"""Main's real dispatcher over real worker hosts, in one process (C2 S7f).

The real `WorkerDispatcher`, `WorkerControl`, `WorkerHost` and gateway, over real
sockets, with the pipeline reduced to what main can see of it: a start on a real
store, and a `ConversationReports` a test speaks through. So nothing here builds a
model or spawns anything, and what crosses the wire is what crosses it in production.

Workers are processes in production, and only some of what a process keeps to itself
stays in one here: each host and main have their own `live` tables and their own
seams (`_standing_in_for`). What a test reads of a worker it reads `rig.inside(index)`.
The rest is one for the whole rig: the store, as in production, and, unlike it, the
pipeline's connection-keyed registries and its intake wakeups, `attention`, `floor`
and the finalizer registry (`_finalizers`; `_MainsFinalizer` keeps main's half apart).
Nothing here runs `WorkerService.run()`, `hello` or a supervisor.
"""

from __future__ import annotations

import asyncio
import os
import shutil
import tempfile
import time
import uuid
from collections.abc import (
    AsyncGenerator,
    Awaitable,
    Callable,
    Generator,
    Iterator,
    Mapping,
    MutableMapping,
)
from contextlib import AbstractContextManager, asynccontextmanager, contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
from functools import partial
from pathlib import Path
from typing import Final, cast

import pytest

from tests.suites.integration.test_pipecat_runtime import (
    FakeConnection,
    FakePeerEmits,
    FakeRequestHandler,
)
from therapy import write_fence
from therapy.integrations.pipecat import pipeline
from therapy.integrations.pipecat.runtime import (
    Connection,
    PipecatVoiceGateway,
    PipelineRunner,
    VendorRequest,
)
from therapy.knowledge.user_model import UserModel
from therapy.memory import MemoryStore
from therapy.memory.finalizer import FinalizesHere, session_finalizing
from therapy.memory.lease import LeaseClock
from therapy.observability import clock as app_clock
from therapy.voice import lifecycle_seams, live
from therapy.voice.contracts import (
    OfferOrderingToken,
    SessionTarget,
    WebRTCAnswer,
    WebRTCOffer,
)
from therapy.voice.fence import DEFAULT_ACCOUNT_ID
from therapy.voice.promotion import PromotionAuthority, current_promotion
from therapy.voice.push import T_SHOW_S, ConversationReports, Landing, PushLedger
from therapy.voice.workers.arbitration import ArbitrationBounds
from therapy.voice.workers.dispatch_state import AccountId, PcId
from therapy.voice.workers.dispatcher import WorkerDispatcher
from therapy.voice.workers.host import GatewayFactory, WorkerHost
from therapy.voice.workers.service import Admission, WorkerService

BOOT_ID: Final = "b" * 32
#: Bounds a wait on something the test expects to happen; never a pacing delay.
WITHIN_S: Final = 5.0
ACCOUNT_B: Final = "account-b"

#: The worker a task stands in for: every task a worker's server starts inherits it.
_PROCESS: ContextVar[int | None] = ContextVar("rig_process", default=None)


@contextmanager
def _standing_in_for(index: int | None) -> Generator[None]:
    token = _PROCESS.set(index)
    try:
        yield
    finally:
        _PROCESS.reset(token)


class _PerProcess[V](MutableMapping[str, V]):
    """One of `live`'s tables, a different one in each stand-in process."""

    def __init__(self) -> None:
        self._tables: dict[int | None, dict[str, V]] = {}

    @property
    def _table(self) -> dict[str, V]:
        return self._tables.setdefault(_PROCESS.get(), {})

    def __getitem__(self, key: str) -> V:
        return self._table[key]

    def __setitem__(self, key: str, value: V) -> None:
        self._table[key] = value

    def __delitem__(self, key: str) -> None:
        del self._table[key]

    def __iter__(self) -> Iterator[str]:
        return iter(self._table)

    def __len__(self) -> int:
        return len(self._table)


class _PerProcessInstance[T]:
    """A process-wide object (`SEAMS`, `WRITES`), a different one in each stand-in."""

    def __init__(self, make: Callable[[], T]) -> None:
        self._make = make
        self._instances: dict[int | None, T] = {}

    def __getattr__(self, name: str) -> object:
        process = _PROCESS.get()
        instance = self._instances.get(process)
        if instance is None:
            instance = self._instances[process] = self._make()
        return getattr(instance, name)


@contextmanager
def _each_process_on_its_own() -> Generator[None]:
    tables = (live._owners, live._attempts)  # pyright: ignore[reportPrivateUsage]
    seams = lifecycle_seams.SEAMS
    writes = write_fence.WRITES
    # Each table is typed as the plain dict it stands in for.
    live._owners = _PerProcess()  # type: ignore[assignment]
    live._attempts = _PerProcess()  # type: ignore[assignment]
    lifecycle_seams.SEAMS = cast(
        lifecycle_seams.LifecycleSeams,
        _PerProcessInstance(lifecycle_seams.LifecycleSeams),
    )
    # A worker that loses main stops its own writes, never main's or another's.
    write_fence.WRITES = cast(
        write_fence.WriteFence, _PerProcessInstance(write_fence.WriteFence)
    )
    try:
        yield
    finally:
        live._owners, live._attempts = tables  # pyright: ignore[reportPrivateUsage]
        lifecycle_seams.SEAMS = seams
        write_fence.WRITES = writes


@dataclass
class _OneWorkersHandler(FakeRequestHandler):
    """A worker's vendor handler: its `close` is the only one that reaches its peers.

    The rig's map is shared so that peer ids stay unique, but `close` disconnects its
    whole map, and a real handler's map holds this worker's peers and no others.
    """

    own: list[FakeConnection] = field(default_factory=list[FakeConnection])

    async def handle_web_request(
        self,
        request: VendorRequest,
        webrtc_connection_callback: Callable[[object], Awaitable[None]],
    ) -> dict[str, object] | None:
        async def noted(connection: object) -> None:
            self.own.append(cast(FakeConnection, connection))
            await webrtc_connection_callback(connection)

        return await super().handle_web_request(request, noted)

    async def close(self) -> None:
        self.closed = True
        for connection in self.own:
            await connection.disconnect()


@dataclass(eq=False, slots=True)
class Conversation:
    """What a test reaches: the peer, its session, and what the pipeline would say."""

    connection: Connection
    session_id: str
    reports: ConversationReports
    task: asyncio.Task[None]
    #: Set by a test to keep an answer in flight through a departure.
    in_flight: asyncio.Event | None = None
    #: The answer that departure lands once `in_flight` is set: the conversation's
    #: own work, so whatever stops that work stops this landing too.
    answer: Landing | None = None
    #: Set by a test to keep a departure from saying how it began.
    undecided: asyncio.Event | None = None
    #: Each `answer_landed` main had this page shown, as its channel would carry it.
    shows: list[Mapping[str, object]] = field(
        default_factory=list[Mapping[str, object]]
    )
    #: Its peer closing, as `run_bot`'s `on_client_disconnected` takes it once the
    #: state is terminal; says whether a departure took it or the conversation ended.
    closes_peer: Callable[[], Awaitable[str]] | None = None

    @property
    def peer(self) -> FakeConnection:
        return cast(FakeConnection, self.connection)


@dataclass(eq=False, slots=True)
class HostedWorker:
    index: int
    service: WorkerService
    host: WorkerHost
    socket_path: Path
    handler: FakeRequestHandler
    conversations: dict[str, Conversation]
    server: asyncio.Server
    #: What each peer's offer asked of its pipeline, as the worker read it.
    targets: dict[str, SessionTarget]

    @property
    def incarnation(self) -> str:
        return self.service.executor.envelope.incarnation


@dataclass(eq=False, slots=True)
class RecoveryRun:
    """One recovery job as the rig ran it: its claimant, session, worker and task."""

    claimant: str
    session_id: str
    worker: int
    task: asyncio.Task[None]
    settled: list[str] = field(default_factory=list[str])


@dataclass(eq=False, slots=True)
class Recoveries:
    """The rig's stand-in recovery jobs (C3 Part 5), as `run_bot` reduces to them: each
    claims its session's pending recordings under the job's claimant, waits for
    `proceed`, then settles what it still holds `unheard`, and ends."""

    proceed: asyncio.Event = field(default_factory=asyncio.Event)
    #: The next this many jobs end holding what they claimed, settling none of it:
    #: a job whose teardown's release failed leaves its claims so.
    keeps_claims: int = 0
    running: list[RecoveryRun] = field(default_factory=list[RecoveryRun])
    #: The jobs that settled anything, in the order they did.
    ran: list[RecoveryRun] = field(default_factory=list[RecoveryRun])


def _recovery(store: MemoryStore, recoveries: Recoveries, index: int) -> PipelineRunner:
    async def run(connection: Connection, target: SessionTarget) -> None:
        session_id = target.session_id
        task = asyncio.current_task()
        assert session_id is not None
        assert task is not None
        claimed = store.claim_pending_voice_intakes(
            session_id, claimant=connection.pc_id
        )
        job = RecoveryRun(connection.pc_id, session_id, index, task)
        recoveries.running.append(job)
        await recoveries.proceed.wait()
        if recoveries.keeps_claims > 0:
            recoveries.keeps_claims -= 1
            return
        for intake in claimed:
            if intake.claim_token is not None and store.finish_voice_intake(
                intake.client_turn_id, "unheard", claim_token=intake.claim_token
            ):
                job.settled.append(intake.client_turn_id)
        if job.settled:
            recoveries.ran.append(job)

    return run


@dataclass(eq=False, slots=True)
class Builds:
    """Holds builds short of `built`, and teardowns short of their end, for a test."""

    held: asyncio.Event | None = None
    #: Set by a test to keep an ended pipeline unwinding, as a real turn does for
    #: seconds after its slot has been answered for.
    unwinding: asyncio.Event | None = None


def _conversation(
    store: MemoryStore,
    conversations: dict[str, Conversation],
    builds: Builds,
    targets: dict[str, SessionTarget],
) -> PipelineRunner:
    """`run_bot`, reduced to what crosses to main."""

    async def run(connection: Connection, target: SessionTarget) -> None:
        targets[connection.pc_id] = target
        control = current_promotion()
        assert control is not None
        reports = control.reports
        assert reports is not None
        task = asyncio.current_task()
        assert task is not None
        session_id = target.session_id or uuid.uuid4().hex
        persisted = store.has_session(session_id)
        conversation = Conversation(connection, session_id, reports, task)
        conversations[connection.pc_id] = conversation
        pipeline.register_pipeline_session(connection, session_id)
        if persisted:
            store.reopen_session(session_id)
        start = pipeline._PipelineStart(reports=reports)  # pyright: ignore[reportPrivateUsage]
        start.register(
            session_id,
            persona=target.persona,
            allow_materialization=not persisted,
            materialization_parent=target.materialization_capability
            if not persisted
            and live.consume_materialization(
                session_id, target.materialization_capability
            )
            else None,
        )
        reports.session_bound(session_id, persisted=persisted, persona=target.persona)

        async def deliver() -> None:
            if conversation.undecided is not None:
                await conversation.undecided.wait()
            held = conversation.in_flight
            reports.departing("pipeline", quiet=held is None)
            if held is not None:
                await held.wait()
                if conversation.answer is not None:
                    reports.landed(conversation.answer)
            reports.departed("pipeline")

        pipeline.register_owner_left_deliver(connection, deliver)

        async def closes_peer() -> str:
            """`run_bot`'s peer close: a departure takes it, or the conversation ends
            itself, its owner-left delivery first."""
            cast(FakeConnection, connection).pc.connectionState = "closed"
            if await pipeline.soft_owner_left_peer_closed(
                connection
            ) or pipeline.pipeline_departure_is_owned(connection):
                return "deferred_to_departure"
            await deliver()
            task.cancel()
            return "ended"

        conversation.closes_peer = closes_peer

        def shown_to_the_page(message: Mapping[str, object]) -> bool:
            conversation.shows.append(message)
            return True

        pipeline.register_landing_shower(connection, shown_to_the_page)
        try:
            if builds.held is not None:
                await builds.held.wait()
            await pipeline._take_the_session_when_told(start, store, control)  # pyright: ignore[reportPrivateUsage]
            await asyncio.Event().wait()
        finally:
            await start.commit_landed()
            if builds.unwinding is not None:
                await builds.unwinding.wait()
            start.settle_if_unsettled()
            pipeline._forget_pipeline(connection)  # pyright: ignore[reportPrivateUsage]

    return run


def _gateway_of(
    handler: FakeRequestHandler,
    store: MemoryStore,
    conversations: dict[str, Conversation],
    builds: Builds,
    targets: dict[str, SessionTarget],
    recovery: PipelineRunner,
) -> GatewayFactory:
    async def gateway(authority: PromotionAuthority) -> PipecatVoiceGateway:
        return PipecatVoiceGateway(
            handler=handler,
            request_factory=lambda offer: offer,
            pipeline_runner=_conversation(store, conversations, builds, targets),
            recovery_runner=recovery,
            runner_reports_its_build=True,
            authority=authority,
            cancel_timeout=1.0,
        )

    return gateway


async def until(condition: Callable[[], bool], what: str) -> None:
    """Wait on observed state, bounded; the bound is a failure, not a pace."""
    deadline = time.monotonic() + WITHIN_S
    while not condition():
        assert time.monotonic() < deadline, f"never saw: {what}"
        await asyncio.sleep(0.005)


@contextmanager
def signalling_held(worker: HostedWorker) -> Generator[asyncio.Event]:
    """A gateway still working on its offer until set, or until the test ends:
    closing a gateway waits for the negotiate holding its lock."""
    released = asyncio.Event()

    async def held() -> None:
        await released.wait()

    worker.handler.inside = held
    try:
        yield released
    finally:
        released.set()


def heard(
    worker: HostedWorker, message_type: str, *,
    on_body: Callable[[Mapping[str, object]], None] | None = None,
) -> list[Mapping[str, object]]:
    """Every such command's body, as it reaches this worker, still carried out."""
    bodies: list[Mapping[str, object]] = []
    executor = worker.service.executor
    carry_out = executor._prefixes[message_type]  # pyright: ignore[reportPrivateUsage]

    def prefix(header: Mapping[str, object]) -> Admission:
        body = cast("Mapping[str, object]", header["body"])
        bodies.append(body)
        if on_body is not None:
            on_body(body)
        return carry_out(header)

    executor.register(message_type, prefix)
    return bodies


def heard_probes(worker: HostedWorker) -> list[Mapping[str, object]]:
    """Every `slot_status` this worker is asked, each still answered."""
    return heard(worker, "slot_status")


def lose_on_the_way(
    worker: HostedWorker, message_type: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A report that never reaches main: the fault main's clocks exist for."""
    executor = worker.service.executor
    emit = cast("Callable[..., None]", executor.emit)

    def filtered(kind: str, **fields: object) -> None:
        if kind != message_type:
            emit(kind, **fields)

    monkeypatch.setattr(executor, "emit", filtered)


def said(
    worker: HostedWorker, message_type: str, monkeypatch: pytest.MonkeyPatch
) -> list[Mapping[str, object]]:
    """Each such event's body once this worker has put it on its stream to main."""
    bodies: list[Mapping[str, object]] = []
    executor = worker.service.executor
    emit = cast("Callable[..., None]", executor.emit)

    def noted(kind: str, **fields: object) -> None:
        emit(kind, **fields)
        if kind == message_type:
            bodies.append(cast("Mapping[str, object]", fields["body"]))

    monkeypatch.setattr(executor, "emit", noted)
    return bodies


def _account_root(data_dir: Path, account: str | None) -> Path | None:
    """The rig's accounts, each in a root of its own under the owner's."""
    if account is None or account == DEFAULT_ACCOUNT_ID:
        return None
    return data_dir / "accounts" / account


@dataclass(eq=False, slots=True)
class Rig:
    """The dispatcher, its workers, and what main would have pushed."""

    dispatcher: WorkerDispatcher
    workers: dict[int, HostedWorker]
    store: MemoryStore
    pushed: list[str]
    released: list[str]
    builds: Builds
    #: Where each answered peer went, as main's route said at its answer.
    homes: dict[str, int]
    #: Each incarnation whose open journal attempts main closed (T14).
    closed_attempts: list[str]
    #: The recovery jobs main had the workers run (C3 Part 5).
    recoveries: Recoveries

    def hosting(self, pc_id: str) -> HostedWorker:
        return self.workers[self.homes[pc_id]]

    def inside(self, index: int) -> AbstractContextManager[None]:
        """Read this worker's own `live` and seams, as its process would."""
        return _standing_in_for(index)

    def armed_in(self, index: int) -> list[lifecycle_seams.ArmedSeam]:
        with self.inside(index):
            return lifecycle_seams.SEAMS.armed()

    async def seam(
        self, name: str, op: str, *, page: str, deadline_s: float | None = None
    ) -> tuple[str, ...]:
        """Arm or release a seam as a carrier does, in every warm worker."""
        return await self.dispatcher.drive_seam(
            name, op, client_id=page, session_id=None, deadline_s=deadline_s
        )

    def conversation(self, pc_id: str) -> Conversation:
        return self.hosting(pc_id).conversations[pc_id]

    async def peer_closed(self, conversation: Conversation) -> str:
        """The page closes this conversation's peer, inside the worker hosting it."""
        closes = conversation.closes_peer
        assert closes is not None, "the conversation's pipeline never started"
        with self.inside(self.homes[conversation.connection.pc_id]):
            return await closes()

    async def caught_up(self) -> None:
        """Main has read everything each worker sent before now: one stream each, and
        a reply asked for now comes after all of it, seam switch or not."""
        await self.dispatcher.module_report(__name__)

    async def offered(
        self,
        sdp: str,
        *,
        page: str = "page",
        sequence: int = 1,
        session: str | None = None,
        account: str | None = None,
        capability: object | None = None,
        persona: str | None = None,
        shows_ack: bool = False,
    ) -> WebRTCAnswer:
        answer = await self.dispatcher.negotiate(
            WebRTCOffer(sdp=sdp, type="offer"),
            SessionTarget(
                session_id=session,
                new_session=session is None,
                persona=persona,
                materialization_capability=capability,
                account_id=account or DEFAULT_ACCOUNT_ID,
                data_dir=_account_root(self.store.data_dir, account),
            ),
            OfferOrderingToken(page, sequence, shows_ack=shows_ack),
        )
        state = self.dispatcher._state  # pyright: ignore[reportPrivateUsage]
        route = state.route(
            AccountId(account or DEFAULT_ACCOUNT_ID), PcId(answer.pc_id)
        )
        assert route is not None
        self.homes[answer.pc_id] = route.worker
        return answer

    async def live(
        self,
        sdp: str,
        *,
        page: str = "page",
        sequence: int = 1,
        session: str | None = None,
        account: str | None = None,
        persona: str | None = None,
        shows_ack: bool = False,
    ) -> Conversation:
        """T1 through T5b, the browser's half included."""
        answer = await self.offered(
            sdp,
            page=page,
            sequence=sequence,
            session=session,
            account=account,
            persona=persona,
            shows_ack=shows_ack,
        )
        worker = self.hosting(answer.pc_id)
        peer = cast(FakePeerEmits, worker.handler.connections[answer.pc_id].pc)
        peer.connect()
        await until(
            lambda: state_of(self, answer.pc_id, account) == "live",
            f"{sdp} went live",
        )
        return worker.conversations[answer.pc_id]


def state_of(rig: Rig, pc_id: str, account: str | None = None) -> str | None:
    """What main believes of a peer; None once it has no route."""
    state = rig.dispatcher._state  # pyright: ignore[reportPrivateUsage]
    route = state.route(AccountId(account or DEFAULT_ACCOUNT_ID), PcId(pc_id))
    slot = None if route is None else state.slot(route.slot)
    return None if slot is None else slot.state.value


class _MainsFinalizer(FinalizesHere):
    """Main's, in a process it shares with its workers: their finalizers are not its.

    `_finalizers` is one registry here and one per process in production, so without
    this a commit's cancel of main's own would pass for main's word to a worker.
    """

    def __init__(
        self,
        store: MemoryStore,
        user_model: Callable[[], UserModel],
        *,
        is_hosted: Callable[[str], bool],
        test_mode: bool,
    ) -> None:
        super().__init__(store, user_model, is_hosted=is_hosted, test_mode=test_mode)
        self.in_workers: set[str] = set()

    def cancel(self, session_id: str) -> bool:
        if session_id in self.in_workers and session_finalizing(session_id):
            return False
        return super().cancel(session_id)


def _note_finalizers(worker: HostedWorker, home: _MainsFinalizer) -> None:
    """Which sessions this worker is running, for main's half of the registry."""
    start = worker.host._finalize_start  # pyright: ignore[reportPrivateUsage]

    def noted(header: Mapping[str, object]) -> Admission:
        body = cast("Mapping[str, object]", header["body"])
        home.in_workers.add(cast(str, body["session_id"]))
        return start(header)

    worker.service.executor.register("finalize_start", noted)


@asynccontextmanager
async def hosted_workers(
    data_dir: Path,
    *,
    count: int = 2,
    clock: Callable[[], float] = app_clock.now,
    deadlines: Mapping[str, float] | None = None,
    grace_s: float = 5.0,
    arbitration: ArbitrationBounds | None = None,
    show_within_s: float = T_SHOW_S,
    sweep_every_s: float | None = None,
    recovery_runner: PipelineRunner | None = None,
    recovery_received: Callable[[Mapping[str, object]], None] | None = None,
) -> AsyncGenerator[Rig, None]:
    """`count` warm workers attached to one dispatcher, torn down in shutdown's order.

    `sweep_every_s` is main's recovery sweep's cadence, production's if None."""
    store = MemoryStore(data_dir)
    pushed: list[str] = []
    released: list[str] = []
    closed_attempts: list[str] = []
    test_mode = os.environ.get("THERAPY_TEST_MODE") == "1"

    def models() -> UserModel:
        return UserModel(data_dir)

    async def stores() -> tuple[MemoryStore, UserModel]:
        return store, models()

    def recorded(session_id: str) -> int:
        pushed.append(session_id)
        return 1

    def release(pc_id: str) -> tuple[str, ...]:
        released.append(pc_id)
        return store.release_voice_intake_claims_with_ids(pc_id)

    def close_attempts(incarnation: str) -> int:
        closed_attempts.append(incarnation)
        return 0

    def hosted(session_id: str) -> bool:
        return dispatcher.hosts_session(DEFAULT_ACCOUNT_ID, session_id)

    home = _MainsFinalizer(store, models, is_hosted=hosted, test_mode=test_mode)
    dispatcher = WorkerDispatcher(
        worker_count=count,
        leases=LeaseClock(store.next_boot_epoch()),
        ledger=PushLedger(
            recorded,
            show_within_s=show_within_s,
            notify_member=lambda _account, session_id: recorded(session_id),
        ),
        resume_grace_s=grace_s,
        release_claims=release,
        owes_work=store.voice_recovery_placement,
        member_release_claims=lambda _account, pc_id: release(pc_id),
        member_owes_work=lambda _account, session: store.voice_recovery_placement(
            session
        ),
        member_finalizer=lambda _account: home,
        owing_sessions=store.sessions_owing_voice_work,
        observe_work=store.voice_recovery_placements,
        close_attempts=close_attempts,
        finalizer=home,
        clock=clock,
        deadlines=deadlines,
        arbitration=arbitration,
        sweep_every_s=sweep_every_s,
    )
    directory = Path(tempfile.mkdtemp(prefix="therapy-hosted-", dir="/tmp"))
    workers: dict[int, HostedWorker] = {}
    builds = Builds()
    recoveries = Recoveries()
    # One map, so that peer ids are unique across the workers' handlers.
    connections: dict[str, FakeConnection] = {}
    with _each_process_on_its_own():
        try:
            for index in range(1, count + 1):
                socket_path = directory / f"worker-{index}.sock"
                service = WorkerService(
                    socket_path, index=index, worker_count=count, boot_id=BOOT_ID
                )
                handler = _OneWorkersHandler(
                    peer_cls=FakePeerEmits, connections=connections
                )
                conversations: dict[str, Conversation] = {}
                targets: dict[str, SessionTarget] = {}
                host = WorkerHost(
                    service.executor,
                    gateway=_gateway_of(
                        handler,
                        store,
                        conversations,
                        builds,
                        targets,
                        recovery_runner or _recovery(store, recoveries, index),
                    ),
                    stores=stores,
                    data_dir_of=partial(_account_root, data_dir),
                    account_stores=lambda _root: stores(),
                )
                with _standing_in_for(index):
                    host.install()
                    server = await asyncio.start_unix_server(
                        service._answer,  # pyright: ignore[reportPrivateUsage]
                        path=str(socket_path),
                    )
                workers[index] = HostedWorker(
                    index,
                    service,
                    host,
                    socket_path,
                    handler,
                    conversations,
                    server,
                    targets,
                )
                _note_finalizers(workers[index], home)
                if recovery_received is not None:
                    heard(workers[index], "recover", on_body=recovery_received)
            for worker in workers.values():
                dispatcher.worker_warm(
                    worker.index,
                    worker.incarnation,
                    worker.socket_path,
                    BOOT_ID,
                    said_warm=True,
                )
            rig = Rig(
                dispatcher,
                workers,
                store,
                pushed,
                released,
                builds,
                {},
                closed_attempts,
                recoveries,
            )
            # Main publishes a worker once it has written its first frame; the worker
            # can write back only once it has read it, and sends nothing said before.
            await until(
                lambda: (
                    len(dispatcher.host_lanes()) == count
                    and all(
                        worker.service.executor._writer is not None  # pyright: ignore[reportPrivateUsage]
                        for worker in workers.values()
                    )
                ),
                "the workers attached",
            )
            yield rig
        finally:
            await dispatcher.close()
            for worker in workers.values():
                with _standing_in_for(worker.index):
                    await worker.host.close()
                    await worker.service.executor.close()
                worker.server.close()
            shutil.rmtree(directory, ignore_errors=True)
