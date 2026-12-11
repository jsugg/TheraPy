"""A worker takes a conversation from T2 to T5b only as main tells it to (C2 §2, §3).

The spec's S7e RED, in this process: a scripted main, with `DispatchState`'s own
decisions, drives the worker's real executor over a real socket. The worker hosts
through the real gateway, on vendor doubles: the pipeline is `run_bot` reduced to
its promotion, on a real store, so nothing here builds a model or spawns anything.
`test_a_test_mode_worker_takes_a_scripted_main_through_promotion.py` is the same
script against a real test-mode worker.

Symbols this step adds are imported inside the tests that need them, so each test
reds on its own before the step.
"""

from __future__ import annotations

import asyncio
import uuid
from collections.abc import AsyncGenerator, Callable, Coroutine, Iterator
from contextlib import asynccontextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, cast

import pytest

from tests.suites.integration.test_pipecat_runtime import (
    FakeConnection,
    FakePeerEmits,
    FakeRequestHandler,
)
from tests.utils.control_stream import WITHIN_S, served_worker
from tests.utils.scripted_main import Attempt, ScriptedMain, body_of, scripted_main
from therapy.integrations.pipecat import pipeline
from therapy.integrations.pipecat.runtime import (
    Connection,
    PipecatVoiceGateway,
    PipelineRunner,
)
from therapy.memory import MemoryStore
from therapy.memory.lease import LeaseClock
from therapy.voice import attention, lifecycle_seams, live
from therapy.voice.contracts import SessionTarget
from therapy.voice.fence import DEFAULT_ACCOUNT_ID
from therapy.voice.lifecycle_seams import SeamKey
from therapy.voice.workers.dispatch_state import Retire

if TYPE_CHECKING:
    from therapy.inference.protocol import Frame
    from therapy.voice.promotion import PromotionAuthority
    from therapy.voice.workers.host import GatewayFactory

_SWITCH = lifecycle_seams.LIFECYCLE_FAULT_ENV
_PAGE_A, _PAGE_B = "page-a", "page-b"


@pytest.fixture(autouse=True)
def no_conversation_left_coming_up() -> Iterator[None]:
    """Leave the housekeeping gate as found, as the gateway's own tests do."""
    yield
    attention.the_owner_is_connected()


@pytest.fixture(autouse=True)
def fresh_seams(monkeypatch: pytest.MonkeyPatch) -> None:
    """A registry of this test's own, read by the gateway at call time."""
    monkeypatch.setattr(lifecycle_seams, "SEAMS", lifecycle_seams.LifecycleSeams())


def _conversation(
    store: MemoryStore, pipelines: dict[str, asyncio.Task[None]]
) -> PipelineRunner:
    """`run_bot` from its start's registration to `runner.run()`, on a real store."""

    async def run(connection: Connection, target: SessionTarget) -> None:
        from therapy.voice.promotion import current_promotion

        task = asyncio.current_task()
        assert task is not None
        pipelines[connection.pc_id] = task
        session_id = target.session_id or uuid.uuid4().hex
        start = pipeline._PipelineStart()  # pyright: ignore[reportPrivateUsage]
        start.register(
            session_id,
            persona=None,
            allow_materialization=False,
            materialization_parent=None,
        )
        control = current_promotion()
        assert control is not None
        try:
            await pipeline._take_the_session_when_told(start, store, control)  # pyright: ignore[reportPrivateUsage]
            await asyncio.Event().wait()
        finally:
            await start.commit_landed()
            start.decide()
            live.release(session_id, start.token)

    return run


@dataclass(frozen=True, slots=True)
class _Rig:
    """What a test reaches past main's stream for: the peers, the store, the leases."""

    main: ScriptedMain
    handler: FakeRequestHandler
    store: MemoryStore
    leases: LeaseClock
    pipelines: dict[str, asyncio.Task[None]]

    def connection(self, attempt: Attempt) -> FakeConnection:
        return self.handler.connections[attempt.pc_id]

    def is_running(self, attempt: Attempt) -> bool:
        """A slot's state only says what the worker wrote: this is the conversation."""
        return not self.pipelines[attempt.pc_id].done()

    def connect(self, attempt: Attempt) -> None:
        """The browser's half of T4."""
        cast(FakePeerEmits, self.connection(attempt).pc).connect()

    async def answered_and_connected(
        self, sdp: str, *, page: str, session: str | None = None
    ) -> Attempt:
        attempt = await self.main.answered(sdp, page=page, session=session)
        self.connect(attempt)
        return attempt

    async def live(self, sdp: str, *, page: str, session: str | None = None) -> Attempt:
        attempt = await self.answered_and_connected(sdp, page=page, session=session)
        assert await self.main.live(attempt, self.leases.mint()) == ()
        return attempt


def _gateway_of(
    handler: FakeRequestHandler,
    store: MemoryStore,
    pipelines: dict[str, asyncio.Task[None]],
) -> GatewayFactory:
    async def gateway(authority: PromotionAuthority) -> PipecatVoiceGateway:
        return PipecatVoiceGateway(
            handler=handler,
            request_factory=lambda offer: offer,
            pipeline_runner=_conversation(store, pipelines),
            runner_reports_its_build=True,
            authority=authority,
            cancel_timeout=1.0,
        )

    return gateway


@asynccontextmanager
async def _rig(tmp_path: Path) -> AsyncGenerator[_Rig, None]:
    from therapy.voice.workers.host import WorkerHost

    store = MemoryStore(tmp_path)
    handler = FakeRequestHandler(peer_cls=FakePeerEmits)
    pipelines: dict[str, asyncio.Task[None]] = {}

    async with served_worker() as worker:
        host = WorkerHost(
            worker.service.executor, gateway=_gateway_of(handler, store, pipelines)
        )
        host.install()
        async with scripted_main(
            worker.socket_path, worker.envelope, within_s=WITHIN_S
        ) as main:
            try:
                yield _Rig(
                    main,
                    handler,
                    store,
                    LeaseClock(store.next_boot_epoch()),
                    pipelines,
                )
            finally:
                await host.close()


type _Scenario = Callable[[_Rig], Coroutine[object, object, None]]


def _run(tmp_path: Path, scenario: _Scenario) -> None:
    async def run() -> None:
        async with _rig(tmp_path) as rig:
            await scenario(rig)

    asyncio.run(run())


def test_a_scripted_main_takes_a_replacement_from_its_offer_to_its_commit(
    tmp_path: Path,
) -> None:
    """T1 through T5b, A live throughout, and A goes on main's `retire`, not before."""

    async def scenario(rig: _Rig) -> None:
        session = rig.store.create_session()
        a = await rig.live("a", page=_PAGE_A, session=session)
        assert await rig.main.state_of(a) == "LIVE"
        assert rig.is_running(a)

        b = await rig.answered_and_connected("b", page=_PAGE_B, session=session)
        assert await rig.main.state_of(b) == "PENDING"
        await rig.main.granted(b)
        assert await rig.main.state_of(b) == "PROMOTING"
        lease_g = rig.leases.mint()
        _, request_id = await rig.main.commit_sent(b, lease_g)
        effects = await rig.main.committed(b, request_id)

        (retire,) = effects
        assert isinstance(retire, Retire)
        assert (retire.to.slot, retire.cause, retire.replaced_by_pc_id) == (
            a.slot,
            "same_session",
            b.pc_id,
        )
        assert rig.store.session_lease(session) == lease_g, "not main's lease"
        assert await rig.main.state_of(b) == "LIVE"
        assert await rig.main.state_of(a) == "LIVE", "only main's retire ends A"
        assert rig.is_running(a), "only main's retire ends A"
        assert rig.connection(a).disconnected is False
        assert rig.connection(b).disconnected is False

    _run(tmp_path, scenario)


def test_the_fail_promotion_seam_answers_promote_failed_and_a_stays_live(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """The spec's RED. Mutation: restore the retire before the build -> A is gone."""
    monkeypatch.setenv(_SWITCH, "1")

    async def scenario(rig: _Rig) -> None:
        a = await rig.live("a", page=_PAGE_A)
        rig.main.send(
            "test_seam",
            name="fail_promotion",
            op="arm",
            params={"client_id": _PAGE_B},
        )
        await rig.main.receive("accepted")

        b = await rig.answered_and_connected("b", page=_PAGE_B)
        await rig.main.granted(b)
        failed = await rig.main.receive("promote_failed", "built")

        assert failed.header["type"] == "promote_failed"
        assert body_of(failed)["slot"] == b.wire
        slot = rig.main.state.slot(b.slot)
        assert slot is not None
        assert body_of(failed)["g"] == slot.g
        # Answers a grant, which its prefix ack settled: no request is left to name.
        assert "request_id" not in failed.header
        assert await rig.main.state_of(a) == "LIVE"
        assert rig.is_running(a), "A stayed LIVE on paper only"
        assert rig.connection(a).disconnected is False, "A stayed LIVE on paper only"
        assert rig.connection(b).disconnected is True
        assert await rig.main.state_of(b) == "RETIRED"
        assert rig.main.state.promote_failed(b.slot, g=cast(int, body_of(failed)["g"]))

    _run(tmp_path, scenario)


def test_a_commit_that_loses_its_compare_and_set_answers_on_the_commit(
    tmp_path: Path,
) -> None:
    """R1: `promote_failed` answers `commit`, and nothing moved, so A stays."""

    async def scenario(rig: _Rig) -> None:
        session = rig.store.create_session()
        a = await rig.live("a", page=_PAGE_A, session=session)
        b = await rig.answered_and_connected("b", page=_PAGE_B, session=session)
        await rig.main.granted(b)
        lost_lease, newer = rig.leases.mint(), rig.leases.mint()
        assert rig.store.commit_session_lease(session, newer)

        _, request_id = await rig.main.commit_sent(b, lost_lease)
        failed = await rig.main.receive("promote_failed", "committed")

        assert failed.header["type"] == "promote_failed", failed.header
        assert failed.header["request_id"] == request_id
        assert body_of(failed)["error_type"] == "SessionCommitLost"
        assert await rig.main.state_of(a) == "LIVE"
        assert rig.is_running(a)
        assert rig.connection(a).disconnected is False
        assert rig.connection(b).disconnected is True

    _run(tmp_path, scenario)


def test_a_commit_for_a_peer_that_has_gone_runs_nothing_and_a_stays(
    tmp_path: Path,
) -> None:
    """Main's `commit` crossed the peer's close: `promote_failed`, and no transaction."""

    async def scenario(rig: _Rig) -> None:
        session = rig.store.create_session()
        a = await rig.live("a", page=_PAGE_A, session=session)
        lease_before = rig.store.session_lease(session)
        b = await rig.answered_and_connected("b", page=_PAGE_B, session=session)
        await rig.main.granted(b)
        cast(FakePeerEmits, rig.connection(b).pc).connectionState = "closed"

        _, request_id = await rig.main.commit_sent(b, rig.leases.mint())
        failed = await rig.main.receive("promote_failed", "committed")

        assert failed.header["type"] == "promote_failed", failed.header
        assert failed.header["request_id"] == request_id
        assert body_of(failed)["error_type"] == "PromotionCancelled"
        assert rig.store.session_lease(session) == lease_before
        assert await rig.main.state_of(a) == "LIVE"
        assert rig.is_running(a)
        assert rig.connection(a).disconnected is False

    _run(tmp_path, scenario)


def test_a_commits_prefix_answers_the_next_command_while_its_body_runs(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Guard and version bump first: a repeat is `stale` with the transaction held."""
    import threading

    entered, let_go = threading.Event(), threading.Event()
    real_commit = MemoryStore.commit_session_lease

    def held(self: MemoryStore, session_id: str, lease_g: int) -> bool:
        entered.set()
        assert let_go.wait(WITHIN_S), "the test never let the transaction go"
        return real_commit(self, session_id, lease_g)

    monkeypatch.setattr(MemoryStore, "commit_session_lease", held)

    async def scenario(rig: _Rig) -> None:
        session = rig.store.create_session()
        a = await rig.answered_and_connected("a", page=_PAGE_A, session=session)
        await rig.main.granted(a)
        commit, request_id = await rig.main.commit_sent(a, rig.leases.mint())
        assert await asyncio.to_thread(entered.wait, WITHIN_S)

        rig.main.send(
            "commit",
            slot=a.wire,
            expect_v=commit.expect_v,
            g=commit.g,
            lease_g=commit.lease_g,
        )
        stale = await rig.main.receive("stale")

        assert body_of(stale)["state"] == "COMMITTING"
        assert cast(int, body_of(stale)["v"]) == commit.expect_v + 1
        let_go.set()
        assert await rig.main.committed(a, request_id) == ()

    _run(tmp_path, scenario)


def test_a_command_for_another_version_or_grant_changes_nothing(tmp_path: Path) -> None:
    async def scenario(rig: _Rig) -> None:
        a = await rig.answered_and_connected("a", page=_PAGE_A)
        connected = body_of(await rig.main.receive("peer_connected"))
        version = cast(int, connected["v"])
        rig.main.send("promote_grant", slot=a.wire, expect_v=version + 1, g=1)
        assert body_of(await rig.main.receive("stale"))["state"] == "PENDING"
        rig.main.send("commit", slot=a.wire, expect_v=version, g=1, lease_g=7)
        assert body_of(await rig.main.receive("stale"))["state"] == "PENDING"
        rig.main.send("promote_grant", slot=a.wire, expect_v=version, g=1)
        await rig.main.receive("accepted")
        built = body_of(await rig.main.receive("built"))
        rig.main.send("commit", slot=a.wire, expect_v=built["v"], g=2, lease_g=7)
        assert body_of(await rig.main.receive("stale"))["state"] == "PROMOTING"
        rig.main.send("promote_grant", slot="never-offered", expect_v=0, g=1)
        unknown = body_of(await rig.main.receive("stale"))
        assert (unknown["state"], unknown["v"]) == ("RETIRED", 0)

    _run(tmp_path, scenario)


def test_a_repeated_negotiate_is_stale_and_starts_nothing(tmp_path: Path) -> None:
    async def scenario(rig: _Rig) -> None:
        a = await rig.main.answered("a", page=_PAGE_A)
        rig.main.send(
            "negotiate",
            slot=a.wire,
            expect_v=0,
            offer={"sdp": "again", "type": "offer"},
            target={
                "session_id": None,
                "new_session": True,
                "persona": None,
                "materialization_grant": None,
                "session_personas": {},
            },
            supersedes=[],
            page={"client_id": _PAGE_A, "seq": 1, "shows_ack": False},
        )
        await rig.main.receive("stale")
        assert rig.handler.callback_count == 1

    _run(tmp_path, scenario)


def test_a_negotiate_the_gateway_refuses_answers_with_its_kind(tmp_path: Path) -> None:
    from fastapi import HTTPException

    async def scenario(rig: _Rig) -> None:
        rig.handler.failure = HTTPException(status_code=422)
        rig.main.send(
            "negotiate",
            slot="1",
            expect_v=0,
            offer={"sdp": "bad", "type": "offer"},
            target={
                "session_id": None,
                "new_session": True,
                "persona": None,
                "materialization_grant": None,
                "session_personas": {},
            },
            supersedes=[],
            page={"client_id": _PAGE_A, "seq": 1, "shows_ack": False},
        )
        assert body_of(await rig.main.receive("error"))["kind"] == "invalid"
        assert rig.handler.callback_count == 0

    _run(tmp_path, scenario)


def test_a_materialization_grant_is_refused_until_a_worker_can_honour_one(
    tmp_path: Path,
) -> None:
    """Dropping it would resume nothing and say nothing (preflight table 3, row 1)."""

    async def scenario(rig: _Rig) -> None:
        rig.main.send(
            "negotiate",
            slot="1",
            expect_v=0,
            offer={"sdp": "grant", "type": "offer"},
            target={
                "session_id": "session-1",
                "new_session": False,
                "persona": None,
                "materialization_grant": "grant-1",
                "session_personas": {},
            },
            supersedes=[],
            page={"client_id": _PAGE_A, "seq": 1, "shows_ack": False},
        )
        assert body_of(await rig.main.receive("error"))["kind"] == "unavailable"
        assert rig.handler.callback_count == 0

    _run(tmp_path, scenario)


def test_each_answer_refills_the_certificate_pool(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """R8: one fill per answer, off the loop; a refused offer used no certificate."""
    from fastapi import HTTPException

    from therapy.integrations.pipecat import dtls_certificates

    filled = asyncio.Queue[str]()
    fills: list[str] = []

    def fill() -> None:
        import threading

        fills.append(threading.current_thread().name)
        filled.put_nowait(threading.current_thread().name)

    monkeypatch.setattr(dtls_certificates, "fill", fill)

    async def scenario(rig: _Rig) -> None:
        loop_thread = __import__("threading").current_thread().name
        rig.handler.failure = HTTPException(status_code=422)
        rig.main.send(
            "negotiate",
            slot="refused",
            expect_v=0,
            offer={"sdp": "bad", "type": "offer"},
            target={
                "session_id": None,
                "new_session": True,
                "persona": None,
                "materialization_grant": None,
                "session_personas": {},
            },
            supersedes=[],
            page={"client_id": _PAGE_A, "seq": 1, "shows_ack": False},
        )
        assert body_of(await rig.main.receive("error"))["kind"] == "invalid"
        rig.handler.failure = None
        await rig.main.answered("a", page=_PAGE_A)
        thread = await asyncio.wait_for(filled.get(), WITHIN_S)
        assert thread != loop_thread, "the refill ran on the event loop"
        await rig.main.answered("b", page=_PAGE_B)
        await asyncio.wait_for(filled.get(), WITHIN_S)
        assert filled.empty()

    _run(tmp_path, scenario)

    # The host's close waited for every refill, so none of them is still to come.
    assert len(fills) == 2, "a refused offer spent a refill"


def test_a_seam_is_refused_unless_the_workers_own_environment_carries_the_switch(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.delenv(_SWITCH, raising=False)

    async def scenario(rig: _Rig) -> None:
        rig.main.send(
            "test_seam", name="barrier", op="arm", params={"client_id": _PAGE_A}
        )
        assert body_of(await rig.main.receive("error"))["kind"] == "seam_disabled"
        assert lifecycle_seams.SEAMS.idle()

    _run(tmp_path, scenario)


def test_a_seam_is_armed_and_released_with_a_positive_reply(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setenv(_SWITCH, "1")

    async def scenario(rig: _Rig) -> None:
        rig.main.send(
            "test_seam",
            name="barrier",
            op="arm",
            params={"session": "session-1", "deadline": 7},
        )
        await rig.main.receive("accepted")
        (armed,) = lifecycle_seams.SEAMS.armed()
        assert armed.key == SeamKey(session_id="session-1")
        assert 0 < armed.remaining_s <= 7

        rig.main.send(
            "test_seam",
            name="barrier",
            op="arm",
            params={"session": "session-1"},
        )
        assert body_of(await rig.main.receive("error"))["kind"] == "conflict"

        rig.main.send(
            "test_seam",
            name="barrier",
            op="release",
            params={"session": "session-1"},
        )
        await rig.main.receive("accepted")
        assert lifecycle_seams.SEAMS.idle()

    _run(tmp_path, scenario)


@pytest.mark.parametrize(
    ("name", "op", "params"),
    [
        ("no_such_seam", "arm", {"client_id": _PAGE_A}),
        ("barrier", "no_such_op", {"client_id": _PAGE_A}),
        ("barrier", "arm", {}),
        ("barrier", "arm", {"client_id": _PAGE_A, "session": "session-1"}),
        ("barrier", "arm", {"client_id": _PAGE_A, "deadline": 3600}),
    ],
)
def test_a_seam_outside_what_the_registry_can_do_is_invalid(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    name: str,
    op: str,
    params: dict[str, object],
) -> None:
    monkeypatch.setenv(_SWITCH, "1")

    async def scenario(rig: _Rig) -> None:
        rig.main.send("test_seam", name=name, op=op, params=params)
        assert body_of(await rig.main.receive("error"))["kind"] == "invalid"
        assert lifecycle_seams.SEAMS.idle()

    _run(tmp_path, scenario)


def test_a_gateway_that_cannot_be_built_retires_the_slot_it_refused(
    tmp_path: Path,
) -> None:
    """Finding 4. Mutation: build it outside the offer's handling -> RESERVED for good."""
    from therapy.voice.workers.host import WorkerHost

    async def no_gateway(authority: PromotionAuthority) -> PipecatVoiceGateway:
        del authority
        raise RuntimeError("the vendor stack would not load")

    offer: dict[str, object] = {
        "slot": "1",
        "expect_v": 0,
        "offer": {"sdp": "a", "type": "offer"},
        "target": {
            "session_id": None,
            "new_session": True,
            "persona": None,
            "materialization_grant": None,
            "session_personas": {},
        },
        "supersedes": [],
        "page": {"client_id": _PAGE_A, "seq": 1, "shows_ack": False},
    }

    async def scenario() -> tuple[object, object, object]:
        async with served_worker() as worker:
            WorkerHost(worker.service.executor, gateway=no_gateway).install()
            async with scripted_main(
                worker.socket_path, worker.envelope, within_s=WITHIN_S
            ) as main:
                main.send("negotiate", **offer)
                refused = body_of(await main.receive("error"))
                main.send("slot_status", slot="1")
                status = body_of(await main.receive("slot_state"))
                main.send("negotiate", **offer)
                repeat = body_of(await main.receive("stale"))
                return refused["kind"], status["state"], repeat["state"]

    assert asyncio.run(scenario()) == ("unavailable", "RETIRED", "RETIRED")


# `supersede` is not in the manifest, and the fake handler swallows the guard's raise.
@pytest.mark.raw_metrics
def test_a_superseded_attempt_is_named_on_the_wire_and_its_late_answer_closes_its_peer(
    tmp_path: Path,
) -> None:
    """§5.3, R12, from `DispatchState` to the peer.

    X is still RESERVED when Y is offered, so Y's `negotiate` carries X's cancel, and
    X's answer, which raced it, owes `close_peer`.
    """

    async def scenario(rig: _Rig) -> None:
        x = rig.main.offered("x", page=_PAGE_A)
        y = rig.main.offered("y", page=_PAGE_B)
        late = await rig.main.answer_taken(x)
        await rig.main.answer_taken(y)

        supersedes = [
            body["supersedes"]
            for message_type, body in rig.main.sent
            if message_type == "negotiate"
        ]
        closed = [
            body["slot"]
            for message_type, body in rig.main.sent
            if message_type == "close_peer"
        ]
        assert supersedes == [[], [late.wire]]
        assert closed == [late.wire]
        # Whichever got there first, `supersedes` or `close_peer`, the slot is over.
        reply = await rig.main.receive("retired", "stale")
        assert body_of(reply)["slot"] == late.wire
        assert rig.connection(late).disconnected

    _run(tmp_path, scenario)


def test_mains_control_stream_takes_a_real_host_from_its_offer_to_its_commit(
    tmp_path: Path,
) -> None:
    """`WorkerControl` and `WorkerHost` meet: nothing else covers that seam until S7f.

    Both real, over a real socket: main's framing, sequencing and reply matching
    against the worker's prefixes and bodies. Only the pipeline is reduced.
    """
    from therapy.voice.workers.client import Intent, WorkerControl
    from therapy.voice.workers.host import WorkerHost

    store = MemoryStore(tmp_path)
    session = store.create_session()
    lease_g = LeaseClock(store.next_boot_epoch()).mint()
    handler = FakeRequestHandler(peer_cls=FakePeerEmits)
    pipelines: dict[str, asyncio.Task[None]] = {}
    account = DEFAULT_ACCOUNT_ID

    async def scenario() -> tuple[str, str, str, str, bool, int]:
        events: asyncio.Queue[Frame] = asyncio.Queue()

        async def event(message_type: str) -> Frame:
            while True:
                frame = await asyncio.wait_for(events.get(), WITHIN_S)
                if frame.header["type"] == message_type:
                    return frame

        async def asked(message_type: str, **body: object) -> Frame:
            reply = control.submit(Intent(message_type, account, body))
            return await asyncio.wait_for(reply, WITHIN_S)

        async with served_worker() as worker:
            host = WorkerHost(
                worker.service.executor,
                gateway=_gateway_of(handler, store, pipelines),
            )
            host.install()
            control = WorkerControl(
                worker.socket_path,
                envelope=worker.envelope,
                worker_count=1,
                on_event=events.put_nowait,
            )
            await control.connect()
            try:
                answer = await asked(
                    "negotiate",
                    slot="1",
                    expect_v=0,
                    offer={"sdp": "a", "type": "offer"},
                    target={
                        "session_id": session,
                        "new_session": False,
                        "persona": None,
                        "materialization_grant": None,
                        "session_personas": {},
                    },
                    supersedes=[],
                    page={"client_id": _PAGE_A, "seq": 1, "shows_ack": False},
                )
                pc_id = cast(str, body_of(answer)["pc_id"])
                cast(FakePeerEmits, handler.connections[pc_id].pc).connect()
                connected = body_of(await event("peer_connected"))
                accepted = await asked(
                    "promote_grant", slot="1", expect_v=connected["v"], g=1
                )
                built = body_of(await event("built"))
                committed = await asked(
                    "commit", slot="1", expect_v=built["v"], g=1, lease_g=lease_g
                )
                status = await asked("slot_status", slot="1")
                return (
                    cast(str, answer.header["type"]),
                    cast(str, accepted.header["type"]),
                    cast(str, committed.header["type"]),
                    cast(str, body_of(status)["state"]),
                    not pipelines[pc_id].done(),
                    store.session_lease(session),
                )
            finally:
                await control.close()
                await host.close()

    answered, accepted, committed, state, running, lease = asyncio.run(scenario())

    print(f"[seam] {answered} {accepted} {committed} state={state} lease={lease}")
    assert (answered, accepted, committed) == ("answer", "accepted", "committed")
    assert (state, running) == ("LIVE", True)
    assert lease == lease_g, "not main's lease"
