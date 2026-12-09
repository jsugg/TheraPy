"""A second pipeline for the same conversation that fails to start takes nothing.

C2 §6.2 (step S4a). Two pipelines of one session overlap whenever a conversation
is resumed while another pipeline of it is still running — a departure finishing
an answer, or a replacement being built. The newer one used to take the session's
registries the moment it started: its intake wakeup overwrote the first one's
(and removing its own on the way out left the session with none), and its lease
displaced the first one's, so the first pipeline's finalizer became a no-op and
the failed one's finalizer closed the session underneath a pipeline still in it.

One that does start takes the session at its commit and not before (C2 LD20,
G8, R1): the commit's store transaction reopens the session and bumps its lease,
so a finalizer write already on its way lands nowhere, and one step after it
cancels the previous owner's finalization and moves the ownership.

Real test-mode pipelines; the production `run_bot` constructs each one; the second
one's start fails, or is held, where the runner is handed its worker — after its
build, before its commit. Container-only, as the pipecat stack is (see
`test_voice_turn_pipeline.py`).
"""

from __future__ import annotations

import asyncio
import io
import json
import sqlite3
import threading
from collections.abc import Awaitable, Callable
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing, suppress
from dataclasses import dataclass
from pathlib import Path
from typing import cast

import pytest
from pipecat.frames.frames import EndFrame, Frame
from pipecat.pipeline.runner import WorkerRunner
from pipecat.pipeline.worker import PipelineWorker
from pipecat.processors.frame_processor import FrameDirection, FrameProcessor
from pipecat.transports.smallwebrtc.connection import SmallWebRTCConnection

from tests.utils.type_contracts import MetricCall
from therapy.integrations.pipecat import pipeline
from therapy.knowledge.user_model import UserModel
from therapy.memory import MemoryStore
from therapy.memory.finalizer import finalize_owned_session, register_session_finalizer
from therapy.memory.lease import GrantedLease, LeaseClock
from therapy.memory.store import RowDict
from therapy.observability import telemetry
from therapy.observability.context import current_trace_context
from therapy.voice import live
from therapy.voice.promotion import Promotion, SessionCommitLost, promoting

#: Longer than any one step here takes on a loaded host.
_WITHIN_S = 10.0

type _TransportHandler = Callable[[object, object], Awaitable[None]]
#: A stored turn as a test reads it: its state, and who claimed it.
type _Turn = tuple[str | None, str | None]


class _PassThrough(FrameProcessor):
    """One side of the transport: every frame goes on unchanged."""

    async def process_frame(self, frame: Frame, direction: FrameDirection) -> None:
        await super().process_frame(frame, direction)
        await self.push_frame(frame, direction)


class _Transport:
    """The SmallWebRTC boundary, reduced to two pass-through processors."""

    def __init__(self, *, webrtc_connection: object, params: object) -> None:
        del params
        self.webrtc_connection = webrtc_connection
        self._input = _PassThrough()
        self._output = _PassThrough()
        self.handlers: dict[str, _TransportHandler] = {}

    def input(self) -> FrameProcessor:
        return self._input

    def output(self) -> FrameProcessor:
        return self._output

    def event_handler[T](self, event: str) -> Callable[[T], T]:
        def register(handler: T) -> T:
            self.handlers[event] = cast(_TransportHandler, handler)
            return handler

        return register

    def remove_event_handler(self, event: str, handler: object) -> None:
        if self.handlers.get(event) == handler:
            self.handlers.pop(event, None)


@dataclass(frozen=True, eq=False)
class _Connection:
    """A peer by identity, as the pipeline's per-connection registries key it."""

    pc_id: str


class _Runner:
    """The real runner, stoppable on demand; one built to fail refuses its worker.

    One built held waits where it is handed its worker — its start built and
    registered, not yet committed — until `admit` is set.
    """

    def __init__(self, *, handle_sigint: bool, fails: bool, held: bool) -> None:
        self._runner = WorkerRunner(handle_sigint=handle_sigint)
        self._fails = fails
        self._worker: PipelineWorker | None = None
        self.adding = asyncio.Event()
        self.admit = asyncio.Event()
        if not held:
            self.admit.set()
        self.running = asyncio.Event()
        self.stop = asyncio.Event()

    async def add_workers(self, worker: PipelineWorker) -> None:
        self.adding.set()
        await self.admit.wait()
        if self._fails:
            raise RuntimeError("the second start fails before it runs")
        self._worker = worker
        await self._runner.add_workers(worker)

    async def run(self) -> None:
        worker = self._worker
        assert worker is not None

        async def stop_when_told() -> None:
            await self.stop.wait()
            await worker.queue_frames([EndFrame()])

        stopping = asyncio.create_task(stop_when_told())
        self.running.set()
        try:
            await self._runner.run()
        finally:
            stopping.cancel()
            with suppress(asyncio.CancelledError):
                await stopping


class _Runners:
    """Every runner the pipelines build, in order; those from `failing_from` fail.

    `held`: every runner waits to be admitted before it takes its worker.
    """

    def __init__(self, *, failing_from: int = 1, held: bool = False) -> None:
        self.built: list[_Runner] = []
        self._failing_from = failing_from
        self._held = held

    def __call__(self, *, handle_sigint: bool) -> _Runner:
        runner = _Runner(
            handle_sigint=handle_sigint,
            fails=len(self.built) >= self._failing_from,
            held=self._held,
        )
        self.built.append(runner)
        return runner

    async def first_built(self) -> _Runner:
        while not self.built:
            await asyncio.sleep(0.01)
        return self.built[0]

    async def first_running(self) -> _Runner:
        first = await self.first_built()
        await first.running.wait()
        return first


def _built_transports(monkeypatch: pytest.MonkeyPatch) -> list[_Transport]:
    """Every transport the pipelines build, so a test can close a peer's."""
    transports: list[_Transport] = []

    def transport(*, webrtc_connection: object, params: object) -> _Transport:
        built = _Transport(webrtc_connection=webrtc_connection, params=params)
        transports.append(built)
        return built

    monkeypatch.setattr(pipeline, "SmallWebRTCTransport", transport)
    return transports


def test_a_second_start_that_fails_leaves_the_first_pipeline_its_wakeup_and_finalizer(
    monkeypatch: pytest.MonkeyPatch,
    data_dir: Path,
    metric_calls: list[MetricCall],
) -> None:
    """A runs; B (same session) starts and fails; A is still the one woken and closing.

    Observed, not inferred: the session's wakeup after B's failure, whether the
    session still exists while A runs (a finalizer B scheduled would have closed
    it within the lane's 0.05 s grace), and which finalizations ran once A ended.
    """
    del data_dir  # the fixture's isolation is its effect
    monkeypatch.setenv("THERAPY_TEST_MODE", "1")
    monkeypatch.setattr(pipeline, "SmallWebRTCTransport", _Transport)
    runners = _Runners()
    monkeypatch.setattr(pipeline, "WorkerRunner", runners)
    session_id = MemoryStore().create_session()

    async def scenario() -> tuple[bool, bool, list[str | None]]:
        first = asyncio.create_task(
            pipeline.run_bot(
                cast(SmallWebRTCConnection, _Connection("first-pipeline")),
                resume_session_id=session_id,
                resume_session_resolved=True,
            )
        )
        first_runner = await asyncio.wait_for(runners.first_running(), _WITHIN_S)
        with pytest.raises(RuntimeError, match="second start fails"):
            await asyncio.wait_for(
                pipeline.run_bot(
                    cast(SmallWebRTCConnection, _Connection("second-pipeline")),
                    resume_session_id=session_id,
                    resume_session_resolved=True,
                ),
                _WITHIN_S,
            )
        # B's `run_bot` has returned, so a finalizer it scheduled is registered.
        await pipeline.drain_session_finalizers(_WITHIN_S)
        woken = pipeline._wake_voice_intake_owner(session_id)  # pyright: ignore[reportPrivateUsage]
        still_open = MemoryStore().has_session(session_id)
        first_runner.stop.set()
        await asyncio.wait_for(first, _WITHIN_S)
        await pipeline.drain_session_finalizers(_WITHIN_S)
        finalized = [
            attrs.get("outcome")
            for name, _value, attrs in metric_calls
            if name == "therapy_session_finalizations_total"
            and attrs.get("artifact") == "session"
        ]
        return woken, still_open, finalized

    woken, still_open, finalized = asyncio.run(scenario())

    print(f"[registries] woken={woken} still_open={still_open} finalized={finalized}")
    # One finalization, A's, after A ended: an empty session is discarded by it.
    assert (woken, still_open, finalized) == (True, True, ["empty_deleted"])


def test_a_stopped_pipeline_gives_back_the_turn_it_was_working_on_at_once(
    monkeypatch: pytest.MonkeyPatch, data_dir: Path
) -> None:
    """C2 U1: a stopped pipeline's intake claims are released, not left to lapse.

    A claim is leased for 300 s; the turn under it is pending again the moment
    its pipeline stops, so another pipeline of the conversation takes it at once.
    Test mode transcribes nothing, so the claimed turn stays `transcribing` for
    as long as this pipeline runs.
    """
    del data_dir  # the fixture's isolation is its effect
    monkeypatch.setenv("THERAPY_TEST_MODE", "1")
    monkeypatch.setattr(pipeline, "SmallWebRTCTransport", _Transport)
    runners = _Runners()
    monkeypatch.setattr(pipeline, "WorkerRunner", runners)
    store = MemoryStore()
    session_id = store.create_session()
    turn_id = "claimed-when-its-pipeline-stopped"
    store.accept_voice_intake(
        session_id, turn_id, b"\x10\x27\xf0\xd8" * 800, 16_000, persona="luna"
    )

    async def state_of_the_turn() -> str | None:
        intake = await asyncio.to_thread(
            MemoryStore().voice_intake, turn_id, include_pcm=False
        )
        return None if intake is None else intake.state

    async def scenario() -> tuple[str | None, list[str], float]:
        loop = asyncio.get_running_loop()
        running = asyncio.create_task(
            pipeline.run_bot(
                cast(SmallWebRTCConnection, _Connection("stopping-pipeline")),
                resume_session_id=session_id,
                resume_session_resolved=True,
            )
        )
        runner = await asyncio.wait_for(runners.first_running(), _WITHIN_S)
        deadline = loop.time() + _WITHIN_S
        while (state := await state_of_the_turn()) == "pending_transcription":
            assert loop.time() < deadline, "the pipeline never claimed the turn"
            await asyncio.sleep(0.01)
        runner.stop.set()
        await asyncio.wait_for(running, _WITHIN_S)
        stopped_at = loop.time()
        taken: list[str] = []
        while not taken and loop.time() - stopped_at < 1.0:
            claimed = await asyncio.to_thread(
                MemoryStore().claim_pending_voice_intakes,
                session_id,
                claimant="another-pipeline",
            )
            taken = [intake.client_turn_id for intake in claimed]
            if not taken:
                await asyncio.sleep(0.02)
        waited = loop.time() - stopped_at
        await pipeline.drain_session_finalizers(_WITHIN_S)
        return state, taken, waited

    state_while_running, taken, waited = asyncio.run(scenario())

    print(f"[u1] while_running={state_while_running} taken={taken} waited={waited}")
    assert state_while_running == "transcribing"
    assert taken == [turn_id], "the stopped pipeline kept its claim on the turn"


def test_a_start_that_fails_while_it_is_built_leaves_nothing_holding_its_session(
    monkeypatch: pytest.MonkeyPatch,
    data_dir: Path,
    metric_calls: list[MetricCall],
) -> None:
    """A start that fails after it registered, before it runs, gives its slot back.

    It fails where the reply model is built (an unconfigured provider), long
    before the runner. Nobody else holds the session, so the start keeps it just
    long enough to close what it reopened: the session ends up held by nobody,
    finalized once. A start left registered would hold it forever, and every
    later owner's finalizer would stand aside for it.
    """
    del data_dir  # the fixture's isolation is its effect
    monkeypatch.setenv("THERAPY_TEST_MODE", "1")
    monkeypatch.setattr(pipeline, "SmallWebRTCTransport", _Transport)
    monkeypatch.setattr(pipeline, "WorkerRunner", _Runners())

    def unconfigured() -> object:
        raise RuntimeError("no reply model is configured")

    monkeypatch.setattr(pipeline, "make_llm_service", unconfigured)
    session_id = MemoryStore().create_session()

    async def scenario() -> tuple[bool, list[str | None]]:
        with pytest.raises(RuntimeError, match="no reply model"):
            await asyncio.wait_for(
                pipeline.run_bot(
                    cast(SmallWebRTCConnection, _Connection("unbuilt-pipeline")),
                    resume_session_id=session_id,
                    resume_session_resolved=True,
                ),
                _WITHIN_S,
            )
        await pipeline.drain_session_finalizers(_WITHIN_S)
        finalized = [
            attrs.get("outcome")
            for name, _value, attrs in metric_calls
            if name == "therapy_session_finalizations_total"
            and attrs.get("artifact") == "session"
        ]
        return live.is_active(session_id), finalized

    held, finalized = asyncio.run(scenario())

    print(f"[unbuilt] held={held} finalized={finalized}")
    assert (held, finalized) == (False, ["empty_deleted"])


def test_a_failed_start_whose_teardown_also_fails_still_closes_its_session(
    monkeypatch: pytest.MonkeyPatch,
    data_dir: Path,
    metric_calls: list[MetricCall],
) -> None:
    """The start fails at its runner, and giving back its intake claims fails too.

    Nobody else holds the session, so this start owes it a finalization; a
    teardown step that raises on the way must not drop that debt, or the
    session stays held forever.
    """
    del data_dir  # the fixture's isolation is its effect
    monkeypatch.setenv("THERAPY_TEST_MODE", "1")
    monkeypatch.setattr(pipeline, "SmallWebRTCTransport", _Transport)
    monkeypatch.setattr(pipeline, "WorkerRunner", _Runners(failing_from=0))

    def locked(self: MemoryStore, claimant: str) -> int:
        del self, claimant
        raise sqlite3.OperationalError("database is locked")

    monkeypatch.setattr(MemoryStore, "release_voice_intake_claims", locked)
    session_id = MemoryStore().create_session()

    async def scenario() -> tuple[bool, list[str | None]]:
        with pytest.raises(sqlite3.OperationalError, match="locked"):
            await asyncio.wait_for(
                pipeline.run_bot(
                    cast(SmallWebRTCConnection, _Connection("torn-down-badly")),
                    resume_session_id=session_id,
                    resume_session_resolved=True,
                ),
                _WITHIN_S,
            )
        await pipeline.drain_session_finalizers(_WITHIN_S)
        finalized = [
            attrs.get("outcome")
            for name, _value, attrs in metric_calls
            if name == "therapy_session_finalizations_total"
            and attrs.get("artifact") == "session"
        ]
        return live.is_active(session_id), finalized

    held, finalized = asyncio.run(scenario())

    print(f"[torn-down] held={held} finalized={finalized}")
    assert (held, finalized) == (False, ["empty_deleted"])


def test_a_resume_that_fails_before_its_commit_leaves_the_owners_finalization_intact(
    monkeypatch: pytest.MonkeyPatch,
    data_dir: Path,
    metric_calls: list[MetricCall],
) -> None:
    """A's finalization is queued; B resumes the session and fails before committing.

    C2 G8. Only a commit cancels the owner's finalization, so a resume that never
    commits leaves it running: A's own finalization closes the session, once, and
    B's start takes nothing. Cancelled when B began instead, A's finalization is
    gone and the closing falls to B's failed start.
    """
    del data_dir  # the fixture's isolation is its effect
    monkeypatch.setenv("THERAPY_TEST_MODE", "1")
    monkeypatch.setattr(pipeline, "SmallWebRTCTransport", _Transport)
    monkeypatch.setattr(pipeline, "WorkerRunner", _Runners(failing_from=0))
    store = MemoryStore()
    session_id = store.create_session()

    async def scenario() -> tuple[bool, list[str | None], bool]:
        owner = live.claim(session_id)
        parent = current_trace_context()
        grace_over = asyncio.Event()

        async def after_the_grace() -> None:
            await grace_over.wait()
            await finalize_owned_session(
                session_id,
                store=store,
                user_model=UserModel(),
                owner=owner,
                test_mode=True,
                parent_trace_id=parent.trace_id,
                parent_span_id=parent.span_id,
            )

        owners = register_session_finalizer(session_id, owner, after_the_grace())
        with pytest.raises(RuntimeError, match="second start fails"):
            await asyncio.wait_for(
                pipeline.run_bot(
                    cast(SmallWebRTCConnection, _Connection("failed-resume")),
                    resume_session_id=session_id,
                    resume_session_resolved=True,
                ),
                _WITHIN_S,
            )
        grace_over.set()
        await pipeline.drain_session_finalizers(_WITHIN_S)
        finalized = [
            attrs.get("outcome")
            for name, _value, attrs in metric_calls
            if name == "therapy_session_finalizations_total"
            and attrs.get("artifact") == "session"
        ]
        return owners.cancelled(), finalized, live.is_active(session_id)

    cancelled, finalized, held = asyncio.run(scenario())

    print(f"[g8] owners_cancelled={cancelled} finalized={finalized} held={held}")
    assert (cancelled, finalized, held) == (False, ["empty_deleted"], False)


@pytest.mark.parametrize("close_lands", ["before_the_commit", "across_the_commit"])
def test_a_resumes_commit_reopens_its_session_and_revokes_the_displaced_finalizer(
    monkeypatch: pytest.MonkeyPatch, data_dir: Path, close_lands: str
) -> None:
    """A's finalizer is inside its closing write when B resumes the session (LD20).

    The write is held in its executor thread, where cancelling A's task does not
    reach it, and let go either while B is built but not committed (it lands,
    and B's commit must reopen the session) or once B has committed (B's lease
    must make it land nowhere). Either way B runs in an open session, under a
    lease of its own.
    """
    monkeypatch.setenv("THERAPY_TEST_MODE", "1")
    monkeypatch.setattr(pipeline, "SmallWebRTCTransport", _Transport)
    runners = _Runners(held=True)
    monkeypatch.setattr(pipeline, "WorkerRunner", runners)
    store = MemoryStore()
    session_id = store.create_session()
    store.add_turn(session_id, "user", "text", "en", "I slept badly again.")
    # Answered, so B resumes owing no reply and writes nothing of its own.
    store.add_turn(session_id, "assistant", "text", "en", "That sounds draining.")
    entered, let_close, closed = threading.Event(), threading.Event(), threading.Event()
    real_end_session = MemoryStore.end_session

    def held_end_session(
        self: MemoryStore,
        closed_id: str,
        summary: str | None = None,
        **lease: int | None,
    ) -> object:
        entered.set()
        try:
            assert let_close.wait(_WITHIN_S), "the test never let the close go"
            return real_end_session(self, closed_id, summary, **lease)
        finally:
            closed.set()

    monkeypatch.setattr(MemoryStore, "end_session", held_end_session)

    async def let_the_close_land() -> None:
        let_close.set()
        assert await asyncio.to_thread(closed.wait, _WITHIN_S), "the close never ran"

    async def scenario() -> RowDict | None:
        owner = live.claim(session_id)
        parent = current_trace_context()
        register_session_finalizer(
            session_id,
            owner,
            finalize_owned_session(
                session_id,
                store=store,
                user_model=UserModel(),
                owner=owner,
                test_mode=True,
                parent_trace_id=parent.trace_id,
                parent_span_id=parent.span_id,
            ),
        )
        assert await asyncio.to_thread(entered.wait, _WITHIN_S), (
            "A's finalizer never reached its closing write"
        )
        resuming = asyncio.create_task(
            pipeline.run_bot(
                cast(SmallWebRTCConnection, _Connection("resuming-pipeline")),
                resume_session_id=session_id,
                resume_session_resolved=True,
            )
        )
        b = await asyncio.wait_for(runners.first_built(), _WITHIN_S)
        # B is built: the session reopened and B registered, not committed.
        await asyncio.wait_for(b.adding.wait(), _WITHIN_S)
        if close_lands == "before_the_commit":
            await let_the_close_land()
        b.admit.set()
        await asyncio.wait_for(b.running.wait(), _WITHIN_S)
        if close_lands == "across_the_commit":
            await let_the_close_land()
        while_b_runs = MemoryStore().session(session_id)
        b.stop.set()
        await asyncio.wait_for(resuming, _WITHIN_S)
        await pipeline.drain_session_finalizers(_WITHIN_S)
        return while_b_runs

    session = asyncio.run(scenario())

    assert session is not None
    print(
        f"[ld20 {close_lands}] ended_at={session['ended_at']} "
        f"summary={session['summary']}"
    )
    assert (session["ended_at"], session["summary"]) == (None, None), (
        "B is running in a session A's finalizer closed"
    )
    with closing(sqlite3.connect(data_dir / "therapy-v2.db")) as connection:
        lease = connection.execute(
            "SELECT lease_g FROM sessions WHERE id = ?", (session_id,)
        ).fetchone()
    assert lease is not None
    assert lease[0] > 0, "B's commit left the lease A's finalizer wrote under"


@pytest.mark.parametrize("ended_by", ["cancellation", "shutdown", "the_peer_closing"])
def test_a_commit_interrupted_in_its_transaction_is_waited_out_before_the_session_closes(
    monkeypatch: pytest.MonkeyPatch, data_dir: Path, ended_by: str
) -> None:
    """B is cut short with its commit transaction still to land (LD20).

    A cancelled await does not stop a transaction already in its executor thread.
    Were B's finalization to run first, that transaction would then reopen a
    closed session that nobody owns and nobody will ever close. So nothing closes
    the session until the outcome is known; then B, which took nothing in memory,
    closes it as a start that nobody else holds the session against (`live.abandon`),
    under whichever lease it finds. A stopping server cancels the task awaiting the
    thread too, and that says nothing about the thread: only its end counts.
    """
    monkeypatch.setenv("THERAPY_TEST_MODE", "1")
    monkeypatch.setenv("THERAPY_RECONNECT_GRACE_SECS", "0.05")
    transports = _built_transports(monkeypatch)
    runners = _Runners()
    monkeypatch.setattr(pipeline, "WorkerRunner", runners)
    store = MemoryStore()
    session_id = store.create_session()
    store.add_turn(session_id, "user", "text", "en", "I slept badly again.")
    store.add_turn(session_id, "assistant", "text", "en", "That sounds draining.")
    entered, let_commit = threading.Event(), threading.Event()
    real_commit = MemoryStore.commit_session_lease

    def held_commit(self: MemoryStore, committed_id: str, lease_g: int) -> bool:
        entered.set()
        assert let_commit.wait(_WITHIN_S), "the test never let the commit go"
        return real_commit(self, committed_id, lease_g)

    monkeypatch.setattr(MemoryStore, "commit_session_lease", held_commit)
    connection = _Connection("interrupted-pipeline")

    async def scenario() -> tuple[str | None, RowDict | None]:
        resuming = asyncio.create_task(
            pipeline.run_bot(
                cast(SmallWebRTCConnection, connection),
                resume_session_id=session_id,
                resume_session_resolved=True,
            )
        )
        assert await asyncio.to_thread(entered.wait, _WITHIN_S), "B never committed"
        if ended_by == "cancellation":
            resuming.cancel()
        elif ended_by == "shutdown":
            for task in asyncio.all_tasks() - {asyncio.current_task()}:
                task.cancel()
        else:
            handler = transports[0].handlers["on_client_disconnected"]
            await asyncio.wait_for(handler(transports[0], connection), _WITHIN_S)
        # Several times the grace: a finalizer that did not wait has closed it.
        await asyncio.sleep(0.5)
        during_commit = MemoryStore().session(session_id)
        assert during_commit is not None
        let_commit.set()
        (await asyncio.wait_for(runners.first_built(), _WITHIN_S)).stop.set()
        with suppress(asyncio.CancelledError):
            await asyncio.wait_for(resuming, _WITHIN_S)
        await pipeline.drain_session_finalizers(_WITHIN_S)
        return cast("str | None", during_commit["ended_at"]), MemoryStore().session(
            session_id
        )

    closed_during_commit, session = asyncio.run(scenario())

    assert session is not None
    with closing(sqlite3.connect(data_dir / "therapy-v2.db")) as database:
        lease = database.execute(
            "SELECT lease_g FROM sessions WHERE id = ?", (session_id,)
        ).fetchone()
    print(
        f"[interrupted {ended_by}] closed_during_commit={closed_during_commit} "
        f"ended_at={session['ended_at']} lease={lease}"
    )
    assert closed_during_commit is None, "the session closed under B's open commit"
    assert session["ended_at"] is not None, "open, with no owner and no finalizer"
    assert lease is not None
    assert lease[0] > 0, "the commit's outcome never landed"


def test_a_commit_cancelled_before_its_thread_began_holds_nothing_up(
    monkeypatch: pytest.MonkeyPatch, data_dir: Path
) -> None:
    """Shutdown cancels a commit still queued for a thread: that is its outcome.

    The transaction will never run, so there is nothing to wait for, and this
    start, abandoned with nobody else holding the session, closes it (`live.abandon`).
    A wait watching for the thread to end would run out instead, and read the outcome
    as unknown.
    """
    del data_dir  # the fixture's isolation is its effect
    monkeypatch.setattr(pipeline, "_COMMIT_OUTCOME_WAIT_S", 0.5, raising=False)
    store = MemoryStore()
    session_id = store.create_session()
    let_the_pool_go = threading.Event()
    pool = ThreadPoolExecutor(max_workers=1)
    pool.submit(let_the_pool_go.wait, _WITHIN_S)

    def the_held_pool(_workload: telemetry.WorkloadClass) -> ThreadPoolExecutor:
        return pool

    monkeypatch.setattr(telemetry, "executor_for", the_held_pool)

    async def scenario() -> tuple[bool, bool]:
        start = pipeline._PipelineStart()  # pyright: ignore[reportPrivateUsage]
        start.register(
            session_id,
            persona=None,
            allow_materialization=False,
            materialization_parent=None,
        )
        committing = asyncio.create_task(
            start.commit(store, LeaseClock(store.next_boot_epoch()))
        )
        await asyncio.sleep(0.05)
        for task in asyncio.all_tasks() - {asyncio.current_task()}:
            task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await committing
        await start.commit_landed()
        finalizes = start.decide()
        live.release(session_id, start.token)
        return start.commit_in_flight, finalizes

    try:
        in_flight, finalizes = asyncio.run(scenario())
    finally:
        let_the_pool_go.set()
        pool.shutdown(wait=True)

    lease = store.session_lease(session_id)
    print(f"[never-began] in_flight={in_flight} finalizes={finalizes} lease={lease}")
    assert (in_flight, finalizes, lease) == (False, True, 0)


def test_a_commit_whose_outcome_never_arrives_leaves_the_session_to_the_next_startup(
    monkeypatch: pytest.MonkeyPatch,
    data_dir: Path,
    metric_calls: list[MetricCall],
    broad_log: io.StringIO,
) -> None:
    """B's commit is stuck in its thread past any bound the store could need.

    B stops waiting, because a teardown must end. But the commit could still land
    after anything B closed and reopen it, so with the outcome unknown B closes
    nothing: it says so, lets go of the session, and startup catch-up closes it.
    """
    del data_dir  # the fixture's isolation is its effect
    monkeypatch.setenv("THERAPY_TEST_MODE", "1")
    monkeypatch.setenv("THERAPY_RECONNECT_GRACE_SECS", "0.05")
    monkeypatch.setattr(pipeline, "_COMMIT_OUTCOME_WAIT_S", 0.2, raising=False)
    monkeypatch.setattr(pipeline, "SmallWebRTCTransport", _Transport)
    monkeypatch.setattr(pipeline, "WorkerRunner", _Runners())
    store = MemoryStore()
    session_id = store.create_session()
    store.add_turn(session_id, "user", "text", "en", "I slept badly again.")
    store.add_turn(session_id, "assistant", "text", "en", "That sounds draining.")
    entered, let_commit, landed = (threading.Event() for _ in range(3))
    real_commit = MemoryStore.commit_session_lease

    def stuck_commit(self: MemoryStore, committed_id: str, lease_g: int) -> bool:
        entered.set()
        try:
            assert let_commit.wait(_WITHIN_S), "the test never let the commit go"
            return real_commit(self, committed_id, lease_g)
        finally:
            landed.set()

    monkeypatch.setattr(MemoryStore, "commit_session_lease", stuck_commit)

    async def scenario() -> tuple[bool, bool]:
        resuming = asyncio.create_task(
            pipeline.run_bot(
                cast(SmallWebRTCConnection, _Connection("stuck-pipeline")),
                resume_session_id=session_id,
                resume_session_resolved=True,
            )
        )
        assert await asyncio.to_thread(entered.wait, _WITHIN_S), "B never committed"
        resuming.cancel()
        done, _ = await asyncio.wait({resuming}, timeout=_WITHIN_S / 2)
        # It has ended, so a finalizer scheduled anyway is registered, and waited for.
        await pipeline.drain_session_finalizers(_WITHIN_S)
        held = live.is_active(session_id)
        let_commit.set()
        assert await asyncio.to_thread(landed.wait, _WITHIN_S), "the commit never ran"
        return bool(done), held

    ended_in_time, held = asyncio.run(scenario())

    finalized = [
        attrs.get("outcome")
        for name, _value, attrs in metric_calls
        if name == "therapy_session_finalizations_total"
        and attrs.get("artifact") == "session"
    ]
    errors = [
        (record.get("event.name"), record.get("outcome"), record.get("severity"))
        for record in (json.loads(line) for line in broad_log.getvalue().splitlines())
        if record.get("event.name") == "voice.session_commit_unknown"
    ]
    owed = session_id in store.sessions_awaiting_finalization()
    print(
        f"[unknown] ended_in_time={ended_in_time} held={held} finalized={finalized} "
        f"errors={errors} owed={owed}"
    )
    assert (ended_in_time, held, finalized) == (True, False, [])
    assert errors == [("voice.session_commit_unknown", "timeout", "ERROR")]
    assert owed is True


def _a_session_with_a_resume_held_before_its_commit(
    monkeypatch: pytest.MonkeyPatch, *, grace_s: float = 0.5, failing_from: int = 1
) -> tuple[str, _Runners, list[_Transport]]:
    monkeypatch.setenv("THERAPY_TEST_MODE", "1")
    monkeypatch.setenv("THERAPY_RECONNECT_GRACE_SECS", str(grace_s))
    transports = _built_transports(monkeypatch)
    runners = _Runners(held=True, failing_from=failing_from)
    monkeypatch.setattr(pipeline, "WorkerRunner", runners)
    store = MemoryStore()
    session_id = store.create_session()
    store.add_turn(session_id, "user", "text", "en", "I slept badly again.")
    store.add_turn(session_id, "assistant", "text", "en", "That sounds draining.")
    return session_id, runners, transports


async def _b_built_with_its_peer_closed(
    session_id: str, runners: _Runners, transports: list[_Transport]
) -> tuple[asyncio.Task[None], _Runner]:
    connection = _Connection("closing-pipeline")
    resuming = asyncio.create_task(
        pipeline.run_bot(
            cast(SmallWebRTCConnection, connection),
            resume_session_id=session_id,
            resume_session_resolved=True,
        )
    )
    b = await asyncio.wait_for(runners.first_built(), _WITHIN_S)
    await asyncio.wait_for(b.adding.wait(), _WITHIN_S)
    handler = transports[0].handlers["on_client_disconnected"]
    await asyncio.wait_for(handler(transports[0], connection), _WITHIN_S)
    return resuming, b


async def _b_commits_after_its_peer_closed(
    session_id: str,
    runners: _Runners,
    transports: list[_Transport],
    *,
    committed: Callable[[], None] | None = None,
) -> None:
    """B is built; its peer closes; B commits and ends with nobody stopping it.

    The closing cancelled B's worker before it ran, so the runner is told to stop
    here by nothing else: its returning is what lets B's teardown run at all.
    """
    resuming, b = await _b_built_with_its_peer_closed(session_id, runners, transports)
    b.admit.set()
    await asyncio.wait_for(b.running.wait(), _WITHIN_S)
    if committed is not None:
        committed()
    await asyncio.wait_for(resuming, _WITHIN_S)
    await pipeline.drain_session_finalizers(_WITHIN_S)


def test_a_peer_that_closes_before_the_commit_still_gets_its_session_closed(
    monkeypatch: pytest.MonkeyPatch, data_dir: Path
) -> None:
    """B's peer closes with B still an attempt; B commits; the session closes.

    The commit cancels the finalization of whoever held the session, so one B
    started before it would go too, and a start schedules its finalization once:
    the session would stay open with nobody left to close it.
    """
    del data_dir  # the fixture's isolation is its effect
    session_id, runners, transports = _a_session_with_a_resume_held_before_its_commit(
        monkeypatch
    )

    asyncio.run(_b_commits_after_its_peer_closed(session_id, runners, transports))

    session = MemoryStore().session(session_id)
    assert session is not None
    held = live.is_active(session_id)
    print(f"[peer-closed] ended_at={session['ended_at']} held={held}")
    assert session["ended_at"] is not None, "open, with nobody left to close it"
    assert held is False


def test_the_same_commit_still_cancels_the_finalizer_of_the_owner_it_displaces(
    monkeypatch: pytest.MonkeyPatch,
    data_dir: Path,
    metric_calls: list[MetricCall],
) -> None:
    """A's finalization is pending at B's commit, and B has none of its own yet.

    A's goes, and A's live entry with it, and nothing is pending once B has
    committed. B's teardown then closes the session.
    """
    del data_dir  # the fixture's isolation is its effect
    session_id, runners, transports = _a_session_with_a_resume_held_before_its_commit(
        monkeypatch
    )

    async def scenario() -> tuple[bool, bool, float]:
        owner = live.claim(session_id)
        let_a_go = asyncio.Event()
        at_commit: list[tuple[bool, bool, float]] = []

        async def a_finalization() -> None:
            await let_a_go.wait()

        a = register_session_finalizer(session_id, owner, a_finalization())

        def committed() -> None:
            pending = [
                value
                for name, value, _attrs in metric_calls
                if name == "therapy_session_finalizers_pending"
            ]
            at_commit.append((a.cancelled(), live.owns(session_id, owner), pending[-1]))
            let_a_go.set()

        await _b_commits_after_its_peer_closed(
            session_id, runners, transports, committed=committed
        )
        return at_commit[0]

    cancelled, a_owns, pending = asyncio.run(scenario())

    session = MemoryStore().session(session_id)
    assert session is not None
    print(
        f"[displaced] cancelled={cancelled} a_owns={a_owns} pending={pending} "
        f"ended_at={session['ended_at']}"
    )
    assert (cancelled, a_owns, pending) == (True, False, 0)
    assert session["ended_at"] is not None, "open, with nobody left to close it"


@pytest.mark.parametrize("grace_ends", ["before_the_commit", "during_the_commit"])
def test_an_attempt_starts_no_finalization_however_long_its_commit_takes(
    monkeypatch: pytest.MonkeyPatch, data_dir: Path, grace_ends: str
) -> None:
    """B's peer closed, and the reconnect grace runs out with B still an attempt.

    Until its commit's outcome is known B owns nothing (LD20). A finalization
    started then would skip a session B does not own yet, spending B's one
    chance to close it, or would close one the commit is about to reopen.
    """
    del data_dir  # the fixture's isolation is its effect
    session_id, runners, transports = _a_session_with_a_resume_held_before_its_commit(
        monkeypatch, grace_s=0.1
    )
    entered, let_commit = threading.Event(), threading.Event()
    real_commit = MemoryStore.commit_session_lease

    def held_commit(self: MemoryStore, committed_id: str, lease_g: int) -> bool:
        entered.set()
        assert let_commit.wait(_WITHIN_S), "the test never let the commit go"
        return real_commit(self, committed_id, lease_g)

    monkeypatch.setattr(MemoryStore, "commit_session_lease", held_commit)

    async def scenario() -> None:
        resuming, b = await _b_built_with_its_peer_closed(
            session_id, runners, transports
        )
        if grace_ends == "before_the_commit":
            await asyncio.sleep(0.5)
        b.admit.set()
        assert await asyncio.to_thread(entered.wait, _WITHIN_S), "B never committed"
        if grace_ends == "during_the_commit":
            await asyncio.sleep(0.5)
        let_commit.set()
        await asyncio.wait_for(resuming, _WITHIN_S)
        await pipeline.drain_session_finalizers(_WITHIN_S)

    asyncio.run(scenario())

    session = MemoryStore().session(session_id)
    assert session is not None
    held = live.is_active(session_id)
    print(f"[attempt {grace_ends}] ended_at={session['ended_at']} held={held}")
    assert session["ended_at"] is not None, "open, with nobody left to close it"
    assert held is False


def test_a_start_that_fails_after_its_peer_closed_still_closes_what_it_reopened(
    monkeypatch: pytest.MonkeyPatch, data_dir: Path
) -> None:
    """B's peer closes, then B fails before its commit, and nobody else holds it.

    The closing started nothing, so the session rests on B's abandoned start,
    which keeps it (`live.abandon`) and closes it from its own teardown: the
    settling that catches a teardown gone wrong is left with nothing to do.
    """
    del data_dir  # the fixture's isolation is its effect
    session_id, runners, transports = _a_session_with_a_resume_held_before_its_commit(
        monkeypatch, failing_from=0
    )

    def no_fallback(*_: object) -> None:
        return None

    monkeypatch.setattr(pipeline, "_finalize_after_the_grace", no_fallback)

    async def scenario() -> None:
        resuming, b = await _b_built_with_its_peer_closed(
            session_id, runners, transports
        )
        b.admit.set()
        with pytest.raises(RuntimeError, match="second start fails"):
            await asyncio.wait_for(resuming, _WITHIN_S)
        await pipeline.drain_session_finalizers(_WITHIN_S)

    asyncio.run(scenario())

    session = MemoryStore().session(session_id)
    assert session is not None
    held = live.is_active(session_id)
    print(f"[abandoned] ended_at={session['ended_at']} held={held}")
    assert session["ended_at"] is not None, "open, with nobody left to close it"
    assert held is False


def _claims_released(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    """Which claimants' turns came back: the real release, with a note of who asked."""
    released: list[str] = []
    real_release = MemoryStore.release_voice_intake_claims

    def release(self: MemoryStore, claimant: str) -> int:
        released.append(claimant)
        return real_release(self, claimant)

    monkeypatch.setattr(MemoryStore, "release_voice_intake_claims", release)
    return released


async def _started_to_lose_its_commit(store: MemoryStore, session_id: str) -> None:
    """A real `run_bot` told to commit under a lease a newer commit has overtaken."""
    leases = LeaseClock(store.next_boot_epoch())
    lost, newer = leases.mint(), leases.mint()
    promotion = Promotion()
    with promoting(promotion):
        losing = asyncio.create_task(
            pipeline.run_bot(
                cast(SmallWebRTCConnection, _Connection("losing-pipeline")),
                resume_session_id=session_id,
                resume_session_resolved=True,
            )
        )
    assert await asyncio.wait_for(promotion.until_built(), _WITHIN_S) is None
    assert await asyncio.to_thread(store.commit_session_lease, session_id, newer)
    promotion.commit(GrantedLease(lost))
    with pytest.raises(SessionCommitLost):
        await asyncio.wait_for(losing, _WITHIN_S)


def test_a_lost_commit_with_nobody_else_holding_the_session_still_closes_it(
    monkeypatch: pytest.MonkeyPatch,
    data_dir: Path,
    metric_calls: list[MetricCall],
) -> None:
    """R1. The start lost, took nothing, and is the only one left to close it.

    Mutation: a start that never committed never finalizes -> open and ownerless.
    """
    del data_dir  # the fixture's isolation is its effect
    monkeypatch.setenv("THERAPY_TEST_MODE", "1")
    monkeypatch.setattr(pipeline, "SmallWebRTCTransport", _Transport)
    monkeypatch.setattr(pipeline, "WorkerRunner", _Runners())
    released = _claims_released(monkeypatch)
    store = MemoryStore()
    session_id = store.create_session()
    store.add_turn(session_id, "user", "text", "en", "I slept badly again.")
    store.add_turn(session_id, "assistant", "text", "en", "That sounds draining.")

    async def scenario() -> None:
        await _started_to_lose_its_commit(store, session_id)
        await pipeline.drain_session_finalizers(_WITHIN_S)

    asyncio.run(scenario())

    session = MemoryStore().session(session_id)
    assert session is not None
    finalized = [
        attrs.get("outcome")
        for name, _value, attrs in metric_calls
        if name == "therapy_session_finalizations_total"
        and attrs.get("artifact") == "session"
    ]
    held = live.is_active(session_id)
    print(
        f"[lost-alone] ended_at={session['ended_at']} released={released} "
        f"finalized={finalized} held={held}"
    )
    assert session["ended_at"] is not None, "open, with no owner and no finalizer"
    assert len(released) == 1, "the teardown skipped its claims"
    assert finalized == [], "skipped, or refused for the lease it lost"
    assert held is False


def test_a_lost_commit_leaves_a_running_owner_its_claim_and_its_closing(
    monkeypatch: pytest.MonkeyPatch,
    data_dir: Path,
    metric_calls: list[MetricCall],
) -> None:
    """R1. B releases only what B holds; A goes on, and A closes the session once.

    Mutation: let the lost start finalize -> the session closes under a running A.
    """
    del data_dir  # the fixture's isolation is its effect
    monkeypatch.setenv("THERAPY_TEST_MODE", "1")
    monkeypatch.setattr(pipeline, "SmallWebRTCTransport", _Transport)
    runners = _Runners(failing_from=2)
    monkeypatch.setattr(pipeline, "WorkerRunner", runners)
    released = _claims_released(monkeypatch)
    store = MemoryStore()
    session_id = store.create_session()
    turn_id = "claimed-by-the-running-owner"
    store.accept_voice_intake(
        session_id, turn_id, b"\x10\x27\xf0\xd8" * 800, 16_000, persona="luna"
    )

    async def state_of_the_turn() -> tuple[str | None, str | None]:
        intake = await asyncio.to_thread(
            MemoryStore().voice_intake, turn_id, include_pcm=False
        )
        assert intake is not None
        return intake.state, intake.claim_token

    async def scenario() -> tuple[_Turn, _Turn, bool, int]:
        loop = asyncio.get_running_loop()
        first = asyncio.create_task(
            pipeline.run_bot(
                cast(SmallWebRTCConnection, _Connection("owning-pipeline")),
                resume_session_id=session_id,
                resume_session_resolved=True,
            )
        )
        first_runner = await asyncio.wait_for(runners.first_running(), _WITHIN_S)
        deadline = loop.time() + _WITHIN_S
        while (claimed := await state_of_the_turn())[0] == "pending_transcription":
            assert loop.time() < deadline, "the owner never claimed the turn"
            await asyncio.sleep(0.01)

        await _started_to_lose_its_commit(store, session_id)
        await pipeline.drain_session_finalizers(_WITHIN_S)
        after_the_loss = await state_of_the_turn()
        session = await asyncio.to_thread(MemoryStore().session, session_id)
        assert session is not None
        released_by_b = len(released)
        first_runner.stop.set()
        await asyncio.wait_for(first, _WITHIN_S)
        await pipeline.drain_session_finalizers(_WITHIN_S)
        return claimed, after_the_loss, session["ended_at"] is None, released_by_b

    claimed, after_the_loss, still_open, released_by_b = asyncio.run(scenario())

    finalized = [
        attrs.get("outcome")
        for name, _value, attrs in metric_calls
        if name == "therapy_session_finalizations_total"
        and attrs.get("artifact") == "session"
    ]
    print(
        f"[lost-owner] after_the_loss={after_the_loss[0]} open={still_open} "
        f"released={released} finalized={finalized}"
    )
    assert after_the_loss == claimed, "the lost start released A's claim"
    assert still_open is True, "the lost start closed A's session"
    assert released_by_b == 1, "the lost start's teardown skipped its claims"
    assert len(set(released)) == 2, "two pipelines, two claimants"
    assert len(finalized) == 1, "A closes the session, once"


def test_two_first_starts_of_a_data_directory_share_one_lease_clock(
    monkeypatch: pytest.MonkeyPatch, data_dir: Path
) -> None:
    """Two cold starts build the clock at once, off the loop, each with an epoch.

    Each keeping its own, the one on the lower epoch would lose every commit to
    the other while owning the session in memory. Only one clock is published,
    and the epoch the other took is simply never used.
    """
    pipeline._memory_store_for(data_dir)  # pyright: ignore[reportPrivateUsage]
    both_have_an_epoch = threading.Barrier(2, timeout=_WITHIN_S)
    real_epoch = MemoryStore.next_boot_epoch

    def paused_epoch(self: MemoryStore) -> int:
        epoch = real_epoch(self)
        both_have_an_epoch.wait()
        return epoch

    monkeypatch.setattr(MemoryStore, "next_boot_epoch", paused_epoch)
    clock_for = pipeline._lease_clock_for  # pyright: ignore[reportPrivateUsage]

    with ThreadPoolExecutor(max_workers=2) as pool:
        first, second = pool.map(clock_for, [data_dir, data_dir])
    later = clock_for(data_dir)

    print(f"[clock] shared={first is second} published={later is first}")
    assert (first is second, later is first) == (True, True)
