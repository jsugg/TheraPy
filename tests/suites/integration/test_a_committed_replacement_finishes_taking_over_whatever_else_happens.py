"""Past its commit a replacement is the conversation; before it, a dead one is not.

C2 T5b, T6, I4, I7, §3. Independent review of S7e. Once B has taken the session,
retiring A and installing B is one transition nothing can cut in half: a disconnect
that arrives then finds B committed, and retires it the ordinary way. Before that,
a peer that has gone takes nothing, a build that never ends is cancelled, and a
failed peer's close keeps being retried without ever touching A.

Vendor doubles, and the real `_PipelineStart` on a real store.
"""

from __future__ import annotations

import asyncio
import io
import json
import threading
from collections.abc import Iterator
from pathlib import Path
from typing import cast

import pytest

from tests.suites.integration.test_pipecat_runtime import (
    FakeConnection,
    FakePeerEmits,
    FakeRequestHandler,
    promoted,
)
from therapy.integrations.pipecat import pipeline
from therapy.integrations.pipecat import runtime as runtime_module
from therapy.integrations.pipecat.runtime import (
    Connection,
    PipecatVoiceGateway,
    PipelineRunner,
)
from therapy.memory import MemoryStore
from therapy.voice import attention, live
from therapy.voice.contracts import (
    ConnectionConflict,
    LaneCounts,
    SessionTarget,
    VoiceUnavailable,
    WebRTCOffer,
)
from therapy.voice.promotion import PromotesAtOnce, RetireLive

_WITHIN_S = 2.0
_A, _B, _C = "peer-1", "peer-2", "peer-3"
#: Enough loop turns for a task that could run to have run.
_SETTLING_TURNS = 20


@pytest.fixture(autouse=True)
def no_conversation_left_coming_up() -> Iterator[None]:
    """Leave the housekeeping gate as found, as the gateway's own tests do."""
    yield
    attention.the_owner_is_connected()


class _Conversations:
    """`run_bot` reduced to its promotion, on a real store; each peer's start kept."""

    def __init__(self, store: MemoryStore) -> None:
        self.store = store
        self.starts: dict[str, pipeline._PipelineStart] = {}  # pyright: ignore[reportPrivateUsage]
        self.tasks: dict[str, asyncio.Task[None]] = {}
        self.committed = {pc_id: asyncio.Event() for pc_id in (_A, _B, _C)}
        self.before_built: dict[str, asyncio.Event] = {}

    async def __call__(self, connection: Connection, target: SessionTarget) -> None:
        from therapy.voice.promotion import current_promotion

        pc_id = connection.pc_id
        session_id = target.session_id
        assert session_id is not None
        task = asyncio.current_task()
        assert task is not None
        self.tasks[pc_id] = task
        start = pipeline._PipelineStart()  # pyright: ignore[reportPrivateUsage]
        self.starts[pc_id] = start
        start.register(
            session_id,
            persona=None,
            allow_materialization=False,
            materialization_parent=None,
        )
        control = current_promotion()
        assert control is not None
        hold = self.before_built.get(pc_id)
        try:
            if hold is not None:
                await hold.wait()
            await pipeline._take_the_session_when_told(start, self.store, control)  # pyright: ignore[reportPrivateUsage]
            self.committed[pc_id].set()
            await asyncio.Event().wait()
        finally:
            await start.commit_landed()
            start.decide()
            # `live` outlives a test, and a restore refuses while it holds anything.
            live.release(session_id, start.token)


def _gateway(
    handler: FakeRequestHandler, runner: PipelineRunner
) -> PipecatVoiceGateway:
    return PipecatVoiceGateway(
        handler=handler,
        request_factory=lambda offer: offer,
        pipeline_runner=runner,
        runner_reports_its_build=True,
        cancel_timeout=0.5,
    )


def _peer(handler: FakeRequestHandler, pc_id: str) -> FakePeerEmits:
    return cast(FakePeerEmits, handler.connections[pc_id].pc)


async def _offered(
    gateway: PipecatVoiceGateway, handler: FakeRequestHandler, session: str
) -> str:
    answer = await gateway.negotiate(
        WebRTCOffer(sdp="offer", type="offer"),
        SessionTarget(session_id=session, new_session=False),
    )
    _peer(handler, answer.pc_id).connect()
    return answer.pc_id


async def _a_live(
    gateway: PipecatVoiceGateway, handler: FakeRequestHandler, session: str
) -> FakeConnection:
    pc_id = await _offered(gateway, handler, session)
    await asyncio.wait_for(promoted(gateway), _WITHIN_S)
    assert gateway.lane_counts().held
    return handler.connections[pc_id]


def _retirements(stream: io.StringIO) -> list[tuple[object, object]]:
    records = [
        cast("dict[str, object]", json.loads(line))
        for line in stream.getvalue().splitlines()
    ]
    return [
        (record.get("pc_id"), record.get("cause"))
        for record in records
        if record.get("event.name") == "voice.retirement"
    ]


def _hold_the_transaction(
    monkeypatch: pytest.MonkeyPatch,
) -> tuple[threading.Event, threading.Event]:
    """From B's on: the first transaction, A's, lands at once."""
    entered, let_go = threading.Event(), threading.Event()
    real_commit = MemoryStore.commit_session_lease
    calls = 0

    def held(self: MemoryStore, session_id: str, lease_g: int) -> bool:
        nonlocal calls
        calls += 1
        if calls > 1:
            entered.set()
            assert let_go.wait(_WITHIN_S), "the test never let the transaction go"
        return real_commit(self, session_id, lease_g)

    monkeypatch.setattr(MemoryStore, "commit_session_lease", held)
    return entered, let_go


def test_a_disconnect_past_the_commit_finds_the_replacement_live_and_retires_it(
    tmp_path: Path, broad_log: io.StringIO
) -> None:
    """Finding 1. T5b is held on the retirement lock, with B committed, as it arrives.

    Mutation: let a disconnect cancel the takeover -> A runs on, owning nothing.
    """
    store = MemoryStore(tmp_path)
    session = store.create_session()

    async def scenario() -> tuple[bool, bool, bool, bool, LaneCounts]:
        handler = FakeRequestHandler(peer_cls=FakePeerEmits)
        conversations = _Conversations(store)
        gateway = _gateway(handler, conversations)
        a = await _a_live(gateway, handler, session)
        retirement_lock = gateway._pipeline_retirement_lock  # pyright: ignore[reportPrivateUsage]
        await retirement_lock.acquire()
        b_id = await _offered(gateway, handler, session)
        await asyncio.wait_for(conversations.committed[b_id].wait(), _WITHIN_S)
        b_owned = live.owns(session, conversations.starts[b_id].token)

        leaving = asyncio.create_task(gateway.disconnect(b_id))
        await asyncio.wait({leaving}, timeout=0.05)
        retirement_lock.release()
        assert await asyncio.wait_for(leaving, _WITHIN_S) is True
        await asyncio.wait({conversations.tasks[_A]}, timeout=_WITHIN_S)

        seen = (
            b_owned,
            a.disconnected,
            conversations.tasks[_A].done(),
            handler.connections[b_id].disconnected,
            gateway.lane_counts(),
        )
        await gateway.close()
        return seen

    b_owned, a_gone, a_ended, b_gone, lanes = asyncio.run(scenario())

    print(
        f"[takeover] b_owned={b_owned} a_gone={a_gone} a_ended={a_ended} "
        f"b_gone={b_gone} lanes={lanes}"
    )
    assert b_owned is True, "the session did not move at the commit"
    assert a_gone is True, "A was left running with no session to own"
    assert a_ended is True
    assert b_gone is True
    assert lanes == LaneCounts(held=False, attempts=0, departures=0)
    assert _retirements(broad_log) == [(_A, "same_session"), (_B, "disconnect")]


def test_a_replacement_whose_peer_closed_while_it_built_leaves_a_everything(
    tmp_path: Path, broad_log: io.StringIO
) -> None:
    """Finding 2, the commit decision. Mutation: ignore the peer there -> A retires."""
    store = MemoryStore(tmp_path)
    session = store.create_session()

    async def scenario() -> tuple[bool, LaneCounts, int, bool]:
        handler = FakeRequestHandler(peer_cls=FakePeerEmits)
        conversations = _Conversations(store)
        gateway = _gateway(handler, conversations)
        a = await _a_live(gateway, handler, session)
        lease = store.session_lease(session)
        conversations.before_built[_B] = asyncio.Event()

        b_id = await _offered(gateway, handler, session)
        promoter = gateway._pending_reaper  # pyright: ignore[reportPrivateUsage]
        assert promoter is not None
        await asyncio.wait({promoter}, timeout=0.05)
        _peer(handler, b_id).connectionState = "closed"
        conversations.before_built[_B].set()
        await asyncio.wait_for(promoted(gateway), _WITHIN_S)

        seen = (
            a.disconnected,
            gateway.lane_counts(),
            store.session_lease(session) - lease,
            conversations.starts[_B].committed,
        )
        await gateway.close()
        return seen

    a_gone, lanes, lease_moved, b_committed = asyncio.run(scenario())

    print(f"[closed] a_gone={a_gone} lanes={lanes} moved={lease_moved}")
    assert a_gone is False, "a replacement with no peer preempted the conversation"
    assert lanes == LaneCounts(held=True, attempts=0, departures=0)
    assert lease_moved == 0, "a dead peer ran its transaction"
    assert b_committed is False
    assert _retirements(broad_log) == [(_A, "shutdown")]


def test_a_first_connection_whose_peer_closed_while_it_built_is_never_installed(
    tmp_path: Path,
) -> None:
    store = MemoryStore(tmp_path)
    session = store.create_session()

    async def scenario() -> LaneCounts:
        handler = FakeRequestHandler(peer_cls=FakePeerEmits)
        conversations = _Conversations(store)
        gateway = _gateway(handler, conversations)
        conversations.before_built[_A] = asyncio.Event()

        a_id = await _offered(gateway, handler, session)
        promoter = gateway._pending_reaper  # pyright: ignore[reportPrivateUsage]
        assert promoter is not None
        await asyncio.wait({promoter}, timeout=0.05)
        _peer(handler, a_id).connectionState = "closed"
        conversations.before_built[_A].set()
        await asyncio.wait_for(promoted(gateway), _WITHIN_S)

        lanes = gateway.lane_counts()
        await gateway.close()
        return lanes

    assert asyncio.run(scenario()) == LaneCounts(held=False, attempts=0, departures=0)


def test_a_peer_that_closes_during_the_transaction_takes_no_ownership(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, broad_log: io.StringIO
) -> None:
    """Finding 2, the ownership step. Mutation: drop the re-check -> B owns, A goes."""
    store = MemoryStore(tmp_path)
    session = store.create_session()
    entered, let_go = _hold_the_transaction(monkeypatch)

    async def scenario() -> tuple[bool, bool, bool, bool]:
        handler = FakeRequestHandler(peer_cls=FakePeerEmits)
        conversations = _Conversations(store)
        gateway = _gateway(handler, conversations)
        a = await _a_live(gateway, handler, session)
        a_token = conversations.starts[_A].token

        b_id = await _offered(gateway, handler, session)
        assert await asyncio.to_thread(entered.wait, _WITHIN_S)
        _peer(handler, b_id).connectionState = "closed"
        let_go.set()
        await asyncio.wait_for(promoted(gateway), _WITHIN_S)

        seen = (
            a.disconnected,
            conversations.starts[_B].committed,
            live.standing_aside(session, a_token) or live.owns(session, a_token),
            gateway.lane_counts().held,
        )
        await gateway.close()
        return seen

    a_gone, b_committed, a_owns, held = asyncio.run(scenario())

    print(f"[transaction] a_gone={a_gone} b_committed={b_committed} a_owns={a_owns}")
    assert (a_gone, b_committed, a_owns, held) == (False, False, True, True)
    assert _retirements(broad_log) == [(_A, "shutdown")]


def test_a_build_that_never_reports_is_cancelled_at_the_promoting_budget(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Finding 3, T6. Mutation: no deadline -> the attempt is held for good."""
    monkeypatch.setattr(runtime_module, "_PENDING_PEER_BUDGET_S", 0.05)

    async def scenario() -> tuple[bool, bool, bool, LaneCounts]:
        handler = FakeRequestHandler()
        hung: list[asyncio.Task[None]] = []

        async def run(connection: Connection, target: SessionTarget) -> None:
            del target
            if connection.pc_id == _A:
                from therapy.voice.promotion import current_promotion

                control = current_promotion()
                assert control is not None
                await control.built()
                control.committed()
            else:
                task = asyncio.current_task()
                assert task is not None
                hung.append(task)
            await asyncio.Event().wait()

        gateway = _gateway(handler, run)
        await gateway.negotiate(
            WebRTCOffer(sdp="a", type="offer"),
            SessionTarget(session_id=None, new_session=True),
        )
        await asyncio.wait_for(promoted(gateway), _WITHIN_S)
        a = handler.connections[_A]
        await gateway.negotiate(
            WebRTCOffer(sdp="b", type="offer"),
            SessionTarget(session_id=None, new_session=True),
        )
        promoter = gateway._pending_reaper  # pyright: ignore[reportPrivateUsage]
        assert promoter is not None
        finished, _ = await asyncio.wait({promoter}, timeout=_WITHIN_S)
        await asyncio.wait(set(hung), timeout=_WITHIN_S)
        seen = (
            promoter in finished,
            handler.connections[_B].disconnected,
            a.disconnected,
            gateway.lane_counts(),
        )
        await gateway.close()
        return seen

    gave_up, b_gone, a_gone, lanes = asyncio.run(scenario())

    print(f"[budget] gave_up={gave_up} b_gone={b_gone} a_gone={a_gone} lanes={lanes}")
    assert gave_up is True, "a hung build held its attempt past the budget"
    assert b_gone is True
    assert a_gone is False
    assert lanes == LaneCounts(held=True, attempts=0, departures=0)


def test_a_failed_peer_that_will_not_close_is_retried_and_a_is_never_touched(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Finding 5. Mutation: no retry -> B stays connected and untracked until shutdown."""
    monkeypatch.setattr(runtime_module, "_PEER_DISPOSAL_RETRY_S", 0.01)

    async def scenario() -> tuple[int, bool, bool, bool]:
        handler = FakeRequestHandler()
        closed = asyncio.Event()

        async def run(connection: Connection, target: SessionTarget) -> None:
            del target
            from therapy.voice.promotion import current_promotion

            if connection.pc_id == _B:
                raise RuntimeError("the build failed")
            control = current_promotion()
            assert control is not None
            await control.built()
            control.committed()
            await asyncio.Event().wait()

        gateway = _gateway(handler, run)
        fresh = SessionTarget(session_id=None, new_session=True)
        await gateway.negotiate(WebRTCOffer(sdp="a", type="offer"), fresh)
        await asyncio.wait_for(promoted(gateway), _WITHIN_S)
        a = handler.connections[_A]

        failures = 2

        async def fails_at_first() -> None:
            nonlocal failures
            if failures:
                failures -= 1
                raise VoiceUnavailable("the peer would not close")
            closed.set()

        # The double counts a close only once its hook has returned.
        original = FakeRequestHandler.handle_web_request

        async def with_a_stubborn_peer(
            self: FakeRequestHandler,
            request: object,
            webrtc_connection_callback: object,
        ) -> dict[str, object] | None:
            answer = await original(
                self,
                request,  # pyright: ignore[reportArgumentType]
                webrtc_connection_callback,  # pyright: ignore[reportArgumentType]
            )
            connection = self.connections.get(_B)
            if connection is not None:
                connection.disconnect_hook = fails_at_first
            return answer

        monkeypatch.setattr(
            FakeRequestHandler, "handle_web_request", with_a_stubborn_peer
        )
        await gateway.negotiate(WebRTCOffer(sdp="b", type="offer"), fresh)
        await asyncio.wait_for(promoted(gateway), _WITHIN_S)
        await asyncio.wait_for(closed.wait(), _WITHIN_S)

        seen = (
            handler.connections[_B].disconnect_calls,
            handler.connections[_B].disconnected,
            a.disconnected,
            handler.closed,
        )
        await gateway.close()
        return seen

    calls, b_gone, a_gone, cleared = asyncio.run(scenario())

    print(f"[retry] calls={calls} b_gone={b_gone} a_gone={a_gone} cleared={cleared}")
    assert calls == 3
    assert b_gone is True
    assert a_gone is False, "the retry reached the live conversation's peer"
    assert cleared is False


def test_a_live_peer_that_will_not_close_leaves_the_replacement_live_and_is_retried(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, broad_log: io.StringIO
) -> None:
    """Audit F4, T5b. B has committed, so A's stubborn peer cannot undo that.

    B ends up installed and reachable, A's task is drained, and A's peer is closed
    alone, however many tries that takes. Mutation: leave A's close to shutdown ->
    A stays connected and untracked.
    """
    monkeypatch.setattr(runtime_module, "_PEER_DISPOSAL_RETRY_S", 0.01)
    store = MemoryStore(tmp_path)
    session = store.create_session()

    async def scenario() -> tuple[LaneCounts, bool, int, bool, bool]:
        handler = FakeRequestHandler(peer_cls=FakePeerEmits)
        conversations = _Conversations(store)
        gateway = _gateway(handler, conversations)
        a = await _a_live(gateway, handler, session)
        closed = asyncio.Event()
        failures = 1

        async def will_not_close() -> None:
            nonlocal failures
            if failures:
                failures -= 1
                raise RuntimeError("the peer would not close")
            closed.set()

        a.disconnect_hook = will_not_close
        b_id = await _offered(gateway, handler, session)
        await asyncio.wait_for(promoted(gateway), _WITHIN_S)
        lanes = gateway.lane_counts()
        await asyncio.wait({conversations.tasks[_A]}, timeout=_WITHIN_S)
        await asyncio.wait_for(closed.wait(), _WITHIN_S)
        seen = (
            lanes,
            conversations.tasks[_A].done(),
            a.disconnect_calls,
            await gateway.disconnect(_A),
            await gateway.disconnect(b_id),
        )
        await gateway.close()
        return seen

    lanes, a_ended, calls, a_reachable, b_reachable = asyncio.run(scenario())

    print(f"[stubborn] lanes={lanes} a_ended={a_ended} calls={calls}")
    assert lanes == LaneCounts(held=True, attempts=0, departures=0)
    assert a_ended is True, "A's task was left unwinding with nobody owning it"
    assert calls == 2, "A's peer was left to shutdown"
    assert a_reachable is False, "A is gone: its id must not resolve to anything"
    assert b_reachable is True, "the replacement is live and must be reachable"
    assert _retirements(broad_log)[:2] == [(_A, "same_session"), (_B, "disconnect")]


async def _a_reporting_conversation(
    connection: Connection, target: SessionTarget
) -> None:
    """Commits at once, as `run_bot` does told so; peer-2 and later fail first."""
    del target
    from therapy.voice.promotion import current_promotion

    if connection.pc_id != _A:
        raise RuntimeError("the build failed")
    control = current_promotion()
    assert control is not None
    await control.built()
    control.committed()
    await asyncio.Event().wait()


def _a_first_conversation_then(
    later: PipelineRunner,
) -> PipelineRunner:
    async def run(connection: Connection, target: SessionTarget) -> None:
        if connection.pc_id == _A:
            await _a_reporting_conversation(connection, target)
        else:
            await later(connection, target)

    return run


async def _commits(connection: Connection, target: SessionTarget) -> None:
    del connection, target
    from therapy.voice.promotion import current_promotion

    control = current_promotion()
    assert control is not None
    await control.built()
    control.committed()
    await asyncio.Event().wait()


_FRESH = SessionTarget(session_id=None, new_session=True)


def test_a_stubborn_a_keeps_being_closed_after_its_task_has_ended(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Sol's sequence 4. A's task ends first, which empties the gateway's fields.

    The job holds the peer it was given, so it does not care. Mutation: read the
    peer from the gateway when the close fails -> nobody to retry.
    """
    monkeypatch.setattr(runtime_module, "_PEER_DISPOSAL_RETRY_S", 0.01)

    async def scenario() -> tuple[int, bool, LaneCounts]:
        handler = FakeRequestHandler()
        gateway = _gateway(handler, _a_first_conversation_then(_commits))
        await gateway.negotiate(WebRTCOffer(sdp="a", type="offer"), _FRESH)
        await asyncio.wait_for(promoted(gateway), _WITHIN_S)
        a = handler.connections[_A]
        let_it_fail, closed = asyncio.Event(), asyncio.Event()
        failed = False

        async def fails_late_once() -> None:
            nonlocal failed
            if not failed:
                failed = True
                await let_it_fail.wait()
                raise RuntimeError("the peer would not close")
            closed.set()

        a.disconnect_hook = fails_late_once
        await gateway.negotiate(WebRTCOffer(sdp="b", type="offer"), _FRESH)
        promoter = gateway._pending_reaper  # pyright: ignore[reportPrivateUsage]
        assert promoter is not None
        await asyncio.wait({promoter}, timeout=0.05)
        let_it_fail.set()
        await asyncio.wait_for(promoted(gateway), _WITHIN_S)
        await asyncio.wait_for(closed.wait(), _WITHIN_S)
        seen = (a.disconnect_calls, a.disconnected, gateway.lane_counts())
        await gateway.close()
        return seen

    calls, a_gone, lanes = asyncio.run(scenario())

    print(f"[seq4] calls={calls} a_gone={a_gone} lanes={lanes}")
    assert (calls, a_gone) == (2, True), "A's open peer was left to shutdown"
    assert lanes == LaneCounts(held=True, attempts=0, departures=0)


def test_a_newer_offer_does_not_cancel_a_failed_peers_disposal(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Sol's sequence 5. The promoter that failed is cancelled; its peer still closes.

    Mutation: close it from the promoter -> the cancel takes the close with it.
    """
    monkeypatch.setattr(runtime_module, "_PEER_DISPOSAL_RETRY_S", 0.01)

    async def scenario() -> tuple[int, bool, LaneCounts, bool]:
        handler = FakeRequestHandler()
        closing, let_it_fail, closed = (asyncio.Event() for _ in range(3))
        failed = False

        async def fails_late_once() -> None:
            nonlocal failed
            if not failed:
                failed = True
                closing.set()
                await let_it_fail.wait()
                raise RuntimeError("the peer would not close")
            closed.set()

        original = FakeRequestHandler.handle_web_request

        async def first_peer_is_stubborn(
            self: FakeRequestHandler,
            request: object,
            webrtc_connection_callback: object,
        ) -> dict[str, object] | None:
            answer = await original(
                self,
                request,  # pyright: ignore[reportArgumentType]
                webrtc_connection_callback,  # pyright: ignore[reportArgumentType]
            )
            self.connections[_A].disconnect_hook = fails_late_once
            return answer

        monkeypatch.setattr(
            FakeRequestHandler, "handle_web_request", first_peer_is_stubborn
        )

        async def only_the_second_builds(
            connection: Connection, target: SessionTarget
        ) -> None:
            if connection.pc_id == _A:
                raise RuntimeError("the build failed")
            await _commits(connection, target)

        gateway = _gateway(handler, only_the_second_builds)
        await gateway.negotiate(WebRTCOffer(sdp="a", type="offer"), _FRESH)
        await asyncio.wait_for(closing.wait(), _WITHIN_S)

        await gateway.negotiate(WebRTCOffer(sdp="b", type="offer"), _FRESH)
        await asyncio.wait_for(promoted(gateway), _WITHIN_S)
        let_it_fail.set()
        done, _ = await asyncio.wait(
            {asyncio.ensure_future(closed.wait())}, timeout=_WITHIN_S
        )
        a = handler.connections[_A]
        seen = (a.disconnect_calls, a.disconnected, gateway.lane_counts(), bool(done))
        await gateway.close()
        return seen

    calls, a_gone, lanes, closed = asyncio.run(scenario())

    print(f"[seq5] calls={calls} a_gone={a_gone} closed={closed} lanes={lanes}")
    assert closed is True, "the failed peer's cleanup died with its promoter"
    assert a_gone is True
    assert lanes == LaneCounts(held=True, attempts=0, departures=0)


def test_a_failed_first_connection_keeps_being_closed_with_nobody_else_on_the_gateway(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The no-A branch used to give up after one try, and its handler swallowed that."""
    monkeypatch.setattr(runtime_module, "_PEER_DISPOSAL_RETRY_S", 0.01)

    async def scenario() -> tuple[int, bool]:
        handler = FakeRequestHandler()
        failures = 2

        async def fails_at_first() -> None:
            nonlocal failures
            if failures:
                failures -= 1
                raise VoiceUnavailable("the peer would not close")

        original = FakeRequestHandler.handle_web_request

        async def stubborn(
            self: FakeRequestHandler,
            request: object,
            webrtc_connection_callback: object,
        ) -> dict[str, object] | None:
            answer = await original(
                self,
                request,  # pyright: ignore[reportArgumentType]
                webrtc_connection_callback,  # pyright: ignore[reportArgumentType]
            )
            self.connections[_A].disconnect_hook = fails_at_first
            return answer

        monkeypatch.setattr(FakeRequestHandler, "handle_web_request", stubborn)

        async def fails(connection: Connection, target: SessionTarget) -> None:
            del connection, target
            raise RuntimeError("the build failed")

        gateway = _gateway(handler, fails)
        await gateway.negotiate(WebRTCOffer(sdp="a", type="offer"), _FRESH)
        await asyncio.wait_for(promoted(gateway), _WITHIN_S)
        a = handler.connections[_A]
        seen = (a.disconnect_calls >= 3, a.disconnected)
        await gateway.close()
        return seen

    assert asyncio.run(scenario()) == (True, True)


def test_a_disposal_holds_no_lane_and_gives_up_at_its_bound(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A peer that never closes is bounded, closes nobody else, and costs no capacity."""
    monkeypatch.setattr(runtime_module, "_PEER_DISPOSAL_RETRY_S", 0.01)
    monkeypatch.setattr(runtime_module, "_PEER_DISPOSAL_ATTEMPTS", 3)

    async def scenario() -> tuple[int, bool, LaneCounts, LaneCounts, bool]:
        handler = FakeRequestHandler()
        gateway = _gateway(
            handler, _a_first_conversation_then(_a_reporting_conversation)
        )
        await gateway.negotiate(WebRTCOffer(sdp="a", type="offer"), _FRESH)
        await asyncio.wait_for(promoted(gateway), _WITHIN_S)
        a = handler.connections[_A]
        original = FakeRequestHandler.handle_web_request

        async def never_closes() -> None:
            raise VoiceUnavailable("the peer will never close")

        async def stubborn(
            self: FakeRequestHandler,
            request: object,
            webrtc_connection_callback: object,
        ) -> dict[str, object] | None:
            answer = await original(
                self,
                request,  # pyright: ignore[reportArgumentType]
                webrtc_connection_callback,  # pyright: ignore[reportArgumentType]
            )
            if _B in self.connections:
                self.connections[_B].disconnect_hook = never_closes
            return answer

        monkeypatch.setattr(FakeRequestHandler, "handle_web_request", stubborn)
        await gateway.negotiate(WebRTCOffer(sdp="b", type="offer"), _FRESH)
        during = gateway.lane_counts()
        await asyncio.wait_for(promoted(gateway), _WITHIN_S)
        after = gateway.lane_counts()
        b = handler.connections[_B]
        calls = b.disconnect_calls
        held_by_live = a.disconnected
        b.disconnect_hook = None
        await gateway.close()
        return calls, held_by_live, during, after, not live.any_active()

    calls, a_gone, during, after, nothing_held = asyncio.run(scenario())

    print(f"[bound] calls={calls} a_gone={a_gone} after={after}")
    assert calls == 3
    assert a_gone is False, "a disposal closed a peer it was not given"
    assert during.held is True
    assert after == LaneCounts(held=True, attempts=0, departures=0)
    assert nothing_held is True


def test_close_stops_a_replacement_that_commits_while_shutdown_is_waiting(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Sol's sequence 2. B's commit lands in one of `close`'s own awaits.

    Mutation: pass over builds and takeovers once -> closed, with a running B held.
    """
    monkeypatch.setattr(runtime_module, "_PEER_DISPOSAL_RETRY_S", 0.01)

    async def scenario() -> tuple[bool, bool, bool]:
        handler = FakeRequestHandler()
        release_commit = asyncio.Event()
        committing = asyncio.Event()
        running: list[asyncio.Task[None]] = []

        async def later(connection: Connection, target: SessionTarget) -> None:
            del target
            from therapy.voice.promotion import current_promotion

            if connection.pc_id == _B:
                raise RuntimeError("the build failed")
            control = current_promotion()
            assert control is not None
            task = asyncio.current_task()
            assert task is not None
            running.append(task)
            await control.built()
            committing.set()
            await release_commit.wait()
            control.committed()
            await asyncio.Event().wait()

        gateway = _gateway(handler, _a_first_conversation_then(later))
        await gateway.negotiate(WebRTCOffer(sdp="a", type="offer"), _FRESH)
        await asyncio.wait_for(promoted(gateway), _WITHIN_S)

        # B fails, and the close of its peer is stuck in a retry `close` has to wait for.
        retrying = asyncio.Event()
        unstick = asyncio.Event()
        original = FakeRequestHandler.handle_web_request

        async def stubborn_second(
            self: FakeRequestHandler,
            request: object,
            webrtc_connection_callback: object,
        ) -> dict[str, object] | None:
            answer = await original(
                self,
                request,  # pyright: ignore[reportArgumentType]
                webrtc_connection_callback,  # pyright: ignore[reportArgumentType]
            )
            connection = self.connections.get(_B)
            if connection is not None and connection.disconnect_hook is None:
                calls = 0

                async def held_close() -> None:
                    nonlocal calls
                    calls += 1
                    if calls == 1:
                        raise RuntimeError("the peer would not close")
                    retrying.set()
                    try:
                        await unstick.wait()
                    except asyncio.CancelledError:
                        await unstick.wait()

                connection.disconnect_hook = held_close
            return answer

        monkeypatch.setattr(FakeRequestHandler, "handle_web_request", stubborn_second)
        await gateway.negotiate(WebRTCOffer(sdp="b", type="offer"), _FRESH)
        await asyncio.wait_for(retrying.wait(), _WITHIN_S)
        await gateway.negotiate(WebRTCOffer(sdp="c", type="offer"), _FRESH)
        await asyncio.wait_for(committing.wait(), _WITHIN_S)

        async def closed_with_c_still_running() -> bool:
            await gateway.close()
            return not running[-1].done()

        closing = asyncio.create_task(closed_with_c_still_running())
        await asyncio.wait({closing}, timeout=0.05)
        release_commit.set()
        await asyncio.wait({closing}, timeout=0.05)
        unstick.set()
        runner_running = await asyncio.wait_for(closing, _WITHIN_S)
        return (
            gateway._closed,  # pyright: ignore[reportPrivateUsage]
            gateway.lane_counts().held,
            runner_running,
        )

    closed, held, runner_running = asyncio.run(scenario())

    print(f"[seq2] closed={closed} held={held} runner_running={runner_running}")
    assert (closed, held, runner_running) == (True, False, False)


def test_a_takeover_that_reaches_a_closed_gateway_tears_its_replacement_down() -> None:
    """A start that swallows its cancel and commits anyway finds `close` already over.

    Mutation: install without checking -> a closed gateway holds a running pipeline.
    """

    async def scenario() -> tuple[bool, bool]:
        handler = FakeRequestHandler()
        built, closed = asyncio.Event(), asyncio.Event()
        running: list[asyncio.Task[None]] = []

        async def run(connection: Connection, target: SessionTarget) -> None:
            del connection, target
            from therapy.voice.promotion import current_promotion

            control = current_promotion()
            assert control is not None
            task = asyncio.current_task()
            assert task is not None
            running.append(task)
            await control.built()
            built.set()
            try:
                await asyncio.Event().wait()
            except asyncio.CancelledError:
                # As a transaction landing in its thread outlives this cancel.
                await closed.wait()
                control.committed()
                await asyncio.Event().wait()

        gateway = _gateway(handler, run)
        await gateway.negotiate(WebRTCOffer(sdp="a", type="offer"), _FRESH)
        await asyncio.wait_for(built.wait(), _WITHIN_S)
        # It outlives the cancel, so shutdown says it could not wait this one out.
        with pytest.raises(VoiceUnavailable, match="shutdown timed out"):
            await gateway.close()
        closed.set()
        await asyncio.wait(set(running), timeout=_WITHIN_S)
        return gateway.lane_counts().held, running[0].done()

    held, torn_down = asyncio.run(scenario())

    print(f"[closed] held={held} torn_down={torn_down}")
    assert (held, torn_down) == (False, True)


def test_the_production_runner_is_one_that_reports_its_build(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Sol's sequence 3 needs a runner that reports nothing; production has none.

    With no runner given, the live conversation is untouched until the commit,
    however long the build. Mutation: only a flag makes a runner report -> the
    synthetic commit retires A before B has built.
    """

    async def scenario() -> tuple[bool, bool]:
        handler = FakeRequestHandler()
        release_build = asyncio.Event()

        async def run_bot(connection: object, **_kwargs: object) -> None:
            from therapy.voice.promotion import current_promotion

            control = current_promotion()
            assert control is not None
            if cast(FakeConnection, connection).pc_id == _B:
                await release_build.wait()
                raise RuntimeError("the build failed")
            await control.built()
            control.committed()
            await asyncio.Event().wait()

        monkeypatch.setattr(runtime_module, "_load_run_bot", lambda: run_bot)
        gateway = PipecatVoiceGateway(
            handler=handler,
            request_factory=lambda offer: offer,
            cancel_timeout=0.5,
        )
        await gateway.negotiate(WebRTCOffer(sdp="a", type="offer"), _FRESH)
        await asyncio.wait_for(promoted(gateway), _WITHIN_S)
        a = handler.connections[_A]
        await gateway.negotiate(WebRTCOffer(sdp="b", type="offer"), _FRESH)
        promoter = gateway._pending_reaper  # pyright: ignore[reportPrivateUsage]
        assert promoter is not None
        await asyncio.wait({promoter}, timeout=0.05)
        while_building = a.disconnected
        release_build.set()
        await asyncio.wait_for(promoted(gateway), _WITHIN_S)
        after_failure = a.disconnected
        await gateway.close()
        return while_building, after_failure

    assert asyncio.run(scenario()) == (False, False), (
        "A went for a B that never committed"
    )


def test_a_wrapped_run_bot_that_fails_before_its_transaction_leaves_a(
    tmp_path: Path,
) -> None:
    """Sol's sequence 3, as the wrapping tests now arrange it: the flag says it reports."""
    store = MemoryStore(tmp_path)
    session = store.create_session()

    async def scenario() -> tuple[bool, LaneCounts]:
        handler = FakeRequestHandler(peer_cls=FakePeerEmits)
        conversations = _Conversations(store)
        release_setup = asyncio.Event()

        async def wrapper(connection: Connection, target: SessionTarget) -> None:
            if connection.pc_id == _B:
                await release_setup.wait()
                raise RuntimeError("its setup failed")
            await conversations(connection, target)

        gateway = _gateway(handler, wrapper)
        a = await _a_live(gateway, handler, session)
        await _offered(gateway, handler, session)
        promoter = gateway._pending_reaper  # pyright: ignore[reportPrivateUsage]
        assert promoter is not None
        await asyncio.wait({promoter}, timeout=0.05)
        release_setup.set()
        await asyncio.wait_for(promoted(gateway), _WITHIN_S)
        seen = (a.disconnected, gateway.lane_counts())
        await gateway.close()
        return seen

    a_gone, lanes = asyncio.run(scenario())

    print(f"[seq3] a_gone={a_gone} lanes={lanes}")
    assert a_gone is False
    assert lanes == LaneCounts(held=True, attempts=0, departures=0)


class _HoldsBsTakeover(PromotesAtOnce):
    """The in-process authority, saying when each takeover reaches the live slot."""

    def __init__(self) -> None:
        self.order: list[str] = []
        self.let_b_go = asyncio.Event()

    async def vacate(self, pc_id: str, retire: RetireLive) -> None:
        self.order.append(f"vacating:{pc_id}")
        if pc_id == _B:
            await self.let_b_go.wait()
        await retire()
        self.order.append(f"vacated:{pc_id}")


def test_replacements_that_commit_close_together_take_over_in_commit_order(
    tmp_path: Path, broad_log: io.StringIO
) -> None:
    """C2 T5b. C commits with B's takeover still under way, and waits its turn.

    Mutation: delete the wait on the previous takeover -> C retires A, B then retires
    C, and the older replacement is left live.
    """
    store = MemoryStore(tmp_path)
    session = store.create_session()

    async def scenario() -> tuple[list[str], str | None, bool, bool]:
        handler = FakeRequestHandler(peer_cls=FakePeerEmits)
        conversations = _Conversations(store)
        authority = _HoldsBsTakeover()
        gateway = PipecatVoiceGateway(
            handler=handler,
            request_factory=lambda offer: offer,
            pipeline_runner=conversations,
            runner_reports_its_build=True,
            authority=authority,
            cancel_timeout=0.5,
        )
        a = await _a_live(gateway, handler, session)
        b_id = await _offered(gateway, handler, session)
        await asyncio.wait_for(conversations.committed[b_id].wait(), _WITHIN_S)
        c_id = await _offered(gateway, handler, session)
        await asyncio.wait_for(conversations.committed[c_id].wait(), _WITHIN_S)
        for _ in range(_SETTLING_TURNS):
            await asyncio.sleep(0)
        authority.let_b_go.set()
        await asyncio.wait_for(promoted(gateway), _WITHIN_S)

        live_peer = gateway._pipeline_connection  # pyright: ignore[reportPrivateUsage]
        seen = (
            authority.order,
            None if live_peer is None else live_peer.pc_id,
            a.disconnected,
            handler.connections[b_id].disconnected,
        )
        await gateway.close()
        return seen

    order, live_peer, a_gone, b_gone = asyncio.run(scenario())

    print(f"[order] order={order} live={live_peer} a_gone={a_gone} b_gone={b_gone}")
    assert order == [
        f"{step}:{pc_id}" for pc_id in (_A, _B, _C) for step in ("vacating", "vacated")
    ]
    assert live_peer == _C, "the newest commit is not the conversation"
    assert (a_gone, b_gone) == (True, True)
    assert _retirements(broad_log)[:2] == [(_A, "same_session"), (_B, "same_session")]


def test_a_peer_handed_to_its_disposal_is_never_revived() -> None:
    """Pipecat evicts a closed peer in its own time, so its id must not resolve here.

    Mutation: delete the id's retirement in `_dispose_peer` -> the renegotiation is
    answered for a peer that has gone.
    """

    async def scenario() -> str:
        handler = FakeRequestHandler()

        async def fails(connection: Connection, target: SessionTarget) -> None:
            del connection, target
            raise RuntimeError("the build failed")

        gateway = _gateway(handler, fails)
        answer = await gateway.negotiate(WebRTCOffer(sdp="a", type="offer"), _FRESH)
        await asyncio.wait_for(promoted(gateway), _WITHIN_S)
        with pytest.raises(ConnectionConflict) as conflict:
            await gateway.negotiate(
                WebRTCOffer(sdp="again", type="offer", pc_id=answer.pc_id), _FRESH
            )
        await gateway.close()
        return str(conflict.value)

    assert asyncio.run(scenario()) == "WebRTC connection is closing or closed"


# `supersede` is not in the manifest, and the fake handler swallows the guard's raise
# just as Pipecat swallows a callback's, which would leave B pending and C unheld.
@pytest.mark.raw_metrics
def test_a_second_offer_during_the_commit_wait_ends_that_attempt_and_goes_on(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, broad_log: io.StringIO
) -> None:
    """Superseded with its transaction in its thread, B takes nothing; C takes over.

    A stays untouched through all of it, and goes only at C's commit. Mutation: leave
    a superseded build running -> B's commit lands and it owns the session.
    """
    store = MemoryStore(tmp_path)
    session = store.create_session()
    entered, let_go = _hold_the_transaction(monkeypatch)

    async def scenario() -> tuple[bool, bool, bool, bool, bool, int, int, LaneCounts]:
        handler = FakeRequestHandler(peer_cls=FakePeerEmits)
        conversations = _Conversations(store)
        gateway = _gateway(handler, conversations)
        a = await _a_live(gateway, handler, session)

        b_id = await _offered(gateway, handler, session)
        assert await asyncio.to_thread(entered.wait, _WITHIN_S)
        c_id = await _offered(gateway, handler, session)
        a_gone_while_undecided = a.disconnected
        let_go.set()
        await asyncio.wait_for(conversations.committed[c_id].wait(), _WITHIN_S)
        await asyncio.wait_for(promoted(gateway), _WITHIN_S)
        await asyncio.wait({conversations.tasks[b_id]}, timeout=_WITHIN_S)

        c_start = conversations.starts[c_id]
        seen = (
            a_gone_while_undecided,
            a.disconnected,
            handler.connections[b_id].disconnected,
            conversations.starts[b_id].committed,
            live.owns(session, c_start.token),
            store.session_lease(session),
            c_start.lease_g,
            gateway.lane_counts(),
        )
        await gateway.close()
        return seen

    a_early, a_gone, b_gone, b_committed, c_owns, lease, c_lease, lanes = asyncio.run(
        scenario()
    )

    print(
        f"[second-offer] a_early={a_early} a_gone={a_gone} b_gone={b_gone} "
        f"b_committed={b_committed} c_owns={c_owns} lanes={lanes}"
    )
    assert a_early is False, "A went before anything had committed"
    assert (a_gone, b_gone, b_committed, c_owns) == (True, True, False, True)
    assert lease == c_lease > 0, "not the newest commit's lease"
    assert lanes == LaneCounts(held=True, attempts=0, departures=0)
    assert _retirements(broad_log)[0] == (_A, "same_session")


def test_close_during_the_commit_wait_waits_out_the_transaction_and_ends_everything(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, broad_log: io.StringIO
) -> None:
    """A stopping server finds B between its `commit` and its outcome.

    Mutation: leave the build out of what `close` stops -> B commits on a closed
    gateway and goes on running.
    """
    store = MemoryStore(tmp_path)
    session = store.create_session()
    entered, let_go = _hold_the_transaction(monkeypatch)

    async def scenario() -> tuple[bool, bool, bool, bool, bool, LaneCounts]:
        handler = FakeRequestHandler(peer_cls=FakePeerEmits)
        conversations = _Conversations(store)
        gateway = _gateway(handler, conversations)
        a = await _a_live(gateway, handler, session)

        b_id = await _offered(gateway, handler, session)
        assert await asyncio.to_thread(entered.wait, _WITHIN_S)
        closing = asyncio.create_task(gateway.close())
        await asyncio.wait({closing}, timeout=0.05)
        let_go.set()
        await asyncio.wait_for(closing, _WITHIN_S)
        await asyncio.wait({conversations.tasks[b_id]}, timeout=_WITHIN_S)

        return (
            a.disconnected,
            handler.connections[b_id].disconnected,
            conversations.starts[b_id].committed,
            conversations.tasks[_A].done(),
            conversations.tasks[b_id].done(),
            gateway.lane_counts(),
        )

    a_gone, b_gone, b_committed, a_ended, b_ended, lanes = asyncio.run(scenario())

    print(
        f"[close] a_gone={a_gone} b_gone={b_gone} b_committed={b_committed} "
        f"a_ended={a_ended} b_ended={b_ended} lanes={lanes}"
    )
    assert (a_gone, b_gone, b_committed) == (True, True, False)
    assert (a_ended, b_ended) == (True, True), "a pipeline outlived the shutdown"
    assert lanes == LaneCounts(held=False, attempts=0, departures=0)
    assert _retirements(broad_log) == [(_A, "shutdown")]
