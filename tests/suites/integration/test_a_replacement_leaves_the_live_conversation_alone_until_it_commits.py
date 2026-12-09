"""A connected replacement takes nothing from the live conversation before its commit.

C2 §2 T4-T6, I4, I7, R1, S7e. B builds beside A, under a fence of its own. A goes
only once B has committed: a B that fails to build, or to commit, finds A exactly
as it was, still owned, still reachable, its peer connected. In one process the
in-process adapter commits at once, so A then goes where it always did.

Driven through the adapter's vendor doubles: no browser, no real peer, no model.
Symbols this step adds are imported inside the tests that need them, so each test
reds on its own before the step.
"""

from __future__ import annotations

import asyncio
import io
import json
from collections.abc import Callable, Iterator
from typing import cast

import pytest

from tests.suites.integration.test_pipecat_runtime import (
    FakeConnection,
    FakePeerEmits,
    FakeRequestHandler,
    promoted,
)
from therapy.integrations.pipecat.runtime import (
    Connection,
    PipecatVoiceGateway,
    PipelineRunner,
)
from therapy.voice import attention
from therapy.voice.contracts import LaneCounts, SessionTarget, WebRTCOffer

_WITHIN_S = 2.0
_FRESH = SessionTarget(session_id=None, new_session=True)
_SESSION = SessionTarget(session_id="session-a", new_session=False)


@pytest.fixture(autouse=True)
def no_conversation_left_coming_up() -> Iterator[None]:
    """Leave the housekeeping gate as found, as the gateway's own tests do."""
    yield
    attention.the_owner_is_connected()


def _gateway(
    handler: FakeRequestHandler, runner: PipelineRunner
) -> PipecatVoiceGateway:
    """A gateway whose runner reports its build, as the production one does."""
    return PipecatVoiceGateway(
        handler=handler,
        request_factory=lambda offer: offer,
        pipeline_runner=runner,
        runner_reports_its_build=True,
        cancel_timeout=0.5,
    )


def _retirements(stream: io.StringIO) -> list[dict[str, object]]:
    records = [
        cast("dict[str, object]", json.loads(line))
        for line in stream.getvalue().splitlines()
    ]
    return [r for r in records if r.get("event.name") == "voice.retirement"]


async def _commits_at_once(connection: Connection, target: SessionTarget) -> None:
    """`run_bot`'s promotion, its transaction left out: built, told, owner."""
    del connection, target
    from therapy.voice.promotion import current_promotion

    control = current_promotion()
    assert control is not None
    await control.built()
    control.committed()
    await asyncio.Event().wait()


def _a_then(
    replacement: Callable[[Connection, SessionTarget], object],
) -> PipelineRunner:
    """peer-1 goes live as usual; every later peer runs `replacement`."""

    async def run(connection: Connection, target: SessionTarget) -> None:
        if connection.pc_id == "peer-1":
            await _commits_at_once(connection, target)
            return
        await cast("asyncio.Future[None]", replacement(connection, target))

    return run


async def _live(
    gateway: PipecatVoiceGateway,
    handler: FakeRequestHandler,
    target: SessionTarget = _FRESH,
) -> FakeConnection:
    answer = await gateway.negotiate(WebRTCOffer(sdp="a", type="offer"), target)
    await asyncio.wait_for(promoted(gateway), _WITHIN_S)
    assert gateway.lane_counts().held
    return handler.connections[answer.pc_id]


def test_the_live_conversation_stays_live_while_its_replacement_builds(
    broad_log: io.StringIO,
) -> None:
    """Mutation: restore the retire before the build -> A is gone before B built."""

    async def scenario() -> tuple[bool, int, LaneCounts, bool]:
        handler = FakeRequestHandler()
        started = asyncio.Event()

        async def still_building(connection: Connection, target: SessionTarget) -> None:
            del connection, target
            started.set()
            await asyncio.Event().wait()

        gateway = _gateway(handler, _a_then(still_building))
        a = await _live(gateway, handler)
        await gateway.negotiate(WebRTCOffer(sdp="b", type="offer"), _FRESH)
        await asyncio.wait_for(started.wait(), _WITHIN_S)
        promoter = gateway._pending_reaper  # pyright: ignore[reportPrivateUsage]
        assert promoter is not None
        await asyncio.wait({promoter}, timeout=0.05)

        held = (a.disconnected, a.disconnect_calls, gateway.lane_counts())
        reachable = await gateway.disconnect(a.pc_id)
        await gateway.close()
        return *held, reachable

    disconnected, calls, lanes, reachable = asyncio.run(scenario())

    print(f"[building] a_disconnected={disconnected} calls={calls} lanes={lanes}")
    assert (disconnected, calls) == (False, 0), "A was retired for a B still building"
    assert lanes == LaneCounts(held=True, attempts=1, departures=0)
    assert reachable, "A's references were overwritten during B's build"
    # The one retirement is the disconnect above, not the replacement.
    assert [r.get("cause") for r in _retirements(broad_log)][:1] == ["disconnect"]


def test_a_replacement_that_fails_to_build_closes_its_own_peer_and_no_other() -> None:
    """Mutation: a failed build clears the handler -> A's peer goes with it."""

    async def scenario() -> tuple[bool, bool, bool, LaneCounts]:
        handler = FakeRequestHandler()

        async def fails(connection: Connection, target: SessionTarget) -> None:
            del connection, target
            raise RuntimeError("the build failed")

        gateway = _gateway(handler, _a_then(fails))
        a = await _live(gateway, handler)
        answer = await gateway.negotiate(WebRTCOffer(sdp="b", type="offer"), _FRESH)
        await asyncio.wait_for(promoted(gateway), _WITHIN_S)
        seen = (
            a.disconnected,
            handler.connections[answer.pc_id].disconnected,
            handler.closed,
            gateway.lane_counts(),
        )
        await gateway.close()
        return seen

    a_gone, b_gone, cleared, lanes = asyncio.run(scenario())

    print(f"[failed] a_gone={a_gone} b_gone={b_gone} cleared={cleared} lanes={lanes}")
    assert a_gone is False, "a failed build disconnected the live conversation's peer"
    assert b_gone is True, "the failed replacement's peer was left open"
    assert cleared is False
    assert lanes == LaneCounts(held=True, attempts=0, departures=0)


def test_a_failed_build_leaves_a_departing_peer_to_finish() -> None:
    """The same handler-wide close would cut a departure's peer as well."""

    async def scenario() -> tuple[bool, int]:
        from therapy.integrations.pipecat.pipeline import (
            OwedTurns,
            register_owed_turns_query,
            register_owner_left_deliver,
        )

        handler = FakeRequestHandler()
        release = asyncio.Event()

        async def fails(connection: Connection, target: SessionTarget) -> None:
            del connection, target
            raise RuntimeError("the build failed")

        gateway = _gateway(handler, _a_then(fails))
        a = await _live(gateway, handler)

        async def deliver() -> None:
            await release.wait()

        register_owner_left_deliver(a, deliver)
        register_owed_turns_query(
            a, lambda: OwedTurns(admitting=frozenset(), answering=frozenset({"t"}))
        )
        assert await gateway.disconnect(a.pc_id, wait_for_departure=False)
        await gateway.negotiate(WebRTCOffer(sdp="b", type="offer"), _FRESH)
        await asyncio.wait_for(promoted(gateway), _WITHIN_S)
        seen = (a.disconnected, gateway.lane_counts().departures)
        release.set()
        await gateway.close()
        return seen

    assert asyncio.run(scenario()) == (False, 1)


def test_a_replacement_that_fails_to_commit_leaves_the_live_conversation_untouched(
    broad_log: io.StringIO,
) -> None:
    """R1: the transaction raised or lost, so nothing moved and T6 applies."""

    async def scenario() -> tuple[bool, bool, LaneCounts]:
        from therapy.voice.promotion import SessionCommitLost, current_promotion

        handler = FakeRequestHandler()

        async def loses(connection: Connection, target: SessionTarget) -> None:
            del target
            control = current_promotion()
            assert control is not None
            await control.built()
            raise SessionCommitLost(connection.pc_id)

        gateway = _gateway(handler, _a_then(loses))
        a = await _live(gateway, handler)
        answer = await gateway.negotiate(WebRTCOffer(sdp="b", type="offer"), _FRESH)
        await asyncio.wait_for(promoted(gateway), _WITHIN_S)
        seen = (
            a.disconnected,
            handler.connections[answer.pc_id].disconnected,
            gateway.lane_counts(),
        )
        await gateway.close()
        return seen

    a_gone, b_gone, lanes = asyncio.run(scenario())

    print(f"[lost] a_gone={a_gone} b_gone={b_gone} lanes={lanes}")
    assert (a_gone, b_gone) == (False, True)
    assert lanes == LaneCounts(held=True, attempts=0, departures=0)
    assert [r.get("cause") for r in _retirements(broad_log)] == ["shutdown"]


def test_the_live_conversation_goes_only_once_its_replacement_has_committed() -> None:
    """Built, committed, then A: in one process, in that order."""

    async def scenario() -> list[str]:
        handler = FakeRequestHandler()
        order: list[str] = []

        async def commits(connection: Connection, target: SessionTarget) -> None:
            del target
            from therapy.voice.promotion import current_promotion

            control = current_promotion()
            assert control is not None
            order.append(f"built:{connection.pc_id}")
            await control.built()
            await asyncio.sleep(0)
            order.append(f"committed:{connection.pc_id}")
            control.committed()
            await asyncio.Event().wait()

        gateway = _gateway(handler, _a_then(commits))
        a = await _live(gateway, handler)

        async def closed() -> None:
            order.append(f"closed:{a.pc_id}")

        a.disconnect_hook = closed
        await gateway.negotiate(WebRTCOffer(sdp="b", type="offer"), _FRESH)
        await asyncio.wait_for(promoted(gateway), _WITHIN_S)
        a.disconnect_hook = None
        await gateway.close()
        return order

    assert asyncio.run(scenario()) == [
        "built:peer-2",
        "committed:peer-2",
        "closed:peer-1",
    ]


def test_a_runner_that_reports_no_build_still_finds_the_live_conversation_untouched(
    broad_log: io.StringIO,
) -> None:
    """A runner with nothing to report commits at its first turn, or fails there."""

    async def scenario() -> tuple[bool, list[str]]:
        handler = FakeRequestHandler()
        started: list[str] = []

        async def run(connection: Connection, target: SessionTarget) -> None:
            del target
            started.append(connection.pc_id)
            if connection.pc_id == "peer-2":
                raise RuntimeError("the build failed")
            await asyncio.Event().wait()

        gateway = PipecatVoiceGateway(
            handler=handler,
            request_factory=lambda offer: offer,
            pipeline_runner=run,
            cancel_timeout=0.5,
        )
        a = await _live(gateway, handler)
        await gateway.negotiate(WebRTCOffer(sdp="b", type="offer"), _FRESH)
        await asyncio.wait_for(promoted(gateway), _WITHIN_S)
        seen = a.disconnected
        await gateway.close()
        return seen, started

    a_gone, started = asyncio.run(scenario())

    assert a_gone is False, "A was retired before its replacement could fail"
    assert started == ["peer-1", "peer-2"]
    assert [r.get("cause") for r in _retirements(broad_log)] == ["shutdown"]


def test_a_returning_owner_lets_the_old_conversation_finish_its_delivery() -> None:
    """A return alone moves no work: only main's hand-off at the commit does (§5.6)."""

    async def scenario() -> tuple[int, bool]:
        from therapy.integrations.pipecat.pipeline import (
            register_owner_left_deliver,
            register_owner_returned,
        )

        handler = FakeRequestHandler(peer_cls=FakePeerEmits)
        deliveries = 0
        suppressed = False

        async def fails(connection: Connection, target: SessionTarget) -> None:
            del connection, target
            raise RuntimeError("the return failed")

        gateway = _gateway(handler, _a_then(fails))
        answer = await gateway.negotiate(WebRTCOffer(sdp="a", type="offer"), _SESSION)
        a = handler.connections[answer.pc_id]
        cast(FakePeerEmits, a.pc).connect()
        await asyncio.wait_for(promoted(gateway), _WITHIN_S)

        async def deliver() -> None:
            nonlocal deliveries
            deliveries += 1

        def owner_returned() -> None:
            nonlocal suppressed
            suppressed = True

        register_owner_left_deliver(a, deliver)
        register_owner_returned(a, owner_returned)
        assert await gateway.disconnect(
            a.pc_id, owner_left=True, pending_turn_ids=("turn-a",)
        )
        back = await gateway.negotiate(WebRTCOffer(sdp="b", type="offer"), _SESSION)
        cast(FakePeerEmits, handler.connections[back.pc_id].pc).connect()
        await asyncio.wait_for(promoted(gateway), _WITHIN_S)
        was_suppressed = suppressed
        await gateway.disconnect(a.pc_id)
        await gateway.close()
        return deliveries, was_suppressed

    deliveries, suppressed = asyncio.run(scenario())

    print(f"[return] deliveries={deliveries} suppressed={suppressed}")
    assert suppressed is False, "connecting suppressed the old conversation's answer"
    assert deliveries == 1
