"""A peer that connected and left again gives the promoter nothing to spin on.

`connected` stays set once a peer connects, and waiting on a set event never
yields. A watch that found its peer no longer connected used to retry that wait for
the rest of the budget, with every conversation on this loop stopped behind it:
1.40 s measured on a 1.5 s budget, and the budget is 12 s by default. Mutation:
delete the spent-event branch of `_promote_pending` -> the heartbeat starves -> RED.

Vendor doubles: no browser, no real peer, no model.
"""

from __future__ import annotations

import asyncio
import io
import json
from collections.abc import Iterator
from typing import cast

import pytest

from tests.suites.integration.test_pipecat_runtime import (
    FakePeerEmits,
    FakeRequestHandler,
    make_gateway,
    promoted,
)
from therapy.integrations.pipecat import runtime as runtime_module
from therapy.integrations.pipecat.runtime import Connection
from therapy.voice import attention
from therapy.voice.contracts import LaneCounts, SessionTarget, WebRTCOffer

#: As measured: long enough that a starved loop cannot be mistaken for a busy host.
_BUDGET_S = 1.5
_WITHIN_S = 5.0
_ALLOWED_SILENCE_S = _BUDGET_S / 2
_FRESH = SessionTarget(session_id=None, new_session=True)
#: Enough loop turns for the watch to read the peer and park, if it is going to.
_SETTLING_TURNS = 20


@pytest.fixture(autouse=True)
def no_conversation_left_coming_up() -> Iterator[None]:
    """Leave the housekeeping gate as found, as the gateway's own tests do."""
    yield
    attention.the_owner_is_connected()


@pytest.fixture(autouse=True)
def short_budget(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(runtime_module, "_PENDING_PEER_BUDGET_S", _BUDGET_S)


class _Heartbeat:
    """Another conversation on this loop: how long it went without a turn."""

    def __init__(self) -> None:
        self.longest_silence_s = 0.0
        self._beating: asyncio.Task[None] | None = None

    def start(self) -> None:
        self._beating = asyncio.create_task(self._beat())

    async def _beat(self) -> None:
        loop = asyncio.get_running_loop()
        last = loop.time()
        while True:
            await asyncio.sleep(0)
            now = loop.time()
            self.longest_silence_s = max(self.longest_silence_s, now - last)
            last = now

    async def stop(self) -> None:
        await asyncio.sleep(0)
        assert self._beating is not None
        self._beating.cancel()
        await asyncio.gather(self._beating, return_exceptions=True)


async def _must_not_start(connection: Connection, target: SessionTarget) -> None:
    raise AssertionError(f"{connection.pc_id} started for {target}")


async def _fallback_poll_armed() -> None:
    def armed() -> bool:
        return any(
            "_poll_pending_connected" in repr(task.get_coro())
            for task in asyncio.all_tasks()
        )

    while not armed():
        await asyncio.sleep(0)


def _watch_steps(stream: io.StringIO, operation: str) -> int:
    """How many times the watch read its peer: `count`, as it reported it."""
    records = [
        cast("dict[str, object]", json.loads(line))
        for line in stream.getvalue().splitlines()
    ]
    (ended,) = [
        record
        for record in records
        if record.get("event.name") == "voice.peer_promotion"
        and record.get("operation") == operation
    ]
    return cast(int, ended["count"])


@pytest.mark.parametrize("state", ["failed", "closed", "disconnected"])
@pytest.mark.parametrize("wait", ["event", "fallback"])
def test_a_peer_gone_terminal_ends_the_watch_and_the_loop_keeps_running(
    monkeypatch: pytest.MonkeyPatch, broad_log: io.StringIO, state: str, wait: str
) -> None:
    """Both of the watch's waits: before the fallback poll is armed, and after."""
    if wait == "fallback":
        monkeypatch.setattr(runtime_module, "_PENDING_PEER_FALLBACK_POLL_DELAY_S", 0.01)

    async def scenario() -> tuple[float, LaneCounts]:
        handler = FakeRequestHandler(peer_cls=FakePeerEmits)
        gateway = make_gateway(handler, _must_not_start)
        heartbeat = _Heartbeat()
        heartbeat.start()
        answer = await gateway.negotiate(WebRTCOffer(sdp="a", type="offer"), _FRESH)
        if wait == "fallback":
            await asyncio.wait_for(_fallback_poll_armed(), _WITHIN_S)
        peer = cast(FakePeerEmits, handler.connections[answer.pc_id].pc)
        peer.connect()
        peer.connectionState = state
        await asyncio.wait_for(promoted(gateway), _WITHIN_S)
        await heartbeat.stop()
        lanes = gateway.lane_counts()
        await gateway.close()
        return heartbeat.longest_silence_s, lanes

    silence, lanes = asyncio.run(scenario())

    print(f"[spin] state={state} wait={wait} silence={silence:.3f}s")
    assert silence < _ALLOWED_SILENCE_S, f"the loop stopped for {silence:.3f} s"
    assert _watch_steps(broad_log, "peer_gone") <= 3, (
        "the watch kept re-reading a gone peer"
    )
    assert lanes == LaneCounts(held=False, attempts=0, departures=0)


def test_a_peer_back_to_connecting_is_waited_for_and_promoted_when_it_connects(
    broad_log: io.StringIO,
) -> None:
    """Spent, but not over: only another connect can set the event, so wait for that."""

    async def scenario() -> tuple[float, bool, LaneCounts]:
        handler = FakeRequestHandler(peer_cls=FakePeerEmits)
        started = asyncio.Event()

        async def run(connection: Connection, target: SessionTarget) -> None:
            del connection, target
            started.set()
            await asyncio.Event().wait()

        gateway = make_gateway(handler, run)
        heartbeat = _Heartbeat()
        heartbeat.start()
        answer = await gateway.negotiate(WebRTCOffer(sdp="a", type="offer"), _FRESH)
        peer = cast(FakePeerEmits, handler.connections[answer.pc_id].pc)
        peer.connect()
        peer.connectionState = "connecting"
        for _ in range(_SETTLING_TURNS):
            await asyncio.sleep(0)
        peer.connect()
        await asyncio.wait_for(promoted(gateway), _WITHIN_S)
        await heartbeat.stop()
        lanes = gateway.lane_counts()
        ran = started.is_set()
        await gateway.close()
        return heartbeat.longest_silence_s, ran, lanes

    silence, ran, lanes = asyncio.run(scenario())

    print(f"[spin] state=connecting silence={silence:.3f}s ran={ran}")
    assert silence < _ALLOWED_SILENCE_S, f"the loop stopped for {silence:.3f} s"
    assert _watch_steps(broad_log, "promoted") <= 3, (
        "the watch kept re-reading its peer"
    )
    assert ran
    assert lanes == LaneCounts(held=True, attempts=0, departures=0)
