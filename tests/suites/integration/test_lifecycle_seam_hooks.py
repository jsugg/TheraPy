"""The gateway's lifecycle seam hooks: fail, hold and release one page's attempts.

Spec C2 §8 H6 and step S5. Until conversations move into workers (S7) the
seams drive in-process hooks in main's gateway: `fail_promotion` as a replacement
starts, beside a live pipeline it leaves untouched, `barrier` between a finished
build and its commit, and `hold_departure_completion` just before a departure's
cleanup.
Each is keyed by the page that offered the peer (`client_id`) or by session,
holds nothing past its deadline, and does nothing unless this process's own
environment carries `THERAPY_E2E_LIFECYCLE_FAULT=1`. Driven through the
adapter's vendor doubles, so it needs no browser and no real peer.

Symbols this step adds are imported inside the tests that need them, so each
test reds on its own before the step instead of the module failing to collect.
"""

from __future__ import annotations

import asyncio
import io
import json
from collections.abc import Iterator
from typing import cast

import pytest

from tests.suites.integration.test_pipecat_runtime import FakeRequestHandler, promoted
from therapy.integrations.pipecat.runtime import Connection, PipecatVoiceGateway
from therapy.voice import attention
from therapy.voice.contracts import OfferOrderingToken, SessionTarget, WebRTCOffer

_ENV = "THERAPY_E2E_LIFECYCLE_FAULT"
# 32 hex digits: the log keeps a session id only when it parses as a UUID.
_SESSION = "0123456789abcdef0123456789abcdef"
_FRESH = SessionTarget(session_id=None, new_session=True)


@pytest.fixture(autouse=True)
def no_conversation_left_coming_up() -> Iterator[None]:
    """Leave the housekeeping gate as found, as the gateway's own tests do."""
    yield
    attention.the_owner_is_connected()


@pytest.fixture(autouse=True)
def fresh_seams(monkeypatch: pytest.MonkeyPatch) -> None:
    """A registry of this test's own, read by the gateway at call time."""
    from therapy.voice import lifecycle_seams

    monkeypatch.setattr(lifecycle_seams, "SEAMS", lifecycle_seams.LifecycleSeams())


class _Runner:
    """A pipeline runner that records which peers it was started for, then idles."""

    def __init__(self) -> None:
        self.started: list[str] = []

    async def __call__(self, connection: Connection, target: SessionTarget) -> None:
        del target
        self.started.append(connection.pc_id)
        await asyncio.Event().wait()


def _gateway(handler: FakeRequestHandler, runner: _Runner) -> PipecatVoiceGateway:
    return PipecatVoiceGateway(
        handler=handler,
        request_factory=lambda offer: offer,
        pipeline_runner=runner,
        cancel_timeout=0.2,
    )


def _from(page: str, sequence: int = 1) -> OfferOrderingToken:
    return OfferOrderingToken(client_id=page, sequence=sequence)


def _seam_records(stream: io.StringIO) -> list[dict[str, object]]:
    found: list[dict[str, object]] = []
    for line in stream.getvalue().splitlines():
        record: object = json.loads(line)
        if isinstance(record, dict):
            payload = cast("dict[str, object]", record)
            if payload.get("event.name") == "test_seam":
                found.append(payload)
    return found


async def _until_held(pc_id: str) -> None:
    from therapy.voice import lifecycle_seams

    async def held() -> None:
        while not any(pc_id in seam.held for seam in lifecycle_seams.SEAMS.armed()):
            await asyncio.sleep(0.01)

    await asyncio.wait_for(held(), timeout=2.0)


async def _go_live(
    gateway: PipecatVoiceGateway, page: str, target: SessionTarget = _FRESH
) -> str:
    answer = await gateway.negotiate(
        WebRTCOffer(sdp=page, type="offer"), target, ordering=_from(page)
    )
    await promoted(gateway)
    assert gateway.lane_counts().held
    return answer.pc_id


async def _leave(
    gateway: PipecatVoiceGateway, handler: FakeRequestHandler, pc_id: str
) -> None:
    """The page hides: owner-left with a delivery, so the live pipeline departs."""
    from therapy.integrations.pipecat.pipeline import register_owner_left_deliver

    async def deliver() -> None:
        return None

    register_owner_left_deliver(handler.connections[pc_id], deliver)
    assert await gateway.disconnect(pc_id, owner_left=True, wait_for_departure=False)


def test_fail_promotion_fails_every_attempt_from_its_page_and_no_other(
    monkeypatch: pytest.MonkeyPatch, broad_log: io.StringIO
) -> None:
    from therapy.voice import lifecycle_seams
    from therapy.voice.lifecycle_seams import SeamKey

    monkeypatch.setenv(_ENV, "1")

    async def scenario() -> None:
        handler = FakeRequestHandler()
        runner = _Runner()
        gateway = _gateway(handler, runner)
        lifecycle_seams.SEAMS.arm("fail_promotion", SeamKey(client_id="page-B"))

        failed: list[str] = []
        for sequence in (1, 2):
            answer = await gateway.negotiate(
                WebRTCOffer(sdp=f"b{sequence}", type="offer"),
                _FRESH,
                ordering=_from("page-B", sequence),
            )
            await promoted(gateway)
            failed.append(answer.pc_id)
            assert not gateway.lane_counts().held
            assert handler.connections[answer.pc_id].disconnected
        unkeyed = await gateway.negotiate(WebRTCOffer(sdp="none", type="offer"), _FRESH)
        await promoted(gateway)
        other = await _go_live(gateway, "page-C")
        await gateway.close()

        assert runner.started == [unkeyed.pc_id, other]
        assert failed == ["peer-1", "peer-2"]

    asyncio.run(scenario())

    fired = [r for r in _seam_records(broad_log) if r.get("outcome") == "fired"]
    assert [(r.get("operation"), r.get("pc_id")) for r in fired] == [
        ("fail_promotion", "peer-1"),
        ("fail_promotion", "peer-2"),
    ]


def test_a_barrier_holds_a_built_promotion_until_it_is_released(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from therapy.voice import lifecycle_seams
    from therapy.voice.lifecycle_seams import SeamKey

    monkeypatch.setenv(_ENV, "1")

    async def scenario() -> None:
        handler = FakeRequestHandler()
        runner = _Runner()
        gateway = _gateway(handler, runner)
        lifecycle_seams.SEAMS.arm("barrier", SeamKey(client_id="page-B"))

        answer = await gateway.negotiate(
            WebRTCOffer(sdp="b", type="offer"), _FRESH, ordering=_from("page-B")
        )
        promotion = asyncio.create_task(promoted(gateway))
        await _until_held(answer.pc_id)

        assert runner.started == [answer.pc_id], "the barrier sits after the build"
        assert not promotion.done()
        lanes = gateway.lane_counts()
        assert (lanes.held, lanes.attempts) == (False, 1)

        released = lifecycle_seams.SEAMS.release("barrier", SeamKey(client_id="page-B"))
        await asyncio.wait_for(promotion, timeout=1.0)

        assert released == (answer.pc_id,)
        assert gateway.lane_counts().held
        await gateway.close()

    asyncio.run(scenario())


def test_a_barrier_at_its_deadline_lets_the_promotion_finish(
    monkeypatch: pytest.MonkeyPatch, broad_log: io.StringIO
) -> None:
    """Released, not merely disarmed: the held peer is installed (I11).

    Mutation: expiry only disarms -> the promotion stays parked -> RED.
    """
    from therapy.voice import lifecycle_seams
    from therapy.voice.lifecycle_seams import SeamKey

    monkeypatch.setenv(_ENV, "1")

    async def scenario() -> None:
        handler = FakeRequestHandler()
        gateway = _gateway(handler, _Runner())
        lifecycle_seams.SEAMS.arm(
            "barrier", SeamKey(client_id="page-B"), deadline_s=0.1
        )

        await gateway.negotiate(
            WebRTCOffer(sdp="b", type="offer"), _FRESH, ordering=_from("page-B")
        )
        await asyncio.wait_for(promoted(gateway), timeout=2.0)

        assert gateway.lane_counts().held
        assert lifecycle_seams.SEAMS.armed() == []
        await gateway.close()

    asyncio.run(scenario())
    assert [r.get("outcome") for r in _seam_records(broad_log)] == [
        "armed",
        "held",
        "released_by_timeout",
    ]


def test_a_held_departure_finishes_only_once_released(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from therapy.voice import lifecycle_seams
    from therapy.voice.lifecycle_seams import SeamKey

    monkeypatch.setenv(_ENV, "1")

    async def scenario() -> None:
        handler = FakeRequestHandler()
        gateway = _gateway(handler, _Runner())
        a = await _go_live(gateway, "page-A")
        lifecycle_seams.SEAMS.arm(
            "hold_departure_completion", SeamKey(client_id="page-A")
        )

        await _leave(gateway, handler, a)
        await _until_held(a)
        await asyncio.sleep(0.05)

        assert gateway.lane_counts().departures == 1
        assert not handler.connections[a].disconnected
        lifecycle_seams.SEAMS.release(
            "hold_departure_completion", SeamKey(client_id="page-A")
        )

        async def departed() -> None:
            while gateway.lane_counts().departures:
                await asyncio.sleep(0.01)

        await asyncio.wait_for(departed(), timeout=1.0)
        assert handler.connections[a].disconnected
        await gateway.close()

    asyncio.run(scenario())


def test_a_departure_held_by_session_is_released_at_its_deadline(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from therapy.voice import lifecycle_seams
    from therapy.voice.lifecycle_seams import SeamKey

    monkeypatch.setenv(_ENV, "1")

    async def scenario() -> None:
        handler = FakeRequestHandler()
        gateway = _gateway(handler, _Runner())
        resumed = SessionTarget(session_id=_SESSION, new_session=False)
        a = await _go_live(gateway, "page-A", resumed)
        lifecycle_seams.SEAMS.arm(
            "hold_departure_completion", SeamKey(session_id=_SESSION), deadline_s=0.1
        )

        await _leave(gateway, handler, a)
        await _until_held(a)

        async def departed() -> None:
            while gateway.lane_counts().departures:
                await asyncio.sleep(0.01)

        await asyncio.wait_for(departed(), timeout=2.0)
        assert handler.connections[a].disconnected
        await gateway.close()

    asyncio.run(scenario())


def test_armed_seams_do_nothing_once_the_switch_is_gone(
    monkeypatch: pytest.MonkeyPatch, broad_log: io.StringIO
) -> None:
    """Spec S5 mutation: a hook active without the switch -> RED.

    The seams are armed while the switch is on, then the switch goes: every
    hook must read it again, so the attempt is promoted at once and its
    departure finishes without waiting.
    """
    from therapy.voice import lifecycle_seams
    from therapy.voice.lifecycle_seams import SeamKey

    monkeypatch.setenv(_ENV, "1")

    async def scenario() -> None:
        handler = FakeRequestHandler()
        runner = _Runner()
        gateway = _gateway(handler, runner)
        for name in ("fail_promotion", "barrier", "hold_departure_completion"):
            lifecycle_seams.SEAMS.arm(name, SeamKey(client_id="page-B"))
        monkeypatch.delenv(_ENV)

        answer = await gateway.negotiate(
            WebRTCOffer(sdp="b", type="offer"), _FRESH, ordering=_from("page-B")
        )
        await asyncio.wait_for(promoted(gateway), timeout=1.0)
        assert runner.started == [answer.pc_id]
        assert gateway.lane_counts().held

        await _leave(gateway, handler, answer.pc_id)

        async def departed() -> None:
            while gateway.lane_counts().departures:
                await asyncio.sleep(0.01)

        await asyncio.wait_for(departed(), timeout=1.0)
        assert handler.connections[answer.pc_id].disconnected
        await gateway.close()

    asyncio.run(scenario())
    assert [r.get("outcome") for r in _seam_records(broad_log)] == [
        *["armed"] * 3,
        *["released_by_disable"] * 3,
    ], "a hook acted on a seam, or disabling left one armed"
