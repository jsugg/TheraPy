"""Departure ownership cannot be renewed after a phase has expired."""

from __future__ import annotations

import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest

from therapy.integrations.pipecat import pipeline
from therapy.integrations.pipecat.pipeline import (
    _ClaimHolds,  # pyright: ignore[reportPrivateUsage]
    _DeparturePhases,  # pyright: ignore[reportPrivateUsage]
)
from therapy.integrations.pipecat.runtime import (
    PipecatVoiceGateway,
    _DepartingPipeline,  # pyright: ignore[reportPrivateUsage]
)


def test_late_progress_cannot_revive_an_expired_recording_hold(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    now = 1.0
    monkeypatch.setattr(pipeline, "time", SimpleNamespace(monotonic=lambda: now))
    holds = _ClaimHolds()
    holds.hold(("turn", "U"), (("U", "older"),), "recording", for_s=10.0)
    holds.hold(("turn", "V"), (("V", "newer"),), "recording", for_s=30.0)

    # Window: U's initial hold through the first reconciliation after expiry.
    # RED: U's late checkpoint keeps its claim in the renewal set.
    now = 12.0
    holds.hold_again("recording", subjects=[("turn", "U"), ("turn", "V")], for_s=30.0)
    renewed, lapsed = holds.due(now)

    assert renewed == ("newer",), f"renewed {renewed}"
    assert [hold.turn_ids for hold in lapsed] == [("U",)]


def test_reentering_the_same_phase_does_not_revive_an_expired_claim(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    now = 1.0
    monkeypatch.setattr(pipeline, "time", SimpleNamespace(monotonic=lambda: now))
    holds = _ClaimHolds()
    holds.hold(("voice", 1), (("U", "stale"),), "voice", for_s=10.0)
    now = 12.0
    holds.hold(("voice", 1), (("U", "stale"),), "voice", for_s=10.0)
    renewed, lapsed = holds.due(now)
    # Window: the first voice hold through a late audio checkpoint under that claim.
    # RED: the stale claim returns to the renewal set, rather than lapsing at 11 s.
    assert renewed == (), f"renewed {renewed}"
    assert [hold.renew_until for hold in lapsed] == [11.0]


def test_other_turns_do_not_renew_the_original_deferral(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    now = 100.0
    monkeypatch.setattr(pipeline, "time", SimpleNamespace(monotonic=lambda: now))
    holds = _ClaimHolds()
    holds.hold(("turn", "U"), (("U", "older"),), "deferred", for_s=180.0)
    holds.hold(("turn", "V"), (("V", "newer"),), "recording", for_s=180.0)
    now = 241.0
    holds.hold_again("recording", subjects=[("turn", "V")], for_s=180.0)
    assert holds.due(now)[0] == ("newer", "older")

    # Window: U's original deferral through t=280, regardless of V's progress.
    # RED: U remains a renewal candidate at its original deadline.
    now = 280.0
    renewed, lapsed = holds.due(now)
    assert renewed == ("newer",), f"renewed {renewed}"
    assert [hold.turn_ids for hold in lapsed] == [("U",)]


def test_voice_progress_past_the_old_age_does_not_revive_a_siblings_write() -> None:
    phases = _DeparturePhases()
    # The outbound voice gets a fresh frame inside its own quiet window each time.
    for now in range(10, 251, 40):
        assert phases.waiting(float(now), {
            ("voice", "V"): (60.0, float(now)),
            ("commit", "U"): (35.0, 10.0),
        })
    # Window: start of U's commit through the last frame of V at t=250.
    # RED: U is still live, or V is no longer live despite its fresh frame.
    assert phases.expired(250.0), "V extended U's write allowance"
    assert not phases.waiting(310.0, {("voice", "V"): (60.0, 250.0)})


def test_runtime_leaves_bounded_delivery_in_charge_past_the_old_age(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def exercise() -> None:
        loop = asyncio.get_running_loop()
        real_time = loop.time
        offset_s = 0.0

        def now() -> float:
            return real_time() + offset_s

        monkeypatch.setattr(loop, "time", now)
        gateway: PipecatVoiceGateway = Mock(spec=PipecatVoiceGateway)
        departure: _DepartingPipeline = Mock(spec=_DepartingPipeline)
        departure.connection = Mock()
        departure.pending_turn_ids = set()
        cleanup = AsyncMock()
        monkeypatch.setattr(gateway, "_finish_departure", cleanup)
        monkeypatch.setattr(gateway, "_seam_hold", AsyncMock())
        completed: list[float] = []

        async def deliver() -> None:
            nonlocal offset_s
            offset_s = 241.0
            tick = asyncio.Event()
            loop.call_at(loop.time(), tick.set)
            await tick.wait()
            completed.append(offset_s)

        # Window: delivery entry to one loop tick past old H. RED: no completion.
        await PipecatVoiceGateway._run_departure(  # pyright: ignore[reportPrivateUsage]
            gateway, departure, deliver
        )
        assert completed == [241.0], "the runtime retired delivery at the old age"
        cleanup.assert_awaited_once_with(departure)

    asyncio.run(exercise())


def test_a_recording_waiting_on_another_decode_gets_queue_time_but_no_receipt(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    now = 100.0
    clock = SimpleNamespace(time=lambda: now, monotonic=lambda: now)
    monkeypatch.setattr(pipeline, "time", clock)
    monkeypatch.setattr(pipeline, "_recovery_wall_time", clock.time)
    holds = _ClaimHolds()
    holds.hold(("turn", "U"), (("U", "decoding"),), "recording", for_s=10.0)
    holds.hold(("turn", "W"), (("W", "waiting"),), "recording", for_s=10.0)
    holds.acknowledge_recovery_progress(holds.recovery_progress())

    # Window: U's decode starts while W waits behind it, through the next flush.
    # RED: W's queue time is reported as W's own progress.
    now = 105.0
    holds.hold_again(
        "recording", subjects=[("turn", "U")], for_s=30.0, semantic_subjects=[("turn", "U")],
        origin=(("turn", "U"), "decoding"), waiters=[(("turn", "W"), "waiting")],
    )

    assert [(item.turn_id, item.claim) for item in holds.recovery_progress()] == [("U", "decoding")]
    now = 120.0
    renewed, lapsed = holds.due(now)
    assert renewed == ("decoding", "waiting"), f"renewed {renewed}"
    assert lapsed == ()
