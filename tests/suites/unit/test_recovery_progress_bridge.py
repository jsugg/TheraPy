"""A scheduler flush must keep the observations that prove continuity."""

import asyncio
from datetime import UTC, datetime
from pathlib import Path
from types import SimpleNamespace
from uuid import uuid4

import pytest

from therapy.integrations.pipecat import pipeline
from therapy.memory import store as memory
from therapy.memory.store import MemoryStore
from therapy.voice.recovery_policy import voice_commit_wait_s


@pytest.mark.parametrize("bridge", [True, False], ids=["contiguous", "gap"])
def test_a_late_flush_keeps_a_claim_only_with_a_timely_bridge(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, bridge: bool,
) -> None:
    store = MemoryStore(tmp_path)
    now = 100.0
    clock = SimpleNamespace(time=lambda: now, monotonic=lambda: now)
    monkeypatch.setattr(memory, "time", clock)
    monkeypatch.setattr(pipeline, "time", clock)
    monkeypatch.setattr(pipeline, "_recovery_wall_time", clock.time)
    session = uuid4().hex
    store.accept_voice_intake(session, "U", b"\x12\x00", 16_000)
    claim = store.claim_voice_intake("U", claimant="worker", lease_seconds=10.0)
    assert claim is not None
    assert claim.claim_token is not None
    token = claim.claim_token
    holds = pipeline._ClaimHolds()  # pyright: ignore[reportPrivateUsage]
    now = 109.8
    assert store.renew_voice_intake_claims([token]) == 1
    if bridge:
        holds.hold(("turn", "U"), (("U", token),), "recording", for_s=5.0)
    now = 110.2
    holds.hold(("reply", 1), (("U", token),), "request", for_s=20.0)
    now = 110.3
    pending = holds.recovery_progress()
    assert pending
    asyncio.run(holds.flush_recovery_progress(store.record_voice_recovery_progress))
    owing = store.sessions_owing_voice_work(datetime.now(UTC), None, 10)
    current = store.voice_intake("U")
    assert current is not None
    if bridge:
        assert owing == [], "the bridge before 110 s did not reach the store"
        assert current.claim_token == token
        assert holds.recovery_progress() == ()
    else:
        assert owing == [], "the fixed receipt window was bypassed"
        assert current.claim_token == token
        assert holds.recovery_progress() == pending, "rejected progress was marked reported"
        now = 110.0 + voice_commit_wait_s(memory.CONNECT_TIMEOUT_S)
        assert store.sessions_owing_voice_work(datetime.now(UTC), None, 10) == [session]
        retired = store.voice_intake("U")
        assert retired is not None
        assert retired.claim_token is None, "unobserved time was credited as progress"
