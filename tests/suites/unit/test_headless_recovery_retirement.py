"""A headless slot must end independently of its runner's unwind."""

import asyncio
import threading
from collections.abc import Awaitable, Callable, Sequence
from datetime import UTC, datetime
from pathlib import Path
from types import SimpleNamespace
from uuid import uuid4

import pytest

from therapy.integrations.pipecat.headless import HeadlessEndpoint
from therapy.integrations.pipecat.pipeline import pending_turn_admission_budget_s
from therapy.integrations.pipecat.runtime import (
    Connection,
    PipecatVoiceGateway,
    SessionTarget,
    VendorRequest,
)
from therapy.memory import store as memory
from therapy.memory.store import VOICE_INTAKE_CLAIM_LEASE_S, MemoryStore
from therapy.voice.fence import session_is_live
from therapy.voice.promotion import PromotesAtOnce
from therapy.voice.recovery_policy import (
    RecoveryProgress,
    recovery_placement_budget_s,
    voice_commit_wait_s,
)
from therapy.voice.workers.recovery import SWEEP_EVERY_S


class _Handler:
    async def handle_web_request(
        self, request: VendorRequest,
        webrtc_connection_callback: Callable[[object], Awaitable[None]],
    ) -> dict[str, object] | None:
        pytest.fail("headless recovery must not negotiate a peer")

    async def close(self) -> None:
        pass


@pytest.mark.parametrize("failure", ["startup", "phase", "claim", "late-startup"])
def test_headless_slot_is_released_before_a_parked_runner_unwinds(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture, failure: str,
) -> None:
    async def exercise() -> None:
        loop = asyncio.get_running_loop()
        clock = loop.time
        advanced = 0.0
        monkeypatch.setattr(loop, "time", lambda: clock() + advanced)
        started, stop, released = asyncio.Event(), asyncio.Event(), asyncio.Event()
        fenced: list[bool] = []
        endpoints: list[HeadlessEndpoint] = []
        phase_expired = False

        class Authority(PromotesAtOnce):
            def peer_over(self, pc_id: str) -> None:
                assert pc_id == "headless"
                released.set()

        async def recover(connection: Connection, _target: SessionTarget) -> None:
            assert isinstance(connection, HeadlessEndpoint)
            endpoints.append(connection)
            if failure not in {"startup", "late-startup"}:
                connection.watch_recovery(
                    lambda: "phase_expired" if phase_expired else "working"
                )
            started.set()
            try:
                await asyncio.Event().wait()
            except asyncio.CancelledError:
                fenced.append(not session_is_live())
                await stop.wait()

        gateway = PipecatVoiceGateway(
            handler=_Handler(), request_factory=lambda offer: offer,
            recovery_runner=recover, authority=Authority(),
        )
        try:
            await gateway.recover("headless", "session")
            async with asyncio.timeout(pending_turn_admission_budget_s()):
                await started.wait()
            assert gateway.holds_departure("headless")
            if failure in {"startup", "late-startup"}:
                advanced = (
                    recovery_placement_budget_s(VOICE_INTAKE_CLAIM_LEASE_S)
                    + pending_turn_admission_budget_s() + SWEEP_EVERY_S
                )
                if failure == "late-startup":
                    endpoints[0].watch_recovery(lambda: "working")
            elif failure == "phase":
                phase_expired = True
                advanced = SWEEP_EVERY_S
            else:
                endpoints[0].retire_recovery("claim_fenced")
            async with asyncio.timeout(2 * SWEEP_EVERY_S):
                await released.wait()
            assert fenced == [True]
            assert not gateway.holds_departure("headless")
            assert not stop.is_set()
        finally:
            stop.set()
            await gateway.close()

    asyncio.run(exercise())
    expected = {
        "startup": "startup_deadline", "late-startup": "startup_deadline",
        "phase": "phase_deadline", "claim": "claim_fenced",
    }
    reasons = [
        getattr(record, "reason", None) for record in caplog.records
        if getattr(record, "pc_id", None) == "headless" and getattr(record, "outcome", None) == "retired"
    ]
    assert reasons == [expected[failure]]


def test_main_fence_releases_headless_slot_before_parked_progress_write_returns(
    monkeypatch: pytest.MonkeyPatch, data_dir: Path,
) -> None:
    """Main may revoke the live claim while its worker's first receipt is parked."""
    monkeypatch.setenv("THERAPY_TEST_MODE", "1")
    now = 100.0
    monkeypatch.setattr(memory, "time", SimpleNamespace(time=lambda: now))
    store = MemoryStore(data_dir)
    session, job, turn = uuid4().hex, "recovery-parked-progress", "U"
    pcm = b"\x10\x27\xf0\xd8" * 800
    store.accept_voice_intake(session, turn, pcm, 16_000)
    unpark = threading.Event()
    finished = threading.Event()
    committed: list[RecoveryProgress] = []
    write_progress = MemoryStore.record_voice_recovery_progress

    async def exercise() -> None:
        nonlocal now
        loop = asyncio.get_running_loop()
        parked, over = asyncio.Event(), asyncio.Event()

        def park_receipt(
            db: MemoryStore, observations: Sequence[RecoveryProgress],
        ) -> tuple[RecoveryProgress, ...]:
            if observations and not unpark.is_set():
                loop.call_soon_threadsafe(parked.set)
                assert unpark.wait(pending_turn_admission_budget_s()), "parked test receipt not released"
            try:
                accepted = write_progress(db, observations)
                committed.extend(accepted)
                return accepted
            finally:
                finished.set()

        class Authority(PromotesAtOnce):
            def peer_over(self, pc_id: str) -> None:
                if pc_id == job:
                    over.set()

        monkeypatch.setattr(MemoryStore, "record_voice_recovery_progress", park_receipt)
        gateway = PipecatVoiceGateway(
            handler=_Handler(), request_factory=lambda offer: offer, authority=Authority(),
        )
        try:
            await gateway.recover(job, session)
            async with asyncio.timeout(pending_turn_admission_budget_s()):
                await parked.wait()
            old = store.voice_intake(turn)
            assert old is not None
            assert old.claim_token is not None
            assert old.claim_token.startswith(f"{job}:")
            assert gateway.holds_departure(job)
            # Main sweeps after either the lease or the existing SQLite settlement allowance.
            now += VOICE_INTAKE_CLAIM_LEASE_S + voice_commit_wait_s(memory.CONNECT_TIMEOUT_S)
            assert store.sessions_owing_voice_work(datetime.now(UTC), None, 10) == [session]
            assert store.sessions_with_retired_voice_claims([session]) == {session}
            async with asyncio.timeout(2 * SWEEP_EVERY_S):
                await over.wait()
            assert not gateway.holds_departure(job)
            assert not unpark.is_set()
            successor = store.claim_voice_intake(turn, claimant="successor")
            assert successor is not None
            assert successor.claim_token != old.claim_token
            assert (successor.pcm, successor.attempts) == (pcm, 2)
        finally:
            unpark.set()
            await gateway.close()
        assert await asyncio.to_thread(finished.wait, pending_turn_admission_budget_s())

    asyncio.run(exercise())
    assert committed == [], "a delayed receipt must not revive the old generation"


def test_a_fence_receipt_is_for_the_exact_slot_not_the_session(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
) -> None:
    """A newer progressing slot must not inherit an old slot's durable fence."""
    now = 100.0
    monkeypatch.setattr(memory, "time", SimpleNamespace(time=lambda: now))
    store = MemoryStore(tmp_path)
    session, turn = uuid4().hex, "U"
    store.accept_voice_intake(session, turn, b"\x01\x00", 16_000)
    previous = store.claim_voice_intake(turn, claimant="recovery-job")
    assert previous is not None
    assert previous.claim_token is not None
    now += VOICE_INTAKE_CLAIM_LEASE_S + voice_commit_wait_s(memory.CONNECT_TIMEOUT_S)
    assert store.sessions_owing_voice_work(datetime.now(UTC), None, 10) == [session]
    assert store.fenced_headless_work("recovery-job") == previous.claim_token

    current = store.claim_voice_intake(turn, claimant="recovery-job-next")
    assert current is not None
    assert current.claim_token is not None
    present = now + VOICE_INTAKE_CLAIM_LEASE_S
    receipt = RecoveryProgress(turn, current.claim_token, "recording", 1, now, present)
    assert store.record_voice_recovery_progress([receipt]) == (receipt,)
    assert store.sessions_owing_voice_work(datetime.now(UTC), None, 10) == []
    assert store.fenced_headless_work("recovery-job-next") is None
    assert store.fenced_headless_work("recovery-job") == previous.claim_token
    assert store.release_voice_intake_claims("recovery-job-next") == 1
    assert store.fenced_headless_work("recovery-job-next") is None
