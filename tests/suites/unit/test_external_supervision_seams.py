"""Unit and seam tests for generic external-supervision hooks and core bugfixes."""

from __future__ import annotations

import asyncio
import fcntl
import os
import sqlite3
import threading
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pytest

from therapy.accounts.catalog import Catalog
from therapy.dialogue.outreach import ProactivityService, VapidKeys
from therapy.inference.protocol import PROTOCOL_VERSION, ProtocolError, validate_message
from therapy.memory.store import MemoryStore, PushEligibleReply
from therapy.observability.audio_quality import ArchiveQualityService
from therapy.observability.interactions import (
    InteractionOperation,
    InteractionProvider,
    InteractionRecord,
    InteractionRequest,
    ProviderNative,
)
from therapy.observability.journal import JournalStore
from therapy.observability.model import InteractionStatus
from therapy.server import limits
from therapy.server.supervision import (
    SUPERVISION,
    CompatibilityManifest,
    QuiescenceSnapshot,
    ResidencySnapshot,
    check_read_only_compatibility,
    manifests_compatible,
)
from therapy.voice import live_scribe, streaming_stt
from therapy.voice.contracts import OfferOrderingToken
from therapy.voice.workers.arbiter import MainArbiter
from therapy.voice.workers.arbitration import (
    ArbitrationBounds,
    ArbitrationKey,
    ArbitrationState,
    JobId,
)
from therapy.voice.workers.boot_record import DataDirOwnership, ownership_lock
from therapy.voice.workers.dispatch_state import (
    AccountId,
    DispatchState,
    Incarnation,
    Offer,
    Refused,
    SessionId,
    WorkerIndex,
)
from therapy.voice.workers.recovery import PublicationSweep


def _make_record(interaction_id: str) -> InteractionRecord:
    return InteractionRecord(
        interaction_id=interaction_id,
        trace_id="t" * 32,
        span_id="s" * 16,
        operation=InteractionOperation.CONVERSATION,
        provider=InteractionProvider.ANTHROPIC,
        status=InteractionStatus.STARTED,
        started_at="2026-12-14T00:00:00+00:00",
        request=InteractionRequest(
            model="test-model",
            system="sys",
            messages=({"role": "user", "content": "hi"},),
        ),
        provider_native=ProviderNative(request={"model": "test-model"}),
    )


def test_unix_socket_peer_isolates_rate_limit_buckets() -> None:
    guard = limits.Limits(
        rates={"offer": limits.Rate(burst=1, seconds=60.0)},
        inflight={},
        trusted=(limits.ipaddress.ip_network("172.18.0.1/32"),),
    )
    scope_a: Any = {
        "type": "http",
        "client": None,
        "headers": [(b"x-therapy-peer", b"198.51.100.10")],
    }
    scope_b: Any = {
        "type": "http",
        "client": None,
        "headers": [(b"x-therapy-peer", b"198.51.100.20")],
    }
    assert guard.client_key(scope_a) == "198.51.100.10"
    assert guard.client_key(scope_b) == "198.51.100.20"
    assert guard.retry_after("offer", guard.client_key(scope_a)) is None
    assert guard.retry_after("offer", guard.client_key(scope_a)) is not None
    # Client B keeps its own independent bucket.
    assert guard.retry_after("offer", guard.client_key(scope_b)) is None

    # Trusted proxy forwarded via X-Therapy-Peer still resolves last X-Forwarded-For hop.
    proxied: Any = {
        "type": "http",
        "client": None,
        "headers": [
            (b"x-therapy-peer", b"172.18.0.1"),
            (b"x-forwarded-for", b"203.0.113.5, 203.0.113.9"),
        ],
    }
    assert guard.client_key(proxied) == "203.0.113.9"

    # Direct TCP connections MUST ignore inbound X-Therapy-Peer (anti-spoofing).
    direct_tcp: Any = {
        "type": "http",
        "client": ("198.51.100.99", 54321),
        "headers": [(b"x-therapy-peer", b"198.51.100.1")],
    }
    assert guard.client_key(direct_tcp) == "198.51.100.99"


def test_catalog_resolve_session_handles_concurrent_disable(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    catalog = Catalog(tmp_path)
    owner = catalog.create_owner("Owner", "secret-pass-123456")
    token = catalog.issue_session(owner.id, method="password")
    assert catalog.resolve_session(token) is not None

    import therapy.accounts.catalog as catalog_mod

    monkeypatch.setattr(catalog_mod, "_session_lock", lambda _conn, _sid: None)
    assert catalog.resolve_session(token) is None


def test_vapid_ensure_is_atomic_across_concurrent_callers(tmp_path: Path) -> None:
    keys = VapidKeys(tmp_path)
    results: list[str] = []
    errors: list[BaseException] = []
    barrier = threading.Barrier(6)

    def worker() -> None:
        try:
            barrier.wait()
            results.append(keys.public_key())
        except BaseException as exc:
            errors.append(exc)

    threads = [threading.Thread(target=worker) for _ in range(6)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    assert not errors
    assert len(results) == 6
    assert len(set(results)) == 1


def test_proactivity_standby_constructor_preserves_processing_jobs(tmp_path: Path) -> None:
    active = ProactivityService(tmp_path)
    active.update_settings("greeting", enabled=True)
    job_id = active.enqueue("greeting", datetime.now(UTC), idempotency_key="standby-test")
    with active._connect() as conn:  # pyright: ignore[reportPrivateUsage]
        with conn:
            conn.execute(
                "UPDATE proactivity_jobs SET state = 'processing' WHERE id = ?",
                (job_id,),
            )

    standby = ProactivityService(tmp_path, standby=True)
    assert not standby.delivery_enabled
    assert standby.queue_greeting() is None
    assert standby.tick() == 0
    jobs = {j["id"]: j["state"] for j in standby.jobs()}
    assert jobs[job_id] == "processing"

    recovered = standby.recover_interrupted_jobs()
    assert recovered == 1
    assert {j["id"]: j["state"] for j in standby.jobs()}[job_id] == "retry"
    standby.set_delivery_enabled(True)
    assert standby.delivery_enabled


def test_journal_writer_boot_id_scoped_recovery_and_read_only(tmp_path: Path) -> None:
    journal_path = tmp_path / "interactions.db"
    old_store = JournalStore(journal_path, writer_boot_id="boot-old")
    dead_store = JournalStore(journal_path, writer_boot_id="boot-dead")
    new_store = JournalStore(journal_path, writer_boot_id="boot-new")

    old_store.start_attempt(_make_record("int-old"))
    dead_store.start_attempt(_make_record("int-dead"))
    new_store.start_attempt(_make_record("int-new"))

    # Read-only open does not mutate anything.
    ro = JournalStore(journal_path, read_only=True)
    assert ro.load("int-old")["interaction"]["status"] == "started"

    # Recovering dead boots leaves live boot-old & boot-new open rows untouched.
    recovered = new_store.recover(
        live_boot_ids={"boot-old", "boot-new"},
        include_legacy_null=False,
    )
    assert recovered == 1
    assert new_store.load("int-dead")["interaction"]["status"] == "incomplete"
    assert new_store.load("int-old")["interaction"]["status"] == "started"
    assert new_store.load("int-new")["interaction"]["status"] == "started"

    # Explicit BOOT_DIED closes only boot-old's open attempts.
    assert new_store.close_attempts_of_boot("boot-old") == 1
    assert new_store.load("int-old")["interaction"]["status"] == "incomplete"
    assert new_store.load("int-new")["interaction"]["status"] == "started"


def test_recover_voice_intakes_excludes_resident_sessions_on_both_passes(
    tmp_path: Path,
) -> None:
    store = MemoryStore(tmp_path)
    s_resident = store.create_session(persona="luna")
    s_dead = store.create_session(persona="luna")

    audio_file = tmp_path / "reply.wav"
    audio_file.write_bytes(b"RIFF0000WAVE")

    # Pass 1 rows: transcribed + reply audio published.
    store.accept_voice_turn(s_resident, "turn-res-pub", b"\x00\x01" * 160, {})
    store.accept_voice_turn(s_dead, "turn-dead-pub", b"\x00\x01" * 160, {})
    reply_res = store.add_turn(s_resident, "assistant", "hello", audio_path=str(audio_file))
    reply_dead = store.add_turn(s_dead, "assistant", "hello", audio_path=str(audio_file))

    # Pass 2 rows: expired transcribing claims.
    store.accept_voice_turn(s_resident, "turn-res-exp", b"\x00\x01" * 160, {})
    store.accept_voice_turn(s_dead, "turn-dead-exp", b"\x00\x01" * 160, {})

    past = 1.0
    with store._connect() as conn:  # pyright: ignore[reportPrivateUsage]
        with conn:
            conn.execute(
                "UPDATE voice_intake SET state='transcribed', assistant_turn_id=? WHERE client_turn_id=?",
                (reply_res, "turn-res-pub"),
            )
            conn.execute(
                "UPDATE voice_intake SET state='transcribed', assistant_turn_id=? WHERE client_turn_id=?",
                (reply_dead, "turn-dead-pub"),
            )
            conn.execute(
                "UPDATE voice_intake SET state='transcribing', claim_token='c1', claim_expires_at=? WHERE client_turn_id IN (?, ?)",
                (past, "turn-res-exp", "turn-dead-exp"),
            )

    changed = store.recover_voice_intakes(exclude_sessions={s_resident})
    assert changed >= 2

    with store._connect() as conn:  # pyright: ignore[reportPrivateUsage]
        rows = {
            str(r["client_turn_id"]): (str(r["state"]), r["claim_token"])
            for r in conn.execute(
                "SELECT client_turn_id, state, claim_token FROM voice_intake"
            ).fetchall()
        }
    # Resident session rows untouched by both SQL passes.
    assert rows["turn-res-pub"][0] == "transcribed"
    assert rows["turn-res-exp"] == ("transcribing", "c1")
    # Dead session rows recovered.
    assert rows["turn-dead-pub"][0] == "answered"
    assert rows["turn-dead-exp"][0] == "pending_transcription"
    assert rows["turn-dead-exp"][1] is None


def test_data_dir_ownership_adopt_inherited_fd_and_replacement_callback(
    tmp_path: Path,
) -> None:
    lock_path = ownership_lock(tmp_path / "voice-workers.json")
    supervisor_fd = os.open(lock_path, os.O_RDWR | os.O_CREAT, 0o600)
    try:
        fcntl.flock(supervisor_fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        adopted_events: list[tuple[int, Path]] = []
        owned = DataDirOwnership.adopt_inherited_fd(
            supervisor_fd,
            lock_path,
            on_adopted=lambda fd, path: adopted_events.append((fd, path)),
        )
        assert owned.held
        # Replacement directory exchange lock.
        new_dir = tmp_path / "swapped"
        new_dir.mkdir()
        new_lock_path = ownership_lock(new_dir / "voice-workers.json")
        replacement = DataDirOwnership.take(new_lock_path)
        assert replacement is not None
        owned.adopt(replacement, new_lock_path)
        assert len(adopted_events) == 1
        assert os.path.samestat(os.fstat(adopted_events[0][0]), new_lock_path.stat())
        owned.release()
    finally:
        os.close(supervisor_fd)


def test_main_arbiter_external_foreground_has_no_feedback_loop() -> None:
    now = [100.0]
    local_changes: list[bool] = []

    class _Workers:
        def broadcast(self, _state: ArbitrationState) -> None:
            pass

        def grant(self, _to: ArbitrationKey, _job: JobId) -> bool:
            return True

    async def _run() -> None:
        arbiter = MainArbiter(
            bounds=ArbitrationBounds(
                connecting_s=1.0,
                settle_s=1.0,
                quiet_s=1.0,
                wait_s=1.0,
                queue_s=1.0,
            ),
            workers=_Workers(),
            clock=lambda: now[0],
            on_foreground_change=local_changes.append,
        )
        try:
            assert not arbiter.floor_held
            assert not arbiter.local_foreground_active
            arbiter.set_external_foreground("boot-old", True, ttl_s=5.0)
            assert arbiter.floor_held
            assert not arbiter.local_foreground_active
            assert local_changes == []
            arbiter.clear_external_foreground("boot-old")
            assert not arbiter.floor_held
        finally:
            arbiter.close()

    asyncio.run(_run())


def test_dispatch_state_page_high_water_and_idle_workers() -> None:
    old = DispatchState(worker_count=2, resume_grace_s=30.0)
    old.worker_warm(WorkerIndex(1), Incarnation("inc-1"))
    old.worker_warm(WorkerIndex(2), Incarnation("inc-2"))
    assert old.strictly_idle_workers() == (1, 2)

    old.offer(
        Offer(
            account=AccountId("default"),
            session=SessionId("s1"),
            pc_id=None,
            ordering=OfferOrderingToken(client_id="page-1", sequence=7, shows_ack=True),
            shows_ack=True,
            now=1.0,
        )
    )
    hw = old.page_high_water()
    assert hw[("default", "page-1")] == 7
    assert len(old.strictly_idle_workers()) == 1

    new = DispatchState(worker_count=2, resume_grace_s=30.0)
    new.worker_warm(WorkerIndex(1), Incarnation("inc-new-1"))
    new.seed_page_high_water(hw)
    stale = new.offer(
        Offer(
            account=AccountId("default"),
            session=SessionId("s1"),
            pc_id=None,
            ordering=OfferOrderingToken(client_id="page-1", sequence=5, shows_ack=True),
            shows_ack=True,
            now=2.0,
        )
    )
    assert isinstance(stale, Refused)
    assert stale.reason.value == "stale_attempt"


def test_publication_sweep_defers_resident_session_without_dropping() -> None:
    async def _run() -> None:
        resident = {"s-old"}
        delivered: list[int] = []
        reply = PushEligibleReply(
            session_id="s-old",
            assistant_turn_id=42,
            client_turn_ids=("ct-1",),
            eligible_at="2026-12-14T00:00:01.000000+00:00",
            publisher=None,
        )
        calls = 0

        def fetch(after: tuple[str, int], _limit: int) -> list[PushEligibleReply]:
            nonlocal calls
            calls += 1
            return [reply] if reply.cursor > after else []

        sweep = PublicationSweep(
            publications=fetch,
            every_s=0.02,
            found=lambda pub: delivered.append(pub.assistant_turn_id),
            report=lambda _op, _exc: None,
            after=("2026-12-14T00:00:00.000000+00:00", 0),
        )
        sweep.set_defer_predicate(lambda pub: pub.session_id in resident)
        sweep.start()
        try:
            await asyncio.sleep(0.08)
            assert delivered == []
            assert sweep.cursor == reply.cursor
            resident.clear()
            await asyncio.sleep(0.08)
            assert delivered == [42]
        finally:
            sweep.close()

    asyncio.run(_run())


def test_watcher_handles_track_and_join_tasks() -> None:
    async def _run() -> None:
        gate = asyncio.Event()
        unsub_called = False

        def unsub() -> None:
            nonlocal unsub_called
            unsub_called = True

        task = asyncio.create_task(gate.wait())
        watching: set[asyncio.Task[None]] = {task}  # type: ignore[arg-type]
        task.add_done_callback(watching.discard)  # type: ignore[arg-type]

        handle_a = live_scribe.WatcherHandle(unsub, watching)
        assert handle_a.active_count == 1
        assert await handle_a.drain(timeout=0.02) is False
        gate.set()
        assert await handle_a.close(timeout=1.0) is True
        assert unsub_called
        assert handle_a.active_count == 0

        handle_b = streaming_stt.WatcherHandle(lambda: None, set())
        assert await handle_b.close(timeout=0.1) is True

    asyncio.run(_run())


def test_archive_quality_stop_and_join_confirms_exit(tmp_path: Path) -> None:
    service = ArchiveQualityService(tmp_path)
    assert service.stop_and_join(timeout=2.0) is True
    assert service.is_stopped


def test_inference_hello_protocol_version_validation() -> None:
    validate_message(
        {
            "type": "hello",
            "id": "h1",
            "protocol_version": PROTOCOL_VERSION,
            "warm": True,
            "pid": 1234,
            "models": {"stt": "ready", "tts": "ready", "recall": "ready"},
        },
        b"",
    )
    validate_message(
        {
            "type": "hello",
            "warm": True,
            "pid": 1234,
            "models": {"stt": "ready", "tts": "ready", "recall": "ready"},
        },
        b"",
    )
    with pytest.raises(ProtocolError):
        validate_message(
            {
                "type": "hello",
                "protocol_version": 0,
                "warm": True,
                "pid": 1234,
                "models": {"stt": "ready", "tts": "ready", "recall": "ready"},
            },
            b"",
        )


def test_read_only_compatibility_and_manifests(tmp_path: Path) -> None:
    store = MemoryStore(tmp_path)
    store.create_session(persona="luna")
    journal_path = tmp_path / "interactions.db"
    JournalStore(journal_path, writer_boot_id="boot-1")

    ok = check_read_only_compatibility(tmp_path, journal_path=journal_path)
    assert ok.compatible

    # Legacy journal missing `writer_boot_id` must refuse live overlap.
    legacy_journal = tmp_path / "legacy.db"
    conn = sqlite3.connect(legacy_journal)
    conn.execute("CREATE TABLE interactions (interaction_id TEXT PRIMARY KEY, status TEXT, incarnation TEXT)")
    conn.execute("CREATE TABLE journal_metadata (key TEXT PRIMARY KEY, value TEXT)")
    conn.execute("INSERT INTO journal_metadata VALUES ('schema_version', '2')")
    conn.commit()
    conn.close()
    res = check_read_only_compatibility(tmp_path, journal_path=legacy_journal)
    assert not res.compatible
    assert res.reason == "migration_requires_cold_restart"

    m1 = CompatibilityManifest(extensions={"ext_0": {"schema": 1}}).to_dict()
    m2 = CompatibilityManifest(extensions={"ext_0": {"schema": 2}}).to_dict()
    assert not manifests_compatible(m1, m2).compatible


def test_residency_and_quiescence_snapshots_round_trip() -> None:
    snap = ResidencySnapshot(
        accounts=frozenset({"default", "acct-2"}),
        peers=frozenset({"pc-1"}),
        pages=frozenset({("default", "page-1")}),
        sessions=frozenset({("default", "sess-1")}),
        turns=frozenset({("default", "sess-1", "turn-1")}),
        page_high_water={("default", "page-1"): 4},
    )
    restored = ResidencySnapshot.from_dict(snap.to_dict())
    assert restored == snap

    assert QuiescenceSnapshot().is_quiescent is True
    assert QuiescenceSnapshot(open_stream_turns=1).is_quiescent is False
    assert QuiescenceSnapshot(active_stt_watchers=1).is_quiescent is False
    assert QuiescenceSnapshot(extensions_quiescent=False).is_quiescent is False


def test_destructive_readiness_route_returns_drain_conflict(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from fastapi.testclient import TestClient

    from therapy.server import app as app_mod

    monkeypatch.setenv("THERAPY_DATA_DIR", str(tmp_path))
    monkeypatch.setenv("THERAPY_TEST_MODE", "1")
    monkeypatch.setenv("THERAPY_ENVIRONMENT", "test")
    monkeypatch.setenv("THERAPY_VOICE_WORKERS", "1")
    SUPERVISION.reset()
    try:
        with TestClient(app_mod.app) as client:
            ok = client.get("/api/data/destructive-readiness")
            assert ok.status_code == 200
            assert ok.json() == {"ready": True}

            SUPERVISION.external_drain_active = True
            blocked = client.get("/api/data/destructive-readiness")
            assert blocked.status_code == 409
            assert blocked.json()["code"] == "drain_in_progress"
    finally:
        SUPERVISION.reset()
