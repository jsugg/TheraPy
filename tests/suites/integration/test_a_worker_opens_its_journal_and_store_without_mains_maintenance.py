"""A worker writes what it hosts, and leaves every process's housekeeping to main.

C2 §6.1 (G13), §6.7 (G2), and §6.4's stall watcher. Recovering claims or attempts
from a worker would reset what another process has in flight; exporting, beating
and checkpointing there would run main's maintenance once per worker. A stalled
worker's report has to say which worker, in a log several of them share.
"""

from __future__ import annotations

import asyncio
import io
import json
import os
import uuid
from contextlib import AbstractAsyncContextManager as AsyncContextManager
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest

from therapy.integrations.pipecat import pipeline
from therapy.memory import MemoryStore
from therapy.observability import capture, telemetry
from therapy.observability.capture import start_capture
from therapy.observability.config import ObservabilityConfig
from therapy.observability.interactions import InteractionRequest
from therapy.observability.journal import JournalStore
from therapy.observability.model import InteractionOperation, Provider
from therapy.observability.stalls import Stall
from therapy.voice.workers.service import WorkerService

_WITHIN_S = 5.0


def _claimed_with_no_expiry(store: MemoryStore) -> str:
    """A turn another process is working on, in the shape recovery resets."""
    session_id = store.create_session()
    store.accept_voice_intake(session_id, "turn", b"\x10\x27" * 400, 16_000)
    [claim] = store.claim_pending_voice_intakes(session_id, claimant="another-worker")
    assert claim.claim_token is not None
    with store._connect() as connection:  # pyright: ignore[reportPrivateUsage]
        connection.execute("UPDATE voice_intake SET claim_expires_at = NULL")
        connection.commit()
    return "turn"


def test_a_workers_store_leaves_a_claim_another_process_holds_alone(
    tmp_path: Path,
) -> None:
    """G13. `_memory_store_for` is how a pipeline opens the store, in any process."""
    turn_id = _claimed_with_no_expiry(MemoryStore(tmp_path))
    pipeline._memory_stores.pop(str(tmp_path), None)  # pyright: ignore[reportPrivateUsage]

    store = pipeline._memory_store_for(tmp_path)  # pyright: ignore[reportPrivateUsage]

    intake = store.voice_intake(turn_id, include_pcm=False)
    assert intake is not None
    print(f"[g13] state={intake.state} claimed={intake.claim_token is not None}")
    assert intake.state == "transcribing", "a worker reset another process's claim"
    assert intake.claim_token is not None


def _config(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> ObservabilityConfig:
    monkeypatch.setenv("THERAPY_DATA_DIR", str(tmp_path))
    monkeypatch.delenv("THERAPY_INTERACTION_JOURNAL", raising=False)
    monkeypatch.setenv("THERAPY_INTERACTION_BACKEND", "journal")
    return ObservabilityConfig.from_env()


def test_a_workers_journal_writes_and_recovers_nothing(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """G2: another writer's open attempt stays open, and this one's attempt lands."""
    config = _config(monkeypatch, tmp_path)

    async def scenario() -> tuple[str, str]:
        other = await start_capture(config, build_version="test")
        try:
            handle = await other.service.start_attempt(
                operation=InteractionOperation.REPLY,
                provider=Provider.OLLAMA,
                requested_model="m",
                request=InteractionRequest(system_instructions="", messages=()),
                provider_request={},
            )
            open_attempt = handle.interaction_id
            assert other.writer is not None
            await other.writer.flush()
            worker = await start_capture(config, build_version="test", recover=False)
            try:
                written = await worker.service.start_attempt(
                    operation=InteractionOperation.REPLY,
                    provider=Provider.OLLAMA,
                    requested_model="m",
                    request=InteractionRequest(system_instructions="", messages=()),
                    provider_request={},
                )
                assert worker.writer is not None
                await worker.writer.flush()
            finally:
                await worker.close()
            return open_attempt, written.interaction_id
        finally:
            await other.close()

    open_attempt, written = asyncio.run(scenario())

    rows = {
        row["interaction_id"]: row["status"]
        for row in JournalStore(config.journal_path)
        ._conn.execute(  # pyright: ignore[reportPrivateUsage]
            "SELECT interaction_id, status FROM interactions"
        )
        .fetchall()
    }
    print(f"[g2] rows={rows}")
    assert rows == {open_attempt: "started", written: "started"}, (
        "a worker ran recover() over another writer's open attempt"
    )


def _telemetry_on(monkeypatch: pytest.MonkeyPatch) -> None:
    """With it off, the health monitor and the stall watch start for nobody."""
    monkeypatch.setattr(telemetry.state(), "enabled", True)


def test_mains_capture_under_the_same_telemetry_runs_what_a_worker_skips(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """The witness for the next test: this telemetry does start the maintenance."""
    config = _config(monkeypatch, tmp_path)
    _telemetry_on(monkeypatch)
    monkeypatch.setattr(capture, "_open_supervisor_channel", lambda: None)

    async def scenario() -> tuple[bool, bool]:
        runtime = await start_capture(config, build_version="test")
        try:
            return runtime.monitor is not None, runtime.stall_watch is not None
        finally:
            await runtime.close()

    assert asyncio.run(scenario()) == (True, True)


def test_a_workers_journal_runs_none_of_mains_maintenance(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Preflight hook map: no export, no server beacon, no health monitor."""
    from therapy.observability.exporters import ExportWorker

    config = replace(_config(monkeypatch, tmp_path), interaction_backend="phoenix")
    _telemetry_on(monkeypatch)

    def no_export(*_args: object, **_kwargs: object) -> ExportWorker:
        raise AssertionError("a worker built main's exporter")

    def no_beacon() -> None:
        raise AssertionError("a worker opened the server's supervisor channel")

    monkeypatch.setattr("therapy.observability.exporters.ExportWorker", no_export)
    monkeypatch.setattr(capture, "_open_supervisor_channel", no_beacon)

    async def scenario() -> tuple[object, object, object, object]:
        runtime = await start_capture(config, build_version="test", recover=False)
        try:
            return runtime.worker, runtime.monitor, runtime.stall_watch, runtime.beacon
        finally:
            await runtime.close()

    assert asyncio.run(scenario()) == (None, None, None, None)


def _a_stall() -> Stall:
    return Stall(seconds=2.5, location="service.py:1 in _hold", samples=3)


def test_a_workers_stall_report_says_which_worker(broad_log: io.StringIO) -> None:
    from therapy.observability import stalls
    from therapy.observability.stalls import WatchedLoop

    incarnation = uuid.uuid4().hex
    stalls._publish(_a_stall(), WatchedLoop(2, incarnation, 4242))  # pyright: ignore[reportPrivateUsage]

    records = [json.loads(line) for line in broad_log.getvalue().splitlines()]
    stalled = [r for r in records if r.get("event.name") == "event_loop.stalled"]
    print(f"[stall] {stalled}")
    (record,) = stalled
    assert (record["index"], record["incarnation"], record["pid"]) == (
        2,
        incarnation,
        4242,
    )


def test_a_workers_liveness_says_which_worker(broad_log: io.StringIO) -> None:
    from therapy.observability.stalls import WatchedLoop, emit_loop_liveness

    incarnation = uuid.uuid4().hex
    emit_loop_liveness(7, WatchedLoop(1, incarnation, 4242))

    records = [json.loads(line) for line in broad_log.getvalue().splitlines()]
    (record,) = [r for r in records if r.get("event.name") == "server.loop_liveness"]
    assert (record["index"], record["incarnation"]) == (1, incarnation)


class _Beacon:
    """The supervisor's heartbeat channel, as `watch_event_loop_stalls` sees it."""

    def __init__(self) -> None:
        self.beats = asyncio.Event()

    def beat(self, monotonic_ns: int) -> None:
        del monotonic_ns
        self.beats.set()


def test_a_serving_worker_watches_its_own_loop_under_its_own_name(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """One watch, tagged, that also beats: the heartbeat task is what it replaces."""
    from therapy.observability import stalls
    from therapy.observability.stalls import WatchedLoop

    monkeypatch.setenv("THERAPY_ENVIRONMENT", "test")
    monkeypatch.setenv("THERAPY_TEST_MODE", "1")
    monkeypatch.setenv(
        "THERAPY_WORKER_WARMUP_FACTORY",
        f"{__name__}:no_warmup",
    )
    seen: list[WatchedLoop | None] = []
    real_watch = stalls.watch_event_loop_stalls

    def recorded(
        *, watched: WatchedLoop | None = None, **kwargs: Any
    ) -> AsyncContextManager[None]:
        seen.append(watched)
        return real_watch(watched=watched, **kwargs)

    monkeypatch.setattr(stalls, "watch_event_loop_stalls", recorded)

    async def scenario() -> str:
        beacon = _Beacon()
        service = WorkerService(
            tmp_path / "w.sock",
            index=1,
            worker_count=1,
            boot_id=uuid.uuid4().hex,
            beacon=beacon,
            heartbeat_interval_s=0.01,
        )
        running = asyncio.create_task(service.run())
        await asyncio.wait_for(beacon.beats.wait(), _WITHIN_S)
        running.cancel()
        await asyncio.gather(running, return_exceptions=True)
        return service._incarnation  # pyright: ignore[reportPrivateUsage]

    incarnation = asyncio.run(scenario())

    assert seen == [WatchedLoop(1, incarnation, os.getpid())]


def no_warmup() -> object:
    def warm(index: int) -> dict[str, float]:
        del index
        return {"stand_in": 0.0}

    return warm
