# pyright: reportPrivateUsage=false
"""Tests for durable metadata-only TTS usage spooling, explicit callbacks, and pre-minted attempt IDs."""

from __future__ import annotations

import asyncio
import contextvars
import dataclasses
import errno
import json
import logging
import os
import stat
import subprocess
import sys
import threading
import time
import uuid
from collections.abc import AsyncGenerator, AsyncIterator, Callable
from pathlib import Path
from typing import Any

import httpx
import pytest

from therapy import extensions
from therapy.extensions import TTSRoute, TTSUsageReport, WorkerPolicy
from therapy.integrations.pipecat import pipeline
from therapy.speech import providers, usage_spool
from therapy.speech.providers import ElevenLabsProvider, KokoroProvider
from therapy.speech.usage_spool import (
    TTS_USAGE_SPOOL_FILENAME,
    TTS_USAGE_SPOOL_LOCK_FILENAME,
    TTSUsageSpool,
    TTSUsageSpoolDrain,
    deserialize_tts_usage_report,
    serialize_tts_usage_report,
)

_KEY = "sk-test-secret-0123456789"
_LUNA = "EXAVITQu4vr4xnSDxMaL"
_TRANSCRIPT_CANARY = "PRIVATE-THERAPY-TRANSCRIPT-CANARY-9841"


@pytest.fixture(autouse=True)
def isolated_data_dir(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    data = tmp_path / "data"
    data.mkdir(mode=0o700)
    monkeypatch.setenv("THERAPY_DATA_DIR", str(data))
    monkeypatch.delenv("THERAPY_REQUIRE_DATA_MARKER", raising=False)
    return data


def _report(
    attempt_id: str,
    *,
    account_id: str = "acct-1",
    characters: int = 42,
    cost_units: float | None = 42.0,
    request_id: str | None = "req-1",
    provider: str = "elevenlabs",
    model: str = "eleven_v4_turbo",
    credential_ref: str = "cred-ref",
    route_id: str = "route-1",
    route_stamp: str = "voice:1:1:1",
) -> TTSUsageReport:
    return TTSUsageReport(
        account_id=account_id,
        attempt_id=attempt_id,
        provider=provider,
        model=model,
        credential_ref=credential_ref,
        route_id=route_id,
        route_stamp=route_stamp,
        characters=characters,
        provider_cost_units=cost_units,
        provider_request_id=request_id,
    )


class _Recorder:
    def __init__(self, answer: Callable[[httpx.Request], httpx.Response]) -> None:
        self.requests: list[httpx.Request] = []
        self._answer = answer
        self.transport = httpx.MockTransport(self._handle)

    def _handle(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        return self._answer(request)


def _pcm(
    *chunks: bytes, headers: dict[str, str] | None = None
) -> Callable[[httpx.Request], httpx.Response]:
    async def body() -> AsyncIterator[bytes]:
        for chunk in chunks:
            yield chunk

    return lambda _request: httpx.Response(200, content=body(), headers=headers)


async def _wait_for_condition(
    predicate: Callable[[], bool], *, timeout_s: float = 5.0
) -> None:
    deadline = time.monotonic() + timeout_s
    while not predicate():
        if time.monotonic() >= deadline:
            pytest.fail(f"condition not met within {timeout_s:.2f}s")
        await asyncio.sleep(0.005)


# --- Spool durability, burst, restart replay, retry, concurrency, safety ------


def test_burst_100_receipts_survive_blocked_recorder_and_restart_replay(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """100-receipt burst + blocked recorder + simulated restart drops 0 receipts,
    preserves exact attempt_id set with 0 duplicates after replay, writes 0o600
    spool, and keeps zero transcript/secret text on disk."""
    data = tmp_path / "burst100"
    data.mkdir(mode=0o700)
    monkeypatch.setenv("THERAPY_DATA_DIR", str(data))

    entered_first = threading.Event()
    entered_second = threading.Event()
    release_second = threading.Event()
    delivered: list[str] = []
    delivered_lock = threading.Lock()

    def blocked_recorder(report: TTSUsageReport) -> None:
        if report.attempt_id == "r-000":
            with delivered_lock:
                delivered.append(report.attempt_id)
            entered_first.set()
            return
        if report.attempt_id == "r-001":
            entered_second.set()
            release_second.wait(timeout=10.0)
            return
        with delivered_lock:
            delivered.append(report.attempt_id)

    monkeypatch.setattr(extensions, "_extensions", ())
    monkeypatch.setattr(
        extensions,
        "_worker_policies",
        (WorkerPolicy(record_tts_usage=blocked_recorder),),
    )

    spool_path = data / TTS_USAGE_SPOOL_FILENAME
    expected_ids = [f"r-{i:03d}" for i in range(100)]

    async def before_crash() -> None:
        pipeline._report_tts_usage_in_background(_report("r-000"))
        await asyncio.to_thread(entered_first.wait, 5.0)
        pipeline._report_tts_usage_in_background(_report("r-001"))
        assert await asyncio.to_thread(entered_second.wait, 5.0)
        for attempt_id in expected_ids[2:]:
            pipeline._report_tts_usage_in_background(_report(attempt_id))

        # Spool exists with strict 0o600 mode and holds zero secrets/transcript text.
        info = spool_path.lstat()
        assert stat.S_ISREG(info.st_mode)
        assert stat.S_IMODE(info.st_mode) == 0o600
        raw_text = spool_path.read_text(encoding="utf-8")
        assert _TRANSCRIPT_CANARY not in raw_text
        assert _KEY not in raw_text
        assert "xi-api-key" not in raw_text
        for line in raw_text.splitlines():
            obj = json.loads(line)
            assert set(obj) <= {
                "account_id",
                "attempt_id",
                "provider",
                "model",
                "credential_ref",
                "route_id",
                "route_stamp",
                "characters",
                "provider_cost_units",
                "provider_request_id",
                "disposition",
            }

        # Drain times out while r-001 is blocked; remaining receipts stay safely spooled.
        await pipeline.drain_tts_usage_reports(timeout_s=0.05)

    asyncio.run(before_crash())
    release_second.set()

    # r-000 was already acknowledged and compacted out; r-001..r-099 remain in spool.
    assert delivered == ["r-000"]
    remaining_ids = [r.attempt_id for r in TTSUsageSpool(data).read_pending()]
    assert remaining_ids == expected_ids[1:]

    # Simulate restart on a fresh event loop and healthy recorder.
    replayed: list[str] = []

    def healthy_recorder(report: TTSUsageReport) -> None:
        replayed.append(report.attempt_id)

    monkeypatch.setattr(
        extensions,
        "_worker_policies",
        (WorkerPolicy(record_tts_usage=healthy_recorder),),
    )

    async def after_restart() -> None:
        await pipeline.replay_tts_usage_spool(data_dir=data, timeout_s=5.0)

    asyncio.run(after_restart())

    assert replayed == expected_ids[1:]
    combined = delivered + replayed
    assert combined == expected_ids
    assert len(set(combined)) == 100
    assert spool_path.stat().st_size == 0


def test_burst_1000_receipts_zero_drops(tmp_path: Path) -> None:
    spool = TTSUsageSpool(tmp_path / "burst1000")
    entered = threading.Event()
    release = threading.Event()
    seen: list[str] = []

    def deliver(report: TTSUsageReport) -> None:
        if report.attempt_id == "b-0000":
            entered.set()
            release.wait(timeout=10.0)
        seen.append(report.attempt_id)

    expected = [f"b-{i:04d}" for i in range(1000)]

    async def scenario() -> None:
        drain = TTSUsageSpoolDrain(spool, deliver, retry_base_s=0.01, retry_max_s=0.05)
        drain.enqueue(_report(expected[0]))
        assert await asyncio.to_thread(entered.wait, 5.0)
        for attempt_id in expected[1:]:
            drain.enqueue(_report(attempt_id))
        release.set()
        await drain.drain(timeout_s=15.0)

    asyncio.run(scenario())
    assert seen == expected
    assert spool.spool_path.stat().st_size == 0


def test_new_drain_auto_replays_existing_spool_on_startup(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    data = tmp_path / "startup"
    spool = TTSUsageSpool(data)
    expected = [f"boot-{i}" for i in range(5)]
    for attempt_id in expected:
        spool.append(_report(attempt_id))

    monkeypatch.setenv("THERAPY_DATA_DIR", str(data))
    delivered: list[str] = []
    monkeypatch.setattr(extensions, "_extensions", ())
    monkeypatch.setattr(
        extensions,
        "_worker_policies",
        (WorkerPolicy(record_tts_usage=lambda r: delivered.append(r.attempt_id)),),
    )

    async def scenario() -> None:
        drain = pipeline._TTSUsageDrain(data_dir=data)
        # No enqueue call — initializing against a non-empty spool triggers replay automatically.
        await _wait_for_condition(
            lambda: len(delivered) == len(expected), timeout_s=5.0
        )
        await drain.drain(timeout_s=5.0)

    asyncio.run(scenario())
    assert delivered == expected
    assert spool.spool_path.stat().st_size == 0


def test_transient_failure_retains_in_spool_backs_off_and_recovers(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    data = tmp_path / "retry"
    spool = TTSUsageSpool(data)
    attempts = 0
    attempt_times: list[float] = []
    first_failed = threading.Event()
    delivered: list[str] = []

    def flaky_recorder(report: TTSUsageReport) -> None:
        nonlocal attempts
        if report.attempt_id == "flaky":
            attempts += 1
            attempt_times.append(time.monotonic())
            if attempts == 1:
                first_failed.set()
                raise RuntimeError("sqlite locked")
        delivered.append(report.attempt_id)

    events: list[tuple[str, dict[str, object]]] = []

    def capture_event(name: str, **kwargs: object) -> None:
        events.append((name, kwargs))

    monkeypatch.setattr("therapy.observability.logging.emit_event", capture_event)
    monkeypatch.setattr(extensions, "_extensions", ())
    monkeypatch.setattr(
        extensions,
        "_worker_policies",
        (WorkerPolicy(record_tts_usage=flaky_recorder),),
    )

    from therapy.inference_routing import report_tts_usage

    async def scenario() -> None:
        drain = TTSUsageSpoolDrain(
            spool,
            lambda r: report_tts_usage(r, raise_on_error=True),
            retry_base_s=0.12,
            retry_max_s=0.5,
        )
        drain.enqueue(_report("ok-before"))
        drain.enqueue(_report("flaky"))
        drain.enqueue(_report("ok-after"))
        assert await asyncio.to_thread(first_failed.wait, 5.0)
        # Allow ok-before acknowledgement flush and ensure no tight spin during backoff.
        await asyncio.sleep(0.04)
        assert attempts == 1
        assert [r.attempt_id for r in spool.read_pending()] == ["flaky", "ok-after"]
        # Wait for automatic backoff retry (without calling drain early).
        await _wait_for_condition(lambda: len(delivered) == 3, timeout_s=5.0)
        await drain.drain(timeout_s=5.0)

    asyncio.run(scenario())
    assert attempts == 2
    assert attempt_times[1] - attempt_times[0] >= 0.08
    assert delivered == ["ok-before", "flaky", "ok-after"]
    assert spool.spool_path.stat().st_size == 0
    assert any(
        name == "tts.usage_report"
        and kw.get("outcome") == "error"
        and kw.get("error_type") == "RuntimeError"
        for name, kw in events
    )


def test_concurrent_append_during_compaction_is_never_lost(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    spool = TTSUsageSpool(tmp_path / "compact")
    spool.append(_report("r-0"))
    spool.append(_report("r-1"))

    real_replace = usage_spool._replace_spool
    inside_replace = threading.Event()
    release_replace = threading.Event()
    append_started = threading.Event()
    append_done = threading.Event()
    errors: list[BaseException] = []

    def paused_replace(root_fd: int, payload: bytes, *, fsync: bool) -> None:
        inside_replace.set()
        release_replace.wait(timeout=5.0)
        real_replace(root_fd, payload, fsync=fsync)

    monkeypatch.setattr(usage_spool, "_replace_spool", paused_replace)

    def compact_worker() -> None:
        try:
            spool.acknowledge({"r-0"})
        except BaseException as exc:  # pragma: no cover - surfaced below
            errors.append(exc)

    def append_worker() -> None:
        try:
            assert inside_replace.wait(timeout=5.0)
            append_started.set()
            spool.append(_report("r-2-concurrent"))
            append_done.set()
        except BaseException as exc:  # pragma: no cover - surfaced below
            errors.append(exc)

    t_compact = threading.Thread(target=compact_worker)
    t_append = threading.Thread(target=append_worker)
    t_compact.start()
    t_append.start()

    assert inside_replace.wait(timeout=5.0)
    assert append_started.wait(timeout=5.0)
    # Give an un-locked append time to race ahead and finish before releasing compaction.
    raced_ahead = append_done.wait(timeout=0.05)
    release_replace.set()
    t_compact.join(timeout=5.0)
    t_append.join(timeout=5.0)

    assert not errors
    assert not raced_ahead, "concurrent append bypassed the compaction lock"
    assert [r.attempt_id for r in spool.read_pending()] == ["r-1", "r-2-concurrent"]


def test_cross_process_flock_serializes_append_with_external_lock_holder(
    tmp_path: Path,
) -> None:
    data = tmp_path / "flock"
    spool = TTSUsageSpool(data)
    spool.append(_report("seed"))
    lock_path = data / TTS_USAGE_SPOOL_LOCK_FILENAME
    assert stat.S_IMODE(lock_path.lstat().st_mode) == 0o600

    holder = subprocess.Popen(
        [
            sys.executable,
            "-c",
            (
                "import fcntl, os, sys; "
                f"fd = os.open({str(lock_path)!r}, os.O_RDWR); "
                "fcntl.flock(fd, fcntl.LOCK_EX); "
                "sys.stdout.write('LOCKED\\n'); sys.stdout.flush(); "
                "sys.stdin.readline(); "
                "fcntl.flock(fd, fcntl.LOCK_UN); os.close(fd)"
            ),
        ],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        text=True,
    )
    try:
        assert holder.stdout is not None
        assert holder.stdin is not None
        assert holder.stdout.readline().strip() == "LOCKED"
        finished = threading.Event()
        thread = threading.Thread(
            target=lambda: (spool.append(_report("after-flock")), finished.set())
        )
        thread.start()
        assert not finished.wait(timeout=0.08)
        holder.stdin.write("release\n")
        holder.stdin.flush()
        assert finished.wait(timeout=5.0)
        thread.join(timeout=5.0)
    finally:
        holder.wait(timeout=5.0)

    assert [r.attempt_id for r in spool.read_pending()] == ["seed", "after-flock"]


def test_corrupt_lines_skipped_without_dropping_valid_receipts_or_logging_raw_content(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    spool = TTSUsageSpool(tmp_path / "corrupt")
    spool.data_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
    line1 = serialize_tts_usage_report(_report("valid-1"))
    line2 = serialize_tts_usage_report(_report("valid-2")).rstrip(b"\n")
    corrupt_secret = "CORRUPT-LINE-SECRET-CANARY-7731"
    unknown_key_line = (
        json.dumps(
            {
                **json.loads(line1),
                "attempt_id": "bad-extra-key",
                "text": corrupt_secret,
            }
        ).encode("utf-8")
        + b"\n"
    )
    spool.spool_path.write_bytes(
        line1
        + f"{{truncated {corrupt_secret}\n".encode()
        + b"\xff\xfe\xfd\n"
        + unknown_key_line
        + b"\n"
        + line2
    )
    spool.spool_path.chmod(0o600)

    with caplog.at_level(logging.WARNING, logger="therapy.speech.usage_spool"):
        pending = spool.read_pending()

    assert [r.attempt_id for r in pending] == ["valid-1", "valid-2"]
    assert corrupt_secret not in caplog.text
    assert len([rec for rec in caplog.records if rec.levelno >= logging.WARNING]) >= 1
    # Corrupt lines were compacted away and trailing newline normalized before next append.
    spool.append(_report("valid-3"))
    assert [r.attempt_id for r in spool.read_pending()] == [
        "valid-1",
        "valid-2",
        "valid-3",
    ]
    assert stat.S_IMODE(spool.spool_path.lstat().st_mode) == 0o600


def test_symlink_rejected_and_permissive_mode_tightened(tmp_path: Path) -> None:
    target = tmp_path / "outside.txt"
    target.write_text("UNTOUCHED", encoding="utf-8")

    # 1. Symlinked spool file
    dir1 = tmp_path / "sym-spool"
    dir1.mkdir()
    (dir1 / TTS_USAGE_SPOOL_FILENAME).symlink_to(target)
    spool1 = TTSUsageSpool(dir1)
    symlink_msg = r"symbolic links|symlink"
    with pytest.raises(OSError, match=symlink_msg) as exc1:
        spool1.append(_report("x"))
    assert exc1.value.errno == errno.ELOOP
    with pytest.raises(OSError, match=symlink_msg) as exc2:
        spool1.read_pending()
    assert exc2.value.errno == errno.ELOOP
    with pytest.raises(OSError, match=symlink_msg) as exc3:
        spool1.acknowledge({"x"})
    assert exc3.value.errno == errno.ELOOP
    with pytest.raises(OSError, match=symlink_msg) as exc4:
        spool1.has_pending()
    assert exc4.value.errno == errno.ELOOP
    assert target.read_text(encoding="utf-8") == "UNTOUCHED"

    # 2. Symlinked lock file
    dir2 = tmp_path / "sym-lock"
    dir2.mkdir()
    (dir2 / TTS_USAGE_SPOOL_LOCK_FILENAME).symlink_to(target)
    with pytest.raises(OSError, match=symlink_msg) as exc5:
        TTSUsageSpool(dir2).append(_report("x"))
    assert exc5.value.errno == errno.ELOOP
    assert target.read_text(encoding="utf-8") == "UNTOUCHED"

    # 3. Symlinked data_dir (Linux returns ENOTDIR for O_DIRECTORY | O_NOFOLLOW; BSD/macOS returns ELOOP).
    real_dir = tmp_path / "real-dir"
    real_dir.mkdir()
    sym_dir = tmp_path / "sym-dir"
    sym_dir.symlink_to(real_dir)
    with pytest.raises(
        OSError, match=r"Not a directory|symbolic links|symlink"
    ) as exc6:
        TTSUsageSpool(sym_dir).append(_report("x"))
    assert exc6.value.errno in (errno.ENOTDIR, errno.ELOOP)
    assert not (real_dir / TTS_USAGE_SPOOL_FILENAME).exists()

    # 4. Pre-existing permissive spool file is tightened to 0o600
    dir4 = tmp_path / "perm"
    dir4.mkdir()
    loose = dir4 / TTS_USAGE_SPOOL_FILENAME
    loose.write_bytes(b"")
    loose.chmod(0o644)
    assert stat.S_IMODE(loose.lstat().st_mode) == 0o644
    TTSUsageSpool(dir4).append(_report("tight"))
    assert stat.S_IMODE(loose.lstat().st_mode) == 0o600


def test_empty_spool_creates_no_files_or_directory(tmp_path: Path) -> None:
    absent = tmp_path / "never-created"
    spool = TTSUsageSpool(absent)
    assert not spool.has_pending()
    assert spool.read_pending() == []
    assert not absent.exists()


def test_serialization_is_metadata_only_and_disposition_forward_compatible(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    report = _report("meta-1", cost_units=float("nan"), request_id="req-m")
    raw = serialize_tts_usage_report(report)
    parsed = json.loads(raw)
    assert parsed["provider_cost_units"] is None
    assert set(parsed) == {
        "account_id",
        "attempt_id",
        "provider",
        "model",
        "credential_ref",
        "route_id",
        "route_stamp",
        "characters",
        "provider_cost_units",
        "provider_request_id",
    }

    # Replay tolerates a serialized `disposition` key even before PR #66 adds the field.
    with_disp = (
        json.dumps({**parsed, "disposition": "speculative_discarded"}).encode("utf-8")
        + b"\n"
    )
    replayed = deserialize_tts_usage_report(with_disp)
    assert replayed is not None
    assert replayed.attempt_id == "meta-1"

    # When TTSUsageReport includes a `disposition` field (PR #66), both serialize and deserialize preserve it.
    @dataclasses.dataclass(frozen=True, slots=True)
    class _ReportWithDisposition:
        account_id: str
        attempt_id: str
        provider: str
        model: str
        credential_ref: str
        route_id: str
        route_stamp: str
        characters: int
        provider_cost_units: float | None = None
        provider_request_id: str | None = None
        disposition: str = "delivered"

    monkeypatch.setattr(usage_spool, "TTSUsageReport", _ReportWithDisposition)
    future = _ReportWithDisposition(
        account_id="acct-1",
        attempt_id="disp-1",
        provider="elevenlabs",
        model="eleven_v4_turbo",
        credential_ref="c",
        route_id="r",
        route_stamp="s",
        characters=12,
        disposition="speculative",
    )
    future_raw = serialize_tts_usage_report(future)  # type: ignore[arg-type]
    assert json.loads(future_raw)["disposition"] == "speculative"
    roundtripped = deserialize_tts_usage_report(future_raw)
    assert roundtripped == future

    # Same attempt_id with distinct dispositions are acknowledged independently.
    spool = TTSUsageSpool(Path(os.environ["THERAPY_DATA_DIR"]) / "disp-spool")
    spool.append(future)  # type: ignore[arg-type]
    updated = dataclasses.replace(future, disposition="speculative_discarded")
    spool.append(updated)  # type: ignore[arg-type]
    assert [getattr(r, "disposition", None) for r in spool.read_pending()] == [
        "speculative",
        "speculative_discarded",
    ]
    spool.acknowledge({("disp-1", "speculative")})
    assert [getattr(r, "disposition", None) for r in spool.read_pending()] == [
        "speculative_discarded",
    ]


# --- Explicit callbacks (fail-closed) in providers.py -------------------------


@pytest.mark.parametrize(
    ("pass_before", "pass_usage"),
    [(False, False), (True, False), (False, True)],
)
def test_clean_context_requires_explicit_callbacks_even_when_contextvars_set(
    pass_before: bool,
    pass_usage: bool,
) -> None:
    recorder = _Recorder(
        _pcm(b"\x01\x00", headers={"character-cost": "5", "request-id": "req-x"})
    )
    provider = ElevenLabsProvider(_KEY, transport=recorder.transport)
    ambient_hits: list[str] = []
    explicit_hits: list[str] = []

    async def ambient_before() -> None:
        ambient_hits.append("before")

    def ambient_usage(chars: int, cost: float | None, req_id: str | None) -> None:
        ambient_hits.append(f"usage:{chars}:{cost}:{req_id}")

    async def explicit_before() -> None:
        explicit_hits.append("before")

    def explicit_usage(chars: int, cost: float | None, req_id: str | None) -> None:
        explicit_hits.append(f"usage:{chars}:{cost}:{req_id}")

    async def scenario() -> None:
        with (
            providers.elevenlabs_before_request(ambient_before),
            providers.elevenlabs_usage(ambient_usage),
        ):
            # Even with ambient ContextVars active, missing explicit callback fails closed before HTTP.
            with pytest.raises(ValueError, match="require_explicit_callbacks"):
                async for _ in provider.synthesize_stream(
                    "Hello.",
                    voice=_LUNA,
                    language="en",
                    before_request=explicit_before if pass_before else None,
                    on_usage=explicit_usage if pass_usage else None,
                    require_explicit_callbacks=True,
                ):
                    pass

        # And inside a completely clean contextvars.Context() prefetch task.
        async def prefetch() -> None:
            with pytest.raises(ValueError, match="require_explicit_callbacks"):
                async for _ in provider.synthesize_stream(
                    "Hello.",
                    voice=_LUNA,
                    language="en",
                    before_request=explicit_before if pass_before else None,
                    on_usage=explicit_usage if pass_usage else None,
                    require_explicit_callbacks=True,
                ):
                    pass

        await asyncio.create_task(prefetch(), context=contextvars.Context())
        await provider.aclose()

    asyncio.run(scenario())
    assert recorder.requests == []
    assert ambient_hits == []
    assert explicit_hits == []


def test_clean_context_explicit_callbacks_run_override_contextvars_and_isolate_concurrency() -> (
    None
):
    first_entered = asyncio.Event()
    second_entered = asyncio.Event()
    release_hooks = asyncio.Event()
    events: list[str] = []
    ambient_hits: list[str] = []
    usage_calls: list[tuple[str, int, float | None, str | None]] = []

    def answer(request: httpx.Request) -> httpx.Response:
        text = str(json.loads(request.content)["text"])
        events.append(f"http:{text}")
        assert "therapy_tts_before_request" not in request.extensions
        return _pcm(
            b"\x10\x00",
            headers={"character-cost": str(len(text)), "request-id": f"id-{text}"},
        )(request)

    recorder = _Recorder(answer)
    provider = ElevenLabsProvider(_KEY, transport=recorder.transport)

    async def ambient_before() -> None:
        ambient_hits.append("before")

    def ambient_usage(chars: int, cost: float | None, req_id: str | None) -> None:
        ambient_hits.append(f"usage:{chars}:{cost}:{req_id}")

    async def scenario() -> None:
        # 1. Clean contextvars.Context() prefetch task with both explicit callbacks.
        async def before_a() -> None:
            events.append("before:a")
            first_entered.set()
            await asyncio.wait_for(release_hooks.wait(), timeout=2.0)

        async def before_b() -> None:
            events.append("before:b")
            second_entered.set()
            await asyncio.wait_for(release_hooks.wait(), timeout=2.0)

        async def run_call(
            tag: str,
            text: str,
            hook: Callable[[], Any],
        ) -> bytes:
            out: list[bytes] = []
            async for chunk in provider.synthesize_stream(
                text,
                voice=_LUNA,
                language="en",
                before_request=hook,
                on_usage=lambda c, u, r: usage_calls.append((tag, c, u, r)),
                require_explicit_callbacks=True,
            ):
                out.append(chunk)
            return b"".join(out)

        with (
            providers.elevenlabs_before_request(ambient_before),
            providers.elevenlabs_usage(ambient_usage),
        ):
            t_a = asyncio.create_task(
                run_call("a", "Alpha", before_a), context=contextvars.Context()
            )
            t_b = asyncio.create_task(
                run_call("b", "Beta", before_b), context=contextvars.Context()
            )
            await asyncio.wait_for(first_entered.wait(), timeout=2.0)
            await asyncio.wait_for(second_entered.wait(), timeout=2.0)
            # Neither HTTP POST sent yet while both hooks are waiting.
            assert recorder.requests == []
            release_hooks.set()
            assert await t_a == b"\x10\x00"
            assert await t_b == b"\x10\x00"

            # 2. Explicit callbacks also override ambient ContextVars when require_explicit_callbacks=False.
            override_seen: list[str] = []

            async def override_before() -> None:
                override_seen.append("before")

            async for _ in provider.synthesize_stream(
                "Gamma",
                voice=_LUNA,
                language="en",
                before_request=override_before,
                on_usage=lambda c, u, r: override_seen.append(f"usage:{c}:{u}:{r}"),
                require_explicit_callbacks=False,
            ):
                pass
            assert override_seen == ["before", "usage:5:5.0:id-Gamma"]

        # 3. Raising in explicit before_request fails closed with 0 HTTP POSTs sent.
        before_count = len(recorder.requests)

        async def deny() -> None:
            raise PermissionError("denied")

        with pytest.raises(PermissionError, match="denied"):
            async for _ in provider.synthesize_stream(
                "Blocked",
                voice=_LUNA,
                language="en",
                before_request=deny,
                on_usage=lambda _c, _u, _r: usage_calls.append(
                    ("blocked", 0, None, None)
                ),
                require_explicit_callbacks=True,
            ):
                pass
        assert len(recorder.requests) == before_count
        await provider.aclose()

    asyncio.run(scenario())
    assert ambient_hits == []
    assert sorted(usage_calls) == [
        ("a", 5, 5.0, "id-Alpha"),
        ("b", 4, 4.0, "id-Beta"),
    ]
    assert events.index("before:a") < events.index("http:Alpha")
    assert events.index("before:b") < events.index("http:Beta")


# --- Pipeline pre-minted attempt_id & explicit callbacks ----------------------


def test_pipeline_pre_mints_unique_attempt_id_before_each_http_post_and_passes_explicit_callbacks(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from pipecat.services.kokoro.tts import KokoroTTSSettings
    from pipecat.transcriptions.language import Language

    from tests.utils.pipecat_frames_harness import _delegated_voice, _DelegatedSynthesis

    _delegated_voice(monkeypatch, _DelegatedSynthesis())
    minted: list[str] = []
    counter = 0

    def fake_uuid4() -> uuid.UUID:
        nonlocal counter
        counter += 1
        value = uuid.UUID(int=counter)
        minted.append(value.hex)
        return value

    monkeypatch.setattr(uuid, "uuid4", fake_uuid4)

    admitted_attempts: list[str | None] = []
    minted_at_post: list[tuple[str, list[str]]] = []
    post_count_before_mint: list[tuple[str, int]] = []
    reports: list[TTSUsageReport] = []
    ambient_hits: list[str] = []
    spy_kwargs: list[dict[str, object]] = []

    def admit(_account: str, _identity: object) -> bool:
        attempt = pipeline.current_tts_attempt_id()
        admitted_attempts.append(attempt)
        post_count_before_mint.append((attempt or "", len(minted_at_post)))
        return True

    monkeypatch.setattr(extensions, "_extensions", ())
    monkeypatch.setattr(
        extensions,
        "_worker_policies",
        (
            WorkerPolicy(
                admit_speech_provider=admit,
                is_route_current=lambda _a, _s, _st: True,
                record_tts_usage=reports.append,
            ),
        ),
    )

    def answer(request: httpx.Request) -> httpx.Response:
        text = str(json.loads(request.content)["text"])
        minted_at_post.append((text, list(minted)))
        return _pcm(
            b"\x10\x00" * 120,
            headers={
                "character-cost": str(len(text)),
                "request-id": f"req-{len(minted_at_post)}",
            },
        )(request)

    recorder = _Recorder(answer)
    route = TTSRoute(
        "elevenlabs",
        api_key=_KEY,
        model="eleven_v4_turbo",
        credential_ref="tts-key",
        route_id="voice-route",
        route_stamp="voice:1:1:1",
    )
    voice = pipeline._bind_connection_voice(
        KokoroTTSSettings(voice="af_heart", language=Language.EN),
        persona="luna",
        account_id="acct-1",
        route=route,
    )
    assert isinstance(voice._speech, ElevenLabsProvider)
    voice._speech._transport = recorder.transport
    vars(voice)["_sample_rate"] = 16_000

    orig_stream = voice._speech.synthesize_stream

    def spy_stream(text: str, **kwargs: Any) -> AsyncGenerator[bytes, None]:
        spy_kwargs.append(dict(kwargs))
        return orig_stream(text, **kwargs)

    monkeypatch.setattr(voice._speech, "synthesize_stream", spy_stream)

    # Multi-chunk reply guaranteed to produce multiple ElevenLabs HTTP POSTs.
    p1 = (
        f"{_TRANSCRIPT_CANARY} first paragraph with plenty of words so the chunker "
        "treats it as a full standalone spoken segment before moving onward today."
    )
    p2 = (
        "Second paragraph with enough steady prose that it cannot be merged into "
        "the opening paragraph and therefore produces a second metered HTTP POST."
    )
    p3 = (
        "Third paragraph with enough steady prose that it produces a third metered "
        "HTTP POST with its own distinct pre-minted attempt identifier for billing."
    )
    reply = f"{p1}\n\n{p2}\n\n{p3}"

    async def ambient_before() -> None:
        ambient_hits.append("before")

    def ambient_usage(chars: int, cost: float | None, req_id: str | None) -> None:
        ambient_hits.append(f"usage:{chars}:{cost}:{req_id}")

    async def scenario() -> None:
        with (
            providers.elevenlabs_before_request(ambient_before),
            providers.elevenlabs_usage(ambient_usage),
        ):

            async def run_in_clean_ctx() -> None:
                async for _ in voice.run_tts(reply, "ctx-attempt"):
                    pass

            await asyncio.create_task(run_in_clean_ctx(), context=contextvars.Context())
        await pipeline.drain_tts_usage_reports(timeout_s=5.0)
        assert voice._speech is not None
        await voice._speech.aclose()

    asyncio.run(scenario())

    assert ambient_hits == []
    assert len(recorder.requests) == 3
    assert len(reports) == 3
    report_ids = [r.attempt_id for r in reports]
    assert len(set(report_ids)) == 3
    # Every call passed require_explicit_callbacks=True and bound the exact pre-minted attempt_id.
    for idx, kw in enumerate(spy_kwargs):
        assert kw["require_explicit_callbacks"] is True
        assert callable(kw["before_request"])
        assert callable(kw["on_usage"])
        assert getattr(kw["before_request"], "attempt_id", None) == report_ids[idx]
        assert getattr(kw["on_usage"], "attempt_id", None) == report_ids[idx]
        # attempt_id was ALREADY minted strictly before the HTTP POST ran,
        # and each later chunk minted a fresh one not present during earlier POSTs.
        assert report_ids[idx] in minted_at_post[idx][1]
        if idx > 0:
            assert report_ids[idx] not in minted_at_post[idx - 1][1]
    # ad_speech_provider inside before_request saw each pre-minted attempt_id before its POST.
    for idx, expected_id in enumerate(report_ids):
        assert expected_id in admitted_attempts
        first_seen_post_count = next(
            pc for aid, pc in post_count_before_mint if aid == expected_id
        )
        assert first_seen_post_count == idx
    # Outside before_request, current_tts_attempt_id() is reset to None.
    assert pipeline.current_tts_attempt_id() is None


def test_kokoro_and_custom_provider_accept_explicit_callbacks(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import numpy as np
    from pipecat.services.kokoro.tts import KokoroTTSSettings
    from pipecat.transcriptions.language import Language

    from tests.utils.pipecat_frames_harness import _delegated_voice, _DelegatedSynthesis

    class _FakeSynth:
        def bind(self, voice: str, /) -> object:
            return voice

        def prepare(
            self, voice: object, text: str, language: str, /, *, speed: float = 1.0
        ) -> list[object]:
            del voice, language, speed
            return [text]

        def synthesize(self, batch: object, /) -> tuple[Any, int]:
            del batch
            return np.zeros(8, dtype=np.float32), 24_000

    hook_called = False

    async def before() -> None:
        nonlocal hook_called
        hook_called = True

    async def run_kokoro() -> list[bytes]:
        kp = KokoroProvider(load=_FakeSynth)
        return [
            chunk
            async for chunk in kp.synthesize_stream(
                "Hi.",
                voice="af_heart",
                language="en",
                before_request=before,
                on_usage=lambda _c, _u, _r: None,
                require_explicit_callbacks=True,
            )
        ]

    assert asyncio.run(run_kokoro()) == [b"\x00" * 16]
    assert hook_called is True

    # Non-ElevenLabs SpeechProvider in pipeline.py still receives explicit callbacks + require_explicit_callbacks=True.
    _delegated_voice(monkeypatch, _DelegatedSynthesis())
    seen_kw: list[dict[str, object]] = []

    class _CustomProvider:
        name = "custom"
        sample_rate = 24_000
        available = True

        def voice_for(self, language: str, persona: str | None = None) -> str:
            del language, persona
            return "v1"

        def synthesize(self, text: str, **kwargs: Any) -> bytes:
            del text, kwargs
            return b"\x01\x00"

        async def synthesize_stream(
            self,
            text: str,
            *,
            voice: str,
            language: str,
            speed: float = 1.0,
            previous_text: str | None = None,
            next_text: str | None = None,
            before_request: Any = None,
            on_usage: Any = None,
            require_explicit_callbacks: bool = False,
        ) -> AsyncGenerator[bytes, None]:
            del text, voice, language, speed, previous_text, next_text
            seen_kw.append(
                {
                    "before_request": before_request,
                    "on_usage": on_usage,
                    "require_explicit_callbacks": require_explicit_callbacks,
                }
            )
            if before_request is not None:
                await before_request()
            yield b"\x01\x00" * 8

        async def aclose(self) -> None:
            return None

    voice = pipeline._bind_connection_voice(
        KokoroTTSSettings(voice="af_heart", language=Language.EN),
        persona="luna",
    )
    voice._speech = _CustomProvider()
    vars(voice)["_sample_rate"] = 16_000

    async def run_custom() -> None:
        async for _ in voice.run_tts("Hello custom.", "ctx-custom"):
            pass

    asyncio.run(run_custom())
    assert len(seen_kw) == 1
    assert seen_kw[0]["require_explicit_callbacks"] is True
    assert callable(seen_kw[0]["before_request"])
    assert callable(seen_kw[0]["on_usage"])


def test_pipeline_run_tts_spool_never_contains_transcript_text_or_api_key(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from pipecat.services.kokoro.tts import KokoroTTSSettings
    from pipecat.transcriptions.language import Language

    from tests.utils.pipecat_frames_harness import _delegated_voice, _DelegatedSynthesis

    data = tmp_path / "no-leak"
    data.mkdir(mode=0o700)
    monkeypatch.setenv("THERAPY_DATA_DIR", str(data))
    _delegated_voice(monkeypatch, _DelegatedSynthesis())
    entered = threading.Event()
    release = threading.Event()
    reports: list[TTSUsageReport] = []

    def hold_recorder(report: TTSUsageReport) -> None:
        entered.set()
        release.wait(timeout=5.0)
        reports.append(report)

    monkeypatch.setattr(extensions, "_extensions", ())
    monkeypatch.setattr(
        extensions,
        "_worker_policies",
        (
            WorkerPolicy(
                is_route_current=lambda _a, _s, _st: True,
                record_tts_usage=hold_recorder,
            ),
        ),
    )
    recorder = _Recorder(
        _pcm(b"\x10\x00", headers={"character-cost": "50", "request-id": "req-leak"})
    )
    route = TTSRoute(
        "elevenlabs",
        api_key=_KEY,
        model="eleven_v4_turbo",
        credential_ref="tts-key",
        route_id="voice-route",
        route_stamp="voice:1:1:1",
    )
    voice = pipeline._bind_connection_voice(
        KokoroTTSSettings(voice="af_heart", language=Language.EN),
        persona="luna",
        account_id="acct-1",
        route=route,
    )
    assert isinstance(voice._speech, ElevenLabsProvider)
    voice._speech._transport = recorder.transport
    vars(voice)["_sample_rate"] = 16_000
    spool_path = data / TTS_USAGE_SPOOL_FILENAME

    async def scenario() -> None:
        try:
            async for _ in voice.run_tts(
                f"Secret note: {_TRANSCRIPT_CANARY}.", "ctx-leak"
            ):
                pass
            assert await asyncio.to_thread(entered.wait, 5.0)
            raw = spool_path.read_text(encoding="utf-8")
            assert raw.strip()
            assert _TRANSCRIPT_CANARY not in raw
            assert _KEY not in raw
            assert "xi-api-key" not in raw
            assert "Secret note" not in raw
            assert stat.S_IMODE(spool_path.lstat().st_mode) == 0o600
        finally:
            release.set()
            await pipeline.drain_tts_usage_reports(timeout_s=5.0)
            assert voice._speech is not None
            await voice._speech.aclose()

    asyncio.run(scenario())
    assert len(reports) == 1


def test_data_marker_confinement_and_pipecat_free_startup_replay(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from therapy.server.data_marker import DataVolumeRefused

    unmarked = tmp_path / "unmarked"
    unmarked.mkdir()
    monkeypatch.setenv("THERAPY_REQUIRE_DATA_MARKER", "1")
    with pytest.raises(DataVolumeRefused):
        TTSUsageSpool(unmarked)

    # Fresh interpreter: start_tts_usage_spool_replay replays pending lines without importing pipecat.
    data = tmp_path / "worker-boot"
    monkeypatch.delenv("THERAPY_REQUIRE_DATA_MARKER")
    TTSUsageSpool(data).append(_report("boot-sub-1"))
    TTSUsageSpool(data).append(_report("boot-sub-2"))
    script = f"""
import asyncio, os, sys
from pathlib import Path
from therapy import extensions
from therapy.extensions import WorkerPolicy
from therapy.speech.usage_spool import TTSUsageSpool, active_loop_drains, start_tts_usage_spool_replay

seen = []
extensions._extensions = ()
extensions._worker_policies = (WorkerPolicy(record_tts_usage=lambda r: seen.append(r.attempt_id)),)

async def main():
    assert start_tts_usage_spool_replay(Path({str(data)!r})) is True
    for drain in active_loop_drains():
        await drain.drain(5.0)

asyncio.run(main())
assert seen == ["boot-sub-1", "boot-sub-2"], seen
assert not TTSUsageSpool(Path({str(data)!r})).has_pending()
loaded = [m for m in sys.modules if m == "pipecat" or m.startswith("pipecat.")]
assert not loaded, loaded
"""
    env = {**os.environ}
    env.pop("THERAPY_REQUIRE_DATA_MARKER", None)
    subprocess.run(
        [sys.executable, "-c", script],
        check=True,
        env=env,
        capture_output=True,
        text=True,
    )


# --- Round-1 review regressions -----------------------------------------------

_DRAIN_LOCK_FILENAME = getattr(
    usage_spool, "TTS_USAGE_SPOOL_DRAIN_LOCK_FILENAME", ".tts-usage-spool.drain.lock"
)
_DEADLETTER_FILENAME = getattr(
    usage_spool,
    "TTS_USAGE_SPOOL_DEADLETTER_FILENAME",
    ".tts-usage-spool.deadletter.jsonl",
)
_ALLOWED_SPOOL_KEYS = {
    "account_id",
    "attempt_id",
    "provider",
    "model",
    "credential_ref",
    "route_id",
    "route_stamp",
    "characters",
    "provider_cost_units",
    "provider_request_id",
    "disposition",
}


def _capture_events(
    monkeypatch: pytest.MonkeyPatch,
) -> list[tuple[str, dict[str, object]]]:
    events: list[tuple[str, dict[str, object]]] = []

    def capture(name: str, **kwargs: object) -> None:
        events.append((name, kwargs))

    monkeypatch.setattr("therapy.observability.logging.emit_event", capture)
    monkeypatch.setattr(pipeline, "emit_event", capture)
    return events


def test_two_drains_sharing_one_spool_deliver_each_receipt_exactly_once(
    tmp_path: Path,
) -> None:
    data = tmp_path / "two-drains"
    delivered: list[str] = []
    guard = threading.Lock()

    def deliver(report: TTSUsageReport) -> None:
        time.sleep(0.002)
        with guard:
            delivered.append(report.attempt_id)

    expected = [f"d-{i:02d}" for i in range(40)]

    async def scenario() -> None:
        drain_a = TTSUsageSpoolDrain(
            TTSUsageSpool(data), deliver, retry_base_s=0.01, retry_max_s=0.05
        )
        drain_b = TTSUsageSpoolDrain(
            TTSUsageSpool(data), deliver, retry_base_s=0.01, retry_max_s=0.05
        )
        for idx, attempt_id in enumerate(expected):
            (drain_a if idx % 2 == 0 else drain_b).enqueue(_report(attempt_id))
            await asyncio.sleep(0.001)
        for _ in range(3):
            await drain_a.drain(timeout_s=10.0)
            await drain_b.drain(timeout_s=10.0)

    asyncio.run(scenario())
    assert sorted(delivered) == expected
    assert len(delivered) == len(expected)
    assert not TTSUsageSpool(data).has_pending()


_REPLAY_RACER = """
import asyncio, sys, time
from pathlib import Path
from therapy import extensions
from therapy.extensions import WorkerPolicy
from therapy.speech.usage_spool import active_loop_drains, start_tts_usage_spool_replay

data, out, go = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])

def record(report):
    time.sleep(0.003)
    with out.open("a", encoding="utf-8") as handle:
        handle.write(report.attempt_id + "\\n")

extensions._extensions = ()
extensions._worker_policies = (WorkerPolicy(record_tts_usage=record),)
print("READY", flush=True)
while not go.exists():
    time.sleep(0.001)

async def main():
    start_tts_usage_spool_replay(data)
    for drain in active_loop_drains():
        await drain.drain(20.0)

asyncio.run(main())
"""


def test_two_worker_processes_replaying_one_spool_deliver_each_receipt_exactly_once(
    tmp_path: Path,
) -> None:
    data = tmp_path / "two-workers"
    spool = TTSUsageSpool(data)
    expected = [f"w-{i:02d}" for i in range(30)]
    for attempt_id in expected:
        spool.append(_report(attempt_id))
    go = tmp_path / "go"
    outs = [tmp_path / f"worker-{n}.txt" for n in (1, 2)]
    env = {**os.environ}
    env.pop("THERAPY_REQUIRE_DATA_MARKER", None)
    procs = [
        subprocess.Popen(
            [sys.executable, "-c", _REPLAY_RACER, str(data), str(out), str(go)],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            env=env,
        )
        for out in outs
    ]
    try:
        for proc in procs:
            assert proc.stdout is not None
            assert proc.stdout.readline().strip() == "READY"
        go.touch()
        for proc in procs:
            _, err = proc.communicate(timeout=30)
            assert proc.returncode == 0, err
    finally:
        for proc in procs:
            if proc.poll() is None:
                proc.kill()
    delivered = [
        line
        for out in outs
        if out.exists()
        for line in out.read_text(encoding="utf-8").splitlines()
    ]
    assert sorted(delivered) == expected, (
        f"{len(delivered)} deliveries for {len(expected)} receipts"
    )
    assert not spool.has_pending()


def test_drain_waits_while_another_process_holds_the_lease_and_takes_over_when_it_dies(
    tmp_path: Path,
) -> None:
    data = tmp_path / "lease"
    spool = TTSUsageSpool(data)
    expected = [f"l-{i}" for i in range(5)]
    for attempt_id in expected:
        spool.append(_report(attempt_id))
    lease_path = data / _DRAIN_LOCK_FILENAME
    holder = subprocess.Popen(
        [
            sys.executable,
            "-c",
            (
                "import fcntl, os, sys, time; "
                f"fd = os.open({str(lease_path)!r}, os.O_CREAT | os.O_RDWR, 0o600); "
                "fcntl.flock(fd, fcntl.LOCK_EX); "
                "sys.stdout.write('LOCKED\\n'); sys.stdout.flush(); "
                "time.sleep(60)"
            ),
        ],
        stdout=subprocess.PIPE,
        text=True,
    )
    delivered: list[str] = []
    try:
        assert holder.stdout is not None
        assert holder.stdout.readline().strip() == "LOCKED"

        async def scenario() -> None:
            drain = TTSUsageSpoolDrain(
                spool, lambda r: delivered.append(r.attempt_id), retry_base_s=0.01
            )
            await asyncio.sleep(0.3)
            assert delivered == [], (
                "a second consumer delivered while another held the drain lease"
            )
            holder.kill()
            await asyncio.to_thread(holder.wait, 5.0)
            await _wait_for_condition(
                lambda: len(delivered) == len(expected), timeout_s=3.0
            )
            await drain.drain(timeout_s=5.0)

        asyncio.run(scenario())
    finally:
        if holder.poll() is None:
            holder.kill()
            holder.wait(timeout=5.0)
    assert delivered == expected
    assert not spool.has_pending()


def test_failing_acknowledge_never_redelivers_backs_off_and_recovers(
    tmp_path: Path,
) -> None:
    data = tmp_path / "ack-enospc"
    spool = TTSUsageSpool(data)
    expected = ["r-0", "r-1", "r-2"]
    for attempt_id in expected:
        spool.append(_report(attempt_id))
    delivered: list[str] = []
    ack_times: list[float] = []
    failing = True
    real_acknowledge = spool.acknowledge

    def acknowledge(keys: Any, *, fsync: bool = True) -> int:
        ack_times.append(time.monotonic())
        if failing:
            raise OSError(errno.ENOSPC, "No space left on device")
        return real_acknowledge(keys, fsync=fsync)

    spool.acknowledge = acknowledge

    async def scenario() -> None:
        nonlocal failing
        drain = TTSUsageSpoolDrain(
            spool,
            lambda r: delivered.append(r.attempt_id),
            retry_base_s=0.05,
            retry_max_s=0.4,
        )
        await asyncio.sleep(0.7)
        assert delivered == expected, (
            f"{len(delivered)} deliveries while acknowledge failed"
        )
        assert 2 <= len(ack_times) <= 10, (
            f"{len(ack_times)} acknowledge attempts in 0.7 s"
        )
        gaps = [b - a for a, b in zip(ack_times, ack_times[1:], strict=False)]
        assert gaps[-1] >= 0.15, gaps
        failing = False
        await _wait_for_condition(lambda: not spool.has_pending(), timeout_s=3.0)
        await drain.drain(timeout_s=5.0)

    asyncio.run(scenario())
    assert delivered == expected


def test_torn_last_line_does_not_swallow_the_next_appended_receipt(
    tmp_path: Path,
) -> None:
    spool = TTSUsageSpool(tmp_path / "torn")
    spool.append(_report("r-0"))
    torn = serialize_tts_usage_report(_report("torn"))[:25]
    with spool.spool_path.open("ab") as handle:
        handle.write(torn)
    spool.append(_report("r-1"))
    spool.append(_report("r-2"))
    assert [r.attempt_id for r in spool.read_pending()] == ["r-0", "r-1", "r-2"]

    with spool.spool_path.open("ab") as handle:
        handle.write(torn)
    assert spool.try_append(_report("r-3")) is True
    assert [r.attempt_id for r in spool.read_pending()] == ["r-0", "r-1", "r-2", "r-3"]

    with spool.deadletter_path.open("ab") as handle:
        handle.write(torn)
    spool.dead_letter(_report("dl-1"))
    lines = spool.deadletter_path.read_bytes().splitlines()
    assert lines[0] == torn
    assert json.loads(lines[1])["attempt_id"] == "dl-1"


class _PcmVoice:
    """A pipeline voice bound to a mocked ElevenLabs route."""

    def __init__(self, monkeypatch: pytest.MonkeyPatch) -> None:
        from pipecat.services.kokoro.tts import KokoroTTSSettings
        from pipecat.transcriptions.language import Language

        from tests.utils.pipecat_frames_harness import (
            _delegated_voice,
            _DelegatedSynthesis,
        )

        _delegated_voice(monkeypatch, _DelegatedSynthesis())
        self.recorder = _Recorder(
            _pcm(
                b"\x10\x00" * 240,
                headers={"character-cost": "11", "request-id": "req-a"},
            )
        )
        route = TTSRoute(
            "elevenlabs",
            api_key=_KEY,
            model="eleven_v4_turbo",
            credential_ref="tts-key",
            route_id="voice-route",
            route_stamp="voice:1:1:1",
        )
        self.voice = pipeline._bind_connection_voice(
            KokoroTTSSettings(voice="af_heart", language=Language.EN),
            persona="luna",
            account_id="acct-1",
            route=route,
        )
        assert isinstance(self.voice._speech, ElevenLabsProvider)
        self.voice._speech._transport = self.recorder.transport
        vars(self.voice)["_sample_rate"] = 16_000

    async def audio(self, text: str, context_id: str) -> bytes:
        out = bytearray()
        async for frame in self.voice.run_tts(text, context_id):
            audio = getattr(frame, "audio", None)
            if isinstance(audio, bytes):
                out += audio
        return bytes(out)

    async def aclose(self) -> None:
        assert self.voice._speech is not None
        await self.voice._speech.aclose()


@pytest.mark.parametrize("failure", ["enospc", "symlink", "refused"])
def test_spool_write_failure_never_silences_the_reply_and_falls_back_to_memory(
    failure: str,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    data = tmp_path / "spool-fail"
    data.mkdir(mode=0o700)
    monkeypatch.setenv("THERAPY_DATA_DIR", str(data))
    reports: list[TTSUsageReport] = []
    monkeypatch.setattr(extensions, "_extensions", ())
    monkeypatch.setattr(
        extensions,
        "_worker_policies",
        (
            WorkerPolicy(
                is_route_current=lambda _a, _s, _st: True,
                record_tts_usage=reports.append,
            ),
        ),
    )
    events = _capture_events(monkeypatch)
    voice = _PcmVoice(monkeypatch)
    expected_error = "OSError"
    if failure == "enospc":

        def no_space(*_args: object, **_kwargs: object) -> None:
            raise OSError(errno.ENOSPC, "No space left on device")

        monkeypatch.setattr(TTSUsageSpool, "append", no_space)
        monkeypatch.setattr(TTSUsageSpool, "try_append", no_space, raising=False)
    elif failure == "symlink":
        outside = tmp_path / "outside.txt"
        outside.write_text("UNTOUCHED", encoding="utf-8")
        (data / TTS_USAGE_SPOOL_FILENAME).symlink_to(outside)
    else:
        monkeypatch.setenv("THERAPY_REQUIRE_DATA_MARKER", "1")
        expected_error = "DataVolumeRefused"

    async def scenario() -> bytes:
        try:
            return await voice.audio(
                f"Hello there, {_TRANSCRIPT_CANARY}.", "ctx-spool-fail"
            )
        finally:
            await pipeline.drain_tts_usage_reports(timeout_s=5.0)
            await voice.aclose()

    audio = asyncio.run(scenario())
    assert len(audio) > 0, "spool failure silenced the reply"
    assert len(voice.recorder.requests) == 1
    assert [r.provider_request_id for r in reports] == ["req-a"]
    failed = [
        kw
        for name, kw in events
        if name == "tts.usage_report" and kw.get("outcome") == "spool_failed"
    ]
    assert failed
    assert failed[0]["error_type"] == expected_error
    assert all(_TRANSCRIPT_CANARY not in repr(kw) for _name, kw in events)
    if failure == "symlink":
        assert (tmp_path / "outside.txt").read_text(encoding="utf-8") == "UNTOUCHED"


def test_spool_failure_fallback_is_bounded_and_reports_drops(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    data = tmp_path / "fallback-cap"
    data.mkdir(mode=0o700)
    monkeypatch.setenv("THERAPY_DATA_DIR", str(data))
    (data / TTS_USAGE_SPOOL_FILENAME).symlink_to(tmp_path / "elsewhere")
    release = threading.Event()
    recorded: list[str] = []
    guard = threading.Lock()

    def blocked(report: TTSUsageReport) -> None:
        release.wait(timeout=10.0)
        with guard:
            recorded.append(report.attempt_id)

    monkeypatch.setattr(extensions, "_extensions", ())
    monkeypatch.setattr(
        extensions, "_worker_policies", (WorkerPolicy(record_tts_usage=blocked),)
    )
    events = _capture_events(monkeypatch)
    cap = getattr(pipeline, "_TTS_USAGE_FALLBACK_MAX_PENDING", 64)
    extra = 5

    async def scenario() -> None:
        try:
            for i in range(cap + extra):
                pipeline._report_tts_usage_in_background(_report(f"f-{i:03d}"))
            dropped = [
                kw
                for name, kw in events
                if name == "tts.usage_report" and kw.get("outcome") == "dropped"
            ]
            assert len(dropped) == extra
        finally:
            release.set()
            await pipeline.drain_tts_usage_reports(timeout_s=10.0)

    asyncio.run(scenario())
    assert sorted(recorded) == [f"f-{i:03d}" for i in range(cap)]


def test_non_retryable_receipt_is_dead_lettered_and_unblocks_the_rest_across_restart(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    data = tmp_path / "poison"
    spool = TTSUsageSpool(data)
    expected = [f"r-{i}" for i in range(5)]
    for attempt_id in expected:
        spool.append(_report(attempt_id))
    secret = "EXCEPTION-MESSAGE-CANARY-5521"
    delivered: list[str] = []
    poison_attempts = 0

    def recorder(report: TTSUsageReport) -> None:
        nonlocal poison_attempts
        if report.attempt_id == "r-1":
            poison_attempts += 1
            raise KeyError(secret)
        delivered.append(report.attempt_id)

    monkeypatch.setattr(extensions, "_extensions", ())
    monkeypatch.setattr(
        extensions, "_worker_policies", (WorkerPolicy(record_tts_usage=recorder),)
    )
    events = _capture_events(monkeypatch)
    from therapy.inference_routing import report_tts_usage

    async def first_boot() -> None:
        drain = TTSUsageSpoolDrain(
            spool,
            lambda r: report_tts_usage(r, raise_on_error=True),
            retry_base_s=0.01,
            retry_max_s=0.05,
        )
        await drain.drain(timeout_s=3.0)

    asyncio.run(first_boot())
    assert delivered == ["r-0", "r-2", "r-3", "r-4"]
    assert poison_attempts == 1
    assert not spool.has_pending()
    deadletter = data / _DEADLETTER_FILENAME
    info = deadletter.lstat()
    assert stat.S_ISREG(info.st_mode)
    assert stat.S_IMODE(info.st_mode) == 0o600
    raw = deadletter.read_text(encoding="utf-8")
    assert secret not in raw
    assert "KeyError" not in raw
    rows = [json.loads(line) for line in raw.splitlines()]
    assert [row["attempt_id"] for row in rows] == ["r-1"]
    assert set(rows[0]) <= _ALLOWED_SPOOL_KEYS
    assert any(
        name == "tts.usage_report"
        and kw.get("outcome") == "dead_lettered"
        and kw.get("error_type") == "KeyError"
        for name, kw in events
    )
    assert all(secret not in repr(kw) for _name, kw in events)

    replayed: list[str] = []

    async def restart() -> None:
        drain = TTSUsageSpoolDrain(
            TTSUsageSpool(data), lambda r: replayed.append(r.attempt_id)
        )
        spool.append(_report("r-5"))
        drain.start()
        await drain.drain(timeout_s=3.0)

    asyncio.run(restart())
    assert replayed == ["r-5"]
    assert [
        json.loads(line)["attempt_id"] for line in deadletter.read_text().splitlines()
    ] == ["r-1"]


def test_retryable_failure_dead_letters_only_after_max_attempts(tmp_path: Path) -> None:
    data = tmp_path / "max-attempts"
    spool = TTSUsageSpool(data)
    for attempt_id in ("r-0", "poison", "flaky", "r-3"):
        spool.append(_report(attempt_id))
    attempts: dict[str, int] = {}
    delivered: list[str] = []

    def deliver(report: TTSUsageReport) -> None:
        attempts[report.attempt_id] = attempts.get(report.attempt_id, 0) + 1
        if report.attempt_id == "poison":
            raise RuntimeError("database is locked")
        if report.attempt_id == "flaky" and attempts["flaky"] < 3:
            raise RuntimeError("database is locked")
        delivered.append(report.attempt_id)

    async def scenario() -> None:
        drain = TTSUsageSpoolDrain(
            spool, deliver, retry_base_s=0.001, retry_max_s=0.005
        )
        await drain.drain(timeout_s=3.0)

    asyncio.run(scenario())
    assert delivered == ["r-0", "flaky", "r-3"]
    assert attempts["poison"] == usage_spool.DEFAULT_MAX_DELIVERY_ATTEMPTS == 10
    assert attempts["flaky"] == 3
    assert not spool.has_pending()
    rows = (data / _DEADLETTER_FILENAME).read_text(encoding="utf-8").splitlines()
    assert [json.loads(line)["attempt_id"] for line in rows] == ["poison"]


def test_dead_letter_write_failure_keeps_the_receipt_in_the_spool(
    tmp_path: Path,
) -> None:
    data = tmp_path / "deadletter-fails"
    spool = TTSUsageSpool(data)
    for attempt_id in ("r-0", "r-1", "r-2"):
        spool.append(_report(attempt_id))
    (data / _DEADLETTER_FILENAME).mkdir()
    delivered: list[str] = []

    def deliver(report: TTSUsageReport) -> None:
        if report.attempt_id == "r-1":
            raise KeyError("missing account")
        delivered.append(report.attempt_id)

    async def scenario() -> None:
        drain = TTSUsageSpoolDrain(spool, deliver, retry_base_s=0.01, retry_max_s=0.05)
        await drain.drain(timeout_s=0.3)

    asyncio.run(scenario())
    assert delivered == ["r-0"]
    assert [r.attempt_id for r in spool.read_pending()] == ["r-1", "r-2"]


def _held_in_process(spool: TTSUsageSpool, hold_s: float) -> Callable[[], object]:
    locked = threading.Event()

    def hold() -> None:
        with spool._lock(create=True):
            locked.set()
            time.sleep(hold_s)

    thread = threading.Thread(target=hold)
    thread.start()
    assert locked.wait(5.0)
    return lambda: thread.join(timeout=5.0)


def _held_by_other_process(spool: TTSUsageSpool, hold_s: float) -> Callable[[], object]:
    spool.data_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
    holder = subprocess.Popen(
        [
            sys.executable,
            "-c",
            (
                "import fcntl, os, sys, time; "
                f"fd = os.open({str(spool.lock_path)!r}, os.O_CREAT | os.O_RDWR, 0o600); "
                "fcntl.flock(fd, fcntl.LOCK_EX); "
                "sys.stdout.write('LOCKED\\n'); sys.stdout.flush(); "
                f"time.sleep({hold_s}); fcntl.flock(fd, fcntl.LOCK_UN)"
            ),
        ],
        stdout=subprocess.PIPE,
        text=True,
    )
    assert holder.stdout is not None
    assert holder.stdout.readline().strip() == "LOCKED"
    return lambda: holder.wait(timeout=5.0)


@pytest.mark.parametrize("holder", ["thread", "process"])
def test_enqueue_never_blocks_the_event_loop_while_the_spool_lock_is_held(
    holder: str,
    tmp_path: Path,
) -> None:
    spool = TTSUsageSpool(tmp_path / f"loop-{holder}")
    delivered: list[str] = []
    hold_s = 0.3

    async def scenario() -> float:
        drain = TTSUsageSpoolDrain(
            spool, lambda r: delivered.append(r.attempt_id), retry_base_s=0.01
        )
        loop = asyncio.get_running_loop()
        fired: asyncio.Future[float] = loop.create_future()
        hold = _held_in_process if holder == "thread" else _held_by_other_process
        join = await asyncio.to_thread(hold, spool, hold_s)
        started = time.monotonic()
        loop.call_later(0.01, lambda: fired.set_result(time.monotonic()))
        drain.enqueue(_report("q-1"))
        drain.enqueue(_report("q-2"))
        lateness = await fired - started
        drain.enqueue(_report("q-3"))
        await asyncio.to_thread(join)
        await _wait_for_condition(lambda: len(delivered) == 3, timeout_s=3.0)
        await drain.drain(timeout_s=3.0)
        return lateness

    lateness = asyncio.run(scenario())
    assert lateness < 0.1, (
        f"the event loop stalled {lateness * 1000:.0f} ms on a held spool lock"
    )
    assert delivered == ["q-1", "q-2", "q-3"]
    assert not spool.has_pending()


def test_drain_never_fsyncs_on_the_event_loop_thread(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    spool = TTSUsageSpool(tmp_path / "no-loop-fsync")
    for attempt_id in ("r-0", "r-1", "r-2"):
        spool.append(_report(attempt_id))
    entered = threading.Event()
    release = threading.Event()
    delivered: list[str] = []

    def deliver(report: TTSUsageReport) -> None:
        if report.attempt_id == "r-1":
            entered.set()
            release.wait(timeout=10.0)
        delivered.append(report.attempt_id)

    fsync_threads: list[int] = []
    real_fsync = os.fsync

    def spy_fsync(fd: int) -> None:
        fsync_threads.append(threading.get_ident())
        real_fsync(fd)

    monkeypatch.setattr(os, "fsync", spy_fsync)
    loop_thread = threading.get_ident()

    async def scenario() -> None:
        drain = TTSUsageSpoolDrain(spool, deliver, retry_base_s=0.01)
        assert await asyncio.to_thread(entered.wait, 5.0)
        await drain.drain(timeout_s=0.1)
        release.set()

    try:
        asyncio.run(scenario())
    finally:
        release.set()
    assert fsync_threads, "drain flushed nothing"
    assert loop_thread not in fsync_threads
    assert [r.attempt_id for r in spool.read_pending()][-1] == "r-2"
    assert "r-0" not in [r.attempt_id for r in spool.read_pending()]


@pytest.mark.parametrize("error", ["DataVolumeRefused", "RuntimeError", "ValueError"])
def test_worker_startup_survives_a_failing_spool_replay(
    error: str,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    from therapy.dialogue import llm_transport
    from therapy.server.data_marker import DataVolumeRefused
    from therapy.voice.workers import __main__ as worker_main

    errors: dict[str, Exception] = {
        "DataVolumeRefused": DataVolumeRefused("SPOOL-REFUSAL-CANARY"),
        "RuntimeError": RuntimeError("SPOOL-REFUSAL-CANARY"),
        "ValueError": ValueError("SPOOL-REFUSAL-CANARY"),
    }

    def refuse(*_args: object, **_kwargs: object) -> bool:
        raise errors[error]

    async def noop(*_args: object, **_kwargs: object) -> None:
        return None

    monkeypatch.delenv("THERAPY_E2E_WORKER_STALL_FAULT", raising=False)
    monkeypatch.setattr(usage_spool, "start_tts_usage_spool_replay", refuse)
    monkeypatch.setattr(llm_transport, "close_llm_clients", noop)
    monkeypatch.setattr(pipeline, "drain_tts_usage_reports", noop)
    served: list[bool] = []

    class _Service:
        async def run(self) -> None:
            served.append(True)

    with caplog.at_level(logging.WARNING, logger=worker_main.__name__):
        asyncio.run(worker_main._serve_until_terminated(_Service(), 1))  # type: ignore[arg-type]
    assert served == [True]
    assert error in caplog.text
    assert "SPOOL-REFUSAL-CANARY" not in caplog.text


def test_startup_replay_runs_deliveries_on_the_background_workload_pool(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from therapy.observability import telemetry
    from therapy.observability.model import WorkloadClass

    data = tmp_path / "replay-pool"
    TTSUsageSpool(data).append(_report("boot-1"))
    delivered: list[str] = []
    classes: list[WorkloadClass] = []

    async def spy_run_in_thread(
        workload_class: WorkloadClass, func: Callable[[], Any], /
    ) -> Any:
        classes.append(workload_class)
        return await asyncio.to_thread(func)

    monkeypatch.setattr(telemetry, "run_in_thread", spy_run_in_thread)
    monkeypatch.setattr(extensions, "_extensions", ())
    monkeypatch.setattr(
        extensions,
        "_worker_policies",
        (WorkerPolicy(record_tts_usage=lambda r: delivered.append(r.attempt_id)),),
    )

    async def scenario() -> None:
        assert usage_spool.start_tts_usage_spool_replay(data) is True
        for drain in usage_spool.active_loop_drains():
            await drain.drain(5.0)

    asyncio.run(scenario())
    assert delivered == ["boot-1"]
    assert classes
    assert set(classes) == {WorkloadClass.BACKGROUND}
