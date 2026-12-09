"""Coverage witnesses for committed user audio across backlog and restart."""

from __future__ import annotations

import json
import sqlite3
import subprocess
import sys
import time
from collections import Counter
from collections.abc import Callable
from contextlib import closing
from math import isclose
from pathlib import Path
from threading import Event, Thread

import pytest

from tests.utils.broad_log import capture_broad_log
from tests.utils.type_contracts import MetricCall
from therapy import audio_quality
from therapy.database import database_path
from therapy.memory import MemoryStore
from therapy.observability import audio_quality as monitor

_PCM = b"\x90\x01" * 320 + b"\x00\x00" * 160 + b"\x90\x01" * 320
_EVENT = "voice.archive_audio_quality"
_COVERAGE = "therapy_audio_quality_coverage"


def _events(text: str, session: str) -> list[dict[str, object]]:
    return [
        event
        for line in text.splitlines()
        if _EVENT in line and (event := json.loads(line)).get("session_id") == session
    ]


def _measured(calls: list[MetricCall], stage: str, value: int) -> bool:
    return (_COVERAGE, value, {"stage": stage}) in calls


def test_a_full_memory_queue_recovers_every_committed_recording(
    data_dir: Path,
    wait_until: Callable[..., None],
    metric_calls: list[MetricCall],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    entered, release = Event(), Event()
    real = audio_quality.analyze_wav

    def held(
        path: Path, *, max_frames: int | None = None
    ) -> audio_quality.AudioQuality:
        if not entered.is_set():
            entered.set()
            assert release.wait(10)
        return real(path, max_frames=max_frames)

    monkeypatch.setattr(audio_quality, "analyze_wav", held)
    store = MemoryStore(data_dir)
    session = store.create_session()
    with capture_broad_log() as logs, monitor.serve_audio_archives(data_dir) as serving:
        first = store.add_turn(session, "user", "voice", "en", "first", audio=_PCM)
        try:
            assert entered.wait(3)
            turns = [
                first,
                *(
                    store.add_turn(session, "user", "voice", "en", "queued", audio=_PCM)
                    for _ in range(50)
                ),
            ]
            assert serving.pending.maxsize == 32
            assert serving.pending.full()
        finally:
            release.set()
        wait_until(lambda: len(_events(logs.getvalue(), session)) == 51, timeout=12)
        events = _events(logs.getvalue(), session)
        wait_until(lambda: _measured(metric_calls, "analyzed", 51))
    assert {event["stored_turn_id"] for event in events} == set(turns)
    assert all(event["outcome"] == "success" for event in events)
    assert _measured(metric_calls, "committed", 51)
    assert _measured(metric_calls, "failed", 0)


def test_worker_start_failure_with_a_blocked_log_survives_process_restart(
    data_dir: Path,
    wait_until: Callable[..., None],
) -> None:
    child = """
import json
import sys
from _thread import start_new_thread
from pathlib import Path
from threading import Event, Thread

from therapy.memory import MemoryStore
from therapy.observability import audio_quality as monitor

failed, logging, saved = Event(), Event(), Event()

def blocked(*args, **kwargs):
    logging.set()
    Event().wait(15)

def failed_start(self):
    failed.set()
    raise RuntimeError("startup failure")

monitor.emit_event = blocked
Thread.start = failed_start
root = Path(sys.argv[1])
store = MemoryStore(root)
serving = monitor.ArchiveQualityService(root)
sid = store.create_session()
turns = []

def save():
    turns.append(store.add_turn(sid, "user", "voice", "en", "stored", audio=bytes.fromhex(sys.argv[2])))
    saved.set()

start_new_thread(save, ())
assert failed.wait(2), "Thread.start failure was never injected"
assert logging.wait(2), "The failure never reached the blocked handler"
assert saved.wait(2), "The save waited on the blocked handler"
print(json.dumps([sid, turns[0]]), flush=True)
"""
    process = subprocess.run(
        [sys.executable, "-c", child, str(data_dir), _PCM.hex()],
        capture_output=True,
        text=True,
        check=False,
        timeout=6,
    )
    assert process.returncode == 0, process.stderr
    session, turn = json.loads(process.stdout.strip().splitlines()[-1])
    with capture_broad_log() as logs, monitor.serve_audio_archives(data_dir):
        store = MemoryStore(data_dir)
        archive = store.turn_audio_path(session, turn)
        assert archive is not None
        assert archive.read_bytes()[44:] == _PCM
        wait_until(lambda: bool(_events(logs.getvalue(), session)), timeout=6)
        (event,) = _events(logs.getvalue(), session)
    assert event["outcome"] == "success"
    assert event["stored_turn_id"] == turn


def test_a_blocked_success_log_leaves_the_next_archived_turn_readable(
    data_dir: Path,
    wait_until: Callable[..., None],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    store = MemoryStore(data_dir)
    session = store.create_session()
    entered, release = Event(), Event()
    real = monitor.emit_event

    def blocked(*args: object, **kwargs: object) -> None:
        if kwargs.get("session_id") == session and not entered.is_set():
            entered.set()
            assert release.wait(3), "Archive caller waited on logging"
        real(*args, **kwargs)  # pyright: ignore[reportArgumentType]

    monkeypatch.setattr(monitor, "emit_event", blocked)
    with capture_broad_log() as logs, monitor.serve_audio_archives(data_dir):
        store.add_turn(session, "user", "voice", "en", "first", audio=_PCM)
        try:
            assert entered.wait(3)
            second = store.add_turn(
                session, "user", "voice", "en", "second", audio=_PCM
            )
            archive = store.turn_audio_path(session, second)
            assert archive is not None
            assert archive.read_bytes()[44:] == _PCM
        finally:
            release.set()
        wait_until(lambda: len(_events(logs.getvalue(), session)) == 2)
        events = _events(logs.getvalue(), session)
    assert all(event["outcome"] == "success" for event in events)


def test_the_frame_budget_records_a_failure_for_a_committed_turn(
    data_dir: Path,
    wait_until: Callable[..., None],
    metric_calls: list[MetricCall],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(monitor, "_MAX_FRAMES", 16)
    store = MemoryStore(data_dir)
    session = store.create_session()
    with capture_broad_log() as logs, monitor.serve_audio_archives(data_dir):
        turn = store.add_turn(session, "user", "voice", "en", "over budget", audio=_PCM)
        assert store.turn_audio_path(session, turn) is not None
        wait_until(lambda: bool(_events(logs.getvalue(), session)))
        (event,) = _events(logs.getvalue(), session)
        wait_until(lambda: _measured(metric_calls, "failed", 1))
    assert event["outcome"] == "error"
    assert event["error.type"] == "ValueError"
    assert _measured(metric_calls, "committed", 1)
    assert _measured(metric_calls, "analyzed", 0)


def test_grid_steps_keep_confirmed_loss_at_zero(
    data_dir: Path,
    wait_until: Callable[..., None],
    metric_calls: list[MetricCall],
) -> None:
    store = MemoryStore(data_dir)
    session = store.create_session()
    up = (800).to_bytes(2, "little", signed=True)
    down = (-800).to_bytes(2, "little", signed=True)
    pcm = down * 321 + up * 160 + down * 160 + up * 360
    with capture_broad_log() as logs, monitor.serve_audio_archives(data_dir):
        store.add_turn(session, "user", "voice", "en", "grid example", audio=pcm)
        wait_until(lambda: bool(_events(logs.getvalue(), session)))
        (event,) = _events(logs.getvalue(), session)
    assert event["grid_step_count"] == 3
    assert event["silence_count"] == 0
    measured = [(name, value) for name, value, _ in metric_calls]
    assert ("therapy_archive_audio_grid_steps_total", 3) in measured
    assert ("therapy_archive_audio_defects_total", 0) in measured
    assert not any(
        name == "therapy_archive_audio_defects_total"
        and attrs.get("defect") == "splice"
        for name, _, attrs in metric_calls
    )


def test_erasing_pending_audio_keeps_its_anonymous_coverage(
    request: pytest.FixtureRequest,
    data_dir: Path,
    wait_until: Callable[..., None],
    metric_calls: list[MetricCall],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    entered, release = Event(), Event()
    real = audio_quality.analyze_wav

    def held(
        path: Path, *, max_frames: int | None = None
    ) -> audio_quality.AudioQuality:
        entered.set()
        assert release.wait(6)
        return real(path, max_frames=max_frames)

    monkeypatch.setattr(audio_quality, "analyze_wav", held)
    store = MemoryStore(data_dir)
    serving = monitor.ArchiveQualityService(data_dir)
    request.addfinalizer(serving.close)
    session = store.create_session()
    store.add_turn(session, "user", "voice", "en", "first", audio=_PCM)
    try:
        assert entered.wait(3)
        store.add_turn(session, "user", "voice", "en", "second", audio=_PCM)
        assert store.delete_session(session)
    finally:
        release.set()
    wait_until(lambda: _measured(metric_calls, "failed", 2))
    assert _measured(metric_calls, "committed", 2)
    assert _measured(metric_calls, "analyzed", 0)


def test_first_metric_crash_replays_once_and_completed_restart_is_quiet(
    data_dir: Path,
) -> None:
    # The review probe exits the process before recording the first turn metric.
    child = """
import json
import os
import sys
from pathlib import Path
from threading import Event

from tests.utils.broad_log import capture_broad_log
from therapy.database import database_path
from therapy.memory import MemoryStore
from therapy.observability import audio_quality as monitor

mode, directory, pcm = sys.argv[1:]
root = Path(directory)
calls = []
done = Event()
completed_scans = 0
coverage = {}

def record(name, value, attrs=None):
    global completed_scans
    if mode == "crash" and name == "therapy_archive_audio_recordings_total":
        print(json.dumps({"attempted_metric": name, "first_increment": value}), flush=True)
        os._exit(87)
    calls.append((name, value, attrs))
    if name == "therapy_audio_quality_coverage":
        coverage[attrs["stage"]] = value
        if attrs["stage"] == "failed" and coverage == {
            "committed": 1, "analyzed": 1, "failed": 0,
        }:
            completed_scans += 1
            if completed_scans == 1:
                monitor.observe_archived_audio((database_path(root), root))
            elif completed_scans == 2:
                done.set()

monitor.telemetry.record_metric = record
with capture_broad_log() as logs, monitor.serve_audio_archives(root):
    store = MemoryStore(root)
    if mode == "crash":
        store.add_turn(store.create_session(), "user", "voice", "en",
                       "crash test", audio=bytes.fromhex(pcm))
    assert done.wait(5), "The archive did not reach analyzed coverage"
    events = [json.loads(line) for line in logs.getvalue().splitlines()]
    print(json.dumps({"calls": calls, "events": events}), flush=True)
"""

    def run(mode: str) -> subprocess.CompletedProcess[str]:
        return subprocess.run(
            [sys.executable, "-c", child, mode, str(data_dir), _PCM.hex()],
            capture_output=True,
            text=True,
            check=False,
            timeout=8,
        )

    crash = run("crash")
    assert crash.returncode == 87, crash.stderr
    assert json.loads(crash.stdout) == {
        "attempted_metric": "therapy_archive_audio_recordings_total",
        "first_increment": 1,
    }
    (archive,) = list((data_dir / "audio").rglob("*.wav"))
    assert archive.read_bytes()[44:] == _PCM

    resumed = run("resume")
    assert resumed.returncode == 0, resumed.stderr
    first = json.loads(resumed.stdout)
    measurements = [call[:2] for call in first["calls"] if call[0] != _COVERAGE]
    assert measurements == [
        ["therapy_archive_audio_recordings_total", 1],
        ["therapy_archive_audio_seconds_total", 0.05],
        ["therapy_archive_audio_defects_total", 1],
        ["therapy_archive_audio_grid_steps_total", 0],
    ]
    (event,) = [event for event in first["events"] if event["event.name"] == _EVENT]
    assert event["silence_count"] == 1
    analyzed = [
        value
        for name, value, attrs in first["calls"]
        if name == _COVERAGE and attrs["stage"] == "analyzed"
    ]
    assert analyzed[0] == 0
    assert analyzed[-1] == 1

    completed = run("resume")
    assert completed.returncode == 0, completed.stderr
    second = json.loads(completed.stdout)
    assert not [call for call in second["calls"] if call[0] != _COVERAGE]
    assert not [event for event in second["events"] if event["event.name"] == _EVENT]


def _assert_publication_totals(calls: list[MetricCall], count: int) -> None:
    for name, expected in (
        ("therapy_archive_audio_recordings_total", count),
        ("therapy_archive_audio_seconds_total", count * len(_PCM) / (2 * 16_000)),
        ("therapy_archive_audio_defects_total", count),
    ):
        measured = sum(value for metric, value, _ in calls if metric == name)
        assert isclose(measured, expected), (name, measured, expected)


def test_a_half_second_write_lock_does_not_repeat_publication(
    data_dir: Path,
    wait_until: Callable[..., None],
    metric_calls: list[MetricCall],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    store = MemoryStore(data_dir)
    session = store.create_session()
    held = Event()
    real = monitor._publish_measurement  # pyright: ignore[reportPrivateUsage]

    def hold_write_lock() -> None:
        with closing(sqlite3.connect(database_path(data_dir), isolation_level=None)) as db:
            db.execute("BEGIN IMMEDIATE")
            held.set()
            time.sleep(0.5)
            db.execute("COMMIT")

    writer = Thread(target=hold_write_lock, daemon=True)

    def publish(*args: object) -> None:
        real(*args)  # pyright: ignore[reportArgumentType]
        if not held.is_set():
            writer.start()
            assert held.wait(3)

    monkeypatch.setattr(monitor, "_publish_measurement", publish)
    with capture_broad_log() as logs, monitor.serve_audio_archives(data_dir):
        first = store.add_turn(session, "user", "voice", "en", "first", audio=_PCM)
        assert held.wait(3)
        writer.join(timeout=3)
        assert not writer.is_alive()
        second = store.add_turn(session, "user", "voice", "en", "second", audio=_PCM)
        wait_until(lambda: _measured(metric_calls, "analyzed", 2))
    events = _events(logs.getvalue(), session)
    assert [event["stored_turn_id"] for event in events] == [first, second]
    assert [event["silence_count"] for event in events] == [1, 1]
    _assert_publication_totals(metric_calls, 2)


def test_three_writer_processes_publish_each_committed_turn_once(
    data_dir: Path,
    wait_until: Callable[..., None],
    metric_calls: list[MetricCall],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    store = MemoryStore(data_dir)
    session = store.create_session()
    published = data_dir / "first-publication"
    held = data_dir / "slow-writer-holds-lock"
    real = monitor._publish_measurement  # pyright: ignore[reportPrivateUsage]

    def publish(*args: object) -> None:
        real(*args)  # pyright: ignore[reportArgumentType]
        if not published.exists():
            published.touch()
            wait_until(held.exists, timeout=10)

    monkeypatch.setattr(monitor, "_publish_measurement", publish)
    child = """
import json
import sys
import time
from pathlib import Path

from therapy.memory import MemoryStore
from therapy.memory import store as storage

root, session, pcm, index = sys.argv[1:]
data = Path(root)
store = MemoryStore(data)
if index == "0":
    # Pause one real archive save inside its write transaction after the
    # observer publishes a turn. This makes contention deterministic.
    original = storage._write_wav

    def slow_wav(*args):
        storage._write_wav = original
        (data / "slow-writer-holds-lock").touch()
        time.sleep(0.5)
        original(*args)

    deadline = time.monotonic() + 10
    while not (data / "first-publication").exists():
        assert time.monotonic() < deadline
        time.sleep(0.01)
    storage._write_wav = slow_wav

turns = [
    store.add_turn(session, "user", "voice", "en", f"{index}-{i}", audio=bytes.fromhex(pcm))
    for i in range(60)
]
print(json.dumps(turns))
"""
    processes: list[subprocess.Popen[str]] = []
    turns: list[int] = []
    with capture_broad_log() as logs, monitor.serve_audio_archives(data_dir):
        try:
            for index in range(3):
                processes.append(
                    subprocess.Popen(
                        [sys.executable, "-c", child, str(data_dir), session, _PCM.hex(), str(index)],
                        stdout=subprocess.PIPE,
                        stderr=subprocess.PIPE,
                        text=True,
                    )
                )
            for process in processes:
                output, errors = process.communicate(timeout=35)
                assert process.returncode == 0, errors
                turns.extend(json.loads(output))
            assert len(set(turns)) == 180
            wait_until(lambda: _measured(metric_calls, "analyzed", 180), timeout=15)
        finally:
            for process in processes:
                if process.poll() is None:
                    process.kill()
                process.communicate(timeout=5)

    events = _events(logs.getvalue(), session)
    assert Counter(event["stored_turn_id"] for event in events) == Counter(turns)
    assert all(event["silence_count"] == 1 for event in events)
    _assert_publication_totals(metric_calls, 180)
