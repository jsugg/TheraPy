"""Process and wake controls for the archive quality observer."""

from __future__ import annotations

import json
import os
import sqlite3
import subprocess
import sys
from collections.abc import Callable
from contextlib import closing, suppress
from pathlib import Path
from threading import Event
from typing import Any

import pytest

from tests.utils.broad_log import capture_broad_log
from therapy.database import database_path
from therapy.memory import MemoryStore
from therapy.observability import audio_quality as monitor

_PCM = b"\x90\x01" * 320 + b"\x00\x00" * 160 + b"\x90\x01" * 320
_EVENT = "voice.archive_audio_quality"


def _run(code: str, root: Path, *args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, "-c", code, str(root), _PCM.hex(), *args],
        capture_output=True,
        text=True,
        check=False,
        timeout=12,
    )


def _events(text: str) -> list[dict[str, Any]]:
    return [json.loads(line) for line in text.splitlines() if _EVENT in line]


def _analyzed(data_dir: Path) -> int:
    with closing(sqlite3.connect(database_path(data_dir))) as connection:
        row = connection.execute(
            "SELECT analyzed FROM archived_audio_quality_totals WHERE id = 1"
        ).fetchone()
    return int(row[0])


def test_archive_server_has_zero_sqlite_connections_during_five_idle_seconds(
    data_dir: Path,
) -> None:
    result = _run(
        """
import json
import sqlite3
import sys
import threading
import time
from contextlib import nullcontext
from pathlib import Path

from therapy.memory import MemoryStore
from therapy.observability import audio_quality as monitor

root = Path(sys.argv[1])
calls, first = [], threading.Event()
real_connect = sqlite3.connect
def connect(*args, **kwargs):
    connection = real_connect(*args, **kwargs)
    if threading.current_thread().name == "archive-audio-quality":
        calls.append(time.monotonic())
        first.set()
    return connection
sqlite3.connect = connect
store = MemoryStore(root)
serve = getattr(monitor, "serve_audio_archives", lambda _: nullcontext())
with serve(root):
    assert first.wait(3), "The observer did not do its startup scan"
    time.sleep(.1)
    start = len(calls)
    time.sleep(5)
    delta = len(calls) - start
if hasattr(monitor, "serve_audio_archives"):
    assert not any(t.name == "archive-audio-quality" for t in threading.enumerate()), (
        "The archive observer outlived the server scope"
    )
print(json.dumps(delta))
""",
        data_dir,
    )
    assert result.returncode == 0, result.stderr
    assert json.loads(result.stdout) == 0


def test_a_store_only_process_forks_a_child_without_starting_an_observer(
    data_dir: Path,
) -> None:
    result = _run(
        """
import json
import os
import sqlite3
import sys
import threading
from pathlib import Path

from therapy.memory import MemoryStore

root = Path(sys.argv[1])
observer = threading.Event()
real_connect = sqlite3.connect
def connect(*args, **kwargs):
    if threading.current_thread().name == "archive-audio-quality":
        observer.set()
    return real_connect(*args, **kwargs)
sqlite3.connect = connect
store = MemoryStore(root)
sid = store.create_session()
started = observer.wait(.5)
pid = os.fork()
if pid == 0:
    child = MemoryStore(root)
    os._exit(0 if child.has_session(sid) else 1)
_, status = os.waitpid(pid, 0)
print(json.dumps({"observer_started": started, "child_exit": os.waitstatus_to_exitcode(status)}))
""",
        data_dir,
    )
    assert result.returncode == 0, result.stderr
    assert json.loads(result.stdout) == {"observer_started": False, "child_exit": 0}


def test_archive_written_while_server_is_down_is_analyzed_once_at_startup(
    data_dir: Path,
    wait_until: Callable[..., None],
) -> None:
    result = _run(_WRITER, data_dir)
    assert result.returncode == 0, result.stderr
    assert json.loads(result.stdout)["unavailable"] == 1
    path = database_path(data_dir)
    with closing(sqlite3.connect(path)) as connection:
        assert connection.execute(
            "SELECT state FROM archived_audio_quality"
        ).fetchall() == [
            ("pending",),
        ]

    with capture_broad_log() as logs, monitor.serve_audio_archives(data_dir):
        wait_until(lambda: bool(_events(logs.getvalue())))
        (event,) = _events(logs.getvalue())
        assert event["silence_count"] == 1
        wait_until(lambda: _analyzed(data_dir) == 1)
    with closing(sqlite3.connect(path)) as connection:
        assert connection.execute(
            "SELECT state FROM archived_audio_quality"
        ).fetchall() == [
            ("analyzed",),
        ]


_WRITER = """
import json
import sys
from pathlib import Path
from therapy.memory import MemoryStore
from therapy.observability.audio_quality import wake_failures

store = MemoryStore(Path(sys.argv[1]))
sid = sys.argv[3] if len(sys.argv) > 3 else store.create_session()
store.add_turn(sid, "user", "voice", "en", "saved by a writer process", audio=bytes.fromhex(sys.argv[2]))
print(json.dumps(wake_failures()))
"""


def test_another_process_wakes_the_running_archive_server(
    data_dir: Path,
    wait_until: Callable[..., None],
) -> None:
    with capture_broad_log() as logs, monitor.serve_audio_archives(data_dir):
        result = _run(_WRITER, data_dir)
        assert result.returncode == 0, result.stderr
        assert not any(json.loads(result.stdout).values())
        wait_until(lambda: bool(_events(logs.getvalue())))
        (event,) = _events(logs.getvalue())
    assert event["silence_count"] == 1


def test_a_full_cross_process_wake_pipe_preserves_the_saved_turn(
    data_dir: Path,
    wait_until: Callable[..., None],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    real = monitor._publish_measurement  # pyright: ignore[reportPrivateUsage]
    entered, release = Event(), Event()
    store = MemoryStore(data_dir)
    session = store.create_session()

    def held(*args: object) -> None:
        if not entered.is_set():
            entered.set()
            assert release.wait(8)
        real(*args)  # pyright: ignore[reportArgumentType]

    monkeypatch.setattr(monitor, "_publish_measurement", held)
    with capture_broad_log() as logs, monitor.serve_audio_archives(data_dir) as serving:
        store.add_turn(session, "user", "voice", "en", "held", audio=_PCM)
        try:
            assert entered.wait(3)
            fd = os.open(serving.wake_path, os.O_WRONLY | os.O_NONBLOCK)
            try:
                with suppress(BlockingIOError):
                    for _ in range(1 << 16):
                        os.write(fd, b"R")
            finally:
                os.close(fd)
            result = subprocess.run(
                [sys.executable, "-c", _WRITER, str(data_dir), _PCM.hex(), session],
                capture_output=True,
                text=True,
                check=False,
                timeout=5,
            )
            assert result.returncode == 0, result.stderr
            assert json.loads(result.stdout)["full"] == 1
        finally:
            release.set()
        wait_until(lambda: _analyzed(data_dir) == 2)
    assert [event["silence_count"] for event in _events(logs.getvalue())] == [1, 1]


def test_fork_waits_for_the_active_observer_to_close_its_sqlite_handle(
    data_dir: Path,
) -> None:
    result = _run(
        """
import os
import sqlite3
import sys
import threading
import time
from contextlib import closing, nullcontext
from pathlib import Path

from therapy.database import database_path
from therapy.memory import MemoryStore
from therapy.observability import audio_quality as monitor
from therapy.write_fence import FencedConnection

root = Path(sys.argv[1])
entered, release, closed = (threading.Event() for _ in range(3))
real_connect = sqlite3.connect

class Witness(FencedConnection):
    def close(self):
        super().close()
        closed.set()

def connect(*args, **kwargs):
    if threading.current_thread().name != "archive-audio-quality" or entered.is_set():
        return real_connect(*args, **kwargs)
    kwargs["factory"] = Witness
    connection = real_connect(*args, **kwargs)
    entered.set()
    assert release.wait(3)
    return connection

sqlite3.connect = connect
store = MemoryStore(root)
serve = getattr(monitor, "serve_audio_archives", lambda _: nullcontext())
with serve(root) as serving:
    assert entered.wait(3), "Observer never entered SQLite"
    fd = None if serving is None else serving._reader
    def release_connect():
        time.sleep(.2)
        release.set()
    threading.Thread(target=release_connect, daemon=True).start()
    pid = os.fork()
    if pid == 0:
        if not closed.is_set():
            os._exit(20)
        if fd is not None:
            try:
                os.fstat(fd)
            except OSError:
                pass
            else:
                os._exit(21)
        with closing(sqlite3.connect(database_path(root))) as connection:
            assert connection.execute("SELECT 1").fetchone() == (1,)
        os._exit(0)
    _, status = os.waitpid(pid, 0)
    print(os.waitstatus_to_exitcode(status))
""",
        data_dir,
    )
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == "0"
