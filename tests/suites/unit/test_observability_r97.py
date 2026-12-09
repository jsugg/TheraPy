"""Review regressions use controlled process lifecycles and offline recipes."""

from __future__ import annotations

import errno
import io
import json
import shlex
import subprocess
import threading
import time
from collections.abc import Iterator
from pathlib import Path
from typing import cast
from urllib.parse import parse_qs, urlsplit

import pytest

from therapy.observability import stall_dump

_SPAWN = stall_dump.DumperClient._spawn  # pyright: ignore[reportPrivateUsage]


class _Input:
    def fileno(self) -> int:
        return 123

    def close(self) -> None:
        pass


class _Process:
    def __init__(self, pid: int) -> None:
        self.pid = pid
        self.stdin = _Input()
        self.stdout: io.IOBase = io.BytesIO()
        self.returncode: int | None = None

    def poll(self) -> int | None:
        return self.returncode

    def wait(self, timeout: float | None = None) -> int:
        self.returncode = 0
        return 0


class _Rig:
    def __init__(self, monkeypatch: pytest.MonkeyPatch) -> None:
        self.processes: list[_Process] = []
        self.threads: list[threading.Thread] = []
        self.killed: list[int] = []

        def spawn(_client: stall_dump.DumperClient) -> subprocess.Popen[bytes]:
            process = _Process(300 + len(self.processes))
            self.processes.append(process)
            return cast("subprocess.Popen[bytes]", process)

        monkeypatch.setattr(stall_dump.DumperClient, "_spawn", spawn)
        monkeypatch.setattr(stall_dump, "_kill_group", self.killed.append)

        def start(thread: threading.Thread) -> None:
            self.threads.append(thread)

        monkeypatch.setattr(threading.Thread, "start", start)
        self.client = stall_dump.DumperClient(["unused"])

    def pending(self, *, finished: bool = False) -> stall_dump._Pending:  # pyright: ignore[reportPrivateUsage]
        client = self.client
        pending = stall_dump._Pending(client._process, client._records / "1.pid")  # pyright: ignore[reportPrivateUsage]
        client._pending[1] = pending  # pyright: ignore[reportPrivateUsage]
        pending.record.write_text("987")
        Path(f"{pending.record}.allowed").touch()
        client._dispatch(b'{"id":1,"event":"started","spy_pid":987}', client._process)  # pyright: ignore[reportPrivateUsage]
        if finished:
            client._dispatch(b'{"id":1,"event":"done","stdout":"[]"}', client._process)  # pyright: ignore[reportPrivateUsage]
        return pending


@pytest.fixture
def rig(monkeypatch: pytest.MonkeyPatch) -> Iterator[_Rig]:
    value = _Rig(monkeypatch)
    yield value
    value.client.close()


@pytest.mark.parametrize("error", [errno.ENOSPC, errno.EACCES])
def test_permit_failure_cannot_escape_or_dispatch(
    rig: _Rig, monkeypatch: pytest.MonkeyPatch, error: int
) -> None:
    original = Path.touch

    def touch(path: Path, *args: object, **kwargs: object) -> None:
        if path.suffix == ".allowed":
            raise OSError(error, "permit unavailable")
        original(path, *args, **kwargs)  # type: ignore[arg-type]

    def send(_process: object, _request: object) -> bool:
        raise AssertionError("request without permit was dispatched")

    monkeypatch.setattr(Path, "touch", touch)
    monkeypatch.setattr(rig.client, "_send", send)
    result = rig.client.dump(
        654, mode="locked", deadline_ns=time.monotonic_ns() + 10**9
    )
    assert result.error_type == "PermitUnavailable"
    assert result.launched_ns is None
    assert result.completed_ns is not None
    assert not rig.client._pending  # pyright: ignore[reportPrivateUsage]


@pytest.mark.parametrize("route", ["eof", "condemn", "close", "kill", "late_started"])
def test_done_retires_tracer_kill_authority(
    rig: _Rig, monkeypatch: pytest.MonkeyPatch, route: str
) -> None:
    pending = rig.pending(finished=True)

    def recorded(_path: Path) -> int:
        return 987

    monkeypatch.setattr(stall_dump, "_recorded_pid", recorded)
    if route == "eof":
        rig.client._read_responses(rig.client._process)  # pyright: ignore[reportPrivateUsage]
    elif route == "condemn":
        with rig.client._lock:  # pyright: ignore[reportPrivateUsage]
            rig.client._condemn_locked(rig.client._process)  # pyright: ignore[reportPrivateUsage]
    elif route == "close":
        rig.client.close()
    elif route == "kill":
        rig.client._kill(pending)  # pyright: ignore[reportPrivateUsage]
    else:
        pending.kill_requested = True
        rig.client._dispatch(  # pyright: ignore[reportPrivateUsage]
            b'{"id":1,"event":"started","spy_pid":987}', pending.process
        )
    assert 987 not in rig.killed
    assert pending.response == {"id": 1, "event": "done", "stdout": "[]"}


def test_idle_helper_exits_do_not_spawn_without_demand(rig: _Rig) -> None:
    for index in range(4):
        if index:
            rig.client._process = cast("subprocess.Popen[bytes]", _Process(400 + index))  # pyright: ignore[reportPrivateUsage]
        process = rig.client._process  # pyright: ignore[reportPrivateUsage]
        rig.client._read_responses(process)  # pyright: ignore[reportPrivateUsage]
        for job in list(rig.threads):
            rig.threads.remove(job)
            job.run()
        assert rig.client._helper_exited(process)  # pyright: ignore[reportPrivateUsage]
    assert len(rig.processes) == 1
    assert not rig.threads


def test_an_idle_exit_is_replaced_when_a_dump_arrives(
    rig: _Rig, monkeypatch: pytest.MonkeyPatch
) -> None:
    rig.client._read_responses(rig.client._process)  # pyright: ignore[reportPrivateUsage]

    def replaced(done: threading.Event, _deadline: int, _cancel: object) -> bool:
        for job in list(rig.threads):
            rig.threads.remove(job)
            job.run()
        return done.is_set()

    def send(process: subprocess.Popen[bytes], request: object) -> bool:
        request_id = cast("dict[str, object]", request)["id"]
        rig.client._dispatch(  # pyright: ignore[reportPrivateUsage]
            json.dumps({"id": request_id, "event": "done", "stdout": "[]"}).encode(),
            process,
        )
        return True

    monkeypatch.setattr(rig.client, "_await_replacement", replaced)
    monkeypatch.setattr(rig.client, "_send", send)
    assert rig.client.dump(
        654, mode="locked", deadline_ns=time.monotonic_ns() + 10**9
    ).ok
    assert len(rig.processes) == 2


@pytest.mark.parametrize("finished", [False, True])
def test_close_then_eof_wakes_waiters_without_losing_answers(
    rig: _Rig, finished: bool
) -> None:
    pending = rig.pending(finished=finished)
    answer = pending.response
    rig.client.close()
    rig.client._read_responses(pending.process)  # pyright: ignore[reportPrivateUsage]
    assert pending.done.is_set()
    assert pending.response == (
        answer if finished else {"error_type": "DumperUnresponsive"}
    )
    assert not rig.client._pending  # pyright: ignore[reportPrivateUsage]


class _Raw(io.RawIOBase):
    def __init__(self) -> None:
        self.remaining = b'{"id":-1,"stdout":"' + b"x" * 65536 + b'"}\n'
        self.reads = 0

    def readable(self) -> bool:
        return True

    def readinto(self, buffer: object) -> int:
        self.reads += 1
        view = memoryview(cast("bytearray", buffer))
        size = min(len(view), len(self.remaining))
        view[:size] = self.remaining[:size]
        self.remaining = self.remaining[size:]
        return size


def test_large_response_lines_use_buffered_raw_reads(
    rig: _Rig, monkeypatch: pytest.MonkeyPatch
) -> None:
    raw = _Raw()
    process = _Process(400)
    process.stdout = raw

    def popen(_command: object, **_kwargs: object) -> subprocess.Popen[bytes]:
        return cast("subprocess.Popen[bytes]", process)

    def blocking(_fd: int, enabled: bool) -> None:
        assert not enabled

    monkeypatch.setattr(stall_dump.subprocess, "Popen", popen)
    monkeypatch.setattr(stall_dump.os, "set_blocking", blocking)
    spawned = _SPAWN(rig.client)
    rig.client._read_responses(spawned)  # pyright: ignore[reportPrivateUsage]
    assert raw.reads < 16


def _recipe(heading: str) -> str:
    text = Path("docs/observability.md").read_text().split(heading, 1)[1]
    return text.split("```bash\n", 1)[1].split("```", 1)[0]


@pytest.mark.parametrize(
    ("inspect", "guard", "ready"), [(0, 0, 0), (1, 0, 0), (0, 1, 0), (0, 0, 1)]
)
def test_hourly_recipe_propagates_each_check_failure(
    inspect: int, guard: int, ready: int
) -> None:
    recipe = _recipe("Run the read-only guard hourly")
    stubs = f"""docker() {{
if [ "$1" = volume ]; then printf /fake; return {inspect}; fi
return {ready};
}}
sudo() {{ return {guard}; }}
"""
    result = subprocess.run(
        ["bash", "-c", stubs + recipe], check=False, capture_output=True, timeout=5
    )
    assert result.returncode == int(bool(inspect or guard or ready))


@pytest.mark.parametrize("query", ["sum by (job) (up)", 'up{job="A&B"}'])
def test_prometheus_recipe_urlencodes_the_query_without_network(
    query: str, tmp_path: Path
) -> None:
    recipe = _recipe("### Prometheus").replace("<PROMQL>", query).replace("\\\n", "")
    args = shlex.split(recipe)
    args = args[args.index("curl") :]
    result = subprocess.run(
        [
            *args,
            "--unix-socket",
            str(tmp_path / "absent.sock"),
            "--max-time",
            "1",
            "--output",
            "/dev/null",
            "--write-out",
            "%{url_effective}",
        ],
        check=False,
        capture_output=True,
        text=True,
        timeout=5,
    )
    assert result.returncode == 7, (
        result.stderr
    )  # The absent socket forbids any HTTP request.
    assert parse_qs(urlsplit(result.stdout).query) == {"query": [query]}


def test_closing_then_terminal_reply_retires_tracer_before_final_cleanup(
    rig: _Rig, monkeypatch: pytest.MonkeyPatch
) -> None:
    pending = rig.pending()
    rig.processes[0].stdout = io.BytesIO(b'{"id":1,"event":"done","stdout":"[]"}\n')
    terminate = rig.client._terminate  # pyright: ignore[reportPrivateUsage]
    signals_after_reply: list[int] = []

    def terminate_and_drain(helper: subprocess.Popen[bytes], wait_s: float) -> None:
        terminate(helper, wait_s)
        assert pending.done.is_set()
        assert pending.response == {"error_type": "DumperUnresponsive"}
        rig.client._read_responses(helper)  # pyright: ignore[reportPrivateUsage]
        signals_after_reply.append(len(rig.killed))

    with monkeypatch.context() as closing:
        closing.setattr(rig.client, "_terminate", terminate_and_drain)
        rig.client.close()

    assert signals_after_reply
    assert rig.killed[signals_after_reply[0] :] == []
    assert pending.reaped
    assert pending.spy_pid is None
    assert not pending.kill_requested
    assert pending.response == {"error_type": "DumperUnresponsive"}
    assert not rig.client._pending  # pyright: ignore[reportPrivateUsage]
