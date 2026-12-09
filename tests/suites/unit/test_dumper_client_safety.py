"""Dumper transport races use controlled streams, never a live tracer."""

from __future__ import annotations

import io
import json
import subprocess
import threading
import time
from collections.abc import Iterator
from pathlib import Path
from typing import cast

import pytest

from therapy.observability import stall_dump


class _Input:
    def fileno(self) -> int:
        return 123

    def write(self, _value: bytes) -> int:
        raise AssertionError("buffered write can block past the deadline")

    def flush(self) -> None:
        raise AssertionError("buffered flush can block past the deadline")

    def close(self) -> None:
        pass


class _Process:
    pid = 321

    def __init__(self, output: bytes = b"") -> None:
        self.stdin = _Input()
        self.stdout = io.BytesIO(output)
        self.returncode: int | None = None

    def poll(self) -> int | None:
        return self.returncode

    def wait(self, timeout: float | None = None) -> int:
        self.returncode = 0
        return 0


def _process(output: bytes = b"") -> subprocess.Popen[bytes]:
    return cast("subprocess.Popen[bytes]", _Process(output))


@pytest.fixture
def client(monkeypatch: pytest.MonkeyPatch) -> Iterator[stall_dump.DumperClient]:
    def spawn(_self: stall_dump.DumperClient) -> subprocess.Popen[bytes]:
        return _process()

    def kill(_pid: int) -> None:
        pass

    monkeypatch.setattr(stall_dump.DumperClient, "_spawn", spawn)
    monkeypatch.setattr(stall_dump, "_kill_group", kill)

    def condemn(
        _self: stall_dump.DumperClient, _process: subprocess.Popen[bytes]
    ) -> None:
        pass

    monkeypatch.setattr(stall_dump.DumperClient, "_condemn_locked", condemn)
    dumper = stall_dump.DumperClient(["unused"])
    yield dumper
    dumper.close()


def test_a_full_pipe_cannot_make_a_buffered_write(
    client: stall_dump.DumperClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    ticks = iter([0, 0, 0, 2_000_000_000])
    monkeypatch.setattr(stall_dump, "_now", lambda: next(ticks, 2_000_000_000))

    writes: list[int] = []

    def full(fd: int, _data: object) -> int:
        writes.append(fd)
        raise BlockingIOError

    def wait(
        _read: object, _write: object, _errors: object, _timeout: float
    ) -> tuple[list[object], list[object], list[object]]:
        return [], [], []

    monkeypatch.setattr(stall_dump.os, "write", full)
    monkeypatch.setattr(stall_dump.select, "select", wait)
    assert not client._send(  # pyright: ignore[reportPrivateUsage]
        _process(), {"deadline_ns": 1_000_000_000}
    )
    assert writes == [123]


def test_foreign_helper_cannot_complete_a_request(
    client: stall_dump.DumperClient,
) -> None:
    pending = stall_dump._Pending(client._process, Path("unused"))  # pyright: ignore[reportPrivateUsage]
    client._pending[1] = pending  # pyright: ignore[reportPrivateUsage]
    foreign = _process(b'{"id":1,"event":"done","stdout":"[]"}\n')
    client._read_responses(foreign)  # pyright: ignore[reportPrivateUsage]
    assert not pending.done.is_set()
    assert pending.response is None


def test_eof_snapshot_cannot_overwrite_a_completed_response(
    client: stall_dump.DumperClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    pending = stall_dump._Pending(client._process, Path("unused"))  # pyright: ignore[reportPrivateUsage]
    client._pending[1] = pending  # pyright: ignore[reportPrivateUsage]
    response = {"id": 1, "event": "done", "stdout": "[]"}

    def reply(_pending: object) -> None:
        client._dispatch(json.dumps(response).encode())  # pyright: ignore[reportPrivateUsage]

    monkeypatch.setattr(client, "_kill", reply)
    client._read_responses(client._process)  # pyright: ignore[reportPrivateUsage]
    assert pending.response == response


def test_a_late_launch_cannot_run_after_its_request_times_out(
    client: stall_dump.DumperClient,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    records: list[Path] = []

    def send(_process: object, request: object) -> bool:
        record = Path(str(cast("dict[str, object]", request)["record"]))
        record.write_text("launching\n")
        records.append(record)
        return True

    def settle(pending: stall_dump._Pending, _until: int) -> None:  # pyright: ignore[reportPrivateUsage]
        pending.kill_requested = True
        pending.done.set()

    def expire(*_args: object) -> str:
        return "expired"

    def no_thread(_self: threading.Thread) -> None:
        pass

    monkeypatch.setattr(client, "_send", send)
    monkeypatch.setattr(client, "_await", expire)
    monkeypatch.setattr(client, "_settle", settle)
    monkeypatch.setattr(threading.Thread, "start", no_thread)
    outcome = client.dump(
        654, mode="locked", deadline_ns=time.monotonic_ns() + 1_000_000_000
    )
    assert outcome.error_type == "TimeoutExpired"
    witness = tmp_path / "tracer-ran"
    executable = tmp_path / "tracer"
    executable.write_text(f"#!/bin/sh\ntouch '{witness}'\n")
    executable.chmod(0o700)
    command = stall_dump._py_spy_command(  # pyright: ignore[reportPrivateUsage]
        str(executable), 654, "locked", str(records[0])
    )
    subprocess.run(command, check=False, timeout=5, capture_output=True)
    assert not witness.exists(), "a late child executed after cancellation"
    assert not client._pending  # pyright: ignore[reportPrivateUsage]


def test_transport_ready_does_not_imply_tracer_ready(
    client: stall_dump.DumperClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    client.tracer_ready = lambda _target, _helper: False

    def send(_process: object, _request: object) -> bool:
        raise AssertionError("unacknowledged helper received a dump")

    monkeypatch.setattr(client, "_send", send)
    outcome = client.dump(
        654, mode="locked", deadline_ns=time.monotonic_ns() + 1_000_000_000
    )
    assert outcome.error_type == "TracerNotDeclared"


def test_eof_condemns_a_helper_that_can_still_launch_a_child(
    client: stall_dump.DumperClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    condemned: list[subprocess.Popen[bytes]] = []
    monkeypatch.setattr(client, "_condemn_locked", condemned.append)
    pending = stall_dump._Pending(client._process, client._records / "1.pid")  # pyright: ignore[reportPrivateUsage]
    client._pending[1] = pending  # pyright: ignore[reportPrivateUsage]
    client._read_responses(client._process)  # pyright: ignore[reportPrivateUsage]
    assert condemned == [client._process]  # pyright: ignore[reportPrivateUsage]


def test_monitor_wires_tracer_readiness_into_the_real_client(
    client: stall_dump.DumperClient,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def factory(_settings: stall_dump.StallDumpSettings) -> stall_dump.DumperClient:
        return client

    def no_thread(_self: threading.Thread) -> None:
        pass

    def emit(_event: stall_dump.StallEvent) -> None:
        pass

    monkeypatch.setattr(threading.Thread, "start", no_thread)
    monitor = stall_dump.StallDumpMonitor(
        stall_dump.StallDumpSettings(heartbeat_dir=tmp_path),
        emit=emit,
        first_beat_s=5.0,
        runner_factory=factory,
    )
    try:
        monitor.start()
        assert client.tracer_ready is not None
        assert not client.tracer_ready(654, client.pid)
    finally:
        monitor.stop()


def test_spawn_makes_the_pipe_unbuffered_and_nonblocking(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    settings: dict[str, object] = {}
    blocking: list[tuple[int, bool]] = []
    process = _process()

    def popen(_command: object, **kwargs: object) -> subprocess.Popen[bytes]:
        settings.update(kwargs)
        return process

    def set_blocking(fd: int, enabled: bool) -> None:
        blocking.append((fd, enabled))

    def no_thread(_self: threading.Thread) -> None:
        pass

    monkeypatch.setattr(stall_dump.subprocess, "Popen", popen)
    monkeypatch.setattr(stall_dump.os, "set_blocking", set_blocking)
    monkeypatch.setattr(threading.Thread, "start", no_thread)
    dumper = object.__new__(stall_dump.DumperClient)
    dumper._command = ["unused"]  # pyright: ignore[reportPrivateUsage]
    assert dumper._spawn() is process  # pyright: ignore[reportPrivateUsage]
    assert settings["bufsize"] == 0
    assert blocking == [(123, False)]


def test_transport_serializes_short_writes_without_buffering(
    client: stall_dump.DumperClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    sent = bytearray()

    def write(_fd: int, data: memoryview) -> int:
        sent.extend(data[:2])
        return min(2, len(data))

    monkeypatch.setattr(stall_dump.os, "write", write)
    request = {"deadline_ns": time.monotonic_ns() + 10**9, "id": 1}
    assert client._send(_process(), request)  # pyright: ignore[reportPrivateUsage]
    assert bytes(sent) == json.dumps(request).encode() + b"\n"


def test_an_authorized_launch_records_its_pid_before_exec(tmp_path: Path) -> None:
    record = tmp_path / "launch.pid"
    Path(f"{record}.allowed").touch()
    witness = tmp_path / "ran"
    executable = tmp_path / "tracer"
    executable.write_text(f"#!/bin/sh\ncat '{record}' > '{witness}'\n")
    executable.chmod(0o700)
    command = stall_dump._py_spy_command(str(executable), 654, "locked", str(record))  # pyright: ignore[reportPrivateUsage]
    subprocess.run(command, check=True, timeout=5, capture_output=True)
    assert int(witness.read_text()) > 1
