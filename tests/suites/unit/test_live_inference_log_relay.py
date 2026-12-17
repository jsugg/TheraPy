"""A live inference capture receives host log records before the turn ends."""

from __future__ import annotations

import fcntl
import json
import os
import resource
import selectors
import subprocess
import sys
import time
from collections.abc import Generator
from contextlib import contextmanager
from pathlib import Path
from typing import IO, Any

import pytest

pytestmark = pytest.mark.unit
_SCRIPT = Path(__file__).resolve().parents[3] / "tests/scripts/relay_inference_log.py"
_DISPATCH = {
    "event.name": "inference.dispatch",
    "operation": "transcribe",
    "service.instance.id": "same-incarnation",
    "session_id": "A",
    "unit": 0,
}


def _line(row: dict[str, Any]) -> bytes:
    return json.dumps(row).encode() + b"\n"


def _receive(stream: IO[bytes], kind: str) -> dict[str, Any]:
    deadline = time.monotonic() + 5
    with selectors.DefaultSelector() as selector:
        selector.register(stream, selectors.EVENT_READ)
        while time.monotonic() < deadline:
            assert selector.select(timeout=max(0.0, deadline - time.monotonic())), (
                f"live relay never delivered {kind} before the observation closed"
            )
            raw = stream.readline()
            assert raw, f"live relay exited before delivering {kind}"
            record = json.loads(raw)
            if record["kind"] == kind:
                return record
    pytest.fail(f"live relay never delivered {kind}")


@contextmanager
def _relay(log: Path, stop: Path) -> Generator[subprocess.Popen[bytes], None, None]:
    assert _SCRIPT.is_file(), "persistent host inference log relay command is missing"
    process = subprocess.Popen(
        [
            sys.executable,
            "-u",
            str(_SCRIPT),
            "--log",
            str(log),
            "--stop-file",
            str(stop),
            "--follow-seconds",
            "20",
        ],
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        bufsize=0,
    )
    try:
        assert process.stdout is not None
        ready = _receive(process.stdout, "source_opened")
        assert ready["source"] == str(log.resolve())
        yield process
    finally:
        stop.touch()
        try:
            process.wait(timeout=5)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait(timeout=5)
            pytest.fail("owned relay did not stop after its stop file")
        if process.stdout is not None:
            process.stdout.close()
        if process.stderr is not None:
            process.stderr.close()


def test_live_inference_log_relay_delivers_dispatch_before_terminal_with_writer_open(
    tmp_path: Path,
) -> None:
    log, stop = tmp_path / "server.log", tmp_path / "stop"
    with log.open("wb", buffering=0) as writer, _relay(log, stop) as process:
        assert process.stdout is not None
        sent_at = time.monotonic_ns()
        payload = _line(_DISPATCH)
        writer.write(payload)
        dispatch = _receive(process.stdout, "event")
        assert not writer.closed
        assert log.read_bytes() == payload, (
            "terminal was written before dispatch delivery"
        )
        assert dispatch["record"] == _DISPATCH
        assert dispatch["source_end_byte"] == len(payload)
        assert dispatch["host_received_monotonic_ns"] >= sent_at
        terminal = {
            **_DISPATCH,
            "event.name": "inference.request",
            "outcome": "success",
        }
        writer.write(_line(terminal))
        assert _receive(process.stdout, "event")["record"] == terminal


def test_live_inference_log_relay_waits_for_the_rest_of_a_split_json_record(
    tmp_path: Path,
) -> None:
    log, stop = tmp_path / "server.log", tmp_path / "stop"
    with log.open("wb", buffering=0) as writer, _relay(log, stop) as process:
        assert process.stdout is not None
        payload = _line(_DISPATCH)
        writer.write(payload[:17])
        partial = _receive(process.stdout, "source_progress")
        assert partial["pending_bytes"] == 17
        assert partial["source_end_byte"] == 0
        writer.write(payload[17:])
        event = _receive(process.stdout, "event")
        assert event["record"] == _DISPATCH
        assert event["source_end_byte"] == len(payload)


def test_live_inference_log_relay_keeps_offsets_across_unrelated_and_invalid_lines(
    tmp_path: Path,
) -> None:
    log, stop = tmp_path / "server.log", tmp_path / "stop"
    with log.open("wb", buffering=0) as writer, _relay(log, stop) as process:
        assert process.stdout is not None
        ignored = b"not json\n" + _line({"event.name": "voice.other"})
        writer.write(ignored + _line(_DISPATCH))
        event = _receive(process.stdout, "event")
        assert event["record"] == _DISPATCH
        assert event["source_end_byte"] == len(ignored + _line(_DISPATCH))
        progress = _receive(process.stdout, "source_progress")
        assert progress["ignored_records"] == 1
        assert progress["malformed_records"] == 1


@pytest.mark.parametrize("change", ["replace", "truncate"])
def test_live_inference_log_relay_refuses_a_changed_source(
    tmp_path: Path,
    change: str,
) -> None:
    log, stop = tmp_path / "server.log", tmp_path / "stop"
    log.write_bytes(_line(_DISPATCH))
    with _relay(log, stop) as process:
        assert process.stdout is not None
        _receive(process.stdout, "event")
        if change == "replace":
            replacement = tmp_path / "other.log"
            replacement.write_bytes(_line(_DISPATCH))
            replacement.replace(log)
        else:
            log.write_bytes(b"")
        failure = _receive(process.stdout, "source_error")
        assert failure["error_type"] == "SourceChanged"
        assert process.wait(timeout=5) == 2


def test_receive_reads_from_file_descriptor_above_select_limit() -> None:
    """_receive must use selectors rather than select.select so fds >= 1024 work."""
    soft, _ = resource.getrlimit(resource.RLIMIT_NOFILE)
    if soft != resource.RLIM_INFINITY and soft <= 1024:
        pytest.skip("RLIMIT_NOFILE too low for high-fd test")
    raw_r, write_fd = os.pipe()
    high_r: int | None = None
    reader: IO[bytes] | None = None
    try:
        high_r = fcntl.fcntl(raw_r, fcntl.F_DUPFD_CLOEXEC, 1024)
        os.close(raw_r)
        raw_r = -1
        reader = os.fdopen(high_r, "rb", buffering=0)
        high_r = None
        assert reader.fileno() >= 1024
        expected = {"kind": "source_opened", "source": "server.log"}
        payload = _line({"kind": "source_progress"}) + _line(expected)
        assert os.write(write_fd, payload) == len(payload)
        assert _receive(reader, "source_opened") == expected
    finally:
        if reader is not None:
            reader.close()
        elif high_r is not None:
            os.close(high_r)
        if raw_r >= 0:
            os.close(raw_r)
        os.close(write_fd)
