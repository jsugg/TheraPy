"""Deterministic contracts for event-driven server-log observation."""

from __future__ import annotations

import json
import tempfile
from pathlib import Path

from tests.utils.server_events import ServerEventCursor

_EVENT_TIMEOUT_SECONDS = 5.0


def _append(path: Path, payload: bytes) -> None:
    """Append and flush one test-controlled byte fragment."""
    with path.open("ab", buffering=0) as stream:
        stream.write(payload)


def test_cursor_finds_a_complete_record_written_before_watcher_readiness(
    tmp_path: Path,
) -> None:
    """Registration closes the scan-to-watch lost-wakeup window."""
    log_path = tmp_path / "server.log"
    log_path.touch()
    cursor = ServerEventCursor(log_path)
    expected = {"event.name": "voice.decode_started", "turn_id": "turn-1"}
    _append(log_path, json.dumps(expected).encode() + b"\n")

    with cursor:
        observed = cursor.wait_for(
            lambda record: record.get("event.name") == "voice.decode_started",
            timeout=_EVENT_TIMEOUT_SECONDS,
        )

    assert observed.record == expected
    assert observed.ordinal == 0


def test_cursor_matches_all_attempt_identity_fields(tmp_path: Path) -> None:
    """A later decode cannot satisfy the first decode's completion wait."""
    log_path = tmp_path / "server.log"
    log_path.touch()
    wrong_attempt = {
        "event.name": "voice.recording_heard_out",
        "operation": "recogniser",
        "span_id": "later-span",
        "turn_id": "turn-1",
    }
    expected = {
        "event.name": "voice.recording_heard_out",
        "operation": "recogniser",
        "span_id": "first-span",
        "turn_id": "turn-1",
    }

    with ServerEventCursor(log_path) as cursor:
        _append(log_path, json.dumps(wrong_attempt).encode() + b"\n")
        _append(log_path, json.dumps(expected).encode() + b"\n")
        observed = cursor.wait_for_fields(
            expected,
            timeout=_EVENT_TIMEOUT_SECONDS,
        )

    assert observed.record == expected
    assert observed.ordinal == 1


def test_cursor_waits_for_a_complete_post_readiness_record_without_polling(
    tmp_path: Path,
) -> None:
    """A partial line stays invisible until its newline-terminated remainder."""
    log_path = tmp_path / "server.log"
    log_path.touch()

    with ServerEventCursor(log_path) as cursor:
        _append(
            log_path,
            b'{"event.name":"scan_witness"}\n'
            b'{"event.name":"voice.control_plane",',
        )
        witness = cursor.wait_for(
            lambda record: record.get("event.name") == "scan_witness",
            timeout=_EVENT_TIMEOUT_SECONDS,
        )
        assert witness.record == {"event.name": "scan_witness"}

        _append(log_path, b'"pc_id":"peer-1"}\n')
        observed = cursor.wait_for(
            lambda record: record.get("pc_id") == "peer-1",
            timeout=_EVENT_TIMEOUT_SECONDS,
        )
        snapshot = cursor.snapshot()

    assert observed.record == {
        "event.name": "voice.control_plane",
        "pc_id": "peer-1",
    }
    assert witness.ordinal == 0
    assert observed.ordinal == 1
    assert snapshot == (witness, observed)


def test_cursor_observes_a_flushed_record_while_its_writer_stays_open(
    repo_root: Path,
) -> None:
    """Observe records from the server's process-lifetime log handle."""
    expected_first = {
        "event.name": "voice.control_plane",
        "pc_id": "peer-open-writer-1",
    }
    expected_second = {
        "event.name": "voice.control_plane",
        "pc_id": "peer-open-writer-2",
    }
    scratch_root = repo_root / ".e2e-tmp"
    scratch_root.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(
        prefix="cursor-open-writer-",
        dir=scratch_root,
    ) as directory:
        log_path = Path(directory) / "server.log"
        log_path.touch()
        observed_first = None
        observed_second = None
        with log_path.open("ab", buffering=0) as writer:
            with ServerEventCursor(log_path) as cursor:
                writer.write(json.dumps(expected_first).encode() + b"\n")
                try:
                    observed_first = cursor.wait_for(
                        lambda record: record.get("pc_id") == "peer-open-writer-1",
                        timeout=_EVENT_TIMEOUT_SECONDS,
                    )
                except TimeoutError:
                    pass

                writer.write(json.dumps(expected_second).encode() + b"\n")
                try:
                    observed_second = cursor.wait_for(
                        lambda record: record.get("pc_id") == "peer-open-writer-2",
                        timeout=_EVENT_TIMEOUT_SECONDS,
                    )
                except TimeoutError:
                    pass

    assert observed_first is not None, (
        "the cursor missed the first flushed record while the writer stayed open"
    )
    assert observed_second is not None, (
        "the cursor missed the second flushed record while the writer stayed open"
    )
    assert observed_first.record == expected_first
    assert observed_first.ordinal == 0
    assert observed_second.record == expected_second
    assert observed_second.ordinal == 1
    assert cursor.snapshot() == (observed_first, observed_second)
