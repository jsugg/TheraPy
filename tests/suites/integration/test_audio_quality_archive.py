"""Quality telemetry observes the committed user audio archive."""

from __future__ import annotations

import json
from collections.abc import Callable
from importlib.util import find_spec
from pathlib import Path
from threading import Event

import pytest

from tests.utils.broad_log import capture_broad_log
from tests.utils.type_contracts import MetricCall
from therapy.memory import MemoryStore
from therapy.observability.audio_quality import serve_audio_archives

_PCM = b"\x90\x01" * 320 + b"\x00\x00" * 160 + b"\x90\x01" * 320
_EVENT = "voice.archive_audio_quality"


def _session_events(logs: str, sid: str) -> list[dict[str, object]]:
    events = (json.loads(line) for line in logs.splitlines() if _EVENT in line)
    return [event for event in events if event.get("session_id") == sid]


def test_archived_user_audio_emits_one_measurement(
    data_dir: Path,
    wait_until: Callable[..., None],
    metric_calls: list[MetricCall],
) -> None:
    store = MemoryStore(data_dir)
    sid = store.create_session()
    with capture_broad_log() as logs, serve_audio_archives(data_dir):
        turn = store.add_turn_once(
            sid,
            "user",
            "voice",
            "en",
            "stored",
            audio=_PCM,
            client_turn_id="audio-quality",
        )
        replay = store.add_turn_once(
            sid,
            "user",
            "voice",
            "en",
            "stored",
            audio=_PCM,
            client_turn_id="audio-quality",
        )
        assert turn.inserted
        assert not replay.inserted
        assert replay.turn_id == turn.turn_id
        store.add_turn(sid, "assistant", "voice", "en", "reply", audio=_PCM)
        other = store.add_turn(sid, "user", "voice", "en", "other", audio=_PCM)
        wait_until(lambda: len(_session_events(logs.getvalue(), sid)) >= 2)
        events = _session_events(logs.getvalue(), sid)
    assert [event["stored_turn_id"] for event in events] == [turn.turn_id, other]
    assert events[0]["silence_count"] == 1
    assert events[0]["splice_count"] == 0
    assert events[0]["audio_seconds"] == 0.05
    assert events[0]["capture_kind"] == events[0]["browser_family"] == "unknown"
    assert "transcript" not in events[0]
    dimensions = {"capture_kind": "unknown", "browser_family": "unknown"}
    archive_metrics = [
        call for call in metric_calls if call[0].startswith("therapy_archive_audio_")
    ]
    assert (
        archive_metrics
        == [
            ("therapy_archive_audio_recordings_total", 1, dimensions),
            ("therapy_archive_audio_seconds_total", 0.05, dimensions),
            (
                "therapy_archive_audio_defects_total",
                1,
                {**dimensions, "defect": "silence"},
            ),
            ("therapy_archive_audio_grid_steps_total", 0, dimensions),
        ]
        * 2
    )
    assert not any(
        name == "therapy_archive_audio_defects_total"
        and attrs.get("defect") == "splice"
        for name, _, attrs in metric_calls
    )


def test_analyzer_failure_leaves_archived_turn_readable(
    data_dir: Path,
    wait_until: Callable[..., None],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    release = Event()

    def fail(_path: Path, *, max_frames: int) -> None:
        assert release.wait(3), "The archive writer waited for analysis"
        raise RuntimeError("private representation")

    if find_spec("therapy.audio_quality"):
        from therapy import audio_quality

        monkeypatch.setattr(audio_quality, "analyze_wav", fail)

    store = MemoryStore(data_dir)
    sid = store.create_session()
    with capture_broad_log() as logs, serve_audio_archives(data_dir):
        turn = store.add_turn(sid, "user", "voice", "en", "stored", audio=_PCM)
        archive = store.turn_audio_path(sid, turn)
        assert archive is not None
        assert archive.read_bytes()[44:] == _PCM
        release.set()
        wait_until(lambda: bool(_session_events(logs.getvalue(), sid)))
        (event,) = _session_events(logs.getvalue(), sid)
    assert event["outcome"] == "error"
    assert event["error.type"] == "RuntimeError"
    assert "private representation" not in json.dumps(event)
