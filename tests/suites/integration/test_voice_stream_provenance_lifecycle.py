"""A streamed turn's provenance lives and dies with the turn.

Capture settings, browser details and the mark timeline describe the owner's audio, so
they go when the conversation or all data is deleted, and travel with export and restore.
"""

from __future__ import annotations

import json
from pathlib import Path
from uuid import uuid4

import pytest

from therapy.data import DataSovereignty

pytestmark = pytest.mark.integration

RECORD = json.dumps({"version": 1, "captures": [{"first_sample": 0, "capture": {"kind": "worklet"}}]})


def _streamed(data: DataSovereignty) -> str:
    session = uuid4().hex
    intake = data.store.accept_voice_intake(session, "t-prov", b"\x01\x00" * 1600, 16_000)
    assert data.store.record_stream_provenance(session, "t-prov", intake.sha256, RECORD)
    assert data.store.voice_stream_provenance("t-prov") == RECORD
    return session


def test_deleting_the_conversation_deletes_the_provenance(tmp_path: Path) -> None:
    data = DataSovereignty(tmp_path)
    session = _streamed(data)
    assert data.store.delete_session(session)
    assert data.store.voice_stream_provenance("t-prov") is None
    assert RECORD.encode() not in b"".join(p.read_bytes() for p in tmp_path.rglob("*") if p.is_file() and "voice_stream" in p.parts)


def test_erasing_all_data_deletes_the_provenance(tmp_path: Path) -> None:
    data = DataSovereignty(tmp_path)
    _streamed(data)
    data.delete_all()
    assert data.store.voice_stream_provenance("t-prov") is None


def test_export_and_restore_carry_the_provenance(tmp_path: Path) -> None:
    source = DataSovereignty(tmp_path / "source")
    _streamed(source)
    snapshot = json.loads(source.export_json())
    rows = snapshot["tables"]["voice_intake"]
    assert [row["stream_provenance"] for row in rows] == [RECORD]
    target = DataSovereignty(tmp_path / "target")
    target.restore_snapshot(snapshot)
    assert target.store.voice_stream_provenance("t-prov") == RECORD


def test_a_streams_record_leaves_the_capture_mode_its_recording_was_stored_with(tmp_path: Path) -> None:
    store = DataSovereignty(tmp_path).store
    session = store.create_session()
    intake = store.accept_voice_intake(
        session, "t-both", b"\x01\x00" * 160, 16_000, capture_mode="hands_free",
    )
    assert store.record_stream_provenance(session, "t-both", intake.sha256, RECORD)
    assert not store.record_stream_provenance(session, "t-both", intake.sha256, RECORD)
    kept = json.loads(store.voice_stream_provenance("t-both") or "null")
    assert kept == {**json.loads(RECORD), "capture_mode": "hands_free"}
