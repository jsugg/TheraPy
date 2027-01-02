"""Every session-state message advertises voice_stream_v2 the same way, or none does."""

from __future__ import annotations

import pytest

from therapy.voice import stream_ingest
from therapy.voice.protocol import session_state_message


def test_every_session_state_names_the_transport(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv(stream_ingest.ENABLED_ENV, raising=False)
    assert session_state_message("", False, [])["capabilities"] == [
        "voice_stream_v2",
        "voice_stream_v2_meta",
        "voice_turn_upload_v1",
        "voice_segment_upload_v1",
    ]
    monkeypatch.setenv(stream_ingest.ENABLED_ENV, "0")
    assert session_state_message("", False, [])["capabilities"] == [
        "voice_turn_upload_v1",
        "voice_segment_upload_v1",
    ]


def test_first_turn_streaming_requires_a_bound_worker_and_enabled_transport(monkeypatch: pytest.MonkeyPatch) -> None:
    for enabled in (True, False):
        monkeypatch.setenv(stream_ingest.ENABLED_ENV, str(int(enabled)))
        for bound in (True, False):
            state = session_state_message("a" * 32, False, [], first_turn_stream=bound)
            assert ("voice_stream_v2_first_turn" in state["capabilities"]) == (enabled and bound)
