"""Legacy provider frames must not replay as speech or conversation history."""

from pathlib import Path

import pytest

from tests.utils.type_contracts import HttpTestClient
from therapy.dialogue.dispatch import unavailable_reply
from therapy.memory import MemoryStore

_PRIVATE = "antml:thinking_mode>\nprivatefixture\n</thinking_mode>\n\n"
_AUDIO = b"\x00\x00\x11\x00" * 800


@pytest.mark.parametrize(("language", "raw", "expected"), [
    ("es", "antml:answer\nHola.", "Hola."),
    ("en", _PRIVATE + "Welcome.", "Welcome."),
    ("pt", "antml:thinking_mode>\nprivatefixture", unavailable_reply("pt")),
])
def test_reopening_never_replays_framing(
    data_dir: Path, client: HttpTestClient, language: str, raw: str, expected: str,
) -> None:
    store = MemoryStore(data_dir)
    session = store.create_session()
    url = f"/api/sessions/{session}"
    cursor = client.get(url).json()["cursor"]
    answer = store.add_turn(session, "assistant", "voice", language, raw, audio=_AUDIO)
    for page in (url, f"{url}?after={cursor}"):
        reply = client.get(page).json()["turns"][0]
        assert reply["id"] == answer
        assert reply["text"] == expected
        assert not reply["has_audio"]
        assert reply["peaks"] is None
        assert "audio_duration_ms" not in reply
    assert store.session_transcript(session, limit=1)[0]["text"] == expected
    assert client.get("/api/sessions").json()["sessions"][0]["preview"] == expected
    assert store.session_turns(session)[0]["text"] == expected
    assert store.session_turns_with_causal_fields(session)[0]["text"] == expected
    assert store.session_turns_with_emotion_anchors(session, ())[0][0]["text"] == expected
    question = store.add_turn(session, "user", "text", language, "Next")
    assert store.resolved_http_history(session, question) == [{"role": "assistant", "text": expected}]


def test_legacy_recording_and_snippet_cannot_bypass_clean_transcript(
    data_dir: Path, client: HttpTestClient,
) -> None:
    store = MemoryStore(data_dir)
    session = store.create_session()
    turn = store.add_turn(session, "assistant", "voice", "en", _PRIVATE + "Welcome.", audio=_AUDIO)
    assert client.get(f"/api/sessions/{session}/turns/{turn}/audio").status_code == 404
    assert store.turn_audio_metadata(session, turn) == (None, None)
    assert not client.get("/api/sessions?q=privatefixture").json()["sessions"]
    assert "privatefixture" not in client.get("/api/sessions?q=Welcome").text


@pytest.mark.parametrize(("role", "text"), [
    ("user", _PRIVATE + "A literal example."),
    ("assistant", "You wrote antml:answer in your example."),
])
def test_user_input_and_ordinary_assistant_mentions_are_unchanged(
    data_dir: Path, client: HttpTestClient, role: str, text: str,
) -> None:
    store = MemoryStore(data_dir)
    session = store.create_session()
    turn = store.add_turn(session, role, "voice", "en", text, audio=_AUDIO)
    reply = client.get(f"/api/sessions/{session}").json()["turns"][0]
    assert reply["text"] == text
    assert reply["has_audio"]
    assert client.get(f"/api/sessions/{session}/turns/{turn}/audio").status_code == 200
    assert client.get("/api/sessions?q=example").json()["sessions"][0]["snippet"]["role"] == role
