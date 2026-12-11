import pytest

from therapy.dialogue.modality import TEXT, VOICE, ReplyModality


def test_voice_replies_are_default_for_every_input_modality() -> None:
    m = ReplyModality()
    assert m.speak  # voice-first default
    assert m.note_turn(TEXT) is True
    assert m.note_turn(VOICE) is True


def test_override_wins_over_voice_first_default() -> None:
    m = ReplyModality()
    m.note_turn(TEXT)
    assert m.set_override(True) is True
    assert m.note_turn(TEXT) is True  # override sticks across turns
    assert m.set_override(False) is False
    assert m.note_turn(VOICE) is False


def test_clearing_override_returns_to_voice_first_default() -> None:
    m = ReplyModality()
    m.note_turn(TEXT)
    m.set_override(True)
    assert m.set_override(None) is True


def test_rejects_unknown_modality() -> None:
    with pytest.raises(ValueError, match="telepathy"):
        ReplyModality().note_turn("telepathy")
