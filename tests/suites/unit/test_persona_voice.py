import pytest

from therapy.dialogue.persona import DEFAULT_PERSONA, persona_for
from therapy.speech.tts import VOICE_BY_LANGUAGE


def test_each_persona_has_distinct_voices_in_all_supported_languages() -> None:
    luna = persona_for("luna")
    alder = persona_for("alder")

    assert dict(luna.voices) == VOICE_BY_LANGUAGE
    assert set(alder.voices) == set(luna.voices)
    assert all(luna.voices[lang] != alder.voices[lang] for lang in luna.voices)


@pytest.mark.parametrize("persona_id", ["alder", "rowan", " ALDER "])
def test_persona_lookup_resolves_current_and_legacy_ids(persona_id: str) -> None:
    assert persona_for(persona_id).id == "alder"


@pytest.mark.parametrize("persona_id", [None, "", "unknown"])
def test_persona_lookup_falls_back_to_luna(persona_id: str | None) -> None:
    assert persona_for(persona_id) is DEFAULT_PERSONA
