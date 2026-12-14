"""A persona's voice is part of its identity, and the turn is spoken in it.

Personas were cosmetic: one Kokoro voice spoke for every one of them, so two
conversations that looked different sounded the same. D-5(a) makes the persona
the conversation's identity — prompt *and* voice — so the voice a turn is
synthesized with has to track the persona, while still switching to the turn's
language. These pin that seam: each persona owns a voice per language, the
selector follows the persona, an operator override still outranks it, and the
default persona keeps the shipped voices so an unchanged install is unchanged.
"""

from __future__ import annotations

import pytest

from therapy.dialogue.persona import DEFAULT_PERSONA, persona_for
from therapy.speech.tts import VOICE_BY_LANGUAGE, voice_for


@pytest.mark.parametrize("legacy_id", ["alder", "rowan"])
def test_retired_persona_ids_resolve_to_nico(legacy_id: str) -> None:
    persona = persona_for(legacy_id)
    assert (persona.id, persona.name) == ("nico", "Nico")


def test_each_persona_owns_a_voice_in_every_language() -> None:
    """Two personas do not share a voice, and the default keeps the shipped one.

    A distinct voice per persona is the audible half of an identity. The es/pt
    Kokoro sets have a single female voice each, so distinctness there is not
    decorative — it is the reason a second persona cannot reuse the first's.
    """
    luna = persona_for("luna")
    nico = persona_for("nico")

    for language in VOICE_BY_LANGUAGE:
        assert luna.voices[language] != nico.voices[language], (
            f"both personas speak {language} in the same voice"
        )

    assert dict(luna.voices) == dict(VOICE_BY_LANGUAGE), (
        "the default persona no longer speaks in the shipped voices"
    )


def test_the_chosen_voice_follows_the_persona() -> None:
    """Selection is a function of the persona, not just the language.

    The same language spoken by two personas resolves to two voices, and no
    persona at all is the default persona — identical to the language-only form
    every existing caller still uses.
    """
    for language in VOICE_BY_LANGUAGE:
        assert voice_for(language, "nico") == persona_for("nico").voices[language]
        assert voice_for(language, "luna") == persona_for("luna").voices[language]
        assert voice_for(language, "nico") != voice_for(language, "luna"), (
            f"{language} sounds the same for both personas"
        )

    assert voice_for("en") == VOICE_BY_LANGUAGE["en"], (
        "the default (no persona) form changed the shipped voice"
    )


def test_an_operator_override_outranks_the_persona(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A deliberate substitution wins over every persona, not one of them.

    The env override is an operator's choice; silently honouring it for one
    persona and ignoring it for another would make the override a lottery.
    """
    monkeypatch.setenv("THERAPY_VOICE_EN", "af_bella")

    assert voice_for("en", "nico") == "af_bella"
    assert voice_for("en", "luna") == "af_bella"


@pytest.mark.parametrize("persona_id", ["nico", " NICO ", "alder", "rowan", " ALDER "])
def test_persona_lookup_resolves_current_and_legacy_ids(persona_id: str) -> None:
    assert persona_for(persona_id).id == "nico"


@pytest.mark.parametrize("persona_id", [None, "", "unknown"])
def test_persona_lookup_falls_back_to_luna(persona_id: str | None) -> None:
    assert persona_for(persona_id) is DEFAULT_PERSONA
