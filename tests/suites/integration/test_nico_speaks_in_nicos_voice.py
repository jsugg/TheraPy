"""A conversation opened as Nico is spoken in Nico's voice, in every language."""

from __future__ import annotations

import pytest

from therapy.integrations.pipecat.pipeline import tts_settings_for
from therapy.speech.tts import voice_for

pytestmark = pytest.mark.integration

NICO_VOICES = {"en": "am_michael", "es": "em_alex", "pt": "pm_alex"}


@pytest.mark.parametrize(("language", "voice"), sorted(NICO_VOICES.items()))
def test_nico_is_voiced_as_nico(
    language: str, voice: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv(f"THERAPY_VOICE_{language.upper()}", raising=False)

    assert voice_for(language, "nico") == voice
    assert getattr(tts_settings_for(language, "nico").delta, "voice", None) == voice
