"""A conversation opened as Alder is spoken in Alder's voice, in every language."""

from __future__ import annotations

import pytest

from therapy.integrations.pipecat.pipeline import tts_settings_for
from therapy.speech.tts import voice_for

pytestmark = pytest.mark.integration

ALDER_VOICES = {"en": "am_michael", "es": "em_alex", "pt": "pm_alex"}


@pytest.mark.parametrize(("language", "voice"), sorted(ALDER_VOICES.items()))
def test_alder_is_voiced_as_alder(
    language: str, voice: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv(f"THERAPY_VOICE_{language.upper()}", raising=False)

    assert voice_for(language, "alder") == voice
    assert getattr(tts_settings_for(language, "alder").delta, "voice", None) == voice
