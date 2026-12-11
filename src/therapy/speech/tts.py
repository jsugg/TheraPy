"""TTS configuration: Kokoro voices per persona and language (framework-free).

Kokoro stock voices, deliberately not a self-clone. Each persona owns a voice
per language (see `dialogue/persona.py`), so the same identity is spoken in the
turn's language; the pipeline switches voice+language per turn on the detected
utterance language. An operator override outranks the persona per language.
"""

import os

from therapy.dialogue.persona import DEFAULT_PERSONA, persona_for

# The default persona's voices, kept under the historical name: the voices a
# stock install speaks and the per-language coverage every persona must match.
VOICE_BY_LANGUAGE = dict(DEFAULT_PERSONA.voices)

KOKORO_SAMPLE_RATE = 24_000
VOICE_SPEEDS = (0.85, 1.0, 1.15)


def voice_for(language: str, persona: str | None = None) -> str:
    """Voice id for a language, in the persona's voice, honoring env overrides.

    The override is an operator's deliberate substitution and wins over every
    persona; otherwise the voice is the persona's own for that language, so a
    turn is spoken by the character the conversation was opened as.
    """
    override = os.environ.get(f"THERAPY_VOICE_{language.upper()}")
    return override or persona_for(persona).voices[language]
