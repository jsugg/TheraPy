"""STT configuration and language detection helpers (framework-free).

The actual pipeline service (a faster-whisper subclass with per-utterance
language auto-detection) lives in the Pipecat integration pipeline
(SPEC §5). This module owns the domain knowledge it consumes: which
languages TheraPy speaks and model selection. Text-language detection for
typed turns lives in dialogue/language_choice.py (lingua, word-level).
"""

import os

SUPPORTED_LANGUAGES = ("en", "es", "pt")
DEFAULT_LANGUAGE = "en"


def whisper_model() -> str:
    """Multilingual faster-whisper model name (env-overridable)."""
    return os.environ.get("THERAPY_WHISPER_MODEL", "small")


def clamp_language(code: str | None, fallback: str) -> str:
    """Clamp a detected language code to the supported set."""
    if code:
        base = code.lower().split("-")[0]
        if base in SUPPORTED_LANGUAGES:
            return base
    return fallback


def is_supported(code: str | None) -> bool:
    """Whether a detected language code is one TheraPy speaks."""
    return bool(code) and code.lower().split("-")[0] in SUPPORTED_LANGUAGES


def genuine_foreign_speech(detected: str | None, text: str) -> bool:
    """Plausible decode in an unsupported language = real speech, not noise.

    Hallucinated decodes die in the plausibility filter (their text comes
    back empty); what survives in an unsupported language is the user
    actually speaking it. Present it verbatim with its real tag — anchoring
    the re-decode to a supported language makes whisper silently translate
    (field test: German shown as English, tagged en).
    """
    return bool(text) and bool(detected) and not is_supported(detected)


def plausible_segment(
    no_speech_prob: float,
    avg_logprob: float,
    compression_ratio: float,
    no_speech_threshold: float = 0.6,
) -> bool:
    """Apply Whisper's silence test to a segment.

    A high no-speech score rejects the segment only when confidence is also
    low. The compression ratio remains available to callers for diagnostics.
    Whisper uses it to request another decode.
    """
    return not (no_speech_prob > no_speech_threshold and avg_logprob < -1.2)
