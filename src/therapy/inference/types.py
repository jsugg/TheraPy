"""Shared typed results for speech inference."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from therapy.perception.stt import TranscriptQuality


@dataclass(frozen=True, slots=True)
class DecodedUtterance:
    """Text, language, and filtering evidence from one decoded utterance."""

    text: str
    language: str | None
    language_probability: float
    segments: int
    implausible: int
    rejected: bool
    rejected_by: tuple[str, ...] = ()
    peak_no_speech_prob: float = 0.0
    lowest_avg_logprob: float = 0.0
    peak_compression_ratio: float = 0.0
    no_speech_threshold: float = 0.0
    quality: TranscriptQuality = "unknown"
    recognizer: str | None = None
