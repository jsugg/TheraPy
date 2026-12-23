"""STT configuration and language detection helpers (framework-free).

The actual pipeline service (a faster-whisper subclass with per-utterance
language auto-detection) lives in the Pipecat integration pipeline
. This module owns the domain knowledge it consumes: which
languages TheraPy speaks and model selection. Text-language detection for
typed turns lives in dialogue/language_choice.py (lingua, word-level).
"""

import os
import re
import unicodedata
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from statistics import mean
from typing import Literal, Protocol

import numpy as np

SUPPORTED_LANGUAGES = ("en", "es", "pt")
DEFAULT_LANGUAGE = "en"

#: "mixed" has doubtful parts and others that are not; in "low" every part is doubtful.
#: Only the recognisers tell them apart: a turn's words are passed on as "low" for both.
type TranscriptQuality = Literal["high", "mixed", "low", "empty", "unknown"]


def whisper_model() -> str:
    """Multilingual faster-whisper model name (env-overridable)."""
    return os.environ.get("THERAPY_WHISPER_MODEL", "small")


def local_stt_backend() -> str:
    """Which local recogniser decodes speech: ``whisper`` (default) or ``parakeet``."""
    backend = os.environ.get("THERAPY_STT_LOCAL", "whisper").strip().lower()
    if backend not in ("whisper", "parakeet"):
        raise ValueError(
            f"THERAPY_STT_LOCAL must be whisper or parakeet, not {backend!r}"
        )
    return backend


def parakeet_quantization() -> str:
    """Parakeet weights: ``fp32`` (default) or ``int8``.

    int8 dropped whole sentences of field speech that fp32 kept
    (voice-stream-v2/evidence/parakeet-tdt-benchmark.md).
    """
    quantization = (
        os.environ.get("THERAPY_PARAKEET_QUANTIZATION", "fp32").strip().lower()
    )
    if quantization not in ("int8", "fp32"):
        raise ValueError(
            f"THERAPY_PARAKEET_QUANTIZATION must be int8 or fp32, not {quantization!r}"
        )
    return quantization


def whisper_cpu_threads() -> int:
    """How many cores a Whisper decode may use (env-overridable; 4).

    CTranslate2's default is every core, and the thread-pool partition around
    the decode bounds only the Python thread that hands it the work — the
    internal OpenMP threads it spawns are the ones that starve the event loop,
    the WebRTC timers, and the delivery tail under load. The cap is the fix,
    and it is not a concession: measured here, a 4-thread decode of the `small`
    model finishes around 2.1s where the 16-thread one lands 4.1-9.6s —
    context-switch thrash costs more than the extra cores save, even idle.
    """
    return int(os.environ.get("THERAPY_WHISPER_CPU_THREADS", "4"))


def kokoro_cpu_threads() -> int:
    """How many cores Kokoro TTS inference may use (env-overridable; 4).

    ONNXRuntime has no process-wide thread cap: an ``InferenceSession`` built
    with no ``SessionOptions`` spawns ``cpu_count`` intra-op threads. The shared
    Kokoro session must be bounded the same way ``whisper_cpu_threads`` bounds
    CTranslate2 — see that function for why an uncapped pool starves the event
    loop and the connect-segment budget under concurrent conversations
    (AC-12 fix 5). Mirrors the whisper default; one core-fraction per model
    keeps the loop schedulable while N conversations run.
    """
    return int(os.environ.get("THERAPY_KOKORO_CPU_THREADS", "4"))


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


def latin_speech(text: str) -> bool:
    """Whether a decode could be en, es or pt: more Latin letters and digits than other script.

    Whisper turns a cough or a throat-clear into Khmer, Japanese or Cyrillic
    (field turn 91: one Khmer letter and seven coeng signs, tagged es). Every
    language TheraPy speaks is written in Latin script.
    """
    latin = other = 0
    for char in unicodedata.normalize("NFC", text):
        if char.isascii():
            latin += char.isalnum()
        elif unicodedata.category(char).startswith("M"):
            other += 1
        elif char.isalpha():
            if unicodedata.name(char, "").startswith("LATIN"):
                latin += 1
            else:
                other += 1
    return latin > other


def genuine_foreign_speech(detected: str | None, text: str) -> bool:
    """Plausible decode in an unsupported language = real speech, not noise.

    Hallucinated decodes die in the plausibility filter (their text comes
    back empty); what survives in an unsupported language is the user
    actually speaking it. Present it verbatim with its real tag — anchoring
    the re-decode to a supported language makes whisper silently translate
    (field test: German shown as English, tagged en).
    """
    return bool(text) and bool(detected) and not is_supported(detected)


#: The logprob floor Whisper stops trusting a decode below, named once so the
#: verdict and the account of the verdict cannot drift apart. The no-speech line
#: is a parameter instead because the service sets it and callers vary it.
MIN_AVG_LOGPROB = -1.2


class _ScoredWhisperSegment(Protocol):
    @property
    def text(self) -> str: ...

    @property
    def no_speech_prob(self) -> float: ...

    @property
    def avg_logprob(self) -> float: ...


def classify_whisper_quality(
    segments: Sequence[_ScoredWhisperSegment], *, no_speech_threshold: float = 0.6,
) -> TranscriptQuality:
    """Describe confidence in kept words without changing what Whisper keeps."""
    if not any(segment.text.strip() for segment in segments) or not keep_whole_decode([
        plausible_segment(segment.no_speech_prob, segment.avg_logprob, no_speech_threshold)
        for segment in segments
    ]):
        return "empty"
    if all(segment.no_speech_prob > 0.6 or segment.avg_logprob < -0.9 for segment in segments):
        return "low"
    logprobs = [segment.avg_logprob for segment in segments]
    if (
        any(segment.no_speech_prob > 0.6 for segment in segments)
        or mean(logprobs) < -0.9
        or min(logprobs) < MIN_AVG_LOGPROB
    ):
        return "mixed"
    return "high"


def joined_transcript_quality(qualities: Sequence[TranscriptQuality]) -> TranscriptQuality:
    if "low" in qualities:
        return "low"
    if "unknown" in qualities:
        return "unknown"
    return "high" if "high" in qualities else "empty"


def quality_of_parts(qualities: Sequence[TranscriptQuality]) -> TranscriptQuality:
    """The quality of one recording read in parts: "low" only if every part is."""
    if "mixed" in qualities or "low" in qualities:
        return "low" if all(quality == "low" for quality in qualities) else "mixed"
    return joined_transcript_quality(qualities)


def failed_thresholds(
    no_speech_prob: float,
    avg_logprob: float,
    no_speech_threshold: float = 0.6,
) -> tuple[str, ...]:
    """Which thresholds condemned this segment, by name. Empty means plausible.

    The verdict alone cannot be acted on. A rejected decode is either a real
    hallucination or the filter misreading real speech, and those want opposite
    fixes — but they are the same boolean. Which threshold fired is the thing
    that separates them, and it was previously computed and thrown away.

    Both names or neither, because the rule is a conjunction: a segment is
    silence only when the no-speech score is over the line *and* the decoder was
    also unconfident. Returning a tuple rather than a bool is still worth it —
    the pair on the span says which rule produced the verdict, and a future
    third criterion would appear here without changing the shape.
    """
    if no_speech_prob > no_speech_threshold and avg_logprob < MIN_AVG_LOGPROB:
        return ("no_speech_prob", "avg_logprob")
    return ()


def plausible_segment(
    no_speech_prob: float,
    avg_logprob: float,
    no_speech_threshold: float = 0.6,
) -> bool:
    """Whisper hallucination signature for one transcription segment.

    Degraded audio makes Whisper emit repeated stock phrases, often in an
    unrelated language (a Korean "뵐게요. 뵐게요." surfaced in field testing
    mid-English-sentence). The thresholds are the ones Whisper itself uses, and
    so is the way they combine: a high no-speech probability is only silence if
    the decoder was *also* unconfident. Whisper is explicit that a healthy
    `avg_logprob` overrules it — "don't skip if the logprob is high enough,
    despite the no_speech_prob" (`faster_whisper/transcribe.py`). Reading the
    two as independent grounds for deletion cost the owner whole utterances:
    real speech scoring -0.17 was discarded for landing 0.05 over the line.

    The compression ratio is deliberately absent. Whisper reads it to decide
    whether to *re-decode this segment hotter*, never to drop it, and by the
    time a segment reaches us that fallback has already run and Whisper has
    already chosen to return this text. Re-reading a fallback trigger as a
    verdict deletes what this room's speech does most: circling something the
    speaker cannot say directly. It is still recorded on the decode span, where
    it is evidence rather than a criterion.

    A verdict about one segment, and *only* about one segment. Whether any
    speech is discarded is `keep_whole_decode`'s decision, because a single
    implausible segment inside a long utterance is normal.

    Defined as "failed nothing" so that one expression of the rule serves both
    the verdict and the reason recorded beside it, which can therefore never
    disagree.
    """
    return not failed_thresholds(no_speech_prob, avg_logprob, no_speech_threshold)


def keep_whole_decode(verdicts: Sequence[bool]) -> bool:
    """Whether a decode is kept as spoken, or rejected whole.

    The utterance is the unit, never the segment. Deleting the implausible
    segments and joining the rest cost the owner the middle of long answers:
    Whisper splits long speech into many segments, and the thresholds select
    against precisely this room's speech — continuation segments score lower
    than openings, people get quieter when the subject is hard, and repetition
    is what someone does when circling something they cannot say directly.
    The borrowed thresholds tell Whisper to *re-decode a segment hotter*; they
    were never a licence to delete one from a transcript it still returns.

    What survives the borrowing is the shape of a real hallucination: degraded
    audio produces a decode that is degenerate *throughout*, not one that sags
    in the middle. So a decode with any plausible segment is the owner talking,
    and is kept in full; a decode with none is the Korean stock phrase, and is
    rejected in full.

    Rejecting whole also keeps a downstream contract that reads as unrelated
    and is not: `run_stt` distinguishes a user genuinely speaking an
    unsupported language from a hallucination by whether the decode came back
    empty, and re-decodes anchored to the conversation when it did.

    An empty decode has nothing to keep and nothing to reject; `False` sends it
    down the same path it already took.
    """
    return any(verdicts)


#: Active speech duration (seconds) at or below which a close-language flip
#: (es <-> pt) from an established session language is re-decoded anchored to
#: the session language before switching. Field 2026-12-19: Scribe mis-detected
#: 2.50 s and 4.59 s Portuguese clips as Spanish.
SHORT_LANGUAGE_FLIP_MAX_SECONDS = 6.0

#: Minimum word count for a non-explicit close-language switch (matches
#: ReplyLanguage.MIN_WORDS_TO_SWITCH).
MIN_WORDS_FOR_CLOSE_LANGUAGE_SWITCH = 4

#: Minimum text-detector confidence to count as strong lexical evidence for a
#: supported language during short-clip flip verification.
STRONG_TEXT_LANGUAGE_CONFIDENCE = 0.75

_SCRIBE_TAIL_WORDS = 8
_SCRIBE_TAIL_CONFIDENCE = 0.90

#: Minimum words required before text confidence counts as strong lexical
#: evidence (avoids flipping on 1-2 word fillers or cognates).
STRONG_TEXT_MIN_WORDS = 3

#: Supported language pairs close enough acoustically and lexically that short
#: clips can flip spuriously between them.
CLOSE_LANGUAGE_PAIRS: frozenset[frozenset[str]] = frozenset({
    frozenset({"es", "pt"}),
})

#: Short acknowledgements and fillers shared across languages that must never
#: flip an established session language on their own.
_SHARED_FILLER_TOKENS: frozenset[str] = frozenset({
    "ok", "okay", "mm", "mmm", "hmm", "hm", "uh", "um", "eh", "ah", "oh", "no", "a", "me",
})

_WORD_TOKEN_RE = re.compile(r"[^\W\d_]+")

_SUPPORTED_LANGUAGE_NAME_ALT = "|".join((
    "english", "ingles",
    "spanish", "espanol", "espanhol", "castellano",
    "portuguese", "portugues",
))

_EXPLICIT_SWITCH_RE = re.compile(
    r"(?:"
    r"\b(?:switch(?:\s+\w+){0,2}\s+to|change(?:\s+\w+){0,2}\s+to"
    r"|speak|talk|chat|in"
    r"|hablar|hablemos|hablame|cambia|cambiemos|cambiar|pasemos|en|al"
    r"|falar|falemos|fala|muda|mudar|conversar|conversemos|em|para(?:\s+o)?|pro)"
    r"(?:\s+(?:in|to|en|a|al|em|para|o))?"
    r"\s+(?:" + _SUPPORTED_LANGUAGE_NAME_ALT + r")\b"
    r"|\b(?:" + _SUPPORTED_LANGUAGE_NAME_ALT + r")\s*,?\s*(?:please|por favor)\b"
    r")"
)


def active_speech_seconds(
    pcm_int16: bytes, *, sample_rate: int = 16_000, peak_threshold: int = 150,
) -> float:
    """Duration of the active span from first to last sample at or above `peak_threshold`."""
    if not pcm_int16 or sample_rate <= 0:
        return 0.0
    samples = np.frombuffer(pcm_int16[: len(pcm_int16) // 2 * 2], dtype=np.int16)
    if not samples.size:
        return 0.0
    loud = np.flatnonzero(np.abs(samples.astype(np.int32)) >= peak_threshold)
    if not loud.size:
        return 0.0
    return float(int(loud[-1]) - int(loud[0]) + 1) / float(sample_rate)


def explicit_language_switch(text: str) -> bool:
    """Whether `text` explicitly asks to speak or switch into a supported language."""
    if not text.strip():
        return False
    folded = "".join(
        ch for ch in unicodedata.normalize("NFKD", text.casefold())
        if not unicodedata.combining(ch)
    )
    return bool(_EXPLICIT_SWITCH_RE.search(folded))


def _strong_text_evidence(
    text: str, target_language: str, text_language: str | None, text_confidence: float,
) -> bool:
    words = _WORD_TOKEN_RE.findall(text.casefold())
    return (
        len(words) >= STRONG_TEXT_MIN_WORDS
        and text_language == target_language
        and text_confidence >= STRONG_TEXT_LANGUAGE_CONFIDENCE
    )


@dataclass(frozen=True)
class LanguageFlipDecision:
    """Decision on whether to accept, re-decode, or keep current language on a flip."""

    action: Literal["accept", "redecode", "keep_current"]
    next_pending_flip: str | None = None
    strong_pass1_text: bool = False


def evaluate_language_flip(
    *,
    current_language: str,
    detected_language: str | None,
    language_probability: float,
    text: str,
    speech_seconds: float,
    text_language: str | None,
    text_confidence: float,
    language_established: bool,
    pending_flip: str | None,
    can_redecode_anchored: bool = True,
    detect_text: Callable[[str], tuple[str | None, float]] | None = None,
) -> LanguageFlipDecision:
    """Decide how to handle a supported-language STT detection against session state.

    Protects established conversations against short-clip false flips between
    close languages (especially Portuguese <-> Spanish) and low-probability
    detections while keeping intentional switches responsive:
    - Cold-start (unestablished) sessions adopt the opening language directly.
    - Explicit switch requests ("Hablemos en español", "Let's switch to English",
      "Podemos falar em português") switch immediately.
    - Distant pairs (en <-> es/pt) with confident non-filler text switch
      immediately unless the text strongly matches the current language.
    - Close pairs (es <-> pt) switch immediately on longer clips (> 6 s and
      >= 4 words) without conflicting evidence, or on a second consecutive
      short turn with strong lexical evidence. Otherwise they re-decode
      anchored to `current_language`.
    """
    current = clamp_language(current_language, DEFAULT_LANGUAGE)
    detected = detected_language.lower().split("-")[0] if detected_language else None

    if not text.strip():
        return LanguageFlipDecision("accept", next_pending_flip=pending_flip)
    if detected is None or not is_supported(detected):
        return LanguageFlipDecision(
            "accept",
            next_pending_flip=None if detected is None else pending_flip,
        )
    if detected == current:
        return LanguageFlipDecision("accept", next_pending_flip=None)
    if not language_established:
        return LanguageFlipDecision("accept", next_pending_flip=None)

    words = _WORD_TOKEN_RE.findall(text.casefold())
    word_count = len(words)
    all_fillers = bool(words) and all(word in _SHARED_FILLER_TOKENS for word in words)
    strong_target = _strong_text_evidence(text, detected, text_language, text_confidence)
    strong_current = _strong_text_evidence(text, current, text_language, text_confidence)

    if language_probability <= 0.5:
        if can_redecode_anchored and not all_fillers:
            return LanguageFlipDecision("redecode", next_pending_flip=None, strong_pass1_text=False)
        return LanguageFlipDecision("keep_current", next_pending_flip=None, strong_pass1_text=False)

    if all_fillers:
        return LanguageFlipDecision("keep_current", next_pending_flip=pending_flip, strong_pass1_text=False)

    if explicit_language_switch(text):
        return LanguageFlipDecision("accept", next_pending_flip=None, strong_pass1_text=True)

    is_close_pair = frozenset({current, detected}) in CLOSE_LANGUAGE_PAIRS
    if is_close_pair:
        short_close_flip = (
            speech_seconds <= SHORT_LANGUAGE_FLIP_MAX_SECONDS
            or word_count < MIN_WORDS_FOR_CLOSE_LANGUAGE_SWITCH
        )
        if not short_close_flip:
            # Scribe can translate the first window yet transcribe the end in the
            # original language. A whole-text vote then hides the disagreement.
            if (
                detect_text is not None and not strong_current
                and word_count >= MIN_WORDS_FOR_CLOSE_LANGUAGE_SWITCH + _SCRIBE_TAIL_WORDS
            ):
                tail_language, confidence = detect_text(" ".join(words[-_SCRIBE_TAIL_WORDS:]))
                strong_current = tail_language == current and confidence >= _SCRIBE_TAIL_CONFIDENCE
            if strong_current:
                return LanguageFlipDecision(
                    "redecode" if can_redecode_anchored else "keep_current",
                    next_pending_flip=None,
                    strong_pass1_text=False,
                )
            return LanguageFlipDecision("accept", next_pending_flip=None, strong_pass1_text=strong_target)

        if pending_flip == detected and strong_target:
            return LanguageFlipDecision("accept", next_pending_flip=None, strong_pass1_text=True)

        return LanguageFlipDecision(
            "redecode" if can_redecode_anchored else "keep_current",
            next_pending_flip=detected if strong_target else None,
            strong_pass1_text=strong_target,
        )

    if strong_current:
        return LanguageFlipDecision(
            "redecode" if can_redecode_anchored else "keep_current",
            next_pending_flip=None,
            strong_pass1_text=False,
        )
    return LanguageFlipDecision("accept", next_pending_flip=None, strong_pass1_text=strong_target)


def should_keep_anchored_redecode(
    redecode_text: str,
    *,
    current_language: str,
    detected_language: str | None,
    redecode_text_language: str | None,
    redecode_text_confidence: float,
    pass1_probability: float,
) -> bool:
    """Whether to adopt the anchored re-decode over pass 1's transcript.

    Returns False if the re-decode came back empty (never drop user words) or if
    forcing `current_language` still produced strong lexical evidence of
    `detected_language` when pass 1 was confident.
    """
    del current_language
    if not redecode_text.strip():
        return False
    detected = detected_language.lower().split("-")[0] if detected_language else None
    if (
        pass1_probability > 0.5
        and detected is not None
        and _strong_text_evidence(
            redecode_text, detected, redecode_text_language, redecode_text_confidence,
        )
    ):
        return False
    return True
