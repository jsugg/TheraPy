"""Speech emotion recognition (SER) for each voice message, off unless switched on.

The server owns the shared model process. Standalone re-analysis can use
`SubprocessAnalyser` with a separate SER interpreter. `EmotionReadings` schedules eligible accepted
recordings and stores validated records with their committed messages. A
reply uses a reading only if it is ready at the boundary.
"""

import base64
import contextlib
import json
import math
import os
import queue
import selectors
import signal
import subprocess
import threading
import time
from collections import Counter, OrderedDict, deque
from collections.abc import Callable, Hashable, Mapping, Set
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from typing import Any, Protocol, cast

import numpy as np
import numpy.typing as npt

from therapy.memory.store import EmotionRecording
from therapy.observability import clock, telemetry
from therapy.observability.telemetry import broad_span
from therapy.perception.ser_switch import PROMPT_NOTES_SWITCH as PROMPT_NOTES_SWITCH
from therapy.perception.ser_switch import SWITCH as SWITCH
from therapy.perception.ser_switch import emotion_enabled as emotion_enabled
from therapy.perception.ser_switch import (
    emotion_prompt_notes_enabled as emotion_prompt_notes_enabled,
)
from therapy.perception.ser_trajectory import LABEL_SET_8 as LABEL_SET_8
from therapy.perception.ser_trajectory import (
    V181_PARAKEET_NAT_SHA256 as V181_PARAKEET_NAT_SHA256,
)
from therapy.perception.ser_trajectory import (
    project_v181_operating_points as project_v181_operating_points,
)
from therapy.perception.ser_trajectory import summarize_v3_vocal_tone

CHILD_SCRIPT = Path(__file__).with_name("ser_child.py")
SAMPLE_RATE_HZ = 16_000
_FAST_MODEL_SHA256 = "20a71151be7d47aec49aee58163dc3eea3cda422f9a63e2ba16d681615fe00a5"  # M5-13
# M6-1 medium-all-data-2026-12-08: private personal use only, not redistributable.
_MEDIUM_MODEL_SHA256 = (
    "f0a01d2dcfbc297a3360f75e3a2290a8cde269c525e940160260f910d2b46b5f"
)
_PINNED_MODEL_SHA256 = {"fast": _FAST_MODEL_SHA256, "medium": _MEDIUM_MODEL_SHA256}
#: The confidence a reading needs to reach a reply: 0.9 unless the model's own
#: calibration supports less. M6-1 medium is temperature-scaled on 11,834 held-out
#: clips (ECE 0.013); its evaluation twin's ECE on natural English speech is at
#: most 0.048 (95% CI). From 0.3 its top label is then right at least about a
#: quarter of the time, twice the 1/8 chance of eight labels, and a near-uniform
#: output stays below.
_MIN_CONFIDENCE = {_MEDIUM_MODEL_SHA256: 0.3}
_MAX_WORKER_START_TIMEOUT_S = 86_400.0

#: Why a message has no reading that are TheraPy's, not SER's.
NO_READING_REASONS = (
    "starting",
    "not_ready",
    "unavailable",
    "not_analysed",
    "unusable",
    "busy",
)

#: Analyses that may wait behind the one running. The newest win: the oldest
#: have had their replies already, so their readings could only be stored
#: late, while the newest may still be ready for theirs. Two keeps a short
#: burst of messages; more means SER is not keeping up, and each waiting
#: analysis holds its audio (up to two minutes, about 3.8 MB).
MAX_WAITING = 2

#: SER's id for its eight labels ("labels:" + SHA-256 of their sorted JSON), and
#: the words TheraPy uses for each. Nothing else SER returns reaches the model.
_PHRASES: dict[str, dict[str, str]] = {
    LABEL_SET_8: {
        "angry": "angry",
        "calm": "calm",
        "disgust": "disgusted",
        "fearful": "fearful",
        "happy": "happy",
        "neutral": "neutral",
        "sad": "sad",
        "surprised": "surprised",
    }
}

#: The line names every label from this probability up, at most three. In medium
#: readings of 473 clips that differ only by resampler or PCM16 quantisation
#: (voice-stream-v2 L5a), the label that won instead had at least 0.10 in the
#: reading shown 99.5% of the time, and was in its top three 99.2%.
_NAMED_FLOOR = 0.10
_NAMED_MAX = 3
#: Top two closer than this are ambiguous: on those clips such a reading's top
#: label flipped 27% of the time, against 4.5% for a wider gap.
_AMBIGUOUS_GAP = 0.20

#: SER's promise across thread settings: every score within this of the other...
SCORE_TOLERANCE = 1e-6
#: ...and the same top label whenever the winner leads by more than this.
TOP_LABEL_MARGIN = 2e-6

_PREFIX = "No voice-tone estimate for the user's next message: "
_REASONS = {
    "too_short": "the recording was too short to judge.",
    "too_long": "the recording was longer than the estimator accepts.",
    "silent": "the recording was too quiet.",
    "unreadable": "the recording could not be read.",
    "timeout": "the estimator ran out of time.",
    "model_error": "the estimator failed on this recording.",
    "low_confidence": "the reading was too uncertain to use.",
    "language_unproven": "the estimator is not validated for this language.",
    "starting": "the estimator is still starting.",
    "not_ready": "it was not ready when the reply began.",
    "unavailable": "the estimator is not running.",
    "not_analysed": "this message was not analysed.",
    "busy": "the estimator was busy with earlier messages.",
}
_UNUSABLE = "the estimator gave an answer this version cannot use."
_REASONS["unusable"] = _UNUSABLE
_SER_STATUSES = frozenset({"ok", *(r for r in _REASONS if r not in NO_READING_REASONS)})


class AnalyserUnavailable(Exception):
    """No reading could be had from the analyser at all."""


class AnalysisShed(AnalyserUnavailable):
    def __init__(self, reason: str, *, path: str = "none") -> None:
        super().__init__(reason)
        self.reason = reason
        self.path = path


class AnalyserStarting(AnalyserUnavailable):
    """The analyser has yet to finish loading."""


class Analyser(Protocol):
    """SER behind a boundary. It may also have `ready` and `warm_up()`."""

    max_threads: int

    def analyze(
        self, pcm16: bytes, sample_rate_hz: int, *, language: str | None = None
    ) -> dict[str, object]: ...

    def close(self) -> None: ...


@dataclass(frozen=True)
class Reading:
    """What is known about a message's voice tone at the reply boundary.

    `status` is SER's own, or one of `NO_READING_REASONS`; `record` is SER's
    record exactly as written, when there is one.
    """

    status: str
    record: Mapping[str, object] | None = None


def pcm16_to_float32(pcm16: bytes) -> npt.NDArray[np.float32]:
    return (
        np.frombuffer(pcm16, dtype="<i2").astype(np.float32) / np.float32(32768.0)
    ).astype(np.float32)


_OK_PREFIX = "Voice-tone estimate for the user's next message,"
_OK_TRAILING_PREFIX = "Voice-tone estimate for the user's latest message,"
_MISSING_TRAILING_PREFIX = "No voice-tone estimate for the user's latest message: "


def context_line(reading: Reading) -> str:
    """The sentence given to the model, never a statement of how the person feels."""
    if reading.status == "ok":
        phrase = _phrase(reading.record)
        if phrase is None:
            return _PREFIX + _UNUSABLE
        return (
            f"{_OK_PREFIX} made automatically from "
            "the sound of their voice; it is weak and often wrong, and not a fact about "
            f"how the person feels: their voice may sound {phrase}. Do not tell them what "
            "they feel and do not act on this alone; use it only alongside what they say."
        )
    return _PREFIX + _REASONS.get(reading.status, _UNUSABLE)


def align_context_lines_for_trailing_note(text: str) -> str:
    """Align SER forward-looking wording when placed in a trailing note after `messages[-1]`."""
    return text.replace(_OK_PREFIX, _OK_TRAILING_PREFIX).replace(_PREFIX, _MISSING_TRAILING_PREFIX)


def late_carryover_line(reading: Reading) -> str | None:
    """Append-only system note for a late ok reading carried once before the next turn."""
    if reading.status != "ok":
        return None
    phrase = _phrase(reading.record)
    if phrase is None:
        return None
    return (
        "Late voice-tone estimate for the user's previous voice message, which finished "
        "after the last reply began; it is weak and often wrong, and not a fact about how "
        f"the person feels: their previous voice message may have sounded {phrase}. Do not "
        "tell them what they feel and do not act on this alone; use it only as light "
        "context alongside what they say now."
    )


def _validated_ok_scores(
    record: object,
) -> tuple[Mapping[str, object], str, Mapping[str, str], str, Mapping[str, float]] | None:
    """Validate an ok record's label-set, top label, confidence, and probability vector."""
    if not isinstance(record, Mapping):
        return None
    fields = cast(Mapping[str, object], record)
    label_set_id = fields.get("label_set_id")
    if fields.get("status") != "ok" or not isinstance(label_set_id, str):
        return None
    phrases = _PHRASES.get(label_set_id)
    if phrases is None:
        return None
    label, labels = fields.get("top_label"), fields.get("labels")
    if not isinstance(label, str) or label not in phrases:
        return None
    if not _probability(fields.get("confidence")) or not isinstance(labels, dict):
        return None
    scores = _scores(cast(dict[object, object], labels), phrases.keys())
    if scores is None:
        return None
    highest = max(scores.values())
    if highest - scores[label] > TOP_LABEL_MARGIN or not math.isclose(
        cast(float, fields["confidence"]), highest, rel_tol=0.0, abs_tol=SCORE_TOLERANCE
    ):
        return None
    return fields, label_set_id, phrases, label, scores


def _phrase(record: object) -> str | None:
    """TheraPy's vocal-tone phrase for a usable ok record, or None.

    `ser.utterance/v3` records with `LABEL_SET_8` use the grouped-mass, VAD,
    and within-turn phrase-trajectory summary so multi-phrase emotional shifts
    and split negative mass are preserved without steady-turn ambiguity noise.
    Legacy `ser.utterance/v2` records keep the original top-3 probability line.
    """
    validated = _validated_ok_scores(record)
    if validated is None:
        return None
    fields, label_set_id, phrases, label, scores = validated
    if fields.get("schema_version") == "ser.utterance/v3" and label_set_id == LABEL_SET_8:
        if "dimensions" not in fields:
            return None
        dimensions = fields["dimensions"]
        if not _dimensions(dimensions) or not _valid_frames(
            fields.get("frames"), phrases, v3=True, dimensions=dimensions
        ):
            return None
        if dimensions is not None:
            return summarize_v3_vocal_tone(
                scores,
                top_label=label,
                dimensions=cast(Mapping[str, float], dimensions),
                frames=cast(list[Mapping[str, object]], fields["frames"]),
            ).phrase
    ranked = sorted(scores.items(), key=lambda item: (-item[1], item[0] != label))
    named = [ranked[0], *(item for item in ranked[1:_NAMED_MAX] if item[1] >= _NAMED_FLOOR)]
    words = [
        f"{phrases[name]} ({'about ' if rank == 0 else ''}{5 * int(score * 20 + 0.5)}%)"
        for rank, (name, score) in enumerate(named)
    ]
    phrase = words[0] if len(words) == 1 else f"{', '.join(words[:-1])} or {words[-1]}"
    if ranked[0][1] - ranked[1][1] < _AMBIGUOUS_GAP:
        phrase += ". The top two are close, so this reading is ambiguous"
    return phrase


def _probability(value: object) -> bool:
    return (
        isinstance(value, int | float)
        and not isinstance(value, bool)
        and 0.0 <= value <= 1.0
    )


def _scores(value: object, labels: Set[str] | None) -> Mapping[str, float] | None:
    if not isinstance(value, dict):
        return None
    fields = cast(dict[object, object], value)
    if labels is not None and fields.keys() != labels:
        return None
    if not fields or not all(
        isinstance(label, str) and label and _probability(score)
        for label, score in fields.items()
    ):
        return None
    scores = cast(dict[str, float], fields)
    if not math.isclose(math.fsum(scores.values()), 1.0, rel_tol=0.0, abs_tol=SCORE_TOLERANCE):
        return None
    return scores


def _dimensions(value: object) -> bool:
    if value is None:
        return True
    if not isinstance(value, dict) or value.keys() != {"valence", "arousal", "dominance"}:
        return False
    return all(
        isinstance(v, int | float) and not isinstance(v, bool) and -1 <= v <= 1
        for v in cast(dict[str, object], value).values()
    )


def _uncertainty(value: object) -> bool:
    if not isinstance(value, dict) or value.keys() != {"entropy", "normalized_entropy", "top2_margin"}:
        return False
    fields = cast(dict[str, object], value)
    entropy = fields["entropy"]
    return (
        isinstance(entropy, int | float) and not isinstance(entropy, bool) and 0 <= entropy < math.inf
        and _probability(fields["normalized_entropy"]) and _probability(fields["top2_margin"])
    )


def _valid_frames(value: object, phrases: Mapping[str, str], *, v3: bool, dimensions: object) -> bool:
    if not isinstance(value, list) or not value:
        return False
    for frame in cast(list[object], value):
        if not isinstance(frame, dict):
            return False
        fields = cast(dict[str, object], frame)
        if v3:
            if fields.keys() != {"start_s", "end_s", "labels", "dimensions"}:
                return False
            if not _dimensions(fields["dimensions"]) or (fields["dimensions"] is None) != (dimensions is None):
                return False
        elif fields.keys() != {"start_s", "end_s", "labels"}:
            return False
        start, end = fields["start_s"], fields["end_s"]
        if (
            type(start) not in (float, int) or type(end) not in (float, int)
            or not 0 <= cast(float, start) < cast(float, end) < math.inf
            or _scores(fields["labels"], phrases.keys()) is None
        ):
            return False
    return True


def _status(record: object) -> str:
    if not isinstance(record, Mapping):
        return "unusable"
    fields = cast(Mapping[str, object], record)
    schema = fields.get("schema_version")
    v3 = schema == "ser.utterance/v3"
    if not v3 and schema != "ser.utterance/v2":
        return "unusable"
    status = fields.get("status")
    if not isinstance(status, str) or status not in _SER_STATUSES:
        return "unusable"
    for name in ("ser_version", "model_id", "model_sha256", "label_set_id"):
        value = fields.get(name)
        if not isinstance(value, str) or not value or any(c.isspace() for c in value):
            return "unusable"
    sha256 = cast(str, fields["model_sha256"])
    if len(sha256) != 64 or any(c not in "0123456789abcdef" for c in sha256):
        return "unusable"
    phrases = _PHRASES.get(cast(str, fields["label_set_id"]))
    withheld = fields.get("unaccepted_model_output")
    dimensions = fields.get("dimensions")
    if v3 and ("dimensions" not in fields or "uncertainty" not in fields or not _dimensions(dimensions)):
        return "unusable"
    if status == "ok":
        confidence_floor = fields.get("confidence_floor")
        if (
            phrases is None or withheld is not None or _validated_ok_scores(fields) is None
            or not _valid_frames(fields.get("frames"), phrases, v3=v3, dimensions=dimensions)
            or (v3 and not _uncertainty(fields["uncertainty"]))
            or (v3 and confidence_floor is not None and not _probability(confidence_floor))
        ):
            return "unusable"
        if v3 and confidence_floor is not None:
            return "ok"
        floor = _MIN_CONFIDENCE.get(sha256, 0.9)
        return "ok" if cast(float, fields["confidence"]) >= floor else "low_confidence"
    if v3 and (fields["uncertainty"] is not None or (dimensions is not None and status != "low_confidence")):
        return "unusable"
    if any(fields.get(name) is not None for name in ("labels", "top_label", "confidence", "frames")):
        return "unusable"
    if status not in ("low_confidence", "language_unproven"):
        return status if withheld is None else "unusable"
    if not isinstance(withheld, dict):
        return "unusable"
    output = cast(dict[str, object], withheld)
    scores = _scores(output.get("scores"), phrases.keys() if phrases is not None else None)
    confidence = output.get("confidence")
    keys = {"scores", "confidence", "language", "dimensions"} if v3 else {"scores", "confidence", "language"}
    if (
        output.keys() != keys or (v3 and (phrases is None or not _dimensions(output.get("dimensions"))))
        or output.get("language") not in ("en", "es", "pt", None)
        or scores is None or not _probability(confidence) or not math.isclose(
            cast(float, confidence), max(scores.values()), rel_tol=0.0, abs_tol=SCORE_TOLERANCE
        )
    ):
        return "unusable"
    return status


class _Unavailable:
    availability = "unavailable"

    def __init__(self, max_threads: int) -> None:
        self.max_threads = max_threads

    def analyze(
        self, pcm16: bytes, sample_rate_hz: int, *, language: str | None = None
    ) -> dict[str, object]:
        raise AnalyserUnavailable("no analyser is configured")

    def close(self) -> None:
        pass


def default_cache_dir(env: Mapping[str, str]) -> str:
    """Where SER keeps the numerical code it compiles: a cache, never owner data."""
    root = env.get("XDG_CACHE_HOME") or os.path.join(os.path.expanduser("~"), ".cache")
    return os.path.join(root, "therapy", "ser")


def _count(value: str | None, default: int) -> int | None:
    try:
        number = int(value) if value else default
    except ValueError:
        return None
    return number if number >= 1 else None


def _seconds(value: str | None, default: float) -> float | None:
    try:
        number = float(value) if value else default
    except ValueError:
        return None
    return number if math.isfinite(number) and number > 0 else None


def _opt_count(value: str | None) -> tuple[bool, int | None]:
    if not value or not value.strip():
        return True, None
    try:
        number = int(value.strip())
    except ValueError:
        return False, None
    return (True, number) if number >= 1 else (False, None)


def _opt_dbfs(value: str | None) -> tuple[bool, float | None]:
    if not value or not value.strip():
        return True, None
    try:
        number = float(value.strip())
    except ValueError:
        return False, None
    return (True, number) if math.isfinite(number) and number <= 0.0 else (False, None)


def _opt_frame_mode(value: str | None) -> tuple[bool, str | None]:
    if not value or not value.strip():
        return True, None
    mode = value.strip().lower()
    return (True, mode) if mode in {"hop", "window", "phrase"} else (False, None)


def _inside(path: Path, root: Path) -> bool:
    return path == root or path.is_relative_to(root)


@dataclass(frozen=True, slots=True)
class AnalyserSettings:
    python: str
    profile: str
    model_path: str | None
    expected_sha256: str | None
    language: str | None
    min_duration_s: float
    max_duration_s: float
    max_threads: int
    start_timeout_s: float
    cache_dir: str
    stream_frame_mode: str | None = None
    silence_rms_dbfs: float | None = None
    phrase_pause_hops: int | None = None
    phrase_min_active_hops: int | None = None
    phrase_max_hops: int | None = None


def analyser_settings(env: Mapping[str, str]) -> AnalyserSettings | None:
    max_threads = _count(env.get("THERAPY_SER_MAX_THREADS"), 2)
    min_s = _seconds(env.get("THERAPY_SER_MIN_S"), 0.3)
    max_s = _seconds(env.get("THERAPY_SER_MAX_S"), 120.0)
    start_timeout_s = _seconds(env.get("THERAPY_SER_START_TIMEOUT_S"), 120.0)
    mode_ok, frame_mode = _opt_frame_mode(env.get("THERAPY_SER_FRAME_MODE"))
    dbfs_ok, silence_rms_dbfs = _opt_dbfs(env.get("THERAPY_SER_SILENCE_RMS_DBFS"))
    pause_ok, phrase_pause_hops = _opt_count(env.get("THERAPY_SER_PHRASE_PAUSE_HOPS"))
    min_hops_ok, phrase_min_active_hops = _opt_count(
        env.get("THERAPY_SER_PHRASE_MIN_ACTIVE_HOPS")
    )
    max_hops_ok, phrase_max_hops = _opt_count(env.get("THERAPY_SER_PHRASE_MAX_HOPS"))
    python = env.get("THERAPY_SER_PYTHON", "").strip()
    if (
        max_threads is None
        or min_s is None
        or max_s is None
        or start_timeout_s is None
        or not (mode_ok and dbfs_ok and pause_ok and min_hops_ok and max_hops_ok)
    ):
        return None
    eff_min_hops = phrase_min_active_hops if phrase_min_active_hops is not None else 4
    eff_max_hops = phrase_max_hops if phrase_max_hops is not None else 20
    if eff_max_hops < eff_min_hops:
        return None
    if not python or start_timeout_s > _MAX_WORKER_START_TIMEOUT_S:
        return None
    cache_dir = env.get("THERAPY_SER_CACHE_DIR") or default_cache_dir(env)
    try:
        data_dir = Path(env.get("THERAPY_DATA_DIR") or "./data").resolve()
        if _inside(Path(cache_dir).resolve(), data_dir):
            return None
    except (OSError, RuntimeError):
        return None
    profile = env.get("THERAPY_SER_PROFILE", "fast").strip() or "fast"
    pinned = _PINNED_MODEL_SHA256.get(profile)
    expected_sha256 = env.get("THERAPY_SER_MODEL_SHA256") or pinned
    return AnalyserSettings(
        python,
        profile=profile,
        model_path=env.get("THERAPY_SER_MODEL_PATH") or None,
        expected_sha256=expected_sha256,
        language=env.get("THERAPY_SER_LANGUAGE") or None,
        min_duration_s=min_s,
        max_duration_s=max_s,
        max_threads=max_threads,
        start_timeout_s=start_timeout_s,
        cache_dir=cache_dir,
        stream_frame_mode=frame_mode,
        silence_rms_dbfs=silence_rms_dbfs,
        phrase_pause_hops=phrase_pause_hops,
        phrase_min_active_hops=phrase_min_active_hops,
        phrase_max_hops=phrase_max_hops,
    )


def analyser_from_environment(
    env: Mapping[str, str],
    *,
    frame_mode: str | None = None,
    silence_rms_dbfs: float | None = None,
    phrase_pause_hops: int | None = None,
    phrase_min_active_hops: int | None = None,
    phrase_max_hops: int | None = None,
) -> Analyser:
    """Standalone batch analyser for the measurement and reanalysis tools."""
    overrides = {
        "THERAPY_SER_FRAME_MODE": frame_mode,
        "THERAPY_SER_SILENCE_RMS_DBFS": silence_rms_dbfs,
        "THERAPY_SER_PHRASE_PAUSE_HOPS": phrase_pause_hops,
        "THERAPY_SER_PHRASE_MIN_ACTIVE_HOPS": phrase_min_active_hops,
        "THERAPY_SER_PHRASE_MAX_HOPS": phrase_max_hops,
    }
    settings = analyser_settings(
        {**env, **{k: str(v) for k, v in overrides.items() if v is not None}}
    )
    if settings is None:
        return _Unavailable(_count(env.get("THERAPY_SER_MAX_THREADS"), 2) or 2)
    return SubprocessAnalyser(
        settings.python,
        profile=settings.profile,
        model_path=settings.model_path,
        expected_sha256=settings.expected_sha256,
        language=settings.language,
        min_duration_s=settings.min_duration_s,
        max_duration_s=settings.max_duration_s,
        max_threads=settings.max_threads,
        start_timeout_s=settings.start_timeout_s,
        cache_dir=settings.cache_dir,
        frame_mode=settings.stream_frame_mode,
        silence_rms_dbfs=settings.silence_rms_dbfs,
        phrase_pause_hops=settings.phrase_pause_hops,
        phrase_min_active_hops=settings.phrase_min_active_hops,
        phrase_max_hops=settings.phrase_max_hops,
    )


def readings_agree(stored: Mapping[str, object], fresh: Mapping[str, object]) -> bool:
    """Whether a re-analysis repeats a stored reading, allowing for SER's thread drift."""
    for name in ("status", "model_sha256", "label_set_id"):
        if stored.get(name) != fresh.get(name):
            return False
    old, new = stored.get("labels"), fresh.get("labels")
    if old is None or new is None:
        return old is new
    if not isinstance(old, dict) or not isinstance(new, dict):
        return False
    old_scores = cast(dict[str, float], old)
    new_scores = cast(dict[str, float], new)
    if old_scores.keys() != new_scores.keys():
        return False
    if not all(
        math.isclose(old_scores[k], new_scores[k], rel_tol=0.0, abs_tol=SCORE_TOLERANCE)
        for k in old_scores
    ):
        return False
    if stored.get("top_label") == fresh.get("top_label"):
        return True
    return (
        _lead(old_scores) <= TOP_LABEL_MARGIN and _lead(new_scores) <= TOP_LABEL_MARGIN
    )


def _lead(scores: Mapping[str, float]) -> float:
    first, second, *_ = sorted(scores.values(), reverse=True) + [0.0, 0.0]
    return first - second


@dataclass(eq=False)
class _Job:
    pcm16: bytes
    sample_rate_hz: int
    language: str | None
    recording: EmotionRecording | None
    account_id: str
    path: str = "none"
    terminal: bool = False
    reading: Reading | None = None
    bound: bool = False
    anchor: object = None
    dropped: bool = False


class EmotionReadings:
    """One reading per accepted recording, claimed once by the reply that answers it.

    Neither `start` nor `at_boundary` waits for the analyser. A reading that is
    not finished at the boundary is bound to the stored message and stored when
    it arrives. The caller supplies the anchor from the transcript commit.
    The store checks it again on insert.
    """

    def __init__(
        self,
        analyser: Analyser,
        store: Callable[[Any, dict[str, object]], object],
        *,
        max_held: int = 64,
        max_waiting: int = MAX_WAITING,
    ) -> None:
        from therapy.perception.ser_client import SidecarAnalyser

        self._analyser = analyser
        self._claim_limit = analyser.max_concurrent_claims if isinstance(analyser, SidecarAnalyser) else 1
        self._active = 0
        self._clients = (
            ThreadPoolExecutor(max_workers=self._claim_limit, thread_name_prefix="emotion-client")
            if self._claim_limit > 1 else None
        )
        self._pending_state = self._client_state()
        self._store = store
        self._max_held = max_held
        self._max_waiting = max_waiting
        self._jobs: dict[Hashable, _Job] = {}
        self._delivered: OrderedDict[tuple[str, str, str, str], None] = OrderedDict()
        self._late_carryover: OrderedDict[str, tuple[int, Reading]] = OrderedDict()
        self._waiting: deque[_Job] = deque()
        self._closing = False
        self._lock = threading.Lock()
        self._idle = threading.Condition(self._lock)
        self._wake = threading.Condition(self._lock)
        self._busy = 0
        self._pending_writes = 0
        self._counts: Counter[str] = Counter()
        self._writer = ThreadPoolExecutor(
            max_workers=1, thread_name_prefix="emotion-store"
        )
        self._worker = threading.Thread(
            target=self._run, name="emotion-readings", daemon=True
        )
        self._worker.start()

    def start(
        self, key: Hashable, pcm16: bytes, *,
        sample_rate_hz: int = SAMPLE_RATE_HZ, language: str | None = None, account_id: str = "",
    ) -> None:
        with self._lock:
            if self._closing or key in self._jobs:
                return
            recording = key if isinstance(key, EmotionRecording) else None
            if recording is not None and (
                account_id, recording.session_id, recording.client_turn_id, recording.generation
            ) in self._delivered:
                return
            job = _Job(pcm16, sample_rate_hz, language, recording, account_id)
            self._jobs[key] = job
            unbound = [k for k, held in self._jobs.items() if not held.bound]
            for evicted in unbound[: max(0, len(unbound) - self._max_held)]:
                old = self._jobs.pop(evicted)
                old.dropped = True
                self._counts["evicted"] += 1
                self._discard(old, "capacity")
                if old in self._waiting:
                    self._waiting.remove(old)
                    old.pcm16 = b""
                    self._done()
            self._busy += 1
            self._waiting.append(job)
            # Hand-offs to idle socket clients do not consume a waiting position.
            available = self._claim_limit - self._active if self._clients is not None else 0
            while len(self._waiting) > self._max_waiting + available:
                self._give_way(self._waiting.popleft())
            self._wake.notify()

    def _give_way(self, job: _Job) -> None:
        """Drop a waiting analysis and its audio; the caller holds the lock."""
        job.pcm16 = b""
        reason = self._pending_state or "busy"
        job.reading = Reading(reason)
        self._counts[f"dropped.{reason}"] += 1
        self._discard(job, "queue_full")
        if job.bound:
            self._jobs = {k: v for k, v in self._jobs.items() if v is not job}
        self._done()

    def _client_state(self) -> str | None:
        state = getattr(self._analyser, "availability", None)
        if state in ("starting", "unavailable"):
            return cast(str, state)
        return None if getattr(self._analyser, "ready", True) else "starting"

    def at_boundary(self, key: Hashable | None, anchor: object) -> Reading:
        with broad_span("voice.ser_boundary", component="voice", operation="ser_lookup"):
            started = clock.now()
            with self._lock:
                reading, result = self._lookup(key, anchor)
            elapsed = clock.measure(started)
            if elapsed is None:
                clock.record_clock_refusal()
            else:
                telemetry.record_metric("therapy_ser_boundary_seconds", elapsed, {"result": result})
            return reading

    def _lookup(self, key: Hashable | None, anchor: object) -> tuple[Reading, str]:
        job = self._jobs.get(key) if key is not None else None
        if key is None or job is None or job.bound:
            self._counts["boundary.not_analysed"] += 1
            return Reading("not_analysed"), "miss"
        if anchor is None:
            del self._jobs[key]
            job.dropped = True
            self._counts["boundary.unavailable"] += 1
            self._discard(job, "stale_claim")
            return Reading("unavailable"), "miss"
        if (recording := job.recording) is not None:
            self._delivered[(job.account_id, recording.session_id, recording.client_turn_id, recording.generation)] = None
            if len(self._delivered) > self._max_held:
                self._delivered.popitem(last=False)
        if job.reading is None:
            job.bound, job.anchor = True, anchor
            reason = self._pending_state or "not_ready"
            self._counts[f"boundary.{reason}"] += 1
            return Reading(reason), "pending"
        del self._jobs[key]
        reading = job.reading
        self._counts[f"boundary.{reading.status}"] += 1
        self._write(anchor, reading)
        return reading, "hit" if reading.record is not None else "miss"

    def consume_late_carryover(self, session_id: str, before_turn_id: int) -> Reading | None:
        """Consume at most one late ok reading from an earlier turn in the same session."""
        with self._lock:
            held = self._late_carryover.pop(session_id, None)
            if held is None or not emotion_prompt_notes_enabled():
                return None
            source_turn_id, reading = held
            if source_turn_id >= before_turn_id or reading.status != "ok":
                return None
            self._counts["carryover.consumed"] += 1
            return reading

    def cancel_recording(self, recording: EmotionRecording, *, account_id: str = "") -> None:
        """Best-effort async cancel of an unclaimed sidecar stream on an empty turn."""
        cancel = getattr(self._analyser, "cancel_recording", None)
        if not callable(cancel):
            return
        with self._lock:
            if self._closing:
                return
            self._busy += 1
        try:
            self._writer.submit(self._cancel_one, cast(Callable[[str, EmotionRecording], object], cancel), account_id, recording)
        except RuntimeError:
            with self._lock:
                self._done()

    def _cancel_one(
        self, cancel: Callable[[str, EmotionRecording], object], account_id: str, recording: EmotionRecording,
    ) -> None:
        try:
            cancel(account_id, recording)
        except Exception:
            pass
        finally:
            with self._lock:
                self._counts["cancelled.empty"] += 1
                self._done()

    def _record_late_carryover(self, anchor: object, reading: Reading) -> None:
        """Hold the newest late ok reading (K=1) per session; caller holds self._lock."""
        if reading.status != "ok" or not emotion_prompt_notes_enabled():
            return
        session_id = getattr(anchor, "session_id", None)
        turn_id = getattr(anchor, "turn_id", None)
        if not isinstance(session_id, str) or not session_id or type(turn_id) is not int:
            return
        prior = self._late_carryover.get(session_id)
        if prior is not None and prior[0] > turn_id:
            return
        self._late_carryover[session_id] = (turn_id, reading)
        self._late_carryover.move_to_end(session_id)
        while len(self._late_carryover) > self._max_held:
            self._late_carryover.popitem(last=False)
        self._counts["carryover.stored"] += 1

    def wait_idle(self, timeout: float) -> bool:
        with self._idle:
            return self._idle.wait_for(lambda: self._busy == 0, timeout)

    def counts(self) -> dict[str, int]:
        with self._lock:
            return dict(self._counts)

    def close(self) -> None:
        with self._lock:
            self._closing = True
            while self._waiting:
                cancelled = self._waiting.popleft()
                self._discard(cancelled, "cancelled")
                cancelled.pcm16 = b""
                self._done()
            self._wake.notify_all()
        self._analyser.close()
        self._worker.join(5)
        if self._clients is not None:
            self._clients.shutdown(wait=True)
        self._writer.shutdown(wait=True, cancel_futures=False)

    def _run(self) -> None:
        warm_up = getattr(self._analyser, "warm_up", None)
        if callable(warm_up):
            threading.Thread(
                target=self._warm_up, args=(warm_up,), name="emotion-start", daemon=True
            ).start()
        while (job := self._next()) is not None:
            if self._clients is None:
                self._process(job)
            else:
                self._clients.submit(self._process, job)

    def _process(self, job: _Job) -> None:
        self._pending_state = self._client_state()
        reading = None if job.dropped else self._read(job)
        with self._lock:
            self._active -= 1
            self._wake.notify()
            job.pcm16 = b""
            if reading is None:
                self._done()
                return
            self._counts[f"analysed.{reading.status}"] += 1
            if not job.terminal:
                status = reading.status if reading.status in _SER_STATUSES or reading.status == "unusable" else "unavailable"
                self._terminal(job, status)
                if status == "unavailable":
                    telemetry.record_metric("therapy_ser_shed_total", 1, {"reason": "sidecar_down"})
                self._record_shadow_projections(reading)
            job.reading = reading
            if job.bound and not job.dropped:
                self._jobs = {k: v for k, v in self._jobs.items() if v is not job}
                self._write(job.anchor, reading)
                self._record_late_carryover(job.anchor, reading)
            self._done()

    @staticmethod
    def _warm_up(warm_up: Callable[[], object]) -> None:
        try:
            warm_up()
        except Exception:
            pass

    def _next(self) -> _Job | None:
        with self._wake:
            self._wake.wait_for(lambda: self._closing or (self._waiting and self._active < self._claim_limit))
            if self._closing:
                return None
            self._active += 1
            return self._waiting.popleft()

    @staticmethod
    def _terminal(job: _Job, status: str) -> None:
        if not job.terminal:
            job.terminal = True
            telemetry.record_metric("therapy_ser_turns_total", 1, {"path": job.path, "status": status})

    @staticmethod
    def _record_shadow_projections(reading: Reading) -> None:
        if reading.record is None or reading.status not in ("ok", "low_confidence"):
            return
        projections = project_v181_operating_points(reading.record)
        if projections is None:
            return
        live_tier: str | None = None
        if reading.status == "ok":
            validated = _validated_ok_scores(reading.record)
            if validated is not None:
                fields, _, _, top_label, scores = validated
                live_tier = summarize_v3_vocal_tone(
                    scores,
                    top_label=top_label,
                    dimensions=cast(Mapping[str, float] | None, fields.get("dimensions")),
                    frames=cast(list[Mapping[str, object]] | None, fields.get("frames")),
                ).tier
        for variant in ("conv04", "raw"):
            projected = projections[variant]
            proj_status = str(projected["status"])
            if live_tier is None or proj_status != "ok":
                agreement = "not_applicable"
            elif projected["tier"] == live_tier:
                agreement = "same_tier"
            else:
                agreement = "different_tier"
            telemetry.record_metric(
                "therapy_ser_shadow_projections_total",
                1,
                {"variant": variant, "status": proj_status, "agreement": agreement},
            )

    def _discard(self, job: _Job, reason: str) -> None:
        self._terminal(job, "shed")
        telemetry.record_metric("therapy_ser_shed_total", 1, {"reason": reason})

    def _read(self, job: _Job) -> Reading:
        try:
            claim = getattr(self._analyser, "analyze_recording", None)
            if job.recording is not None and callable(claim):
                analyze = cast(Callable[[str, EmotionRecording, bytes, str | None], tuple[str, dict[str, object]]], claim)
                job.path, record = analyze(job.account_id, job.recording, job.pcm16, job.language)
            else:
                job.path = "offline"
                record = (
                    self._analyser.analyze(job.pcm16, job.sample_rate_hz)
                    if job.language is None
                    else self._analyser.analyze(job.pcm16, job.sample_rate_hz, language=job.language)
                )
        except AnalysisShed as exc:
            with self._lock:
                if not job.dropped:
                    job.path = exc.path
                    if exc.reason == "stale_claim":
                        # The socket owner already accepted another claim for this turn.
                        job.terminal = True
                        telemetry.record_metric("therapy_ser_shed_total", 1, {"reason": "stale_claim"})
                    else:
                        self._discard(job, exc.reason)
            return Reading("busy" if exc.reason in ("queue_full", "capacity") else "unavailable")
        except AnalyserStarting:
            return Reading("starting")
        except Exception:
            return Reading("unavailable")
        status = _status(record)
        return Reading(status, None if status == "unusable" else record)

    def _write(self, anchor: object, reading: Reading) -> None:
        """Hand the record to the writer; the caller holds the lock."""
        if reading.status == "model_error" or reading.record is None or anchor is None:
            return
        if self._pending_writes >= MAX_WAITING + 1:
            self._counts["dropped.store_busy"] += 1
            telemetry.record_metric("therapy_ser_shed_total", 1, {"reason": "store_busy"})
            return
        record = dict(reading.record)
        self._pending_writes += 1
        self._busy += 1
        try:
            self._writer.submit(self._store_one, anchor, record)
        except RuntimeError:
            self._pending_writes -= 1
            self._busy -= 1

    def _store_one(self, anchor: object, record: dict[str, object]) -> None:
        reason = "stale_claim"
        try:
            inserted = self._store(anchor, record)
            stored = type(inserted) is int and inserted > 0
        except Exception:
            reason = "store_busy"
            stored = False
        with self._lock:
            if stored:
                self._counts["stored"] += 1
            else:
                self._counts[f"dropped.{reason}"] += 1
                telemetry.record_metric("therapy_ser_shed_total", 1, {"reason": reason})
            self._pending_writes -= 1
            self._done()

    def _done(self) -> None:
        self._busy -= 1
        if self._busy == 0:
            self._idle.notify_all()


class _Language(Enum):
    CONFIGURED = "configured"


_START_FAILURES = frozenset({
    "cache_dir", "missing_dependency", "model_unavailable", "model_load",
})


class SubprocessAnalyser:
    """SER in one long-lived child process, killed past any deadline and started again.

    One thread, started by `warm_up` or the first `analyze`, starts the child,
    waits up to `start_timeout_s` for it to load, and starts it again after it
    fails or dies: `restart_after_s` after the first failure, doubling with
    each failure in a row up to `max_restart_after_s`, and back to the first
    wait once a child has answered. So only one start is ever in flight, and a
    model that cannot load is not reloaded in a tight loop. Until a child is
    ready, `analyze` raises `AnalyserStarting` at once. The child runs SER's
    own worker, which compiles numerical code into `cache_dir` as it loads.
    """

    def __init__(
        self,
        python: str,
        *,
        profile: str = "fast",
        model_path: str | None = None,
        expected_sha256: str | None = None,
        language: str | None = None,
        min_duration_s: float = 0.3,
        max_duration_s: float = 120.0,
        max_threads: int = 2,
        cache_dir: str | None = None,
        start_timeout_s: float = 120.0,
        timeout_floor_s: float = 10.0,
        timeout_per_audio_second: float = 2.0,
        margin_s: float = 2.0,
        restart_after_s: float = 30.0,
        max_restart_after_s: float = 900.0,
        env: Mapping[str, str] | None = None,
        frame_mode: str | None = None,
        silence_rms_dbfs: float | None = None,
        phrase_pause_hops: int | None = None,
        phrase_min_active_hops: int | None = None,
        phrase_max_hops: int | None = None,
    ) -> None:
        framing = {
            "frame_mode": frame_mode,
            "silence_rms_dbfs": silence_rms_dbfs,
            "phrase_pause_hops": phrase_pause_hops,
            "phrase_min_active_hops": phrase_min_active_hops,
            "phrase_max_hops": phrase_max_hops,
        }
        self._command = [
            python,
            str(CHILD_SCRIPT),
            json.dumps(
                {
                    "profile": profile,
                    "model_path": model_path,
                    "expected_sha256": expected_sha256,
                    "min_duration_s": min_duration_s,
                    "max_duration_s": max_duration_s,
                    "max_threads": max_threads,
                    "cache_dir": cache_dir or default_cache_dir(os.environ),
                    "start_timeout_s": start_timeout_s,
                    "owner_pid": os.getpid(),
                    "timeout_floor_s": timeout_floor_s,
                    "timeout_per_audio_second": timeout_per_audio_second,
                    **{k: v for k, v in framing.items() if v is not None},
                }
            ),
        ]
        self.max_threads = max_threads
        self._language = language
        self.cache_dir = cache_dir or default_cache_dir(os.environ)
        self._env = dict(os.environ if env is None else env)
        self._start_timeout_s = start_timeout_s + margin_s
        self._timeout_floor_s = timeout_floor_s
        self._timeout_per_audio_second = timeout_per_audio_second
        self._margin_s = margin_s
        self._restart_after_s = restart_after_s
        self._max_restart_after_s = max_restart_after_s
        self._lock = threading.Lock()
        self._settled = threading.Condition(self._lock)
        self._stop = threading.Event()
        self._child: subprocess.Popen[bytes] | None = None
        self._loaded: subprocess.Popen[bytes] | None = None
        self._lines: queue.SimpleQueue[bytes] = queue.SimpleQueue()
        self._keeper: threading.Thread | None = None
        self._attempts = 0
        self._failures = 0
        self._startup_failure: str | None = None
        self._next_id = 0
        self._closed = False

    @property
    def child_pid(self) -> int | None:
        child = self._child
        return child.pid if child is not None else None

    @property
    def ready(self) -> bool:
        child = self._loaded
        return child is not None and child is self._child and child.poll() is None

    @property
    def availability(self) -> str:
        if self.ready:
            return "ready"
        return "unavailable" if self._startup_failure or self._closed else "starting"

    def warm_up(self) -> None:
        """Start the child if nothing has yet, and wait for its first load to end."""
        with self._settled:
            self._keep()
            self._settled.wait_for(
                lambda: self._attempts > 0 or self._closed, self._start_timeout_s + 5
            )

    def analyze(
        self, pcm16: bytes, sample_rate_hz: int, *,
        language: str | None | _Language = _Language.CONFIGURED,
    ) -> dict[str, object]:
        with self._lock:
            self._keep()
            if self._closed:
                raise AnalyserUnavailable("closed")
            child = self._loaded
            if child is None or child is not self._child or child.poll() is not None:
                if self._startup_failure:
                    raise AnalyserUnavailable(self._startup_failure)
                raise AnalyserStarting("the analyser child is not ready")
            self._next_id += 1
            request = {
                "id": self._next_id,
                "sample_rate_hz": sample_rate_hz,
                "language": self._language if language is _Language.CONFIGURED else language,
                "pcm16": base64.b64encode(pcm16).decode("ascii"),
            }
            duration_s = len(pcm16) / 2 / sample_rate_hz
            ends = time.monotonic() + (
                max(self._timeout_floor_s, self._timeout_per_audio_second * duration_s)
                + self._margin_s
            )
            self._send(child, json.dumps(request).encode("utf-8") + b"\n", ends)
            response = self._message(ends - time.monotonic())
            if response.get("id") != self._next_id:
                self._kill()
                raise AnalyserUnavailable("the analyser child answered out of turn")
            record = response.get("record")
            if not isinstance(record, dict):
                raise AnalyserUnavailable("the analyser refused the recording")
            self._failures = 0
            return cast(dict[str, object], record)

    def close(self) -> None:
        self._stop.set()
        child = self._child
        if child is not None:
            with contextlib.suppress(ProcessLookupError, PermissionError):
                os.killpg(child.pid, signal.SIGKILL)
        with self._lock:
            self._closed = True
            self._kill()
            self._settled.notify_all()
            keeper = self._keeper
        if keeper is not None and keeper is not threading.current_thread():
            keeper.join(5)

    def _keep(self) -> None:
        """Start the keeper thread once; the caller holds the lock."""
        if self._keeper is None and not self._closed:
            # The child ends with the thread that started it (PR_SET_PDEATHSIG),
            # so it is started from this thread, which lives as long as we do.
            self._keeper = threading.Thread(
                target=self._keep_running, name="emotion-analyser", daemon=True
            )
            self._keeper.start()

    def _keep_running(self) -> None:
        while not self._stop.wait(self._wait_before_start()):
            with self._lock:
                if self._closed:
                    return
                self._startup_failure = None
                started = self._start_child()
                if started is None:
                    self._startup_failure = "interpreter"
            loaded = started is not None and self._loads(*started)
            with self._settled:
                self._attempts += 1
                self._settled.notify_all()
            if loaded:
                assert started is not None
                started[0].wait()
            with self._lock:
                if started is not None and self._child is started[0]:
                    self._kill()
                if loaded:
                    self._startup_failure = "child_exited"
                self._failures += 1

    def _wait_before_start(self) -> float:
        with self._lock:
            if self._failures == 0:
                return 0.0
            return min(
                self._max_restart_after_s,
                self._restart_after_s * 2.0 ** min(self._failures - 1, 1023),
            )

    def _start_child(
        self,
    ) -> tuple[subprocess.Popen[bytes], "queue.SimpleQueue[bytes]"] | None:
        """Start a child; the caller holds the lock."""
        if self._child is not None:
            self._kill()
            if self.child_pid is not None:
                return None
        try:
            self._child = subprocess.Popen(
                self._command,
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.DEVNULL,
                env=self._env,
                close_fds=True,
                start_new_session=True,
            )
        except OSError:
            return None
        assert self._child.stdin is not None
        os.set_blocking(self._child.stdin.fileno(), False)
        self._lines = queue.SimpleQueue()
        threading.Thread(
            target=self._pump,
            args=(self._child, self._lines),
            name="emotion-child",
            daemon=True,
        ).start()
        return self._child, self._lines

    def _loads(
        self, child: subprocess.Popen[bytes], lines: "queue.SimpleQueue[bytes]"
    ) -> bool:
        """Wait, without the lock, for the child to say it loaded; True once it is ready."""
        reason = "startup_protocol"
        try:
            hello: object = json.loads(lines.get(timeout=self._start_timeout_s) or b"null")
        except queue.Empty:
            hello, reason = None, "startup_timeout"
        except ValueError:
            hello = None
        with self._lock:
            if child is not self._child or self._closed:
                return False
            if isinstance(hello, dict):
                envelope = cast(dict[str, object], hello)
                if envelope.get("ready") is True:
                    self._loaded = child
                    return True
                error = envelope.get("error")
                if isinstance(error, str) and error in _START_FAILURES:
                    reason = error
            self._startup_failure = reason
            self._kill()
            return False

    def _send(self, child: subprocess.Popen[bytes], data: bytes, ends: float) -> None:
        """Write a request within the deadline; a child that will not take it is killed."""
        assert child.stdin is not None
        fd = child.stdin.fileno()
        pending = memoryview(data)
        with selectors.DefaultSelector() as selector:
            selector.register(fd, selectors.EVENT_WRITE)
            while pending:
                remaining = ends - time.monotonic()
                if remaining <= 0:
                    self._kill()
                    raise AnalyserUnavailable("the analyser child overran its deadline")
                if not selector.select(timeout=remaining):
                    continue
                try:
                    pending = pending[os.write(fd, pending) :]
                except BlockingIOError:
                    continue
                except OSError as exc:
                    self._kill()
                    raise AnalyserUnavailable("the analyser child is gone") from exc

    def _message(self, timeout_s: float) -> dict[str, object]:
        try:
            if timeout_s <= 0:
                raise queue.Empty
            line = self._lines.get(timeout=timeout_s)
        except queue.Empty:
            self._kill()
            raise AnalyserUnavailable(
                "the analyser child overran its deadline"
            ) from None
        if not line:
            self._kill()
            raise AnalyserUnavailable("the analyser child died")
        try:
            message = json.loads(line)
        except ValueError:
            self._kill()
            raise AnalyserUnavailable(
                "the analyser child spoke out of protocol"
            ) from None
        if not isinstance(message, dict):
            self._kill()
            raise AnalyserUnavailable("the analyser child spoke out of protocol")
        return cast(dict[str, object], message)

    @staticmethod
    def _pump(
        child: subprocess.Popen[bytes], lines: "queue.SimpleQueue[bytes]"
    ) -> None:
        assert child.stdout is not None
        for line in child.stdout:
            lines.put(line)
        lines.put(b"")

    def _kill(self) -> None:
        child = self._child
        self._loaded = None
        if child is None:
            return
        # SER's own workers share the child's process group; end them with it.
        with contextlib.suppress(ProcessLookupError, PermissionError):
            os.killpg(child.pid, signal.SIGKILL)
        try:
            child.wait(5)
        except subprocess.TimeoutExpired:
            return
        self._child = None
        for stream in (child.stdin, child.stdout):
            if stream is not None:
                try:
                    stream.close()
                except OSError:
                    pass
