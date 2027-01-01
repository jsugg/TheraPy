"""Grouped-mass, VAD, phrase-trajectory wording and v1.8.1 shadow projection.

Pure, dependency-free domain helpers for `ser.utterance/v3` (`LABEL_SET_8`)
readings:

1. Vocal-tone summary (`summarize_v3_vocal_tone`): replaces single-label
   turn averaging and steady-turn ambiguity noise with grouped family masses
   (`steady`, `negative`, `positive`), continuous VAD energy cues, and
   within-turn phrase trajectory shifts.
2. Zero-cost (`0 ms`, `0 MiB`) analytical operating-point projection
   (`project_v181_operating_points`): reconstructs the exact `conv04` and
   `raw` v1.8.1 Parakeet DynINT8 operating points from a live `nat` reading
   without mutating the stored record or running a second model.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Final, Literal, cast

#: SER's id for its eight labels ("labels:" + SHA-256 of their sorted JSON).
LABEL_SET_8: Final[str] = (
    "labels:c6e1e67f97b725a52c927353a3b7fbd079e9219b6efc92cc495c98c416f3b718"
)
#: Live v1.8.1 Parakeet DynINT8 `nat` artifact digest.
V181_PARAKEET_NAT_SHA256: Final[str] = (
    "320a9b6ce2f7571f944579fc3135f8cbd965f500a04f136e56ccbd73b1148627"
)

_LABELS_8: Final[tuple[str, ...]] = (
    "angry",
    "calm",
    "disgust",
    "fearful",
    "happy",
    "neutral",
    "sad",
    "surprised",
)
_STEADY_LABELS: Final[tuple[str, ...]] = ("neutral", "calm")
_NEGATIVE_LABELS: Final[tuple[str, ...]] = ("sad", "angry", "fearful", "disgust")
_POSITIVE_LABELS: Final[tuple[str, ...]] = ("happy", "surprised")
_NEGATIVE_WORDS: Final[dict[str, str]] = {
    "sad": "sad",
    "angry": "angry",
    "fearful": "fearful",
    "disgust": "disgusted",
}

#: Tie tolerance matching `ser_adapter.TOP_LABEL_MARGIN`.
_TOP_LABEL_MARGIN: Final[float] = 2e-6
#: Secondary negative color is named alongside primary when nearly tied.
_SPLIT_NEG_GAP: Final[float] = 0.08
_SPLIT_NEG_MIN: Final[float] = 0.15

#: Grouped-mass + VAD utterance-tier thresholds (calibrated on TheraPy 292).
_CLEAR_NEG_MASS: Final[float] = 0.52
_CLEAR_NEG_VALENCE_MASS: Final[float] = 0.45
_CLEAR_NEG_VALENCE_MAX: Final[float] = -0.22
_CLEAR_POS_MASS: Final[float] = 0.40
_SUBTLE_NEG_MASS: Final[float] = 0.42

#: VAD energy thresholds separating low-energy `sad` vs tense/sharp `angry`/`disgust`.
_LOW_ENERGY_AROUSAL_MAX: Final[float] = -0.48
_LOW_ENERGY_DOMINANCE_MAX: Final[float] = 0.0
_TENSE_AROUSAL_MIN: Final[float] = -0.38
_TENSE_DOMINANCE_MIN: Final[float] = 0.06

#: Within-turn phrase-trajectory shift thresholds.
_NEG_SHIFT_PEAK_MIN: Final[float] = 0.50
_NEG_SHIFT_EXCESS_MIN: Final[float] = 0.12
_NEG_MULTI_PHRASE_MIN: Final[float] = 0.48
_NEG_MULTI_PHRASE_COUNT: Final[int] = 2
_POS_SHIFT_PEAK_MIN: Final[float] = 0.45
_POS_SHIFT_EXCESS_MIN: Final[float] = 0.12
_STEADY_BOUNDARY_MIN: Final[float] = 0.55

#: Exact analytical calibration parameters linking `nat` -> `conv04` and `raw`.
_T_NAT: Final[float] = 1.14079360
_V181_CONFIDENCE_FLOOR: Final[float] = 0.30
_LOG_PROB_FLOOR: Final[float] = 1e-15

_V181_TARGETS: Final[dict[Literal["conv04", "raw"], tuple[float, Mapping[str, float]]]] = {
    "conv04": (
        1.22612803,
        {
            "angry": -0.075,
            "calm": 0.125,
            "disgust": -0.075,
            "fearful": -0.075,
            "happy": -0.075,
            "neutral": 0.325,
            "sad": -0.075,
            "surprised": -0.075,
        },
    ),
    "raw": (
        1.08666015,
        {
            "angry": -0.20584887,
            "calm": 0.35005724,
            "disgust": 0.16547887,
            "fearful": 0.14334553,
            "happy": -0.37797141,
            "neutral": -0.16607846,
            "sad": -0.03818994,
            "surprised": 0.12920702,
        },
    ),
}

type VocalTier = Literal["steady", "subtle_neg", "clear_neg", "clear_pos"]
type ShiftKind = Literal["none", "neg", "pos", "both"]
type ShadowVariant = Literal["conv04", "raw"]


@dataclass(frozen=True, slots=True)
class VocalMasses:
    """Three-family probability mass partition of SER's 8-label distribution."""

    steady: float
    negative: float
    positive: float


@dataclass(frozen=True, slots=True)
class VocalSummary:
    """Structured vocal-tone interpretation and prompt phrase for a v3 ok reading."""

    tier: VocalTier
    masses: VocalMasses
    shift: ShiftKind
    phrase: str


@dataclass(frozen=True, slots=True)
class OperatingPointProjection:
    """Analytical shadow verdict for a sibling v1.8.1 operating point."""

    variant: ShadowVariant
    status: Literal["ok", "low_confidence"]
    top_label: str
    confidence: float
    p_neg: float
    p_steady: float
    p_pos: float
    tier: VocalTier
    shift: ShiftKind
    approx: bool

    def to_dict(self) -> dict[str, object]:
        return {
            "status": self.status,
            "top_label": self.top_label,
            "confidence": round(self.confidence, 6),
            "p_neg": round(self.p_neg, 6),
            "p_steady": round(self.p_steady, 6),
            "p_pos": round(self.p_pos, 6),
            "tier": self.tier,
            "shift": self.shift,
            "approx": self.approx,
        }


def vocal_masses(scores: Mapping[str, float]) -> VocalMasses:
    """Partition an 8-class probability distribution into steady, negative, and positive mass."""
    return VocalMasses(
        steady=math.fsum(float(scores[label]) for label in _STEADY_LABELS),
        negative=math.fsum(float(scores[label]) for label in _NEGATIVE_LABELS),
        positive=math.fsum(float(scores[label]) for label in _POSITIVE_LABELS),
    )


def _extract_dimensions(value: object) -> tuple[float, float, float] | None:
    if not isinstance(value, Mapping):
        return None
    fields = cast(Mapping[object, object], value)
    if len(fields) != 3 or not all(axis in fields for axis in ("valence", "arousal", "dominance")):
        return None
    out: list[float] = []
    for axis in ("valence", "arousal", "dominance"):
        raw = fields[axis]
        if isinstance(raw, bool) or not isinstance(raw, int | float):
            return None
        num = float(raw)
        if not math.isfinite(num) or not -1.0 <= num <= 1.0:
            return None
        out.append(num)
    return out[0], out[1], out[2]


def _extract_scores_8(value: object) -> dict[str, float] | None:
    if not isinstance(value, Mapping):
        return None
    fields = cast(Mapping[object, object], value)
    if len(fields) != len(_LABELS_8) or not all(label in fields for label in _LABELS_8):
        return None
    parsed: dict[str, float] = {}
    for label in _LABELS_8:
        raw = fields[label]
        if isinstance(raw, bool) or not isinstance(raw, int | float):
            return None
        num = float(raw)
        if not math.isfinite(num) or not 0.0 <= num <= 1.0:
            return None
        parsed[label] = num
    if not math.isclose(math.fsum(parsed.values()), 1.0, rel_tol=0.0, abs_tol=1e-6):
        return None
    return parsed


def _classify_tier(masses: VocalMasses, valence: float | None) -> VocalTier:
    if masses.negative >= _CLEAR_NEG_MASS or (
        masses.negative >= _CLEAR_NEG_VALENCE_MASS
        and valence is not None
        and valence <= _CLEAR_NEG_VALENCE_MAX
    ):
        return "clear_neg"
    if masses.positive >= _CLEAR_POS_MASS:
        return "clear_pos"
    if masses.negative >= _SUBTLE_NEG_MASS:
        return "subtle_neg"
    return "steady"


def _energy_cue(dims: tuple[float, float, float] | None) -> str | None:
    if dims is None:
        return None
    _, arousal, dominance = dims
    if arousal <= _LOW_ENERGY_AROUSAL_MAX and dominance <= _LOW_ENERGY_DOMINANCE_MAX:
        return "low-energy / heavy"
    if arousal >= _TENSE_AROUSAL_MIN or dominance >= _TENSE_DOMINANCE_MIN:
        return "tense / sharp"
    return "subdued / strained"


def _negative_color(scores: Mapping[str, float], preferred: str | None = None) -> str:
    ranked = sorted(
        _NEGATIVE_LABELS,
        key=lambda lbl: (-float(scores[lbl]), lbl != preferred, _NEGATIVE_LABELS.index(lbl)),
    )
    primary = ranked[0]
    if (
        preferred in _NEGATIVE_WORDS
        and float(scores[primary]) - float(scores[preferred]) <= _TOP_LABEL_MARGIN
    ):
        primary = preferred
        ranked = [primary, *(lbl for lbl in ranked if lbl != primary)]
    secondary = ranked[1]
    primary_score = float(scores[primary])
    secondary_score = float(scores[secondary])
    if (
        secondary_score >= _SPLIT_NEG_MIN
        and primary_score - secondary_score < _SPLIT_NEG_GAP
    ):
        return f"{_NEGATIVE_WORDS[primary]} / {_NEGATIVE_WORDS[secondary]}"
    return _NEGATIVE_WORDS[primary]


def _negative_descriptor(
    scores: Mapping[str, float],
    dims: tuple[float, float, float] | None,
    *,
    preferred: str | None = None,
) -> str:
    color = _negative_color(scores, preferred=preferred)
    energy = _energy_cue(dims)
    return f"{energy} ({color})" if energy is not None else color


def _positive_descriptor(scores: Mapping[str, float]) -> str:
    if float(scores["happy"]) >= float(scores["surprised"]):
        return "upbeat (happy)"
    return "surprised"


def _position_bucket(index: int, total: int) -> str:
    rel = index / (total - 1) if total > 1 else 0.5
    if rel < 0.34:
        return "early in the turn"
    if rel <= 0.66:
        return "mid-turn"
    return "toward the end of the turn"


def _parse_frames(
    frames: Sequence[Mapping[str, object]] | None,
) -> list[tuple[dict[str, float], tuple[float, float, float] | None]]:
    if not frames:
        return []
    parsed: list[tuple[dict[str, float], tuple[float, float, float] | None]] = []
    for frame in frames:
        scores = _extract_scores_8(frame.get("labels"))
        if scores is None:
            return []
        dims = _extract_dimensions(frame.get("dimensions"))
        parsed.append((scores, dims))
    return parsed


def summarize_v3_vocal_tone(
    scores: Mapping[str, float],
    *,
    top_label: str,
    dimensions: Mapping[str, float] | None,
    frames: Sequence[Mapping[str, object]] | None,
) -> VocalSummary:
    """Build grouped-mass, VAD, and phrase-trajectory wording for a validated v3 ok record."""
    turn_masses = vocal_masses(scores)
    turn_dims = _extract_dimensions(dimensions)
    valence = turn_dims[0] if turn_dims is not None else None
    tier = _classify_tier(turn_masses, valence)

    turn_neg_desc = _negative_descriptor(scores, turn_dims, preferred=top_label)
    turn_pos_desc = _positive_descriptor(scores)

    parsed_frames = _parse_frames(frames)
    if len(parsed_frames) < 2:
        if tier == "clear_neg":
            phrase = turn_neg_desc
        elif tier == "clear_pos":
            phrase = turn_pos_desc
        elif tier == "subtle_neg":
            phrase = f"slightly {turn_neg_desc}, close to a steady baseline"
        else:
            phrase = "steady and conversational"
        return VocalSummary(tier=tier, masses=turn_masses, shift="none", phrase=phrase)

    frame_masses = [vocal_masses(f_scores) for f_scores, _ in parsed_frames]
    total = len(frame_masses)
    peak_neg_idx = max(range(total), key=lambda idx: frame_masses[idx].negative)
    peak_pos_idx = max(range(total), key=lambda idx: frame_masses[idx].positive)
    peak_neg = frame_masses[peak_neg_idx].negative
    peak_pos = frame_masses[peak_pos_idx].positive
    neg_hit_count = sum(1 for item in frame_masses if item.negative >= _NEG_MULTI_PHRASE_MIN)

    neg_shift = (
        peak_neg >= _NEG_SHIFT_PEAK_MIN
        and peak_neg - turn_masses.negative >= _NEG_SHIFT_EXCESS_MIN
    ) or (neg_hit_count >= _NEG_MULTI_PHRASE_COUNT)
    pos_shift = (
        peak_pos >= _POS_SHIFT_PEAK_MIN
        and peak_pos - turn_masses.positive >= _POS_SHIFT_EXCESS_MIN
    )

    peak_neg_scores, peak_neg_dims = parsed_frames[peak_neg_idx]
    peak_pos_scores, _ = parsed_frames[peak_pos_idx]
    peak_neg_desc = _negative_descriptor(peak_neg_scores, peak_neg_dims)
    peak_pos_desc = _positive_descriptor(peak_pos_scores)
    neg_pos = _position_bucket(peak_neg_idx, total)
    pos_pos = _position_bucket(peak_pos_idx, total)

    neg_rel = peak_neg_idx / (total - 1)
    pos_rel = peak_pos_idx / (total - 1)
    starts_steady = frame_masses[0].steady >= _STEADY_BOUNDARY_MIN
    starts_positive = frame_masses[0].positive >= _POS_SHIFT_PEAK_MIN
    ends_steady = frame_masses[-1].steady >= _STEADY_BOUNDARY_MIN

    shift_kind: ShiftKind = (
        "both"
        if neg_shift and pos_shift
        else "neg"
        if neg_shift
        else "pos"
        if pos_shift
        else "none"
    )

    if tier == "steady":
        neg_clause = (
            f"{peak_neg_desc} moments peaking {neg_pos}"
            if neg_hit_count >= _NEG_MULTI_PHRASE_COUNT
            else f"a brief {peak_neg_desc} shift {neg_pos}"
        )
        pos_clause = f"a brief {peak_pos_desc} shift {pos_pos}"
        if neg_shift and pos_shift:
            if neg_pos != pos_pos:
                if peak_pos_idx < peak_neg_idx:
                    phrase = f"mostly steady, with {pos_clause} and {neg_clause}"
                else:
                    phrase = f"mostly steady, with {neg_clause} and {pos_clause}"
            else:
                phrase = f"mostly steady, with {neg_clause}"
        elif neg_shift:
            phrase = f"mostly steady, with {neg_clause}"
        elif pos_shift:
            phrase = f"mostly steady, with {pos_clause}"
        else:
            phrase = "mostly steady and conversational throughout"
        return VocalSummary(tier=tier, masses=turn_masses, shift=shift_kind, phrase=phrase)

    if tier == "clear_neg":
        if starts_positive and pos_shift and peak_pos_idx < peak_neg_idx:
            phrase = f"{peak_pos_desc} at first, shifting {peak_neg_desc} {neg_pos}"
        elif starts_steady and neg_rel > 0.5:
            phrase = f"{peak_neg_desc}, starting steady before shifting {neg_pos}"
        elif ends_steady and neg_rel < 0.34:
            phrase = (
                f"{peak_neg_desc}, most noticeable {neg_pos} before steadying toward the end"
            )
        else:
            phrase = turn_neg_desc
        return VocalSummary(tier=tier, masses=turn_masses, shift=shift_kind, phrase=phrase)

    if tier == "subtle_neg":
        if starts_positive and pos_shift and peak_pos_idx < peak_neg_idx:
            phrase = f"{peak_pos_desc} at first, shifting {peak_neg_desc} {neg_pos}"
        elif starts_steady and neg_rel > 0.5:
            phrase = f"mostly steady at first, with a subtle {peak_neg_desc} shift {neg_pos}"
        elif neg_shift:
            phrase = f"slightly {turn_neg_desc}, with a stronger {peak_neg_desc} moment {neg_pos}"
        else:
            phrase = f"slightly {turn_neg_desc}, close to a steady baseline"
        return VocalSummary(tier=tier, masses=turn_masses, shift=shift_kind, phrase=phrase)

    # tier == "clear_pos"
    if neg_shift:
        phrase = f"{turn_pos_desc} overall, with a brief {peak_neg_desc} shift {neg_pos}"
    elif starts_steady and pos_rel > 0.5:
        verb = "brightening" if turn_pos_desc.startswith("upbeat") else "shifting"
        phrase = f"{turn_pos_desc}, starting steady before {verb} {pos_pos}"
    else:
        phrase = turn_pos_desc
    return VocalSummary(tier=tier, masses=turn_masses, shift=shift_kind, phrase=phrase)


def _project_distribution(
    scores: Mapping[str, float],
    *,
    t_dst: float,
    delta_b: Mapping[str, float],
) -> dict[str, float]:
    logits = {
        label: (_T_NAT * math.log(max(scores[label], _LOG_PROB_FLOOR)) + delta_b[label])
        / t_dst
        for label in _LABELS_8
    }
    peak = max(logits.values())
    exps = {label: math.exp(value - peak) for label, value in logits.items()}
    total = math.fsum(exps.values())
    return {label: value / total for label, value in exps.items()}


def _frame_duration(frame: Mapping[str, object]) -> float | None:
    start, end = frame.get("start_s"), frame.get("end_s")
    if (
        isinstance(start, bool)
        or isinstance(end, bool)
        or not isinstance(start, int | float)
        or not isinstance(end, int | float)
    ):
        return None
    s_val, e_val = float(start), float(end)
    if not (math.isfinite(s_val) and math.isfinite(e_val)):
        return None
    return max(e_val - s_val, 0.0)


def _project_one_variant(
    variant: ShadowVariant,
    *,
    frame_inputs: list[tuple[float, dict[str, float], Mapping[str, object] | None]] | None,
    fallback_scores: dict[str, float] | None,
    utterance_dims: Mapping[str, float] | None,
) -> OperatingPointProjection:
    t_dst, delta_b = _V181_TARGETS[variant]
    if frame_inputs is not None:
        projected_frames: list[dict[str, object]] = []
        weights: list[float] = []
        for dur, f_scores, f_dims in frame_inputs:
            proj = _project_distribution(f_scores, t_dst=t_dst, delta_b=delta_b)
            projected_frames.append({"labels": proj, "dimensions": f_dims})
            weights.append(dur)
        weight_sum = math.fsum(weights)
        if weight_sum <= 0.0:
            weights = [1.0] * len(projected_frames)
            weight_sum = float(len(projected_frames))
        agg = {
            label: math.fsum(
                w * cast(dict[str, float], frame["labels"])[label]
                for w, frame in zip(weights, projected_frames, strict=True)
            )
            / weight_sum
            for label in _LABELS_8
        }
        approx = False
    else:
        assert fallback_scores is not None
        agg = _project_distribution(fallback_scores, t_dst=t_dst, delta_b=delta_b)
        projected_frames = []
        approx = True

    top_label = max(_LABELS_8, key=lambda lbl: agg[lbl])
    confidence = agg[top_label]
    status: Literal["ok", "low_confidence"] = (
        "ok" if confidence >= _V181_CONFIDENCE_FLOOR else "low_confidence"
    )
    summary = summarize_v3_vocal_tone(
        agg,
        top_label=top_label,
        dimensions=utterance_dims,
        frames=projected_frames if projected_frames else None,
    )
    return OperatingPointProjection(
        variant=variant,
        status=status,
        top_label=top_label,
        confidence=confidence,
        p_neg=summary.masses.negative,
        p_steady=summary.masses.steady,
        p_pos=summary.masses.positive,
        tier=summary.tier,
        shift=summary.shift,
        approx=approx,
    )


def project_v181_operating_points(
    record: Mapping[str, object],
) -> dict[str, dict[str, object]] | None:
    """Analytically project a live v1.8.1 `nat` reading onto `conv04` and `raw`.

    Returns `None` for any non-`nat`, non-`LABEL_SET_8`, non-scored, or malformed
    record. Never mutates `record`.
    """
    if (
        record.get("model_sha256") != V181_PARAKEET_NAT_SHA256
        or record.get("label_set_id") != LABEL_SET_8
    ):
        return None
    status = record.get("status")
    if status not in ("ok", "low_confidence"):
        return None

    raw_dims = record.get("dimensions")
    utterance_dims = (
        cast(Mapping[str, float], raw_dims)
        if _extract_dimensions(raw_dims) is not None
        else None
    )

    frame_inputs: list[tuple[float, dict[str, float], Mapping[str, object] | None]] | None = None
    fallback_scores: dict[str, float] | None = None

    raw_frames = record.get("frames")
    if isinstance(raw_frames, list) and raw_frames:
        collected: list[tuple[float, dict[str, float], Mapping[str, object] | None]] = []
        for raw_frame in cast(list[object], raw_frames):
            if not isinstance(raw_frame, Mapping):
                return None
            frame_map = cast(Mapping[str, object], raw_frame)
            dur = _frame_duration(frame_map)
            f_scores = _extract_scores_8(frame_map.get("labels"))
            if dur is None or f_scores is None:
                return None
            f_dims_raw = frame_map.get("dimensions")
            f_dims = (
                cast(Mapping[str, object], f_dims_raw)
                if _extract_dimensions(f_dims_raw) is not None
                else None
            )
            collected.append((dur, f_scores, f_dims))
        frame_inputs = collected
    elif status == "low_confidence":
        withheld = record.get("unaccepted_model_output")
        if not isinstance(withheld, Mapping):
            return None
        withheld_map = cast(Mapping[str, object], withheld)
        fallback_scores = _extract_scores_8(withheld_map.get("scores"))
        if fallback_scores is None:
            return None
        if utterance_dims is None:
            w_dims = withheld_map.get("dimensions")
            if _extract_dimensions(w_dims) is not None:
                utterance_dims = cast(Mapping[str, float], w_dims)
    else:
        return None

    return {
        variant: _project_one_variant(
            variant,
            frame_inputs=frame_inputs,
            fallback_scores=fallback_scores,
            utterance_dims=utterance_dims,
        ).to_dict()
        for variant in ("conv04", "raw")
    }
