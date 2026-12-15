"""Per-turn product boundary for the existing SER analyser contract.

The live coordinator owns scheduling and deadlines. This synchronous adapter
is for bounded backends and offline re-analysis; it starts no SER processes.
"""

import math
import sys
from collections.abc import Mapping
from copy import deepcopy
from dataclasses import dataclass
from typing import Protocol, cast

from therapy.perception.emotion import EmotionFrame

SAMPLE_RATE_HZ = 16_000
_STATUSES = frozenset(
    {
        "ok",
        "too_short",
        "too_long",
        "silent",
        "unreadable",
        "timeout",
        "model_error",
        "low_confidence",
        "language_unproven",
    }
)


class Analyser(Protocol):
    def analyze(self, pcm16: bytes, sample_rate_hz: int) -> object: ...


@dataclass(frozen=True)
class TurnEmotion:
    turn_id: str
    status: str
    frame: EmotionFrame | None = None
    record: Mapping[str, object] | None = None


def _probability(value: object) -> bool:
    return (
        isinstance(value, int | float)
        and not isinstance(value, bool)
        and 0 <= value <= 1
        and math.isfinite(value)
    )


def _copy_depth_is_safe(record: Mapping[str, object]) -> bool:
    # An ordinary container needs both deepcopy and its recursive copier on the stack.
    limit = sys.getrecursionlimit() // 2
    pending: list[tuple[object, int]] = [(record, 1)]
    while pending:
        value, depth = pending.pop()
        if isinstance(value, Mapping):
            children = cast(Mapping[object, object], value).values()
        elif isinstance(value, list | tuple):
            children = cast(list[object] | tuple[object, ...], value)
        else:
            continue
        if depth >= limit:
            return False
        pending.extend((child, depth + 1) for child in children)
    return True


def from_record(
    turn_id: str,
    start_s: float,
    end_s: float,
    record: Mapping[str, object],
) -> TurnEmotion:
    """Project an existing stored record without loading SER or altering its raw layer."""
    raw: dict[str, object] | None = None
    try:
        if not _copy_depth_is_safe(record):
            return TurnEmotion(turn_id, "unusable")
        raw = deepcopy(dict(record))
        status = raw.get("status")
        schema = raw.get("schema_version")
        if isinstance(schema, str) and schema.startswith("ser.utterance/"):
            from therapy.perception.ser_adapter import (
                _status,  # pyright: ignore[reportPrivateUsage]
            )

            status = _status(raw)
        if not isinstance(status, str) or status not in _STATUSES:
            return TurnEmotion(turn_id, "unusable", record=raw)
        if status != "ok":
            return TurnEmotion(turn_id, status, record=raw)
        version, label_set = raw.get("ser_version"), raw.get("label_set_id")
        labels, top = raw.get("labels"), raw.get("top_label")
        if (
            not isinstance(version, str)
            or not version.strip()
            or not isinstance(label_set, str)
            or not label_set.strip()
            or not isinstance(labels, dict)
            or not labels
            or not isinstance(top, str)
            or top not in labels
            or not _probability(raw.get("confidence"))
        ):
            return TurnEmotion(turn_id, "unusable", record=raw)
        scores = cast(dict[object, object], labels)
        if not all(
            isinstance(k, str) and k and _probability(v) for k, v in scores.items()
        ):
            return TurnEmotion(turn_id, "unusable", record=raw)
        frame = EmotionFrame(
            turn_id, start_s, end_s, version, dict(cast(dict[str, float], labels))
        )
        return TurnEmotion(turn_id, status, frame, raw)
    except (OverflowError, RecursionError):
        return TurnEmotion(turn_id, "unusable", record=raw)


class TurnEmotionAdapter:
    def __init__(self, backend: Analyser | None, *, enabled: bool = False) -> None:
        self._backend = backend
        self.enabled = enabled

    def analyze(self, turn_id: str, pcm16: bytes) -> TurnEmotion:
        if not self.enabled:
            return TurnEmotion(turn_id, "disabled")
        if self._backend is None:
            return TurnEmotion(turn_id, "unavailable")
        if len(pcm16) % 2:
            return TurnEmotion(turn_id, "unusable")
        try:
            raw = self._backend.analyze(pcm16, SAMPLE_RATE_HZ)
        except Exception:
            return TurnEmotion(turn_id, "unavailable")
        if not isinstance(raw, Mapping):
            return TurnEmotion(turn_id, "unusable")
        return from_record(
            turn_id,
            0.0,
            len(pcm16) / (2 * SAMPLE_RATE_HZ),
            cast(Mapping[str, object], raw),
        )
