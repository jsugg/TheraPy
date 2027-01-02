"""Validated product interpretations, independent of SER's native labels."""

import json
import math
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import cast

from therapy.perception.emotion_adapter import TurnEmotion

LABEL_SET_8 = "labels:c6e1e67f97b725a52c927353a3b7fbd079e9219b6efc92cc495c98c416f3b718"
_DEFAULT_PATH = Path(__file__).with_name("emotion_mapping.json")


@dataclass(frozen=True)
class ProductEmotion:
    hint: str
    emotion: str
    valence: float | None
    arousal: float | None


def _mapping(value: object) -> Mapping[str, object]:
    if not isinstance(value, Mapping):
        raise ValueError("invalid emotion mapping object")
    fields = cast(Mapping[object, object], value)
    if not all(isinstance(key, str) and key.strip() for key in fields):
        raise ValueError("invalid emotion mapping key")
    return cast(Mapping[str, object], fields)


def _text(value: object) -> str:
    if (
        not isinstance(value, str)
        or not value.strip()
        or len(value) > 120
        or not value.isprintable()
    ):
        raise ValueError("invalid emotion mapping text")
    return value


def _dimension(value: object, minimum: float) -> float | None:
    if value is None:
        return None
    if (
        not isinstance(value, int | float)
        or isinstance(value, bool)
        or not minimum <= value <= 1
        or not math.isfinite(value)
    ):
        raise ValueError("invalid emotion mapping dimension")
    return float(value)


def _unique_object(pairs: list[tuple[str, object]]) -> dict[str, object]:
    result: dict[str, object] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("duplicate emotion mapping key")
        result[key] = value
    return result


class EmotionMapping:
    def __init__(self) -> None:
        self._sets: dict[str, dict[str, ProductEmotion]] = {}

    @classmethod
    def from_config(cls, config: Mapping[str, object]) -> "EmotionMapping":
        fields = _mapping(config)
        if (
            set(fields) != {"schema_version", "label_sets"}
            or type(fields["schema_version"]) is not int
            or fields["schema_version"] != 1
        ):
            raise ValueError("invalid emotion mapping schema")
        result = cls()
        for label_set_id, entries in _mapping(fields["label_sets"]).items():
            labels: dict[str, ProductEmotion] = {}
            for label, value in _mapping(entries).items():
                entry = _mapping(value)
                if set(entry) != {"hint", "emotion", "valence", "arousal"}:
                    raise ValueError("invalid emotion mapping entry")
                labels[label] = ProductEmotion(
                    _text(entry["hint"]),
                    _text(entry["emotion"]),
                    _dimension(entry["valence"], -1),
                    _dimension(entry["arousal"], 0),
                )
            if not labels:
                raise ValueError("empty emotion mapping label set")
            result._sets[label_set_id] = labels
        return result

    @classmethod
    def load(cls, path: Path | None = None) -> "EmotionMapping":
        """Missing, malformed or incompatible config disables every interpretation."""
        try:
            raw: object = json.loads(
                (path or _DEFAULT_PATH).read_text(encoding="utf-8"),
                object_pairs_hook=_unique_object,
            )
            return cls.from_config(_mapping(raw))
        except (OSError, ValueError):
            return cls()

    def project(self, reading: TurnEmotion) -> ProductEmotion | None:
        if reading.status != "ok" or reading.frame is None or reading.record is None:
            return None
        label_set_id, top = (
            reading.record.get("label_set_id"),
            reading.record.get("top_label"),
        )
        if not isinstance(label_set_id, str) or not isinstance(top, str):
            return None
        labels = self._sets.get(label_set_id)
        if labels is None or set(labels) != set(reading.frame.raw_labels):
            return None
        mapped = labels.get(top)
        if mapped is None:
            return None
        if (
            reading.record.get("schema_version") == "ser.utterance/v3"
            and (mapped.valence is None or mapped.arousal is None)
        ):
            raw_dims = reading.record.get("dimensions")
            if isinstance(raw_dims, Mapping):
                dims = cast(Mapping[object, object], raw_dims)
                try:
                    v3_valence = (
                        _dimension(dims.get("valence"), -1)
                        if mapped.valence is None
                        else mapped.valence
                    )
                    v3_arousal = (
                        _dimension(dims.get("arousal"), -1)
                        if mapped.arousal is None
                        else mapped.arousal
                    )
                except ValueError:
                    return None
                if v3_valence != mapped.valence or v3_arousal != mapped.arousal:
                    return ProductEmotion(
                        hint=mapped.hint,
                        emotion=mapped.emotion,
                        valence=v3_valence,
                        arousal=v3_arousal,
                    )
        return mapped
