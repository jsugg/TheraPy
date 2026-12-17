from typing import Any

import pytest

from tests.utils.fake_ser import ser_record
from therapy.perception.ser_adapter import (
    _status,  # pyright: ignore[reportPrivateUsage]
)


def native(status: str) -> dict[str, Any]:
    record: dict[str, Any] = ser_record(status, confidence=0.55)
    record["schema_version"] = "ser.utterance/v3"
    dimensions = {"valence": -0.2, "arousal": 0.1, "dominance": 1}
    record["dimensions"] = dimensions if status == "ok" else None
    record["uncertainty"] = None
    if status == "ok":
        record["frames"][0]["dimensions"] = dimensions
        record["uncertainty"] = {
            "entropy": 1.7,
            "normalized_entropy": 0.8,
            "top2_margin": 0.4,
        }
    if status in {"low_confidence", "language_unproven"}:
        record["unaccepted_model_output"]["dimensions"] = dimensions
    return record


@pytest.mark.parametrize(
    "status", ["ok", "low_confidence", "language_unproven", "silent"]
)
def test_v3_native_decisions_survive_projection(status: str) -> None:
    assert _status(native(status)) == status


@pytest.mark.parametrize(
    ("status", "change"),
    [
        ("ok", "frame"),
        ("ok", "dimensions"),
        ("ok", "uncertainty"),
        ("language_unproven", "withheld"),
        ("silent", "uncertainty"),
    ],
)
def test_invalid_dimensions_and_uncertainty_are_unusable(
    status: str, change: str
) -> None:
    record = native(status)
    if change == "frame":
        record["frames"][0]["dimensions"] = None
    elif change == "dimensions":
        record["dimensions"]["arousal"] = -1.01
    elif change == "withheld":
        record["unaccepted_model_output"]["dimensions"]["dominance"] = True
    elif status == "ok":
        record["uncertainty"]["entropy"] = float("nan")
    else:
        record.pop("uncertainty")
    assert _status(record) == "unusable"


def test_product_projection_rejects_a_malformed_v3_frame_without_rewriting_it() -> None:
    from therapy.perception.emotion_adapter import from_record

    raw = native("ok")
    raw["frames"][0]["dimensions"] = {"unexpected": 0.1}
    result = from_record("turn", 0, 1, raw)
    assert result.status == "unusable"
    assert result.frame is None
    assert result.record == raw


def test_v3_record_without_embedded_confidence_floor_still_applies_adapter_floor() -> None:
    """An uncalibrated v3 record with confidence_floor=None must not bypass the 0.9 fallback floor,
    and a malformed non-None confidence_floor is rejected as unusable."""
    uncalibrated = native("ok")
    uncalibrated["confidence_floor"] = None
    assert _status(uncalibrated) == "low_confidence"

    calibrated = native("ok")
    calibrated["confidence_floor"] = 0.3
    assert _status(calibrated) == "ok"

    for bad_floor in (True, -0.1, 1.1, float("nan"), "0.3"):
        malformed = native("ok")
        malformed["confidence_floor"] = bad_floor
        assert _status(malformed) == "unusable"
