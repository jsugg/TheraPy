import json
from pathlib import Path
from typing import Any

import pytest

from tests.utils.fake_ser import ser_record
from therapy.perception.ser_adapter import (
    _status,  # pyright: ignore[reportPrivateUsage]
)

FIXTURES = Path(__file__).resolve().parents[2] / "fixtures" / "ser_v3"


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


def recorded(status: str) -> dict[str, Any]:
    """A record written by a SER v1.7.1 candidate for a public test clip."""
    return json.loads((FIXTURES / f"{status}.json").read_text(encoding="utf-8"))


def test_v171_records_validate_as_written() -> None:
    assert _status(recorded("ok")) == "ok"
    low = recorded("low_confidence")
    assert low["dimensions"] is not None
    assert _status(low) == "low_confidence"


def test_v170_low_confidence_without_top_level_dimensions_still_validates() -> None:
    low = recorded("low_confidence")
    low["dimensions"] = None
    assert _status(low) == "low_confidence"


@pytest.mark.parametrize(
    "change",
    [
        "uncertainty",
        "out_of_range",
        "nan",
        "infinite",
        "boolean",
        "missing_axis",
        "extra_axis",
        "not_an_object",
        "language_unproven",
        "failure_status",
    ],
)
def test_v171_low_confidence_shape_rejects_what_the_contract_forbids(change: str) -> None:
    record = recorded("low_confidence")
    dimensions = record["dimensions"]
    if change == "uncertainty":
        record["uncertainty"] = recorded("ok")["uncertainty"]
    elif change == "out_of_range":
        dimensions["arousal"] = 1.01
    elif change == "nan":
        dimensions["valence"] = float("nan")
    elif change == "infinite":
        dimensions["dominance"] = float("-inf")
    elif change == "boolean":
        dimensions["dominance"] = True
    elif change == "missing_axis":
        del dimensions["dominance"]
    elif change == "extra_axis":
        dimensions["tension"] = 0.1
    elif change == "not_an_object":
        record["dimensions"] = [0.1, 0.2, 0.3]
    elif change == "language_unproven":
        record["status"] = "language_unproven"
    else:
        record["status"] = "timeout"
        del record["unaccepted_model_output"]
    assert _status(record) == "unusable"


def test_a_failure_status_with_dimensions_is_unusable() -> None:
    record = native("silent")
    record["dimensions"] = {"valence": 0.0, "arousal": 0.0, "dominance": 0.0}
    assert _status(record) == "unusable"
