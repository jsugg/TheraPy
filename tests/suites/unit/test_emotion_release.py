"""Pinned SER acceptance contract."""

from pathlib import Path

import pytest

from tests.utils.fake_ser import ser_record
from therapy.perception.ser_adapter import (
    _status,  # pyright: ignore[reportPrivateUsage]
)


@pytest.mark.parametrize("schema", ["ser.utterance/v1", "future", None])
def test_old_or_unknown_schemas_cannot_produce_a_reading(schema: str | None) -> None:
    record = ser_record(confidence=0.95)
    record["schema_version"] = schema
    assert _status(record) == "unusable"


def test_below_confidence_floor_is_no_reading() -> None:
    record = ser_record(confidence=0.89)
    record["schema_version"] = "ser.utterance/v2"
    assert _status(record) == "low_confidence"


def test_the_floor_accepts_a_v2_reading() -> None:
    record = ser_record(confidence=0.9)
    record["schema_version"] = "ser.utterance/v2"
    assert _status(record) == "ok"


@pytest.mark.parametrize(
    ("schema", "confidence", "reason", "stored_count"),
    [
        ("ser.utterance/v1", 0.95, "unusable", 0),
        ("ser.utterance/v2", 0.61, "low_confidence", 1),
    ],
)
def test_old_contract_values_have_counted_outcomes(
    schema: str, confidence: float, reason: str, stored_count: int
) -> None:
    from tests.utils.fake_ser import FakeAnalyser
    from therapy.perception.ser_adapter import EmotionReadings

    class Released(FakeAnalyser):
        def analyze(
            self, pcm16: bytes, sample_rate_hz: int, *, language: str | None = None
        ) -> dict[str, object]:
            record = ser_record(confidence=confidence)
            record["schema_version"] = schema
            return record

    stored: list[dict[str, object]] = []
    readings = EmotionReadings(
        Released(), lambda anchor, record: stored.append(record) or len(stored)
    )
    try:
        readings.start("c", bytes(32000))
        assert readings.wait_idle(5)
        assert readings.at_boundary("c", 1).status == reason
        assert readings.wait_idle(5)
        assert readings.counts()["analysed." + reason] == 1
        assert len(stored) == stored_count
    finally:
        readings.close()


def test_child_receives_configured_language(tmp_path: Path) -> None:
    from tests.suites.unit.test_ser_adapter import (
        _child,  # pyright: ignore[reportPrivateUsage]
        _seen,  # pyright: ignore[reportPrivateUsage]
    )

    analyser = _child(tmp_path, [], language="en")
    try:
        analyser.warm_up()
        analyser.analyze(bytes(32000), 16000)
        assert _seen(tmp_path)[0]["language"] == "en"
    finally:
        analyser.close()


def test_internal_worker_replacement_runs_under_the_cache_lock(tmp_path: Path) -> None:
    from tests.suites.unit.test_ser_adapter import (
        _child,  # pyright: ignore[reportPrivateUsage]
        _reap,  # pyright: ignore[reportPrivateUsage]
        _seen,  # pyright: ignore[reportPrivateUsage]
        _workers,  # pyright: ignore[reportPrivateUsage]
    )

    analyser = _child(tmp_path, ["spawn"], nested=True)
    try:
        analyser.warm_up()
        analyser.analyze(bytes(32000), 16000)
        assert _seen(tmp_path)[0]["cache_lock_held"] is True
    finally:
        analyser.close()
        _reap(_workers(tmp_path))


def test_the_image_installs_the_emotion_extra() -> None:
    dockerfile = (Path(__file__).resolve().parents[3] / "Dockerfile").read_text()
    syncs = [line for line in dockerfile.splitlines() if line.startswith("RUN uv sync")]
    assert syncs == [
        "RUN uv sync --frozen --no-install-project --extra emotion",
        "RUN uv sync --frozen --extra emotion",
    ]
