"""Capture-loss attribution between the app sink and independent monitor."""

from __future__ import annotations

from typing import cast

from tests.utils.capture_attribution import attribute_capture_loss


def _expected(samples: int = 24_000) -> list[int]:
    """Return deterministic nonzero PCM whose local windows are unique."""
    return [((index * 73) % 30_000) + 1 for index in range(samples)]


def _drop(
    expected: list[int], at: int, length: int, *, inserted_zeros: int = 0
) -> list[int]:
    """Drop one expected region and optionally insert silence at its break."""
    return expected[:at] + [0] * inserted_zeros + expected[at + length :]


def _region(evidence: dict[str, object], consumer: str) -> dict[str, object]:
    """Return one asserted loss-region evidence mapping."""
    value = evidence[consumer]
    assert isinstance(value, dict)
    return cast("dict[str, object]", value)


def test_app_exact_is_attributed_as_app_exact() -> None:
    expected = _expected()

    result = attribute_capture_loss(expected, expected, expected)

    assert result.kind == "app_exact"
    assert result.evidence["app"] == {
        "location": 0,
        "break_index": None,
        "resume_index": None,
        "zero_run_length": 0,
        "inserts": [],
        "drops": [],
    }


def test_app_exact_with_two_buffer_insert_is_attributed_as_app_exact() -> None:
    expected = _expected()
    app = expected[:1_000] + [0] * 320 + expected[1_000:]

    result = attribute_capture_loss(expected, app, expected)

    assert result.kind == "app_exact"
    assert result.evidence["app"] == {
        "location": 0,
        "break_index": None,
        "resume_index": None,
        "zero_run_length": 0,
        "inserts": ["320@1000"],
        "drops": [],
    }


def test_one_reported_drop_is_attributed_as_app_exact_with_evidence() -> None:
    expected = _expected()
    app = _drop(expected, 1_000, 160)

    result = attribute_capture_loss(expected, app, expected)

    assert result.kind == "app_exact"
    assert result.evidence["app"] == {
        "location": 0,
        "break_index": None,
        "resume_index": None,
        "zero_run_length": 0,
        "inserts": [],
        "drops": ["drop160@1000"],
    }


def test_one_reported_drop_and_insert_are_attributed_as_app_exact() -> None:
    expected = _expected()
    app = _drop(expected, 1_000, 160)
    app = app[:2_000] + [0] * 160 + app[2_000:]

    result = attribute_capture_loss(expected, app, expected)

    assert result.kind == "app_exact"
    assert _region(result.evidence, "app")["drops"] == ["drop160@1000"]
    assert _region(result.evidence, "app")["inserts"] == ["160@2160"]


def test_a_second_160_sample_drop_is_attributed_as_app_loss() -> None:
    expected = _expected()
    app = expected[:1_000] + expected[1_160:5_000] + expected[5_160:]

    result = attribute_capture_loss(expected, app, expected)

    assert result.kind == "app_loss"
    assert _region(result.evidence, "app")["drops"] == ["drop160@1000"]
    assert _region(result.evidence, "app")["break_index"] == 5_000
    assert _region(result.evidence, "app")["resume_index"] == 5_160


def test_app_drop_with_exact_monitor_is_attributed_as_app_loss() -> None:
    expected = _expected()
    app = _drop(expected, 1_000, 480)

    result = attribute_capture_loss(expected, app, expected)

    assert result.kind == "app_loss"
    assert _region(result.evidence, "app")["break_index"] == 1_000
    assert _region(result.evidence, "app")["resume_index"] == 1_480


def test_identical_480_sample_drop_in_both_is_attributed_as_upstream_loss() -> None:
    expected = _expected()
    capture = _drop(expected, 1_000, 480)

    result = attribute_capture_loss(expected, capture, capture)

    assert result.kind == "upstream_loss"
    assert _region(result.evidence, "app")["resume_index"] == 1_480
    assert _region(result.evidence, "monitor")["resume_index"] == 1_480


def test_identical_long_loss_with_zeros_is_attributed_as_upstream_loss() -> None:
    expected = _expected()
    capture = _drop(expected, 1_000, 1_760, inserted_zeros=480)

    result = attribute_capture_loss(expected, capture, capture)

    assert result.kind == "upstream_loss"
    assert _region(result.evidence, "app")["resume_index"] == 2_760
    assert _region(result.evidence, "app")["zero_run_length"] == 480
    assert _region(result.evidence, "monitor")["zero_run_length"] == 480


def test_monitor_drop_after_app_resume_is_attributed_as_app_loss() -> None:
    expected = _expected()
    app = _drop(expected, 1_000, 480)
    monitor = _drop(expected, 20_000, 480)

    result = attribute_capture_loss(expected, app, monitor)

    assert result.kind == "app_loss"
    assert _region(result.evidence, "monitor")["break_index"] == 20_000


def test_monitor_drop_before_app_drop_is_unattributed() -> None:
    expected = _expected()
    monitor = _drop(expected, 500, 480)
    app = _drop(expected, 9_000, 480)

    result = attribute_capture_loss(expected, app, monitor)

    assert result.kind == "unattributed"


def test_missing_monitor_pcm_is_unattributed() -> None:
    expected = _expected()
    app = _drop(expected, 1_000, 480)

    result = attribute_capture_loss(expected, app, None)

    assert result.kind == "unattributed"
    assert result.evidence["monitor"] is None


def test_a_shared_loss_is_upstream_even_when_one_consumer_glitches_again_soon() -> None:
    """Measured at `14225cd`: same resume, one buffer apart, a second insert after.

    The app lost 11808..12287; the monitor lost 11648..12287 and then took a
    whole-buffer insert 100 samples after resuming. Every sample the app lost the
    monitor lost too, so the loss is upstream of both.
    """
    expected = _expected()
    app = _drop(expected, 11_808, 480)
    resumed = _drop(expected, 11_648, 640)
    monitor = resumed[:11_748] + [0] * 160 + resumed[11_748:]

    result = attribute_capture_loss(expected, app, monitor)

    assert _region(result.evidence, "app")["resume_index"] == 12_288
    assert _region(result.evidence, "monitor")["resume_index"] == 12_288
    assert result.kind == "upstream_loss"
