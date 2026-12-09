"""Contracts for the AC-1 probes' named source-drain release conjuncts."""

from __future__ import annotations

import pytest

from tests.utils.ac1_release import (
    EXACT_ANCHOR_BOUNDARY,
    MONITOR_DRAIN_SAMPLES,
    TOLERANT_MATCH_BOUNDARY,
    release_drain_checks,
    release_witness,
    stimulus_end,
)

_EXPECTED = 25_760
_ANCHOR = 2_496
_SOUND_END = _ANCHOR + _EXPECTED


def _scenario(boundary: object, released: object) -> dict[str, object]:
    return {
        "pointerReleased": released is not None,
        "releaseBoundary": boundary,
        "monitorSamplesAtRelease": released,
        "error": None,
    }


def _monitor(anchor: object, completed: object) -> dict[str, object]:
    return {"anchorAt": anchor, "fullMatchCompletedAt": completed, "fullMatchAt": 1}


def test_the_stimulus_end_is_the_completion_index_before_the_anchor_estimate() -> None:
    """A completed tolerant match already counts every insert and drop."""
    assert stimulus_end(_monitor(_ANCHOR, _SOUND_END + 160), _EXPECTED) == (
        _SOUND_END + 160
    )
    assert stimulus_end(_monitor(_ANCHOR, None), _EXPECTED) == _SOUND_END
    assert stimulus_end(_monitor(None, None), _EXPECTED) is None


@pytest.mark.parametrize(
    ("anchor", "completed", "released"),
    [
        (_ANCHOR, _SOUND_END, _SOUND_END + MONITOR_DRAIN_SAMPLES),
        # A monitor drop ends the stimulus 160 samples before the anchor's estimate.
        (_ANCHOR, _SOUND_END - 160, _SOUND_END - 160 + MONITOR_DRAIN_SAMPLES),
        # The full match is reported, never required, while the anchor stands.
        (_ANCHOR, None, _SOUND_END + MONITOR_DRAIN_SAMPLES),
    ],
    ids=["exact", "monitor_drop", "no_full_match"],
)
def test_an_exact_anchor_release_a_drain_past_the_end_holds_every_conjunct(
    anchor: int, completed: int | None, released: int
) -> None:
    checks = release_drain_checks(
        _scenario(EXACT_ANCHOR_BOUNDARY, released),
        _monitor(anchor, completed),
        _EXPECTED,
    )

    assert checks == {
        "release_on_source_drain": True,
        "exact_anchor_release_margin": True,
        "tolerant_match_release_margin": True,
    }


@pytest.mark.parametrize(
    ("anchor", "completed", "released"),
    [
        (_ANCHOR, _SOUND_END, _SOUND_END + MONITOR_DRAIN_SAMPLES - 1),
        # Inserts after the anchor: the anchor estimate fired before the true end.
        (_ANCHOR, _SOUND_END + 26 * 160, _SOUND_END + MONITOR_DRAIN_SAMPLES),
        (None, _SOUND_END, _SOUND_END + MONITOR_DRAIN_SAMPLES),
    ],
    ids=["one_sample_short", "inserts_outran_the_anchor", "no_anchor"],
)
def test_an_exact_anchor_release_short_of_its_margin_fails_its_named_conjunct(
    anchor: int | None, completed: int | None, released: int
) -> None:
    checks = release_drain_checks(
        _scenario(EXACT_ANCHOR_BOUNDARY, released),
        _monitor(anchor, completed),
        _EXPECTED,
    )

    assert checks["release_on_source_drain"] is True
    assert checks["exact_anchor_release_margin"] is False
    assert checks["tolerant_match_release_margin"] is True


def test_a_tolerant_release_a_drain_past_its_completion_holds_every_conjunct() -> None:
    completed = _SOUND_END + 320
    checks = release_drain_checks(
        _scenario(TOLERANT_MATCH_BOUNDARY, completed + MONITOR_DRAIN_SAMPLES),
        _monitor(None, completed),
        _EXPECTED,
    )

    assert all(checks.values()), checks


@pytest.mark.parametrize(
    ("anchor", "completed", "released"),
    [
        (None, _SOUND_END, _SOUND_END + MONITOR_DRAIN_SAMPLES - 1),
        (_ANCHOR, _SOUND_END, _SOUND_END + MONITOR_DRAIN_SAMPLES),
        (None, None, _SOUND_END + MONITOR_DRAIN_SAMPLES),
    ],
    ids=["one_sample_short", "exact_anchor_present", "no_completion"],
)
def test_a_tolerant_release_outside_its_rule_fails_only_its_named_conjunct(
    anchor: int | None, completed: int | None, released: int
) -> None:
    checks = release_drain_checks(
        _scenario(TOLERANT_MATCH_BOUNDARY, released),
        _monitor(anchor, completed),
        _EXPECTED,
    )

    assert checks["release_on_source_drain"] is True
    assert checks["exact_anchor_release_margin"] is True
    assert checks["tolerant_match_release_margin"] is False


@pytest.mark.parametrize(
    ("boundary", "released"),
    [
        (None, None),
        ("diagnostic_deadline", _SOUND_END + MONITOR_DRAIN_SAMPLES),
        (["monitor_count_drain"], _SOUND_END + MONITOR_DRAIN_SAMPLES),
        (EXACT_ANCHOR_BOUNDARY, True),
        (EXACT_ANCHOR_BOUNDARY, -1),
    ],
    ids=[
        "unreleased",
        "foreign_boundary",
        "unhashable_boundary",
        "boolean",
        "negative",
    ],
)
def test_an_unregistered_or_unreleased_boundary_is_not_a_source_drain_release(
    boundary: object, released: object
) -> None:
    scenario = _scenario(boundary, released)
    scenario["pointerReleased"] = True
    checks = release_drain_checks(scenario, _monitor(_ANCHOR, _SOUND_END), _EXPECTED)

    assert checks["release_on_source_drain"] is False


def test_the_witness_reports_the_path_margin_and_positions() -> None:
    completed = _SOUND_END + 320
    monitor = _monitor(None, completed) | {
        "insertPositions": [{"buffers": 1, "expectedAt": 100, "monitorAt": 2_596}],
        "dropPositions": [],
        "anchorBreak": {"monitorAt": 2_596, "anchorProgress": 100},
    }
    witness = release_witness(
        _scenario(TOLERANT_MATCH_BOUNDARY, completed + 4_100), monitor, _EXPECTED
    )

    assert witness["tolerant"] is True
    assert witness["stimulus_end"] == completed
    assert witness["margin_samples"] == 4_100
    assert witness["insert_positions"] == monitor["insertPositions"]
    assert witness["anchor_break"] == monitor["anchorBreak"]
    assert witness["checks"] == {
        "release_on_source_drain": True,
        "exact_anchor_release_margin": True,
        "tolerant_match_release_margin": True,
    }
