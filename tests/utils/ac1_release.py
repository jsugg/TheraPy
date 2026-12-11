"""Verdict and witness for the AC-1 probes' source-drain pointer release.

Both source probes (`AC1_PROBE`, `SOURCE_RTC_PROBE`) release the hidden pointer
once their harness monitor has counted `MONITOR_DRAIN_SAMPLES` past the
stimulus's end. The end is where the insert-tolerant full match completed; with
no full match it is the exact anchor's nominal end. With neither match the probe
declares `monitor_unmatched` instead of releasing.
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from typing import Final, TypedDict

MONITOR_DRAIN_SAMPLES: Final = 4_096
EXACT_ANCHOR_BOUNDARY: Final = "monitor_count_drain"
TOLERANT_MATCH_BOUNDARY: Final = "monitor_count_drain_tolerant"
RELEASE_BOUNDARIES: Final = frozenset({EXACT_ANCHOR_BOUNDARY, TOLERANT_MATCH_BOUNDARY})
MONITOR_UNMATCHED: Final = "monitor_unmatched"
SOURCE_OBSERVATION_OVERFLOW: Final = "source_observation_overflow"
SCENARIO_ERRORS: Final = frozenset({SOURCE_OBSERVATION_OVERFLOW, MONITOR_UNMATCHED})


class ReleaseDrainChecks(TypedDict):
    """Named release conjuncts; each margin binds only on its own boundary."""

    release_on_source_drain: bool
    exact_anchor_release_margin: bool
    tolerant_match_release_margin: bool


def _count(value: object) -> int | None:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        return None
    return value


def stimulus_end(monitor: Mapping[str, object], expected_samples: int) -> int | None:
    """Return the stimulus's end in monitor samples, by the probes' release rule."""
    completed = _count(monitor.get("fullMatchCompletedAt"))
    if completed is not None:
        return completed
    anchor = _count(monitor.get("anchorAt"))
    return None if anchor is None else anchor + expected_samples


def release_drain_checks(
    scenario: Mapping[str, object],
    monitor: Mapping[str, object],
    expected_samples: int,
) -> ReleaseDrainChecks:
    """Judge a recorded release against the monitor evidence it claims.

    Args:
        scenario: The probe's scenario snapshot.
        monitor: The probe's monitor snapshot.
        expected_samples: Length of the controlled stimulus (A + gap + B).

    Returns:
        Each conjunct by name. A margin that does not match the recorded
        boundary holds vacuously; the tolerant margin also requires the exact
        anchor to be absent and the completion index to be present.
    """
    boundary = scenario.get("releaseBoundary")
    released = _count(scenario.get("monitorSamplesAtRelease"))
    completed = _count(monitor.get("fullMatchCompletedAt"))
    end = stimulus_end(monitor, expected_samples)
    return {
        "release_on_source_drain": scenario.get("pointerReleased") is True
        and isinstance(boundary, str)
        and boundary in RELEASE_BOUNDARIES
        and released is not None,
        "exact_anchor_release_margin": boundary != EXACT_ANCHOR_BOUNDARY
        or (
            _count(monitor.get("anchorAt")) is not None
            and end is not None
            and released is not None
            and released >= end + MONITOR_DRAIN_SAMPLES
        ),
        "tolerant_match_release_margin": boundary != TOLERANT_MATCH_BOUNDARY
        or (
            monitor.get("anchorAt") is None
            and completed is not None
            and released is not None
            and released >= completed + MONITOR_DRAIN_SAMPLES
        ),
    }


def release_witness(
    scenario: Mapping[str, object],
    monitor: Mapping[str, object],
    expected_samples: int,
) -> dict[str, object]:
    """Return one run's release path, margin, and monitor discontinuity positions."""
    boundary = scenario.get("releaseBoundary")
    released = _count(scenario.get("monitorSamplesAtRelease"))
    end = stimulus_end(monitor, expected_samples)
    return {
        "boundary": boundary,
        "tolerant": boundary == TOLERANT_MATCH_BOUNDARY,
        "error": scenario.get("error"),
        "anchor_at": monitor.get("anchorAt"),
        "full_match_at": monitor.get("fullMatchAt"),
        "full_match_completed_at": monitor.get("fullMatchCompletedAt"),
        "stimulus_end": end,
        "monitor_samples_at_release": released,
        "margin_samples": None if released is None or end is None else released - end,
        "start_samples": monitor.get("startSamples"),
        "unmatched_at": monitor.get("unmatchedAt"),
        "insert_positions": monitor.get("insertPositions"),
        "drop_positions": monitor.get("dropPositions"),
        "positions_omitted": monitor.get("positionsOmitted"),
        "anchor_break": monitor.get("anchorBreak"),
        "checks": release_drain_checks(scenario, monitor, expected_samples),
    }


def print_release_witness(node: str, witness: Mapping[str, object]) -> None:
    """Print the per-run witness, so a rising tolerant rate stays visible."""
    print(
        "AC1_RELEASE_WITNESS "
        + json.dumps(
            {"node": node, **witness},
            sort_keys=True,
            separators=(",", ":"),
            default=str,
        ),
        flush=True,
    )
