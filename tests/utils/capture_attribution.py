"""Attribute exact-capture loss between independent WebAudio consumers."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal, TypedDict

from tests.utils.ramp_clips import locate_with_whole_buffer_inserts

_ANCHOR_WINDOW_SAMPLES = 32
# The locator's own resume proof; longer windows straddle the next sink glitch.
_RESUME_PROOF_SAMPLES = 32
_RESUME_SEARCH_SAMPLES = 48_000


@dataclass(frozen=True)
class CaptureAttribution:
    """Classification and bounded comparison evidence for two consumers."""

    kind: Literal["app_exact", "app_loss", "upstream_loss", "unattributed"]
    evidence: dict[str, object]


class _LossRegion(TypedDict):
    location: int
    break_index: int | None
    resume_index: int | None
    zero_run_length: int
    inserts: list[str]
    drops: list[str]


def _capture_start(expected: Sequence[int], captured: Sequence[int]) -> int | None:
    """Recover the matcher start even though a failed location is reported as -1."""
    anchor = next(
        (
            index
            for index in range(len(expected) - _ANCHOR_WINDOW_SAMPLES + 1)
            if any(expected[index : index + _ANCHOR_WINDOW_SAMPLES])
        ),
        None,
    )
    if anchor is None:
        return None
    window = list(expected[anchor : anchor + _ANCHOR_WINDOW_SAMPLES])
    start = next(
        (
            index
            for index in range(len(captured) - _ANCHOR_WINDOW_SAMPLES + 1)
            if list(captured[index : index + _ANCHOR_WINDOW_SAMPLES]) == window
        ),
        None,
    )
    if start is None or start < anchor or any(captured[start - anchor : start]):
        return None
    return start - anchor


def _inserted_before(inserts: Sequence[str], break_index: int) -> int:
    """Return accepted insert samples preceding one expected index."""
    total = 0
    for insert in inserts:
        raw_length, raw_at = insert.split("@", maxsplit=1)
        if int(raw_at) < break_index:
            total += int(raw_length)
    return total


def _dropped_before(drops: Sequence[str], break_index: int) -> int:
    """Return accepted dropped samples preceding one expected index."""
    total = 0
    for drop in drops:
        raw_length, raw_at = drop.removeprefix("drop").split("@", maxsplit=1)
        if int(raw_at) < break_index:
            total += int(raw_length)
    return total


def _loss_region(expected: Sequence[int], captured: Sequence[int]) -> _LossRegion:
    """Locate the first mismatch and any later 256-sample exact continuation."""
    located = locate_with_whole_buffer_inserts(captured, expected)
    break_index = located["mismatch"]
    if break_index is None:
        return {
            "location": located["location"],
            "break_index": None,
            "resume_index": None,
            "zero_run_length": 0,
            "inserts": located["inserts"],
            "drops": located["drops"],
        }

    capture_start = _capture_start(expected, captured)
    if capture_start is None:
        return {
            "location": located["location"],
            "break_index": break_index,
            "resume_index": None,
            "zero_run_length": 0,
            "inserts": located["inserts"],
            "drops": located["drops"],
        }
    capture_index = (
        capture_start
        + break_index
        + _inserted_before(located["inserts"], break_index)
        - _dropped_before(located["drops"], break_index)
    )
    zero_end = capture_index
    while zero_end < len(captured) and captured[zero_end] == 0:
        zero_end += 1
    zero_run_length = zero_end - capture_index
    resume_index: int | None = None
    if len(captured) - zero_end >= _RESUME_PROOF_SAMPLES:
        observed = list(captured[zero_end : zero_end + _RESUME_PROOF_SAMPLES])
        last_candidate = min(
            len(expected) - _RESUME_PROOF_SAMPLES,
            break_index + _RESUME_SEARCH_SAMPLES,
        )
        resume_index = next(
            (
                index
                for index in range(break_index, last_candidate + 1)
                if list(expected[index : index + _RESUME_PROOF_SAMPLES]) == observed
            ),
            None,
        )
    return {
        "location": located["location"],
        "break_index": break_index,
        "resume_index": resume_index,
        "zero_run_length": zero_run_length,
        "inserts": located["inserts"],
        "drops": located["drops"],
    }


def attribute_capture_loss(
    expected: Sequence[int], app: Sequence[int], monitor: Sequence[int] | None
) -> CaptureAttribution:
    """Attribute an app capture mismatch using an independent consumer.

    Args:
        expected: Expected PCM samples under the AC-1 rule.
        app: PCM observed by the app capture sink.
        monitor: PCM observed by the harness monitor, or ``None`` if unavailable.

    Returns:
        A frozen classification with bounded loss-region evidence.
    """
    app_region = _loss_region(expected, app)
    monitor_region = _loss_region(expected, monitor) if monitor is not None else None
    evidence: dict[str, object] = {"app": app_region, "monitor": monitor_region}
    if app_region["break_index"] is None:
        return CaptureAttribution("app_exact", evidence)
    if monitor_region is None:
        return CaptureAttribution("unattributed", evidence)
    if monitor_region["break_index"] is None or (
        app_region["resume_index"] is not None
        and monitor_region["break_index"] > app_region["resume_index"]
    ):
        return CaptureAttribution("app_loss", evidence)
    if (
        abs(monitor_region["break_index"] - app_region["break_index"]) <= 160
        and app_region["resume_index"] is not None
        and monitor_region["resume_index"] is not None
        and abs(monitor_region["resume_index"] - app_region["resume_index"]) <= 160
    ):
        return CaptureAttribution("upstream_loss", evidence)
    return CaptureAttribution("unattributed", evidence)
