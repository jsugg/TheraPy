"""Pure exactness oracle for the browser track-toggle timeline diagnostic."""

from __future__ import annotations

from collections import Counter
from collections.abc import Sequence
from typing import Final, Literal, TypedDict, get_args

SOURCE_BUFFER_SAMPLES: Final = 160
MAX_INSERTED_BUFFERS: Final = 2
# Two sinks on one track and its clone may start at different 32-sample phases (census:
# -160 and +32 samples, CONTROL arm included); a constant offset inside this bound is
# start alignment, anything else is a timeline fault.
MAX_START_OFFSET_SAMPLES: Final = 160
START_OFFSET_STEP_SAMPLES: Final = 32
Arm = Literal["control", "toggle_after_attach", "disabled_at_attach"]
_ARMS: Final = frozenset(get_args(Arm))
# Where the intentional mute must sit in A's own frame: interior, so a toggle's offset is
# observed on both sides of it; leading, since a disabled-at-attach track starts silent.
MutePlacement = Literal["none", "interior", "leading"]
REQUIRED_MUTE_PLACEMENT: Final[dict[str, MutePlacement]] = {
    "control": "none",
    "toggle_after_attach": "interior",
    "disabled_at_attach": "leading",
}


class ZeroRun(TypedDict):
    start: int
    samples: int


class SinkUnderrun(ZeroRun):
    buffers: int


class RejectedRun(ZeroRun):
    stream: Literal["a", "b"]
    reason: str


class ContinuityBreak(TypedDict):
    at: int
    previous_source_index: int | None
    expected_source_index: int | None
    actual_source_index: int | None


class TimelineSummary(TypedDict):
    ref_onset: int
    ref_contiguous: bool
    ref_samples: int
    a_onset: int
    a_end: int
    a_frame_start: int
    a_ref_offset: int | None
    a_ref_offset_counts: list[list[int]]
    a_ref_offset_unique: bool
    a_ref_offset_within_bound: bool
    a_ref_offset_max_abs: int
    a_ref_offset_step: int
    start_alignment_observable: bool
    a_samples_outside_own_frame: int
    intentional_mute_required_placement: MutePlacement
    intentional_mute_placement_ok: bool
    a_zero_in_own_span: int
    a_zero_in_ref_span: int
    a_timeline_breaks: int
    first_breaks: list[list[int | None]]
    a_ref_offsets: list[int]
    a_same_frame_mismatch: int
    a_zero_runs: list[ZeroRun]
    b_zero_runs: list[ZeroRun]
    common_zero_runs: list[ZeroRun]
    a_continuity_breaks: list[ContinuityBreak]
    b_continuity_breaks: list[ContinuityBreak]
    sink_underruns: list[SinkUnderrun]
    sink_underrun_buffers: int
    rejected_runs: list[RejectedRun]
    ambiguous_runs: list[ZeroRun]
    normalized_a_samples: int
    normalized_b_samples: int
    normalized_a_exact: bool
    normalized_b_exact: bool
    reference_exact_after_ruled_underruns: bool
    a_has_no_unclassified_breaks: bool
    ambiguous_reference_during_toggle: bool


def source_sequence(samples: int) -> list[int]:
    """Return a position-unique, nonzero Int16 source sequence."""
    if not 0 < samples <= 65_535:
        raise ValueError("a nonzero Int16 code supports 1..65,535 samples")
    negative_samples = min(samples, 32_768)
    negative = [-(index + 1) for index in range(negative_samples)]
    positive = [index + 1 for index in range(samples - negative_samples)]
    return negative + positive


def _zero_runs(run: Sequence[int], start: int, end: int) -> list[ZeroRun]:
    runs: list[ZeroRun] = []
    position = start
    bounded_end = min(end, len(run))
    while position < bounded_end:
        if run[position] != 0:
            position += 1
            continue
        run_end = position + 1
        while run_end < bounded_end and run[run_end] == 0:
            run_end += 1
        runs.append({"start": position, "samples": run_end - position})
        position = run_end
    return runs


def _continuity_breaks(
    run: Sequence[int],
    start: int,
    end: int,
    source_positions: dict[int, int],
) -> list[ContinuityBreak]:
    breaks: list[ContinuityBreak] = []
    previous_position: int | None = None
    previous_source_index: int | None = None
    for position in range(start, min(end, len(run))):
        value = run[position]
        if value == 0:
            continue
        actual = source_positions.get(value)
        if previous_position is not None:
            expected = (
                None
                if previous_source_index is None
                else previous_source_index + position - previous_position
            )
            if actual != expected:
                breaks.append(
                    {
                        "at": position,
                        "previous_source_index": previous_source_index,
                        "expected_source_index": expected,
                        "actual_source_index": actual,
                    }
                )
        previous_position = position
        previous_source_index = actual
    return breaks


def _delete_runs(
    run: Sequence[int], start: int, end: int, deleted: Sequence[ZeroRun]
) -> list[int]:
    deleted_by_start = {item["start"]: item["samples"] for item in deleted}
    normalized: list[int] = []
    position = start
    bounded_end = min(end, len(run))
    while position < bounded_end:
        samples = deleted_by_start.get(position)
        if samples is not None:
            position += samples
        else:
            normalized.append(run[position])
            position += 1
    return normalized


def _touches(first: ZeroRun, span: tuple[int, int]) -> bool:
    first_end = first["start"] + first["samples"]
    return first_end >= span[0] and first["start"] <= span[1]


def _bracketed_equally(
    run: ZeroRun,
    a: Sequence[int],
    b: Sequence[int],
    span_start: int,
    span_end: int,
) -> bool:
    before = run["start"] - 1
    after = run["start"] + run["samples"]
    return (
        before >= span_start
        and after < span_end
        and after < len(a)
        and after < len(b)
        and a[before] != 0
        and b[before] != 0
        and a[after] != 0
        and b[after] != 0
        and a[before] == b[before]
        and a[after] == b[after]
    )


def _shifted_span(
    span: tuple[int, int], deleted: Sequence[ZeroRun], origin: int
) -> tuple[int, int]:
    removed_before_start = sum(
        item["samples"]
        for item in deleted
        if item["start"] + item["samples"] <= span[0]
    )
    removed_before_end = sum(
        item["samples"]
        for item in deleted
        if item["start"] + item["samples"] <= span[1]
    )
    return (
        span[0] - origin - removed_before_start,
        span[1] - origin - removed_before_end,
    )


def _a_matches_source(
    normalized_a: Sequence[int],
    source: Sequence[int],
    mute: tuple[int, int] | None,
    deleted: Sequence[ZeroRun],
    origin: int,
) -> bool:
    """A equals the source (control) or the source minus exactly the mute (toggled)."""
    if mute is None:
        return list(normalized_a) == list(source)
    mute_start, mute_end = _shifted_span(mute, deleted, origin)
    return (
        len(normalized_a) == len(source)
        and 0 <= mute_start < mute_end <= len(source)
        and all(
            value == 0 if mute_start <= index < mute_end else value == source[index]
            for index, value in enumerate(normalized_a)
        )
    )


def _mute_placed_as_required(
    placement: MutePlacement,
    mute: tuple[int, int] | None,
    a_nonzero: Sequence[int],
    frame: tuple[int, int],
) -> bool:
    if placement == "none" or mute is None:
        return placement == "none" and mute is None
    if placement == "leading":
        return mute[0] == frame[0]
    return any(frame[0] <= position < mute[0] for position in a_nonzero) and any(
        mute[1] <= position < frame[1] for position in a_nonzero
    )


def _a_offsets_to_reference(
    a: Sequence[int], b: Sequence[int], span_start: int, span_end: int
) -> list[tuple[int, int]]:
    """Return (A position, A position - B position) for every A value B also carries."""
    b_positions = {
        b[position]: position for position in range(span_start, span_end) if b[position]
    }
    return [
        (position, position - b_positions[value])
        for position, value in enumerate(a)
        if value != 0 and value in b_positions
    ]


def infer_intentional_mute_span(
    *, a: Sequence[int], source: Sequence[int], arm: str
) -> tuple[int, int] | None:
    """Infer a toggled arm's intentional mute: A's longest zero run in A's own frame.

    A's frame starts where its first source sample places source index 0, so the
    leading silence of ``disabled_at_attach`` is measured from A's own start alignment
    rather than from the reference's.
    """
    if arm not in _ARMS:
        raise ValueError(f"unknown arm: {arm}")
    if arm == "control":
        return None
    source_positions = {value: index for index, value in enumerate(source)}
    a_source = [
        position for position, value in enumerate(a) if value in source_positions
    ]
    if not a_source:
        return (0, len(a))
    first = a_source[0]
    origin = max(0, first - source_positions[a[first]])
    runs = _zero_runs(a, origin, a_source[-1] + 1)
    if not runs:
        return (origin, origin)
    longest = max(runs, key=lambda run: run["samples"])
    return (longest["start"], longest["start"] + longest["samples"])


def summarize_track_toggle_timeline(
    *,
    a: Sequence[int],
    b: Sequence[int],
    source: Sequence[int],
    arm: str,
    intentional_mute_span: tuple[int, int] | None,
) -> TimelineSummary:
    """Judge exact source continuity while tolerating only proven common inserts.

    Each stream is judged over its own span. B (always enabled) must be the source,
    up to ruled common sink underruns. A is placed in its own frame by its offset to B,
    measured by source value (A position - B position): there must be exactly one
    offset over all of A, with ``|offset| <= MAX_START_OFFSET_SAMPLES`` and a multiple
    of ``START_OFFSET_STEP_SAMPLES``, and in that frame A must be the source (control)
    or the source minus exactly the intentional mute (toggled arms). Ruled common
    underruns keep the frame-aligned rule, so an insert at a nonzero offset fails.

    The mute must sit where the arm puts it in A's frame: interior in
    ``toggle_after_attach`` (A has samples before and after it, so the offset is
    observed on both sides), leading in ``disabled_at_attach`` (it starts at A's frame
    origin).

    Limit: in ``disabled_at_attach`` A renders nothing before the enable, so the offset
    is observable only after it (``start_alignment_observable`` is false). What passes
    there is a post-enable offset within +-160 samples of B, which can be up to 320
    samples from A's unobserved start phase; an enable-time shift in that range, or a
    lost first buffer after the enable, cannot be told apart from start alignment or a
    later enable. ``toggle_after_attach`` covers that transition against a pre-toggle
    reference.
    """
    if arm not in _ARMS:
        raise ValueError(f"unknown arm: {arm}")
    if not source or 0 in source or len(set(source)) != len(source):
        raise ValueError("source must be nonempty, nonzero, and position-unique")
    if (arm == "control") != (intentional_mute_span is None):
        raise ValueError("only toggled arms require an intentional mute span")
    if not b or not any(b):
        raise ValueError("always-enabled reference rendered no source samples")

    source_positions = {value: index for index, value in enumerate(source)}
    ref_nonzero = [position for position, value in enumerate(b) if value != 0]
    ref_onset = ref_nonzero[0]
    span_end = ref_nonzero[-1] + 1
    ref_samples = span_end - ref_onset

    a_offsets = _a_offsets_to_reference(a, b, ref_onset, span_end)
    offset_counts = Counter(offset for _, offset in a_offsets)
    offset_unique = len(offset_counts) == 1
    a_ref_offset = next(iter(offset_counts)) if offset_unique else None
    offset_within_bound = (
        a_ref_offset is not None
        and abs(a_ref_offset) <= MAX_START_OFFSET_SAMPLES
        and a_ref_offset % START_OFFSET_STEP_SAMPLES == 0
    )
    # With no single offset, A is framed by its first sample's; the verdict is red anyway.
    frame_offset = a_offsets[0][1] if a_offsets else 0
    a_frame_start = ref_onset + frame_offset
    a_frame_end = span_end + frame_offset
    a_start = max(0, a_frame_start)
    a_nonzero = [position for position, value in enumerate(a) if value != 0]
    outside_frame = sum(
        1 for position in a_nonzero if not a_frame_start <= position < a_frame_end
    )
    required_placement = REQUIRED_MUTE_PLACEMENT[arm]
    mute_placement_ok = _mute_placed_as_required(
        required_placement,
        intentional_mute_span,
        a_nonzero,
        (a_frame_start, a_frame_end),
    )

    a_runs = _zero_runs(a, a_start, a_frame_end)
    b_runs = _zero_runs(b, ref_onset, span_end)
    a_run_keys = {(item["start"], item["samples"]) for item in a_runs}
    common_runs = [
        item for item in b_runs if (item["start"], item["samples"]) in a_run_keys
    ]

    ambiguous: list[ZeroRun] = []
    rejected: list[RejectedRun] = []
    candidates: list[SinkUnderrun] = []
    for run in b_runs:
        if intentional_mute_span is not None and _touches(run, intentional_mute_span):
            ambiguous.append(run)
            continue
        if run["samples"] not in {SOURCE_BUFFER_SAMPLES, 2 * SOURCE_BUFFER_SAMPLES}:
            rejected.append({**run, "stream": "b", "reason": "not_160_or_320_samples"})
            continue
        if (run["start"], run["samples"]) not in a_run_keys:
            rejected.append({**run, "stream": "b", "reason": "not_same_maximal_run"})
            continue
        if not _bracketed_equally(run, a, b, ref_onset, span_end):
            rejected.append({**run, "stream": "b", "reason": "not_equally_bracketed"})
            continue
        candidates.append(
            {
                **run,
                "buffers": run["samples"] // SOURCE_BUFFER_SAMPLES,
            }
        )

    candidate_buffers = sum(item["buffers"] for item in candidates)
    if candidate_buffers > MAX_INSERTED_BUFFERS:
        rejected.extend(
            {
                "start": item["start"],
                "samples": item["samples"],
                "stream": "b",
                "reason": "total_buffer_cap_exceeded",
            }
            for item in candidates
        )
        candidates = []

    mute_key = None
    if intentional_mute_span is not None:
        mute_key = (
            intentional_mute_span[0],
            intentional_mute_span[1] - intentional_mute_span[0],
        )
    accepted_keys = {(item["start"], item["samples"]) for item in candidates}
    unclassified_a_runs: list[ZeroRun] = []
    for run in a_runs:
        key = (run["start"], run["samples"])
        if key not in accepted_keys and key != mute_key:
            unclassified_a_runs.append(run)
            reason = (
                "ambiguous_with_intentional_mute"
                if run in ambiguous
                else "unclassified_zero_run"
            )
            rejected.append({**run, "stream": "a", "reason": reason})

    normalized_b = _delete_runs(b, ref_onset, span_end, candidates)
    normalized_a = _delete_runs(a, a_start, a_frame_end, candidates)
    normalized_b_exact = normalized_b == list(source)
    normalized_a_exact = _a_matches_source(
        normalized_a, source, intentional_mute_span, candidates, a_start
    )

    candidate_proof_holds = (
        normalized_b_exact
        and normalized_a_exact
        and not unclassified_a_runs
        and not rejected
        and not ambiguous
    )
    if candidates and not candidate_proof_holds:
        rejected.extend(
            {
                "start": item["start"],
                "samples": item["samples"],
                "stream": stream,
                "reason": "normalization_not_exact",
            }
            for item in candidates
            for stream in ("a", "b")
        )
        candidates = []
        normalized_b = _delete_runs(b, ref_onset, span_end, candidates)
        normalized_a = _delete_runs(a, a_start, a_frame_end, candidates)
        normalized_b_exact = normalized_b == list(source)
        normalized_a_exact = normalized_a == list(source) if arm == "control" else False

    a_breaks = _continuity_breaks(a, a_start, a_frame_end, source_positions)
    b_breaks = _continuity_breaks(b, ref_onset, span_end, source_positions)
    own_onset = a_nonzero[0] if a_nonzero else -1
    own_end = a_nonzero[-1] if a_nonzero else -1
    own_span_zeros = 0 if not a_nonzero else own_end - own_onset + 1 - len(a_nonzero)
    offsets = sorted(
        {
            source_positions[a[position]] - source_positions[b[position]]
            for position in range(ref_onset, min(span_end, len(a), len(b)))
            if a[position] in source_positions and b[position] in source_positions
        }
    )
    ambiguous_reference = bool(ambiguous)
    reference_exact = (
        normalized_b_exact
        and not any(item["stream"] == "b" for item in rejected)
        and not ambiguous_reference
    )
    a_exact = (
        offset_unique
        and offset_within_bound
        and outside_frame == 0
        and mute_placement_ok
        and normalized_a_exact
        and not any(item["stream"] == "a" for item in rejected)
        and not ambiguous_reference
    )
    return {
        "ref_onset": ref_onset,
        "ref_contiguous": list(b[ref_onset:span_end]) == list(source),
        "ref_samples": ref_samples,
        "a_onset": own_onset,
        "a_end": own_end,
        "a_frame_start": a_frame_start,
        "a_ref_offset": a_ref_offset,
        "a_ref_offset_counts": [
            [offset, count] for offset, count in sorted(offset_counts.items())[:16]
        ],
        "a_ref_offset_unique": offset_unique,
        "a_ref_offset_within_bound": offset_within_bound,
        "a_ref_offset_max_abs": MAX_START_OFFSET_SAMPLES,
        "a_ref_offset_step": START_OFFSET_STEP_SAMPLES,
        "start_alignment_observable": arm != "disabled_at_attach",
        "a_samples_outside_own_frame": outside_frame,
        "intentional_mute_required_placement": required_placement,
        "intentional_mute_placement_ok": mute_placement_ok,
        "a_zero_in_own_span": own_span_zeros,
        "a_zero_in_ref_span": sum(
            1
            for position in range(ref_onset, span_end)
            if position >= len(a) or a[position] == 0
        ),
        "a_timeline_breaks": len(a_breaks),
        "first_breaks": [
            [
                item["at"],
                item["expected_source_index"],
                item["actual_source_index"],
            ]
            for item in a_breaks[:8]
        ],
        "a_ref_offsets": offsets[:16],
        "a_same_frame_mismatch": sum(
            1
            for position in range(ref_onset, min(span_end, len(a), len(b)))
            if a[position] != 0 and a[position] != b[position]
        ),
        "a_zero_runs": a_runs,
        "b_zero_runs": b_runs,
        "common_zero_runs": common_runs,
        "a_continuity_breaks": a_breaks,
        "b_continuity_breaks": b_breaks,
        "sink_underruns": candidates,
        "sink_underrun_buffers": sum(item["buffers"] for item in candidates),
        "rejected_runs": rejected,
        "ambiguous_runs": ambiguous,
        "normalized_a_samples": len(normalized_a),
        "normalized_b_samples": len(normalized_b),
        "normalized_a_exact": normalized_a_exact,
        "normalized_b_exact": normalized_b_exact,
        "reference_exact_after_ruled_underruns": reference_exact,
        "a_has_no_unclassified_breaks": a_exact,
        "ambiguous_reference_during_toggle": ambiguous_reference,
    }
