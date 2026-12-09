"""Exact judging for the same-clock track-toggle timeline diagnostic."""

from __future__ import annotations

from collections.abc import Callable
from typing import Literal

import pytest

from tests.utils.track_toggle_timeline import (
    TimelineSummary,
    infer_intentional_mute_span,
    source_sequence,
    summarize_track_toggle_timeline,
)

SOURCE = source_sequence(48_000)
MUTE = (8_000, 11_200)
ARMS = ("control", "toggle_after_attach", "disabled_at_attach")
# Census reds: B at 1312 with A 160 earlier, and A 32 later than B at 1280.
REF_ONSET = 1_312
CAPTURE_SAMPLES = 50_176
ALLOWED_START_OFFSETS = (-160, -32, 32, 160)
REJECTION_OFFSETS = (0, -160, 32)
DISABLED_SOURCE_SPAN = (0, 3_424)

Placed = tuple[list[int], list[int], tuple[int, int] | None]
Case = tuple[list[int], list[int], str, tuple[int, int] | None]
CaseFactory = Callable[[], Case]
Predicate = Literal[
    "reference_exact_after_ruled_underruns",
    "a_ref_offset_unique",
    "a_ref_offset_within_bound",
    "normalized_a_exact",
    "ambiguous_reference_during_toggle",
    "intentional_mute_placement_ok",
]
# Adversarial-review inputs: B at 1024, A silent from attach until it is shifted at the enable.
REVIEW_ONSET = 1_024
REVIEW_SAMPLES = REVIEW_ONSET + 48_000 + 2_048


def _insert(run: list[int], start: int, samples: int) -> list[int]:
    return run[:start] + [0] * samples + run[start:]


def _place(run: list[int], onset: int) -> list[int]:
    return [0] * onset + run + [0] * (CAPTURE_SAMPLES - onset - len(run))


def _muted(run: list[int], span: tuple[int, int]) -> list[int]:
    muted = run.copy()
    muted[span[0] : span[1]] = [0] * (span[1] - span[0])
    return muted


def _arm_source_span(arm: str) -> tuple[int, int] | None:
    return {"control": None, "toggle_after_attach": MUTE}.get(arm, DISABLED_SOURCE_SPAN)


def _offset_case(
    arm: str,
    offset: int,
    *,
    ref_onset: int = REF_ONSET,
    a_source: list[int] = SOURCE,
    mute_source_span: tuple[int, int] | None = None,
) -> Placed:
    """Place A at ``offset`` samples from B; the mute is given in source indices."""
    span = mute_source_span if mute_source_span is not None else _arm_source_span(arm)
    a_origin = ref_onset + offset
    a = _place(a_source if span is None else _muted(a_source, span), a_origin)
    mute = None if span is None else (a_origin + span[0], a_origin + span[1])
    return a, _place(SOURCE, ref_onset), mute


def _at_offset(case: CaseFactory, offset: int) -> Case:
    """Move a source-frame case to B at ``REF_ONSET`` and A ``offset`` samples from it."""
    a, b, arm, mute = case()
    a_origin = REF_ONSET + offset
    shifted = None if mute is None else (mute[0] + a_origin, mute[1] + a_origin)
    return _place(a, a_origin), _place(b, REF_ONSET), arm, shifted


def _summarize(
    a: list[int],
    b: list[int],
    *,
    arm: str = "control",
    mute: tuple[int, int] | None = None,
) -> TimelineSummary:
    return summarize_track_toggle_timeline(
        a=a,
        b=b,
        source=SOURCE,
        arm=arm,
        intentional_mute_span=mute,
    )


def _assert_red(summary: TimelineSummary) -> None:
    assert not (
        summary["reference_exact_after_ruled_underruns"]
        and summary["a_has_no_unclassified_breaks"]
        and not summary["ambiguous_reference_during_toggle"]
    )


def _assert_red_by(summary: TimelineSummary, predicate: Predicate) -> None:
    _assert_red(summary)
    failing = predicate == "ambiguous_reference_during_toggle"
    assert summary[predicate] is failing, (predicate, summary["rejected_runs"])


def test_source_code_is_position_unique_and_never_zero() -> None:
    assert len(SOURCE) == len(set(SOURCE)) == 48_000
    assert 0 not in SOURCE


@pytest.mark.parametrize("samples", [160, 320])
def test_common_ruled_sink_inserts_pass_and_are_reported(samples: int) -> None:
    start = 20_000
    captured = _insert(SOURCE, start, samples)

    summary = _summarize(captured, captured)

    assert summary["reference_exact_after_ruled_underruns"]
    assert summary["a_has_no_unclassified_breaks"]
    assert not summary["ambiguous_reference_during_toggle"]
    assert summary["sink_underruns"] == [
        {"start": start, "samples": samples, "buffers": samples // 160}
    ]
    assert summary["normalized_a_samples"] == 48_000
    assert summary["normalized_b_samples"] == 48_000


def test_toggled_arm_accepts_exactly_one_intentional_mute_span() -> None:
    a = SOURCE.copy()
    a[MUTE[0] : MUTE[1]] = [0] * (MUTE[1] - MUTE[0])

    summary = _summarize(a, SOURCE, arm="toggle_after_attach", mute=MUTE)

    assert summary["reference_exact_after_ruled_underruns"]
    assert summary["a_has_no_unclassified_breaks"]
    assert not summary["ambiguous_reference_during_toggle"]


def test_toggled_arm_accepts_a_common_insert_away_from_the_mute() -> None:
    a = SOURCE.copy()
    a[MUTE[0] : MUTE[1]] = [0] * (MUTE[1] - MUTE[0])
    start = 20_000
    a = _insert(a, start, 160)
    b = _insert(SOURCE, start, 160)

    summary = _summarize(a, b, arm="toggle_after_attach", mute=MUTE)

    assert summary["reference_exact_after_ruled_underruns"]
    assert summary["a_has_no_unclassified_breaks"]
    assert summary["sink_underruns"] == [{"start": start, "samples": 160, "buffers": 1}]


def _assert_green_at_offset(summary: TimelineSummary, arm: str, offset: int) -> None:
    assert summary["a_has_no_unclassified_breaks"], (
        summary["rejected_runs"],
        summary["normalized_a_exact"],
    )
    assert summary["reference_exact_after_ruled_underruns"]
    assert not summary["ambiguous_reference_during_toggle"]
    assert summary["a_ref_offset"] == offset
    assert summary["start_alignment_observable"] is (arm != "disabled_at_attach")


@pytest.mark.parametrize("offset", ALLOWED_START_OFFSETS)
@pytest.mark.parametrize("arm", ARMS)
def test_constant_start_offset_between_the_sinks_passes(arm: str, offset: int) -> None:
    a, b, mute = _offset_case(arm, offset)

    summary = _summarize(a, b, arm=arm, mute=mute)

    _assert_green_at_offset(summary, arm, offset)


@pytest.mark.parametrize(
    ("arm", "ref_onset", "offset", "mute_source_span"),
    [
        ("control", 1_312, -160, None),
        ("toggle_after_attach", 1_312, -160, (8_224, 11_424)),
        ("disabled_at_attach", 1_280, 32, DISABLED_SOURCE_SPAN),
    ],
    ids=["quiet-control-06", "loaded-toggle-18", "loaded-disabled-11"],
)
def test_census_red_shapes_pass(
    arm: str,
    ref_onset: int,
    offset: int,
    mute_source_span: tuple[int, int] | None,
) -> None:
    a, b, mute = _offset_case(
        arm, offset, ref_onset=ref_onset, mute_source_span=mute_source_span
    )

    summary = _summarize(a, b, arm=arm, mute=mute)

    _assert_green_at_offset(summary, arm, offset)


@pytest.mark.parametrize("offset", [0, *ALLOWED_START_OFFSETS])
@pytest.mark.parametrize("arm", ARMS)
def test_mute_is_inferred_in_the_toggled_sinks_own_frame(arm: str, offset: int) -> None:
    a, _, mute = _offset_case(arm, offset)

    assert infer_intentional_mute_span(a=a, source=SOURCE, arm=arm) == mute


def test_two_separate_common_buffers_use_the_total_execution_cap() -> None:
    captured = _insert(_insert(SOURCE, 15_000, 160), 30_160, 160)

    summary = _summarize(captured, captured)

    assert summary["reference_exact_after_ruled_underruns"]
    assert summary["a_has_no_unclassified_breaks"]
    assert summary["sink_underrun_buffers"] == 2
    assert summary["sink_underruns"] == [
        {"start": 15_000, "samples": 160, "buffers": 1},
        {"start": 30_160, "samples": 160, "buffers": 1},
    ]


def test_structural_candidate_is_not_reported_when_exact_normalization_fails() -> None:
    captured = SOURCE.copy()
    captured[20_000:20_160] = [0] * 160

    summary = _summarize(captured, captured)

    assert summary["sink_underruns"] == []
    assert {item["reason"] for item in summary["rejected_runs"]} == {
        "normalization_not_exact"
    }
    _assert_red(summary)


def _common_insert(samples: int) -> Case:
    captured = _insert(SOURCE, 20_000, samples)
    return captured, captured, "control", None


def _a_only_insert() -> Case:
    return _insert(SOURCE, 20_000, 160), SOURCE, "control", None


def _b_only_insert() -> Case:
    return SOURCE, _insert(SOURCE, 20_000, 160), "control", None


def _different_insert_positions() -> Case:
    return (
        _insert(SOURCE, 20_000, 160),
        _insert(SOURCE, 21_000, 160),
        "control",
        None,
    )


def _three_total_buffers() -> Case:
    captured = _insert(_insert(SOURCE, 15_000, 160), 30_160, 320)
    return captured, captured, "control", None


@pytest.mark.parametrize("offset", REJECTION_OFFSETS)
@pytest.mark.parametrize(
    ("name", "case", "predicate"),
    [
        (
            "common 480-sample insert",
            lambda: _common_insert(480),
            "reference_exact_after_ruled_underruns",
        ),
        ("A-only insert", _a_only_insert, "a_ref_offset_unique"),
        ("B-only insert", _b_only_insert, "reference_exact_after_ruled_underruns"),
        (
            "same-sized inserts at different positions",
            _different_insert_positions,
            "reference_exact_after_ruled_underruns",
        ),
        (
            "three total inserted buffers",
            _three_total_buffers,
            "reference_exact_after_ruled_underruns",
        ),
    ],
)
def test_unruled_insert_shapes_fail(
    name: str, case: CaseFactory, predicate: Predicate, offset: int
) -> None:
    del name
    a, b, arm, mute = _at_offset(case, offset)
    _assert_red_by(_summarize(a, b, arm=arm, mute=mute), predicate)


@pytest.mark.parametrize("start", [9_000, MUTE[0] - 160, MUTE[1]])
def test_reference_insert_inside_or_touching_mute_is_ambiguous(start: int) -> None:
    b = _insert(SOURCE, start, 160)
    mute = (MUTE[0], MUTE[1] + 160 if start < MUTE[1] else MUTE[1])
    a = b.copy()
    a[mute[0] : mute[1]] = [0] * (mute[1] - mute[0])

    summary = _summarize(a, b, arm="toggle_after_attach", mute=mute)

    assert summary["ambiguous_reference_during_toggle"]
    assert summary["ambiguous_runs"] == [{"start": start, "samples": 160}]
    assert summary["sink_underruns"] == []
    _assert_red(summary)


def _cancelling_reference_insert() -> Case:
    b = _insert(SOURCE, 9_000, 160)
    mute = (MUTE[0], MUTE[1] + 160)
    a = b.copy()
    a[mute[0] : mute[1]] = [0] * (mute[1] - mute[0])
    return a, b, "toggle_after_attach", mute


@pytest.mark.parametrize("offset", REJECTION_OFFSETS)
def test_reference_insert_cannot_cancel_a_toggle_phase_error(offset: int) -> None:
    a, b, arm, mute = _at_offset(_cancelling_reference_insert, offset)

    summary = _summarize(a, b, arm=arm, mute=mute)

    assert summary["ambiguous_reference_during_toggle"]
    assert not summary["a_has_no_unclassified_breaks"]
    _assert_red(summary)


def _altered_resume() -> Case:
    a = SOURCE.copy()
    a[MUTE[0] : MUTE[1]] = [0] * (MUTE[1] - MUTE[0])
    a[MUTE[1]] = SOURCE[MUTE[1] - 1]
    return a, SOURCE, "toggle_after_attach", MUTE


def _dropped_sample() -> Case:
    captured = SOURCE[:20_000] + SOURCE[20_001:]
    return captured, captured, "control", None


def _duplicated_sample() -> Case:
    captured = SOURCE[:20_000] + [SOURCE[19_999]] + SOURCE[20_000:]
    return captured, captured, "control", None


def _prefix_loss() -> Case:
    captured = SOURCE[1:]
    return captured, captured, "control", None


def _tail_loss() -> Case:
    captured = SOURCE[:-1]
    return captured, captured, "control", None


def _former_period_alias() -> Case:
    captured = SOURCE[32_767:] + SOURCE[:32_767]
    return captured, captured, "control", None


@pytest.mark.parametrize("offset", REJECTION_OFFSETS)
@pytest.mark.parametrize(
    ("name", "case", "predicate"),
    [
        ("altered resume", _altered_resume, "a_ref_offset_unique"),
        ("dropped sample", _dropped_sample, "reference_exact_after_ruled_underruns"),
        (
            "duplicated sample",
            _duplicated_sample,
            "reference_exact_after_ruled_underruns",
        ),
        ("prefix loss", _prefix_loss, "reference_exact_after_ruled_underruns"),
        ("tail loss", _tail_loss, "reference_exact_after_ruled_underruns"),
        (
            "former 32,767-sample alias",
            _former_period_alias,
            "reference_exact_after_ruled_underruns",
        ),
    ],
)
def test_every_source_discontinuity_fails(
    name: str, case: CaseFactory, predicate: Predicate, offset: int
) -> None:
    del name
    a, b, arm, mute = _at_offset(case, offset)
    _assert_red_by(_summarize(a, b, arm=arm, mute=mute), predicate)


def _offset_changes_across_the_mute() -> Placed:
    a = [0] * CAPTURE_SAMPLES
    for index in range(MUTE[0]):
        a[REF_ONSET - 160 + index] = SOURCE[index]
    for index in range(MUTE[1], len(SOURCE)):
        a[REF_ONSET + index] = SOURCE[index]
    return a, _place(SOURCE, REF_ONSET), None


def _silent_until_shifted_enable(position: int, index: int) -> Placed:
    """A renders nothing until source ``index``, which lands at source ``position``'s slot."""
    a = [0] * REVIEW_SAMPLES
    start = REVIEW_ONSET + position
    a[start : start + len(SOURCE) - index] = SOURCE[index:]
    b = (
        [0] * REVIEW_ONSET
        + SOURCE
        + [0] * (REVIEW_SAMPLES - REVIEW_ONSET - len(SOURCE))
    )
    return a, b, None


def _start_offset_rule_cases() -> list[
    tuple[str, str, Callable[[], Placed], Predicate]
]:
    cases: list[tuple[str, str, Callable[[], Placed], Predicate]] = [
        (
            "offset -160 before the mute, 0 after",
            "toggle_after_attach",
            _offset_changes_across_the_mute,
            "a_ref_offset_unique",
        ),
        (
            "A never rendered",
            "disabled_at_attach",
            lambda: ([0] * CAPTURE_SAMPLES, _place(SOURCE, REF_ONSET), None),
            "a_ref_offset_unique",
        ),
        (
            "toggle silent until the enable, first buffer lost (-160)",
            "toggle_after_attach",
            lambda: _silent_until_shifted_enable(MUTE[1], MUTE[1] + 160),
            "intentional_mute_placement_ok",
        ),
        (
            "toggle silent until the enable, delayed (+160)",
            "toggle_after_attach",
            lambda: _silent_until_shifted_enable(MUTE[1] + 160, MUTE[1]),
            "intentional_mute_placement_ok",
        ),
        (
            "toggle silent until the enable, delayed (+128)",
            "toggle_after_attach",
            lambda: _silent_until_shifted_enable(MUTE[1] + 128, MUTE[1]),
            "intentional_mute_placement_ok",
        ),
        (
            "disabled_at_attach with a mid-stream mute",
            "disabled_at_attach",
            lambda: _offset_case("disabled_at_attach", 0, mute_source_span=MUTE),
            "intentional_mute_placement_ok",
        ),
    ]
    for arm in ARMS:
        cases.extend(
            (
                f"{arm} offset {offset}",
                arm,
                lambda arm=arm, offset=offset: _offset_case(arm, offset),
                "a_ref_offset_within_bound",
            )
            for offset in (192, -192, 16, -16)
        )
    for offset in (-160, 32):
        cases.extend(
            [
                (
                    f"160 drop inside A at offset {offset}",
                    "control",
                    lambda offset=offset: _offset_case(
                        "control", offset, a_source=SOURCE[:20_000] + SOURCE[20_160:]
                    ),
                    "a_ref_offset_unique",
                ),
                (
                    f"160 insert inside A at offset {offset}",
                    "control",
                    lambda offset=offset: _offset_case(
                        "control", offset, a_source=_insert(SOURCE, 20_000, 160)
                    ),
                    "a_ref_offset_unique",
                ),
                (
                    f"common 160 insert at offset {offset}",
                    "control",
                    lambda offset=offset: (
                        _place(_insert(SOURCE, 20_000, 160), REF_ONSET + offset),
                        _place(_insert(SOURCE, 20_000, 160), REF_ONSET),
                        None,
                    ),
                    "reference_exact_after_ruled_underruns",
                ),
            ]
        )
    for offset in REJECTION_OFFSETS:
        for arm in ("control", "toggle_after_attach"):
            cases.append(
                (
                    f"{arm} A missing its first buffer at offset {offset}",
                    arm,
                    lambda arm=arm, offset=offset: _offset_case(
                        arm, offset, a_source=[0] * 160 + SOURCE[160:]
                    ),
                    "normalized_a_exact",
                )
            )
        for arm in ARMS:
            cases.append(
                (
                    f"{arm} A missing its last buffer at offset {offset}",
                    arm,
                    lambda arm=arm, offset=offset: _offset_case(
                        arm, offset, a_source=SOURCE[:-160] + [0] * 160
                    ),
                    "normalized_a_exact",
                )
            )
    return cases


START_OFFSET_RULE_CASES = _start_offset_rule_cases()


@pytest.mark.parametrize(
    ("name", "arm", "case", "predicate"),
    START_OFFSET_RULE_CASES,
    ids=[name for name, *_ in START_OFFSET_RULE_CASES],
)
def test_start_offset_rules_fail(
    name: str, arm: str, case: Callable[[], Placed], predicate: Predicate
) -> None:
    del name
    a, b, _ = case()
    mute = infer_intentional_mute_span(a=a, source=SOURCE, arm=arm)

    _assert_red_by(_summarize(a, b, arm=arm, mute=mute), predicate)
