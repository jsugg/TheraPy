"""Contracts for classifying independent synthetic-source delivery."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from tests.utils.gate_void import declaration_of
from tests.utils.source_delivery_witness import (
    VOID_STIMULUS_MARKER,
    SourceDeliveryVerdict,
    declare_void_stimulus,
    judge_source_delivery,
)


def _snapshot(
    *,
    frames: list[float],
    wall_ms: list[float],
    overflow: bool = False,
) -> dict[str, object]:
    return {
        "frames": frames,
        "wallMs": wall_ms,
        "overflow": overflow,
        "quantum": 128,
    }


def test_a_stall_colocated_with_the_break_voids_with_evidence() -> None:
    verdict = judge_source_delivery(
        _snapshot(frames=[0, 128, 256], wall_ms=[0, 8, 49]),
        rate=16_000,
        break_frame=300,
    )

    assert verdict.void is True
    assert verdict.reason == "source_stalled_at_break"
    assert verdict.evidence == {
        "break_frame": 300,
        "quanta_recorded": 3,
        "overflow": False,
        "nearest_stall": {"at_frame": 256.0, "gap_ms": 41.0, "late_ms": 33.0},
        "stall_count": 1,
        "largest_late_ms": 33.0,
    }


def test_a_stall_far_from_the_break_does_not_void() -> None:
    verdict = judge_source_delivery(
        _snapshot(frames=[0, 128, 256], wall_ms=[0, 8, 49]),
        rate=16_000,
        break_frame=4_000,
    )

    assert verdict.void is False
    assert verdict.reason == "no_stall_at_break"
    assert verdict.evidence["stall_count"] == 1


def test_no_stall_does_not_void() -> None:
    verdict = judge_source_delivery(
        _snapshot(frames=[0, 128, 256], wall_ms=[0, 8, 16]),
        rate=16_000,
        break_frame=128,
    )

    assert verdict.void is False
    assert verdict.reason == "no_stall_at_break"
    assert verdict.evidence["nearest_stall"] is None


def test_no_break_does_not_void() -> None:
    verdict = judge_source_delivery(
        _snapshot(frames=[0, 128], wall_ms=[0, 40]),
        rate=16_000,
        break_frame=None,
    )

    assert verdict.void is False
    assert verdict.reason == "no_break"


def test_overflow_before_the_break_does_not_void() -> None:
    verdict = judge_source_delivery(
        _snapshot(frames=[0, 128], wall_ms=[0, 40], overflow=True),
        rate=16_000,
        break_frame=4_000,
    )

    assert verdict.void is False
    assert verdict.reason == "witness_overflow"


def test_malformed_snapshot_is_witness_invalid() -> None:
    verdict = judge_source_delivery(
        {"frames": [128, 0], "wallMs": [0], "overflow": "no", "quantum": 128},
        rate=16_000,
        break_frame=128,
    )

    assert verdict.void is False
    assert verdict.reason == "witness_invalid"


def test_a_gap_exactly_at_the_stall_budget_is_not_a_stall() -> None:
    verdict = judge_source_delivery(
        _snapshot(frames=[0, 128], wall_ms=[0, 28]),
        rate=16_000,
        break_frame=128,
    )

    assert verdict.void is False
    assert verdict.reason == "no_stall_at_break"
    assert verdict.evidence["stall_count"] == 0


def test_a_stall_exactly_at_the_colocation_boundary_is_inclusive() -> None:
    verdict = judge_source_delivery(
        _snapshot(frames=[0, 128], wall_ms=[0, 29]),
        rate=16_000,
        break_frame=1_728,
    )

    assert verdict.void is True
    assert verdict.reason == "source_stalled_at_break"


def test_declaring_a_void_writes_evidence_and_fails_with_the_marker(
    tmp_path: Path,
) -> None:
    verdict = SourceDeliveryVerdict(
        void=True,
        reason="source_stalled_at_break",
        evidence={"break_frame": 512, "stall_count": 1},
    )

    with pytest.raises(pytest.fail.Exception) as raised:
        declare_void_stimulus(
            "tests/audio.py::test_exact", verdict, tmp_path, pending={}, explains={}
        )

    assert raised.value.msg == (
        f"{VOID_STIMULUS_MARKER} tests/audio.py::test_exact: "
        '{"break_frame":512,"stall_count":1}'
    )
    assert raised.value.pytrace is True
    artifacts = list(tmp_path.glob("*.json"))
    assert len(artifacts) == 1
    assert json.loads(artifacts[0].read_text(encoding="utf-8")) == {
        "node": "tests/audio.py::test_exact",
        "reason": "source_stalled_at_break",
        "evidence": {"break_frame": 512, "stall_count": 1},
        "v": 1,
        "kind": "stimulus",
        "class": "rerun",
        "marker": VOID_STIMULUS_MARKER,
        "scope": "node",
        "pending": {},
        "explains": {},
    }
    declaration = declaration_of(raised.value)
    assert declaration is not None
    assert declaration.record == artifacts[0]
