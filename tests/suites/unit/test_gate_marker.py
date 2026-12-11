"""The shared `GATE_ASSERTION` emitter, read back through the sweep's own parser."""

from __future__ import annotations

import json
import re
from typing import cast

import pytest

from tests.scripts.loaded_arm import parse_assertion_markers
from tests.utils.gate_marker import GateMarker, print_gate_assertion

pytestmark = pytest.mark.unit

AC = "AC-T"
CONTRACT_KEYS = {
    "ac",
    "claim",
    "conjuncts",
    "evaluated",
    "measured",
    "passed",
    "window",
    "witness",
}


def _gate() -> GateMarker:
    return GateMarker(AC, "a-claim", start="the stimulus", end="the read", run="r1")


def _swept(capsys: pytest.CaptureFixture[str]) -> tuple[int, bool | None, bool]:
    return parse_assertion_markers(capsys.readouterr().out, AC)


def test_a_held_claim_prints_one_passing_marker_only_when_emitted(
    capsys: pytest.CaptureFixture[str],
) -> None:
    gate = _gate()
    gate.record({"first": True, "second": True})
    assert _swept(capsys) == (0, None, False)

    gate.emit()

    assert _swept(capsys) == (1, True, False)


def test_a_failing_conjunct_prints_a_failing_marker_before_any_emit(
    capsys: pytest.CaptureFixture[str],
) -> None:
    gate = _gate()
    gate.record({"held": True})

    gate.record({"broken": False})

    assert _swept(capsys) == (1, False, False)


def test_a_gate_with_nothing_recorded_prints_nothing(
    capsys: pytest.CaptureFixture[str],
) -> None:
    _gate()

    assert capsys.readouterr().out == ""


def test_both_shapes_print_exactly_the_contract_keys(
    capsys: pytest.CaptureFixture[str],
) -> None:
    gate = _gate()
    gate.measured["elapsed_ms"] = 12.5
    gate.record({"held": True})
    gate.emit()
    print_gate_assertion(
        AC,
        "a-claim",
        {"held": False},
        start="the stimulus",
        end="the read",
        measured={},
        witness={"run": "r1"},
    )

    out = capsys.readouterr().out
    bodies = re.findall(r"^GATE_ASSERTION (\{.*\})$", out, flags=re.MULTILINE)
    assert len(bodies) == 2, out
    for body in bodies:
        marker = cast(dict[str, object], json.loads(body))
        assert set(marker) == CONTRACT_KEYS
        assert body == json.dumps(marker, sort_keys=True)
        assert marker["window"] == {"start": "the stimulus", "end": "the read"}
        assert marker["evaluated"] is True
    assert parse_assertion_markers(out, AC) == (2, False, False)
