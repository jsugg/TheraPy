"""EOF must preserve pending ownership bounds and distinguish missing input from silence."""
import json
import subprocess
from pathlib import Path
from typing import Any

import pytest

pytestmark = pytest.mark.dom


@pytest.fixture(scope="module")
def terminal_inputs() -> dict[str, Any]:
    folder = Path(__file__).parent
    result = subprocess.run(
        ["nice", "-n", "10", "node", str(folder / "capture_terminal_liveness_r111_cases.mjs")],
        cwd=folder.parents[2], capture_output=True, text=True, check=True,
    )
    return json.loads(result.stdout)


def _settled_once(result: dict[str, Any]) -> None:
    assert result["errors"] == [], result
    assert all(len(outcomes) == 1 for outcomes in result["outcomes"].values()), result


def test_a_mapping_reply_after_EOF_preserves_the_card_cut_and_the_next_hold(terminal_inputs: dict[str, Any]) -> None:
    result = terminal_inputs["delayed"]
    _settled_once(result)
    assert len(result["cards"]) == 1, result
    card = result["cards"][0]
    assert card["ids"] == ["A", "B"], result
    assert card["parts"][0]["first"] == 1920, result
    assert card["parts"][-1]["end"] == 8960, result
    assert card["at"] >= 16387, result
    assert all(part["exact"] for part in card["parts"]), result
    assert all(a["end"] == b["first"] for a, b in zip(card["parts"], card["parts"][1:], strict=False)), result
    assert result["sealed"] == [{"id": "C", "first": 9856, "end": 14080, "exact": True}], result

    alone = terminal_inputs["delayedWithoutSuccessor"]
    _settled_once(alone)
    assert alone["cards"][0]["parts"][-1]["end"] == 8960, alone

    missing = terminal_inputs["missingReply"]
    _settled_once(missing)
    assert missing["cards"][0]["at"] <= 190001, missing
    assert missing["cards"][0]["parts"][-1]["end"] <= 9856, missing
    assert missing["sealed"] == [{"id": "C", "first": 9856, "end": 14080, "exact": True}], missing


def test_a_dropped_suffix_inside_the_pair_is_unproved_capture_not_silence(terminal_inputs: dict[str, Any]) -> None:
    clean = terminal_inputs["completeZeros"]
    _settled_once(clean)
    assert all(outcomes[0]["reason"] == "no_sound" for outcomes in clean["outcomes"].values()), clean

    for name in ("droppedSuffix", "incompleteZeros"):
        result = terminal_inputs[name]
        _settled_once(result)
        assert all((outcomes[0]["type"], outcomes[0]["reason"]) == ("not-recorded", "unproved_capture")
                   for outcomes in result["outcomes"].values()), result
