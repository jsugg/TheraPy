"""Irrevocable input termination must settle each hold once under any ownership rule."""
import json
import subprocess
from pathlib import Path
from typing import Any

import pytest

pytestmark = pytest.mark.dom


@pytest.fixture(scope="module")
def terminal_inputs() -> dict[str, dict[str, Any]]:
    folder = Path(__file__).parent
    result = subprocess.run(["nice", "-n", "10", "node", str(folder / "capture_terminal_liveness_cases.mjs")],
                            cwd=folder.parents[2], capture_output=True, text=True, check=True)
    return {row["name"]: row for row in json.loads(result.stdout)}


@pytest.mark.parametrize("case", ["unmapped-pair-EOF-before-tail", "unmapped-silent-pair-EOF",
                                  "unmapped-sounded-pair-stale-cancel"])
def test_EOF_and_both_deadlines_settle_each_hold_once_without_throwing(terminal_inputs: dict[str, dict[str, Any]], case: str):
    result = terminal_inputs[case]
    assert result["throws"] == [], ("terminal sequence threw", result)
    assert all(len(outcomes) == 1 for outcomes in result["outcomes"].values()), (
        "a hold did not end exactly once after EOF and both deadlines", result,
    )
    assert result["duplicateSentSamples"] == [], ("a source sample was sent twice", result)
