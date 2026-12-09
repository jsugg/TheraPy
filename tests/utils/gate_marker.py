"""The `GATE_ASSERTION` line a binding claim prints for the certification sweep.

`tests/scripts/loaded_arm.py` decides an iteration from this line's `passed`
rather than from pytest's exit code, which cannot tell a real red from a harness
fault. So a red run has to print its marker before the failure unwinds the test,
and the sweep's all() over a node's markers is that node's verdict.

Two shapes, because a carrier either has one place to print from or it does not:

- `print_gate_assertion` prints one claim per binding assert, ahead of it, for a
  test with no `finally` to print from.
- `GateMarker` accumulates one claim across many asserts and prints it either
  the moment a conjunct fails or once after the last one holds.
"""

from __future__ import annotations

import json
from collections.abc import Callable


def print_gate_assertion(
    ac: str,
    claim: str,
    conjuncts: dict[str, bool],
    *,
    start: str,
    end: str,
    measured: dict[str, object],
    witness: dict[str, object],
    default: Callable[[object], object] | None = str,
) -> None:
    """Print one binding claim; `passed` is all() over its conjuncts.

    `default` is `json.dumps`'s: `str` stringifies a value the encoder cannot
    serialise, and None lets the encoder raise instead.
    """
    marker = {
        "ac": ac,
        "claim": claim,
        "conjuncts": conjuncts,
        "evaluated": True,
        "measured": measured,
        "passed": all(conjuncts.values()),
        "window": {"start": start, "end": end},
        "witness": witness,
    }
    encoded = json.dumps(marker, sort_keys=True, default=default)
    print(f"GATE_ASSERTION {encoded}", flush=True)


class GateMarker:
    """One node's claim, recorded conjunct by conjunct across its asserts.

    A failing conjunct prints the marker as it is recorded, before its assert can
    raise, so a red run still reads `passed: false`; a green run prints it once,
    through `emit`, after its last binding assert.
    """

    def __init__(
        self, ac: str, claim: str, *, start: str, end: str, **witness: object
    ) -> None:
        self.ac = ac
        self.claim = claim
        self.window = {"start": start, "end": end}
        self.witness = witness
        self.conjuncts: dict[str, bool] = {}
        self.measured: dict[str, object] = {}

    def record(self, conjuncts: dict[str, bool]) -> None:
        held = {name: bool(holds) for name, holds in conjuncts.items()}
        self.conjuncts.update(held)
        if not all(held.values()):
            self.emit()

    def emit(self) -> None:
        print_gate_assertion(
            self.ac,
            self.claim,
            self.conjuncts,
            start=self.window["start"],
            end=self.window["end"],
            measured=self.measured,
            witness=self.witness,
        )
