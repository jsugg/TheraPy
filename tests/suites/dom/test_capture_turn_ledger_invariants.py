"""Generated v62 ledger schedules on both producers, checked against indexed audio."""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import cast

import pytest
from playwright.sync_api import Page

pytestmark = pytest.mark.dom

_SUITE = Path(__file__).with_name("capture_turn_ledger_v4_dom_suite.js").read_text()
_FRAME_ORACLE = Path(__file__).with_name("capture_turn_ledger_v4_dom_oracle.js").read_text()
_DEADLINE_CHECK = Path(__file__).with_name("capture_turn_ledger_r52_deadline.js").read_text()
_OWNERSHIP = Path(__file__).with_name("capture_turn_ledger_deadline_ownership.mjs").read_text()

_LIFECYCLE = (
    Path(__file__).with_name("capture_turn_ledger_lifecycle_cases.js").read_text()
)

_RUN = """async ({suite, lifecycle, seeds, named, extensions, frameOracle, deadlineCheck, ownership}) => {
  const {TurnLedger} = await import('/capture-v62/turn-ledger.js');
  const {createCaptureCore} = await import('/capture-v62/capture-core.js');
  const assert = {
    ok(value,message){if(!value)throw Error(message);},
    equal(actual,expected,message){if(actual!==expected)throw Error(message+': '+actual+' != '+expected);},
    deepEqual(actual,expected,message){if(JSON.stringify(actual)!==JSON.stringify(expected))throw Error(message);},
  };
  const checkOwnership = new Function('assert',ownership.replace(/^import .*$/m,'').replace('export ','')
    +';return checkDeadlineOwnership;')(assert);
  const producer = (0,eval)(lifecycle);
  const checkDeadline = (0,eval)('('+deadlineCheck+')');
  const deadlineReceipt = render => {
    let result;
    const observed = {deadlineReceipt(...args) {
      const row=producer.deadlineReceipt(...args);
      if(args.length===2)result=row;
      return row;
    }};
    checkDeadline(createCaptureCore,observed,render,checkOwnership);
    return result;
  };
  const started = performance.now();
  const out = (0, eval)('(' + suite + ')')(TurnLedger, {
    seeds, named, extensions, workletCheck:(0,eval)(frameOracle), deadlineReceipt,
  });
  const counts = {};
  for (const {violations} of out.failing) {
    for (const n of new Set(violations.map(v => v.invariant))) counts[n] = (counts[n] ?? 0) + 1;
  }
  return {
    ms: Math.round(performance.now() - started),
    schedules: out.schedules,
    red: out.failing.length,
    counts,
    failing: out.failing.map(({name, violations}) => ({name, violations})),
    outside: out.outside,
    coverage: out.coverage,
  };
}"""


def _run(
    page: Page, *, seeds: list[int], named: bool = False, extensions: bool = False
) -> dict[str, object]:
    result = cast(
        "dict[str, object]",
        page.evaluate(
            _RUN,
            {
                "suite": _SUITE,
                "lifecycle": _LIFECYCLE,
                "seeds": seeds,
                "named": named,
                "extensions": extensions,
                "frameOracle": _FRAME_ORACLE,
                "deadlineCheck": _DEADLINE_CHECK,
                "ownership": _OWNERSHIP,
            },
        ),
    )
    print({key: v for key, v in result.items() if key != "failing"})
    return result



def test_v4_dom_oracle_copies_match_the_accepted_gate() -> None:
    folder = Path(__file__).parent
    assert hashlib.sha256((folder / "capture_turn_ledger_v4_dom_suite.js").read_bytes()).hexdigest() == (
        "c3d75c9a4947e0440a4933a63ee30a5d9b404474fec02d939c636e4005811e61"
    )
    assert hashlib.sha256((folder / "capture_turn_ledger_v4_dom_oracle.js").read_bytes()).hexdigest() == (
        "53c83411458d1f1dd16ca879acd946bd0857bcb225bf3d3f405595b73e68904a"
    )


def test_each_reviewer_finding_keeps_its_invariant(static_page: Page) -> None:
    result = _run(static_page, seeds=[], named=True)
    assert result["schedules"] == 68, result
    assert result["failing"] == [], result


@pytest.mark.parametrize("seed", [1, 2, 3])
def test_generated_schedules_keep_every_invariant(static_page: Page, seed: int) -> None:
    result = _run(static_page, seeds=[seed])
    assert result["schedules"] == 400, result
    boundary_limits: dict[int, set[str]] = {1: {"seed 1:235"}, 2: {"seed 2:81", "seed 2:189"}, 3: set()}
    assert set(cast("list[str]", result["outside"])) <= boundary_limits[seed], result
    failing = cast("list[dict[str, object]]", result["failing"])
    assert failing == [], (len(failing), failing[:10])


def test_successor_exits_deadlines_and_receipts_keep_every_invariant(
    static_page: Page,
) -> None:
    result = _run(static_page, seeds=[], extensions=True)
    assert result["schedules"] == 204, result
    coverage = cast("dict[str, dict[str, int]]", result["coverage"])
    assert all(count >= 2 for count in coverage["splits"].values()), coverage
    failing = cast("list[dict[str, object]]", result["failing"])
    assert failing == [], (len(failing), failing[:10])


def test_discarding_cards_releases_their_turns(static_page: Page) -> None:
    cases = Path(__file__).with_name("capture_turn_ledger_unknown_assignment_cases.js").read_text()
    result = static_page.evaluate(
        """async cases => {
      const ledgerModule = await import('/capture-v62/turn-ledger.js');
      const {CaptureRuntime} = await import('/capture-v62/capture-runtime.js');
      const {RecoveryStore} = await import('/capture-v62/recovery-store.js');
      return (0, eval)(cases).discard({
        TurnLedger: ledgerModule.TurnLedger, CaptureRuntime, RecoveryStore,
      });
    }""",
        cases,
    )
    assert result["cardChecks"] == [
        {"ids": [f"A{i}", f"B{i}"], "exact": True} for i in range(8)
    ], result
    assert result["discarded"] == 8, result
    assert result["ninth"].count("sealed") == 1, result
    assert result["exact"], result
