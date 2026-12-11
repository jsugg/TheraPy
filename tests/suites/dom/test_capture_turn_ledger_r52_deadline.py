from pathlib import Path

import pytest
from playwright.sync_api import Page

_CHECK = Path(__file__).with_name("capture_turn_ledger_r52_deadline.js").read_text()
_OWNERSHIP = Path(__file__).with_name("capture_turn_ledger_deadline_ownership.mjs").read_text()
_LIFECYCLE = (
    Path(__file__).with_name("capture_turn_ledger_lifecycle_cases.js").read_text()
)


@pytest.mark.parametrize("render", [False, True], ids=["processor", "worklet"])
def test_proposal_at_deadline_has_its_own_bounded_fallback(
    static_page: Page, render: bool
) -> None:
    static_page.evaluate(
        """async ({check, lifecycle, render, ownership}) => {
          const assert = {
            ok(value,message){if(!value)throw Error(message);},
            equal(actual,expected,message){if(actual!==expected)throw Error(message+': '+actual+' != '+expected);},
            deepEqual(actual,expected,message){if(JSON.stringify(actual)!==JSON.stringify(expected))throw Error(message);},
          };
          const checkOwnership=new Function('assert',ownership.replace(/^import .*$/m,'').replace('export ','')
            +';return checkDeadlineOwnership;')(assert);
          const {createCaptureCore} = await import('/capture-v62/capture-core.js');
          (0, eval)('(' + check + ')')(createCaptureCore, (0, eval)(lifecycle), render, checkOwnership);
        }""",
        {"check": _CHECK, "lifecycle": _LIFECYCLE, "render": render, "ownership": _OWNERSHIP},
    )
