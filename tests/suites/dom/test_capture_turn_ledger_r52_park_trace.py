from pathlib import Path

import pytest
from playwright.sync_api import Page

_REPLAY = Path(__file__).with_name("capture_turn_ledger_r52_park_trace.js").read_text()


@pytest.mark.parametrize(
    "name", ["reference-109200", "thirteen-quantum-cap", "disposition-sent", "disposition-draft", "stopped-loss"]
)
def test_render_draft_keeps_the_trace_tail_within_its_sample_cap(
    static_page: Page, name: str
) -> None:
    static_page.evaluate(
        """async ({replay, name}) => {
          const {TurnLedger} = await import('/capture-v62/turn-ledger.js');
          (0, eval)('(' + replay + ')')(TurnLedger, name);
        }""",
        {"replay": _REPLAY, "name": name},
    )
