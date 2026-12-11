from pathlib import Path

import pytest
from playwright.sync_api import Page

_REPLAY = Path(__file__).with_name("capture_turn_ledger_r52_park.js").read_text()


@pytest.mark.parametrize("path", ["park", "released", "successor"])
def test_render_draft_keeps_its_boundary_quantum_short_of_a_successor(
    static_page: Page, path: str
) -> None:
    static_page.evaluate(
        """async ({replay, path}) => {
          const {TurnLedger} = await import('/capture-v62/turn-ledger.js');
          (0, eval)('(' + replay + ')')(TurnLedger, path);
        }""",
        {"replay": _REPLAY, "path": path},
    )
