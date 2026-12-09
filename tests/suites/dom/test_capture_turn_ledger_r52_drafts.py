from pathlib import Path

import pytest
from playwright.sync_api import Page

_REPLAYS = Path(__file__).with_name("capture_turn_ledger_r52_drafts.js").read_text()


@pytest.mark.parametrize(
    "replay",
    [
        "cutoff",
        "cutoff-checkpoint",
        "coarse",
        "native-transient",
        "native-long",
        "native-falls",
        "render-covered-labels",
        "render-lasting",
        "native-burst",
        "native-early-step",
        "native-short-rise",
        "native-open-rise",
        "render-lasting-edge",
        "render-long-hide",
        "render-release-drop",
    ],
)
def test_draft_keeps_indexed_samples_and_states_its_bound(
    static_page: Page, replay: str
) -> None:
    static_page.evaluate(
        """async ({replays, replay}) => {
          const {TurnLedger} = await import('/capture-v62/turn-ledger.js');
          (0, eval)('(' + replays + ')')(TurnLedger, replay);
        }""",
        {"replays": _REPLAYS, "replay": replay},
    )
