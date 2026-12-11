from pathlib import Path

from playwright.sync_api import Page

_REPLAY = Path(__file__).with_name("capture_turn_ledger_r52_sent_tail_trace.js").read_text()


def test_sent_tail_keeps_the_indexed_trace_with_both_release_mappings(static_page: Page) -> None:
    static_page.evaluate(
        """async replay => {
          const {TurnLedger} = await import('/capture-v62/turn-ledger.js');
          (0, eval)('(' + replay + ')')(TurnLedger);
        }""",
        _REPLAY,
    )
