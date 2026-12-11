from pathlib import Path

from playwright.sync_api import Page

_REPLAY = (
    Path(__file__).with_name("capture_turn_ledger_r52_stopped_processor.js").read_text()
)


def test_stopped_processor_drafts_until_the_latest_release_mapping_is_read(
    static_page: Page,
) -> None:
    static_page.evaluate(
        """async replay => {
          const {TurnLedger} = await import('/capture-v62/turn-ledger.js');
          (0, eval)('(' + replay + ')')(TurnLedger);
        }""",
        _REPLAY,
    )
