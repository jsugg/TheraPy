from pathlib import Path

import pytest

from tests.suites.dom.harness import AppHarness

pytestmark = pytest.mark.dom
_INPUT = Path(__file__).with_name("capture_frame_clock_kind_inputs.js").read_text()


@pytest.mark.parametrize("schedule", ["seed 3:165", "seed 3:271", "seed 3:304"])
def test_audio_ending_at_the_press_shows_capture_failure(app: AppHarness, schedule: str) -> None:
    app.show_debug_notices()
    result = app.page.evaluate("""async ({input, schedule}) => {
      const {TurnLedger}=await import('/capture-v62/turn-ledger.js');
      const out=(0,eval)('('+input+')')(TurnLedger,schedule);
      for(const effect of out.terminal) applyCaptureEffect(effect);
      return out.terminal.map(({type,reason})=>({type,reason}));
    }""", {"input": _INPUT, "schedule": schedule})
    assert result == [{"type": "not-recorded", "reason": "unproved_capture"}], result
    notice = app.page.locator("[data-voice-capture-failed]")
    assert notice.is_visible()
    assert notice.inner_text().strip()
    assert app.page.locator("[data-voice-no-sound]").count() == 0
