import pytest
from playwright.sync_api import expect

from tests.suites.dom.harness import AppHarness
from tests.suites.dom.ramp_microphone import wire_turn_order
from tests.suites.dom.v61_recorder_witness import (
    EARLIER,
    LATER,
    _complete_tap_without_earlier_pcm,
    _open,
    _wait_for_tag,
)

pytestmark = pytest.mark.dom


def test_capacity_lost_during_admission_does_not_seed_the_next_message(
    app: AppHarness, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The next message must never contain sound from the hold refused because storage filled."""
    monkeypatch.setenv("THERAPY_DOM_CAPTURE_V61", "1")
    _open(app)
    app.page.evaluate(
        """tag => {
            const reconcile = reconcileMicInputPolicy;
            const gate = new Promise(resolve => { window.__allowRoute = resolve; });
            reconcileMicInputPolicy = async () => {
              const before = bufferedTurnMode === "hold";
              const result = await reconcile();
              if (before) {
                window.__routeWaiting = true;
                await gate;
              }
              return result;
            };
            const count = unresolvedAudioTurnCount;
            unresolvedAudioTurnCount = () => window.__budgetFull
              ? AUDIO_TURN_UNRESOLVED_MAX_TURNS : count();
            window.__tag(tag);
            window.__press("pointerdown", 1);
        }""",
        EARLIER,
    )
    app.page.wait_for_function("() => window.__routeWaiting")
    _wait_for_tag(app, EARLIER)
    app.page.evaluate("() => { window.__budgetFull = true; window.__allowRoute(); }")
    expect(app.page.locator("[data-voice-storage-full]")).to_be_visible(timeout=5000)
    assert wire_turn_order(app) == []
    app.page.evaluate(
        """tag => {
            window.__press("pointerup", 1);
            window.__budgetFull = false;
            window.__tag(tag);
            window.__tap(2);
        }""",
        LATER,
    )
    _complete_tap_without_earlier_pcm(app, 3)
