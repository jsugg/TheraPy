"""An attached v62 producer with no PCM leaves a retryable voice failure."""

from os import getenv
from pathlib import Path

import pytest
from playwright.sync_api import Route, expect

from tests.suites.dom.harness import AppHarness
from tests.suites.dom.ramp_microphone import (
    RAMP_IN_THE_CAPTURE_CONTEXT,
    RAMP_MICROPHONE,
)
from tests.suites.dom.scheduled_render_ramp import simulate_default_audio_rate
from tests.suites.dom.test_typed_chat_without_microphone import (
    dom_browser as dom_browser,
)

pytestmark = [
    pytest.mark.dom,
    pytest.mark.skipif(bool(getenv("THERAPY_DOM_CAPTURE_V61")), reason="v62 capture ledger"),
]

GATE_INPUT = """
class GatedRenderCapture extends RenderCapture {
  constructor(options) {
    super(options);
    this.port.addEventListener("message", ({data}) => {
      if (data === "test:open-input") this.testInputOpen = true;
    });
  }

  process(inputs, outputs) {
    return super.process(this.testInputOpen ? inputs : [], outputs);
  }
}
registerProcessor("capture-render", GatedRenderCapture);
"""


def _gate_render_input(route: Route) -> None:
    source = Path("src/therapy/server/static/capture-v62/render-worklet.js").read_text()
    original = 'registerProcessor("capture-render", RenderCapture);'
    assert original in source
    route.fulfill(
        status=200, content_type="text/javascript", body=source.replace(original, GATE_INPUT)
    )


@pytest.mark.parametrize("action", ["release", "expiry"])
def test_v62_attached_hold_without_pcm_fails(app: AppHarness, action: str) -> None:
    page = app.page
    page.context.route("**/capture-v62/render-worklet.js", _gate_render_input)
    simulate_default_audio_rate(app, 16_000)
    app.reopen()
    app.attempt_conversation()
    app.open_channel()
    app.drive("connected")
    app.page.evaluate(RAMP_MICROPHONE)
    app.page.evaluate(RAMP_IN_THE_CAPTURE_CONTEXT)

    page = app.page
    page.locator("#mic").hover()
    page.mouse.down()
    page.wait_for_function("""() => captureSource && captureGraph?.ledger?.waitingForMicrophone
        && !!captureGraph.ledger.renderNode && document.getElementById("mic").ariaPressed === "true"
        && !voiceCaptureWasLive""")
    expect(page.locator("#recording-cue")).to_be_hidden()
    expect(page.locator("#turn-status")).to_have_text("Starting microphone…")
    if action == "release":
        page.mouse.up()
    else:
        expect(page.locator("#microphone-notice-text")).to_contain_text(
            "The microphone isn’t sending audio.", timeout=8_000
        )
        page.mouse.up()
    expect(page.locator("#microphone-notice-text strong")).to_be_visible()
    expect(page.locator("#mic")).to_have_attribute("aria-pressed", "false")
    assert app.turn == {"state": "failed", "reason": "not_recorded"}
    assert not any(message["type"] == "audio_turn" for message in app.sent())

    app.type_message("Still here")
    sent = app.sent()[-1]
    assert sent["type"] == "user_text"
    assert sent["text"] == "Still here"
    assert str(sent.get("client_turn_id", "")).startswith("webrtc-text:")
    app.receive({"type": "transcript", "role": "assistant", "text": "I can reply"})
    expect(page.locator("#chat .msg.assistant").last).to_contain_text("I can reply")

    page.locator("#mic").hover()
    page.mouse.down()
    page.wait_for_function("""() => captureSource && captureGraph?.ledger?.waitingForMicrophone
        && !!captureGraph.ledger.renderNode""")
    page.evaluate("() => captureGraph.ledger.renderNode.port.postMessage('test:open-input')")
    page.wait_for_function("() => voiceCaptureWasLive && Turn.state === 'capturing'")
    page.mouse.up()
    assert len(app.offers) == 1
