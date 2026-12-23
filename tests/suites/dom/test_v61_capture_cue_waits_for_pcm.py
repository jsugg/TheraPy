"""The capture cue follows PCM buffered by the v61 AudioWorklet."""

from os import getenv
from pathlib import Path

import pytest
from playwright.sync_api import Route, expect

from tests.suites.dom.harness import WORKLET_ONLY, AppHarness
from tests.suites.dom.ramp_microphone import (
    RAMP_IN_THE_CAPTURE_CONTEXT,
    RAMP_MICROPHONE,
    assert_whole_ramp,
    play,
    wait_for_phase,
    wire_turns,
)
from tests.suites.dom.scheduled_render_ramp import simulate_default_audio_rate
from tests.suites.dom.test_typed_chat_without_microphone import (
    dom_browser as dom_browser,
)

pytestmark = [
    pytest.mark.dom,
    WORKLET_ONLY,
    pytest.mark.skipif(not getenv("THERAPY_DOM_CAPTURE_V61"), reason="v61 worklet cue"),
]

GATE_INPUT = """
class GatedMicCapture extends MicCaptureProcessor {
  constructor() {
    super();
    this.port.addEventListener("message", ({data}) => {
      if (data === "test:open-input") this.testInputOpen = true;
    });
  }

  process(inputs) {
    if (!this.testInputOpen) return super.process([]);
    if (!this.testFirstPcm && this._recording && inputs[0]?.[0]?.length) {
      this.testFirstPcm = true;
      const opening = new Float32Array(inputs[0][0].length).fill(0.5);
      super.process([[opening]]);
      return true;
    }
    return super.process(inputs);
  }
}
registerProcessor("mic-capture", GatedMicCapture);
"""


def _gate_worklet_input(route: Route) -> None:
    source = Path("src/therapy/server/static/mic-capture-worklet.js").read_text()
    original = 'registerProcessor("mic-capture", MicCaptureProcessor);'
    assert original in source
    route.fulfill(
        status=200, content_type="text/javascript", body=source.replace(original, GATE_INPUT)
    )


def test_hold_cue_waits_for_first_pcm_and_keeps_the_opening(app: AppHarness) -> None:
    app.page.context.route("**/mic-capture-worklet.js", _gate_worklet_input)
    simulate_default_audio_rate(app, 16_000)
    app.reopen()
    app.attempt_conversation()
    assert app.microphone_requests == 0
    app.open_channel()
    app.drive("connected")
    page = app.page
    page.evaluate(RAMP_MICROPHONE)
    page.evaluate(RAMP_IN_THE_CAPTURE_CONTEXT)

    page.locator("#mic").hover()
    page.mouse.down()
    page.wait_for_function("() => bufferedTurnMode === 'hold' && captureActive")
    assert page.evaluate("() => Turn.state") != "capturing"
    expect(page.locator("#recording-cue")).to_be_hidden()
    expect(page.get_by_text("Starting microphone…", exact=True)).to_be_visible()

    page.evaluate("() => captureGraph.node.port.postMessage('test:open-input')")
    expect(page.locator("#recording-cue")).to_be_visible()
    assert page.evaluate("() => Turn.state") == "capturing"
    expect(page.get_by_text("Starting microphone…", exact=True)).to_be_hidden()
    play(app, 8_000, 0)
    page.wait_for_function("() => window.__rampMic.indexNow() >= 8_000")
    page.mouse.up()

    wait_for_phase(app, "end")
    (samples,) = wire_turns(app).values()
    assert samples[:128] == [16_383] * 128
    assert_whole_ramp(samples, 0, 8_000)


LEGACY_PORT = """
class CachedMicCapture extends MicCaptureProcessor {
  constructor() {
    super();
    const send = this.port.postMessage.bind(this.port);
    this.port.postMessage = (data, ...transfer) => {
      if (data instanceof Int16Array || data?.done) send(data, ...transfer);
    };
  }
}
registerProcessor("mic-capture", CachedMicCapture);
"""


def _serve_legacy_worklet(route: Route) -> None:
    cached = getenv("THERAPY_TEST_CACHED_WORKLET")
    if cached:
        route.fulfill(status=200, content_type="text/javascript", path=cached)
        return
    source = Path("src/therapy/server/static/mic-capture-worklet.js").read_text()
    original = 'registerProcessor("mic-capture", MicCaptureProcessor);'
    assert original in source
    route.fulfill(
        status=200, content_type="text/javascript", body=source.replace(original, LEGACY_PORT)
    )


def test_buffered_pcm_from_a_cached_worklet_raises_the_cue(app: AppHarness) -> None:
    app.page.context.route("**/mic-capture-worklet.js", _serve_legacy_worklet)
    simulate_default_audio_rate(app, 16_000)
    app.reopen()
    app.attempt_conversation()
    app.open_channel()
    app.drive("connected")

    page = app.page
    page.locator("#mic").hover()
    page.mouse.down()
    page.wait_for_function("() => capturedChunks.some(chunk => chunk.length > 0)")
    assert page.evaluate("() => Turn.state") == "capturing"
    expect(page.locator("#recording-cue")).to_be_visible()
    page.mouse.up()
    wait_for_phase(app, "end")


def _hold_with_attached_producer(app: AppHarness, *, gate_input: bool = True) -> None:
    if gate_input:
        app.page.context.route("**/mic-capture-worklet.js", _gate_worklet_input)
    simulate_default_audio_rate(app, 16_000)
    app.reopen()
    app.attempt_conversation()
    app.open_channel()
    app.drive("connected")
    app.page.evaluate(RAMP_MICROPHONE)
    app.page.evaluate(RAMP_IN_THE_CAPTURE_CONTEXT)
    app.page.locator("#mic").hover()
    app.page.mouse.down()
    app.page.wait_for_function("() => captureSource && bufferedTurnMode === 'hold' && captureActive")


def test_releasing_an_attached_hold_without_pcm_fails(app: AppHarness) -> None:
    _hold_with_attached_producer(app)
    page = app.page
    expect(page.locator("#recording-cue")).to_be_hidden()
    assert page.evaluate("() => capturedChunks.length") == 0
    page.mouse.up()
    page.wait_for_function("() => !stoppingTurns.length")

    assert app.turn == {"state": "failed", "reason": "not_recorded"}
    assert not any(message.get("phase") == "chunk" for message in app.sent())


def test_an_attached_hold_without_pcm_times_out_and_can_retry(app: AppHarness) -> None:
    _hold_with_attached_producer(app)
    page = app.page
    expect(page.locator("#turn-status")).to_have_text("Starting microphone…")
    expect(page.locator("#microphone-notice-text")).to_contain_text(
        "The microphone isn’t sending audio.", timeout=8_000
    )
    expect(page.locator("#microphone-retry")).to_be_visible()
    expect(page.locator("#recording-cue")).to_be_hidden()
    expect(page.locator("#mic")).to_have_attribute("aria-pressed", "false")
    assert app.turn == {"state": "failed", "reason": "not_recorded"}
    assert not any(message.get("phase") == "chunk" for message in app.sent())
    page.mouse.up()
    assert app.turn == {"state": "failed", "reason": "not_recorded"}

    app.type_message("Still here")
    sent = app.sent()[-1]
    assert sent["type"] == "user_text"
    assert sent["text"] == "Still here"
    assert str(sent.get("client_turn_id", "")).startswith("webrtc-text:")
    app.receive({"type": "transcript", "role": "assistant", "text": "I can reply"})
    expect(page.locator("#chat .msg.assistant").last).to_contain_text("I can reply")

    page.locator("#mic").hover()
    page.mouse.down()
    page.wait_for_function("() => captureSource && bufferedTurnMode === 'hold' && captureActive")
    page.evaluate("() => captureGraph.node.port.postMessage('test:open-input')")
    expect(page.locator("#recording-cue")).to_be_visible()
    play(app, 8_000, 0)
    page.wait_for_function("() => window.__rampMic.indexNow() >= 8_000")
    page.mouse.up()
    wait_for_phase(app, "end")
    (samples,) = wire_turns(app).values()
    assert_whole_ramp(samples, 0, 8_000)
    assert len(app.offers) == 1


def test_zero_valued_pcm_opens_the_v61_cue(app: AppHarness) -> None:
    _hold_with_attached_producer(app, gate_input=False)
    page = app.page
    page.wait_for_function("() => capturedChunks.some(chunk => chunk.length > 0)")
    assert page.evaluate("() => capturedChunks.every(chunk => chunk.every(value => value === 0))")
    expect(page.locator("#recording-cue")).to_be_visible()
    assert app.turn["state"] == "capturing"
    page.mouse.up()
    wait_for_phase(app, "end")
