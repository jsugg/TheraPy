"""A first-PCM timeout belongs to the stalled voice gesture."""

import re
from os import getenv
from pathlib import Path

import pytest
from playwright.sync_api import Page, Route, expect

from tests.suites.dom.harness import WORKLET_ONLY, AppHarness
from tests.suites.dom.ramp_microphone import (
    RAMP_IN_THE_CAPTURE_CONTEXT,
    RAMP_MICROPHONE,
)
from tests.suites.dom.scheduled_render_ramp import simulate_default_audio_rate
from tests.suites.dom.test_typed_chat_without_microphone import (
    dom_browser as dom_browser,
)
from tests.suites.dom.test_v61_capture_cue_waits_for_pcm import (
    GATE_INPUT as LEGACY_GATE,
)
from tests.suites.dom.test_v62_first_pcm_watchdog import GATE_INPUT as RENDER_GATE

pytestmark = [pytest.mark.dom, WORKLET_ONLY]
V61 = bool(getenv("THERAPY_DOM_CAPTURE_V61"))
STARTING = "Starting microphone…"

TRACE_FIRST_PCM_TIMEOUT = """() => {
    const start = window.setTimeout;
    window.__firstPcmTimers = [];
    window.setTimeout = (callback, delay, ...args) => {
        const body = callback.toString();
        if (!body.includes('"startup_timeout"')
            || !/captureGraph !== graph|source.startupTimer !== timer/.test(body)) {
            return start(callback, delay, ...args);
        }
        const timer = {delay};
        window.__firstPcmTimers.push(timer);
        return start(() => { timer.elapsed = true; callback(...args); }, delay);
    };
}"""


def _gate_input(route: Route) -> None:
    path, marker, gate = (
        ("mic-capture-worklet.js", 'registerProcessor("mic-capture", MicCaptureProcessor);', LEGACY_GATE)
        if V61
        else ("capture-v62/render-worklet.js", 'registerProcessor("capture-render", RenderCapture);', RENDER_GATE)
    )
    source = Path("src/therapy/server/static", path).read_text()
    assert source.count(marker) == 1
    route.fulfill(content_type="text/javascript", body=source.replace(marker, gate))


def _prepare(app: AppHarness) -> Page:
    path = "**/mic-capture-worklet.js" if V61 else "**/capture-v62/render-worklet.js"
    app.page.context.route(path, _gate_input)
    simulate_default_audio_rate(app, 16_000)
    app.reopen()
    app.attempt_conversation()
    app.open_channel()
    app.drive("connected")
    page = app.page
    page.evaluate(RAMP_MICROPHONE)
    page.evaluate(RAMP_IN_THE_CAPTURE_CONTEXT)
    page.evaluate(TRACE_FIRST_PCM_TIMEOUT)
    return page


def _press(app: AppHarness) -> None:
    page = app.page
    page.locator("#mic").hover()
    page.mouse.down()
    page.wait_for_function(
        "() => captureSource && bufferedTurnMode === 'hold' && captureActive" if V61 else
        """() => captureSource && captureGraph?.ledger?.waitingForMicrophone
            && captureGraph.ledger.renderNode && !voiceCaptureWasLive
            && document.getElementById("mic").ariaPressed === 'true'"""
    )


def assert_typed_submission(app: AppHarness, text: str) -> None:
    bubble = app.page.locator("#chat .msg.user[data-typed-turn]").last
    submission = bubble.get_attribute("data-rtc-submission-id")
    assert submission
    assert re.fullmatch(r"webrtc-text:[0-9a-f]+", submission)
    sent = app.sent()
    expected = {"type": "user_text", "text": text, "client_turn_id": submission}
    assert sent[-1] == expected
    assert [item for item in sent if item.get("type") == "user_text"] == [expected]


def _type_during_hold(app: AppHarness, text: str) -> None:
    page = app.page
    page.locator("#text-toggle").press("Enter")
    page.locator("#text").fill(text)
    page.locator("#text").press("Enter")
    assert_typed_submission(app, text)


def _turn_report(app: AppHarness, state: str, reason: str | None = None) -> None:
    app.receive({
        "type": "turn", "pc_id": app.peer_id(), "state": state, "reason": reason,
    })


def _wait_for_expiry(page: Page) -> None:
    page.wait_for_function("() => __firstPcmTimers.some(t => 'elapsed' in t)", timeout=8_000)
    page.wait_for_function("() => document.getElementById('mic').ariaPressed === 'false'")


def _expect_separate_failure(page: Page) -> None:
    note = page.locator("[data-voice-capture-failed]")
    expect(note).to_have_text(page.evaluate("() => I18n.t('microphoneNoAudio')"))
    expect(note).to_be_visible()
    expect(page.get_by_text(STARTING, exact=True)).to_be_hidden()


@pytest.mark.parametrize("typed_first", [True, False], ids=["typed-before-press", "typed-during-hold"])
def test_voice_timeout_while_typed_is_in_flight(app: AppHarness, typed_first: bool) -> None:
    if not typed_first and not V61:
        pytest.skip("The v62 dock ends the hold when opening the keyboard")
    page = _prepare(app)
    if typed_first:
        app.type_message("Typed before the stalled voice press")
        assert_typed_submission(app, "Typed before the stalled voice press")
        _turn_report(app, "answering")
        assert app.turn == {"state": "answering", "reason": None}
        _press(app)
    else:
        _press(app)
        _type_during_hold(app, "Typed during the stalled voice press")
        _turn_report(app, "answering")
    status = page.locator("#turn-status")
    expect(status).to_have_text(STARTING)
    assert app.turn == {"state": "answering", "reason": None}
    _wait_for_expiry(page)
    after_timer = {"turn": app.turn, "copy": status.inner_text()}
    page.mouse.up()
    _turn_report(app, "failed", "reply_unavailable")
    after_typed_failure = {"turn": app.turn, "copy": status.inner_text()}
    print("Overlap", {"typedFirst": typed_first, "afterTimer": after_timer,
                      "afterTypedFailure": after_typed_failure})
    assert after_typed_failure == {
        "turn": {"state": "failed", "reason": "reply_unavailable"},
        "copy": "",
    }
    assert after_timer == {"turn": {"state": "answering", "reason": None}, "copy": ""}
    _expect_separate_failure(page)


@pytest.mark.skipif(not V61, reason="v61 can open the keyboard during a hold")
def test_voice_timeout_preserves_a_typed_turn_completed_during_the_hold(app: AppHarness) -> None:
    page = _prepare(app)
    _press(app)
    _type_during_hold(app, "Typed during the stalled voice press")
    app.receive({"type": "transcript", "role": "assistant", "text": "Typed reply"})
    expect(page.locator("#chat .msg.assistant").last).to_contain_text("Typed reply")
    assert app.turn == {"state": "complete", "reason": None}
    expect(page.locator("#turn-status")).to_have_text(STARTING)
    _wait_for_expiry(page)
    page.mouse.up()
    assert app.turn == {"state": "complete", "reason": None}
    expect(page.locator("#turn-status")).to_be_empty()
    _expect_separate_failure(page)
