"""iOS stops the audio engine while the app is away and starts it again only when a touch ends.

The microphone was opened again while the engine was still stopped, on the engine's old clock, so its
sound was ignored and every press failed until the app was closed.
"""

from typing import cast

import numpy as np
import pytest

from tests.suites.dom.harness import AppHarness
from tests.suites.dom.ramp_microphone import (
    go_live,
    hold,
    open_ramp_microphone,
    play,
    release,
    wait_for_phase,
    wire_turns,
)
from tests.suites.dom.test_capture_graph_failure_recovery import (
    _Deliveries,  # pyright: ignore[reportPrivateUsage]
)

pytestmark = pytest.mark.dom

_STOP_THE_ENGINE = """until => {
  const media = navigator.mediaDevices, open = media.getUserMedia.bind(media);
  const Context = window.AudioContext, resume = Context.prototype.resume;
  // No sound is rendered in this page until then.
  const stuck = () => until === "touch" ? !window.__touched : window.__opened < 2, frozen = new WeakSet();
  window.addEventListener("pointerup", () => { window.__touched = true; }, true);
  Context.prototype.resume = function () {
    return stuck() && frozen.has(this) ? new Promise(() => {}) : resume.call(this);
  };
  const freeze = context => {
    if (!context || context.state === "closed") return;
    frozen.add(context);
    void context.suspend();
  };
  window.AudioContext = class extends Context {
    constructor(...args) { super(...args); if (stuck()) freeze(this); }
  };
  window.__opened = 0;
  freeze(captureGraph?.ledger?.renderContext);
  freeze(captureStandbyGraph?.ledger?.renderContext);
  media.getUserMedia = async (...args) => {
    window.__opened += 1;
    return open(...args);
  };
}"""


def _said_after(app: AppHarness, deliveries: _Deliveries) -> int:
    turns = [*wire_turns(app).values(), *(np.frombuffer(body, dtype="<i2").tolist() for _, body in deliveries.posted)]
    return sum(-18_001 <= value <= -10_001 for samples in turns for value in samples)


def _come_back(app: AppHarness) -> None:
    app.page.evaluate("() => document.dispatchEvent(new Event('therapy:covered'))")
    app.page.wait_for_timeout(300)
    app.page.evaluate("() => document.dispatchEvent(new Event('therapy:uncovered'))")
    app.page.wait_for_timeout(500)


def _go_live_and_say_something(app: AppHarness) -> _Deliveries:
    deliveries = _Deliveries(app)
    app.api["/api/voice/disconnect"] = {}
    open_ramp_microphone(app, "worklet", in_capture_context=True)
    go_live(app, "worklet")
    hold(app)
    wait_for_phase(app, "begin")
    play(app, 4000, 0)
    release(app)
    wait_for_phase(app, "end")
    [first] = wire_turns(app)
    app.receive({"type": "audio_turn_ack", "turn_id": first, "status": "accepted",
                 "acceptance": "durable_audio", "session_id": "test-session"})
    return deliveries


def _assert_the_next_press_is_recorded_whole(app: AppHarness, deliveries: _Deliveries) -> None:
    hold(app)
    app.page.wait_for_function(
        "() => captureGraph?.source && [...nativeRows.values()].some(row => !row.ended)", timeout=8_000
    )
    app.page.wait_for_timeout(300)
    app.page.evaluate("() => { void __rampMic.play(8000, 10000); }")
    app.page.wait_for_function("() => __rampMic.indexNow() >= 9_600", timeout=8_000)
    release(app)
    app.page.wait_for_timeout(1500)
    for _ in range(140):
        if _said_after(app, deliveries) >= 7_900:
            break
        app.page.wait_for_timeout(100)
    assert _said_after(app, deliveries) >= 7_900


def test_a_press_after_coming_back_and_touching_the_screen_is_recorded(app: AppHarness) -> None:
    deliveries = _go_live_and_say_something(app)
    app.page.evaluate(_STOP_THE_ENGINE, "touch")
    _come_back(app)
    assert app.page.evaluate("() => micTrack?.readyState === 'live' && captureGraph?.ledger?.renderContext?.state") == "suspended"
    app.page.mouse.click(5, 5)
    app.page.wait_for_function("() => captureGraph?.ledger?.renderContext?.state === 'running'", timeout=2_000)
    app.page.wait_for_timeout(300)
    _assert_the_next_press_is_recorded_whole(app, deliveries)


def test_the_press_after_an_engine_that_never_starts_is_recorded(app: AppHarness) -> None:
    deliveries = _go_live_and_say_something(app)
    [first] = wire_turns(app)
    app.page.evaluate(_STOP_THE_ENGINE, "a second microphone")
    _come_back(app)
    hold(app)
    app.page.wait_for_timeout(6_500)
    release(app)
    app.page.wait_for_timeout(2_000)
    for turn in {cast("str", sent["turn_id"]) for sent in app.sent_on_every_peer() if sent.get("type") == "audio_turn"}:
        if turn != first:
            app.receive({"type": "audio_turn_ack", "turn_id": turn, "status": "rejected", "reason": "empty"})
    app.page.wait_for_function("() => __opened >= 2 && captureGraph?.source", timeout=8_000)
    app.page.wait_for_timeout(1_000)
    _assert_the_next_press_is_recorded_whole(app, deliveries)


@pytest.mark.parametrize("lifted_after_ms", [0, 400])
def test_a_press_made_before_the_microphone_is_back_is_not_refused(app: AppHarness, lifted_after_ms: int) -> None:
    """Coming back, an iPhone takes a moment to open the microphone. A press in that moment was
    thrown away on release and told as "The microphone didn't start."
    """
    _go_live_and_say_something(app)
    app.page.evaluate("""() => { const media = navigator.mediaDevices, open = media.getUserMedia.bind(media);
      media.getUserMedia = async (...args) => { await new Promise(done => setTimeout(done, 1200)); return open(...args); }; }""")
    _come_back(app)
    hold(app)
    app.page.wait_for_function("() => micTrack?.readyState === 'live' && captureGraph?.source", timeout=5_000)
    app.page.wait_for_timeout(lifted_after_ms)
    assert app.page.evaluate("() => captureGraph.ledger.waitingForMicrophone") is False
    release(app)
    app.page.wait_for_timeout(500)
    assert app.page.locator("#microphone-notice strong").count() == 0
