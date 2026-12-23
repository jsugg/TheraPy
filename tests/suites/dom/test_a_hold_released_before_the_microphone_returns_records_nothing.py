"""Unlocking the app reopens the microphone, and a press can come before it is back.

Such a press and its release had no place on the clock. On the worklet producer a hold
that had ended took the next microphone's sound: 8 to 11 s recorded after the owner let
go, and sent. On the track processor a hold still down ended by itself and lost
everything said after it.
"""

import numpy as np
import pytest
from playwright.sync_api import expect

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

_SLOW_MICROPHONE = """() => {
  const media = navigator.mediaDevices, open = media.getUserMedia.bind(media);
  const answered = new Promise(resolve => { window.__answerMicrophone = resolve; });
  media.getUserMedia = async (...args) => {
    await answered;
    return (await open(...args)).clone();
  };
}"""


def _spoken_before(app: AppHarness, kind: str) -> str:
    """One ordinary message, so the page has recorded before it is locked."""
    app.api["/api/voice/disconnect"] = {}
    open_ramp_microphone(app, kind, in_capture_context=kind == "worklet")
    go_live(app, kind)
    hold(app)
    wait_for_phase(app, "begin")
    play(app, 4000, 0)
    release(app)
    wait_for_phase(app, "end")
    [first] = [str(message["turn_id"]) for message in app.sent_on_every_peer()
               if message.get("type") == "audio_turn" and message.get("phase") == "end"]
    app.receive({"type": "audio_turn_ack", "turn_id": first, "status": "accepted",
                 "acceptance": "durable_audio", "session_id": "test-session"})
    return first


def _lock_and_unlock(app: AppHarness) -> None:
    app.page.evaluate(_SLOW_MICROPHONE)
    app.page.evaluate("() => document.dispatchEvent(new Event('therapy:covered'))")
    app.page.wait_for_timeout(300)
    app.page.evaluate("() => document.dispatchEvent(new Event('therapy:uncovered'))")


def _said_late(app: AppHarness, before: str, deliveries: _Deliveries) -> int:
    """How much of the second ramp left the page, over the channel or over HTTP."""
    turns = [samples for turn, samples in wire_turns(app).items() if turn != before]
    turns += [np.frombuffer(body, dtype="<i2").tolist() for _, body in deliveries.posted]
    return sum(-18_001 <= value <= -10_001 for samples in turns for value in samples)


@pytest.mark.parametrize("kind", ["worklet", "mstp"])
def test_nothing_said_after_letting_go_is_recorded_or_sent(app: AppHarness, kind: str) -> None:
    deliveries = _Deliveries(app)
    before = _spoken_before(app, kind)
    _lock_and_unlock(app)
    hold(app)
    app.page.wait_for_timeout(350)
    release(app)
    app.page.wait_for_timeout(500)
    settled = app.page.evaluate("() => Turn.reason === 'not_recorded' || Turn.state === 'idle'")
    app.page.evaluate("() => __answerMicrophone()")
    app.page.wait_for_timeout(500)
    play(app, 8000, 10000)
    app.page.wait_for_timeout(12_000)
    assert _said_late(app, before, deliveries) == 0
    assert app.page.evaluate("() => captureRecoveryStore.items().length") == 0
    assert settled, "the released hold was still shown as being sent"


@pytest.mark.parametrize("answered", ["never", "after-release"])
@pytest.mark.parametrize("kind", ["worklet", "mstp"])
def test_the_person_is_told_that_what_they_said_was_not_recorded(app: AppHarness, kind: str, answered: str) -> None:
    """Reddening value: a press of two seconds that ends with nothing on the screen."""
    _spoken_before(app, kind)
    _lock_and_unlock(app)
    hold(app)
    app.page.wait_for_timeout(2_000)
    release(app)
    if answered == "after-release":
        app.page.wait_for_timeout(300)
        app.page.evaluate("() => __answerMicrophone()")
    card = app.page.locator("#microphone-notice-text")
    expect(card).to_contain_text("The microphone didn't start.", timeout=5_000)
    expect(card).to_contain_text("Your message was not recorded.")
    expect(card.locator("strong")).to_be_visible()


@pytest.mark.parametrize("kind", ["worklet", "mstp"])
def test_a_press_that_did_not_wait_for_the_microphone_records_nothing_later(app: AppHarness, kind: str) -> None:
    """The ledger's own guard, for a page that wrongly takes the microphone to be there."""
    deliveries = _Deliveries(app)
    before = _spoken_before(app, kind)
    _lock_and_unlock(app)
    app.page.evaluate("""() => {
      voiceCaptureWasLive = true;
      window.__captured = [];
      const clone = MediaStreamTrack.prototype.clone;
      MediaStreamTrack.prototype.clone = function () { __captured.push(clone.call(this)); return __captured.at(-1); };
    }""")
    hold(app)
    app.page.wait_for_timeout(350)
    release(app)
    app.page.evaluate("() => __answerMicrophone()")
    app.page.wait_for_timeout(500)
    if kind == "worklet":
        assert app.page.evaluate("() => __captured.at(-1).enabled") is False, "the microphone was left on"
    play(app, 8000, 10000)
    app.page.wait_for_timeout(12_000)
    assert _said_late(app, before, deliveries) == 0
    assert app.page.evaluate("() => captureRecoveryStore.items().length") == 0


@pytest.mark.parametrize("kind", ["worklet", "mstp"])
def test_a_hold_kept_down_until_the_microphone_returns_is_sent(app: AppHarness, kind: str) -> None:
    deliveries = _Deliveries(app)
    before = _spoken_before(app, kind)
    _lock_and_unlock(app)
    hold(app)
    app.page.wait_for_timeout(350)
    app.page.evaluate("() => __answerMicrophone()")
    app.page.wait_for_function(
        "() => captureGraph?.source && [...nativeRows.values()].some(row => !row.ended)", timeout=8_000
    )
    app.page.wait_for_timeout(300)
    app.page.evaluate("() => { void __rampMic.play(8000, 10000); }")
    # The audio clock runs late on a busy machine: let go once all of it has been said.
    app.page.wait_for_function("() => __rampMic.indexNow() >= 9_600", timeout=8_000)
    release(app)
    # At once, well inside the 11 s after which a turn that cannot be placed is given up. When the
    # machine dropped part of the test microphone, seen on the first message, it may take those 11 s.
    dropped = before not in wire_turns(app)
    for _ in range(140 if dropped else 50):
        if _said_late(app, before, deliveries) >= 7_900:
            break
        app.page.wait_for_timeout(100)
    assert _said_late(app, before, deliveries) >= 7_900
