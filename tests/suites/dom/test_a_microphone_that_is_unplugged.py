"""A headset pulled out ends its microphone, and the next press uses the one that is left.

The page went on taking the ended microphone for the one it had: every press after that
recorded nothing and said nothing until the page was loaded again.
"""

from __future__ import annotations

import numpy as np
import pytest
from playwright.sync_api import expect

from tests.suites.dom.harness import CAPTURE_KIND_PARAMS, AppHarness
from tests.suites.dom.ramp_microphone import (
    assert_whole_ramp,
    go_live,
    hold,
    open_ramp_microphone,
    play,
    release,
    wait_for_phase,
    wire_turns,
)
from tests.suites.dom.scheduled_render_ramp import simulate_default_audio_rate
from tests.suites.dom.test_capture_graph_failure_recovery import (
    _Deliveries,  # pyright: ignore[reportPrivateUsage]
)

pytestmark = pytest.mark.dom

SAID = 8_000
#: A device that goes away ends every track that came from it, and says so on each.
_DEVICE = """() => {
  const media = navigator.mediaDevices, open = media.getUserMedia.bind(media);
  const clone = MediaStreamTrack.prototype.clone;
  let tracks = [];
  window.__asked = 0;
  MediaStreamTrack.prototype.clone = function () {
    const copy = clone.call(this);
    tracks.push(copy);
    return copy;
  };
  media.getUserMedia = async (...args) => {
    window.__asked += 1;
    if (window.__noMicrophoneLeft) throw new DOMException("Requested device not found", "NotFoundError");
    const stream = await open(...args);
    tracks.push(...stream.getAudioTracks());
    return stream;
  };
  window.__unplug = () => {
    const gone = tracks.filter(track => track.readyState === "live");
    tracks = [];
    for (const track of gone) track.stop();
    for (const track of gone) track.dispatchEvent(new Event("ended"));
    return gone.length;
  };
}"""


def _live(app: AppHarness, producer: str) -> _Deliveries:
    deliveries = _Deliveries(app)
    if producer == "worklet":
        simulate_default_audio_rate(app, 16_000)
    open_ramp_microphone(app, producer, in_capture_context=producer == "worklet")
    app.page.evaluate(_DEVICE)
    go_live(app, producer)
    return deliveries


def _say(app: AppHarness, base: int) -> None:
    hold(app)
    app.page.wait_for_timeout(400)
    play(app, SAID, base)
    app.page.wait_for_timeout(900)
    release(app)


def _accept(app: AppHarness, deliveries: _Deliveries) -> None:
    """The server's receipt for each message: the next one leaves only after it. A posted message
    leaves an empty opening on the channel, and the server says so."""
    for turn in wire_turns(app):
        app.receive({"type": "audio_turn_ack", "turn_id": turn, "status": "accepted",
                     "acceptance": "durable_audio", "session_id": "test-session"})
    for path, _ in deliveries.posted:
        app.receive({"type": "audio_turn_ack", "turn_id": path.rsplit("/", 1)[-1],
                     "status": "rejected", "reason": "empty"})


def _sent(app: AppHarness, deliveries: _Deliveries) -> list[list[int]]:
    turns = [samples for samples in wire_turns(app).values() if samples]
    return turns + [np.frombuffer(body, dtype="<i2").tolist() for _, body in deliveries.posted]


def _wait_until_said(app: AppHarness, deliveries: _Deliveries, base: int) -> list[int]:
    for _ in range(60):
        _accept(app, deliveries)
        for samples in _sent(app, deliveries):
            if -(base + 1) in samples and -(base + SAID) in samples:
                return samples
        app.page.wait_for_timeout(100)
    raise AssertionError([len(samples) for samples in _sent(app, deliveries)])


@pytest.mark.parametrize("producer", CAPTURE_KIND_PARAMS)
def test_the_next_press_is_recorded_by_the_microphone_that_is_left(app: AppHarness, producer: str) -> None:
    deliveries = _live(app, producer)
    _say(app, 0)
    _wait_until_said(app, deliveries, 0)

    assert app.page.evaluate("() => __unplug()") > 0
    app.page.wait_for_timeout(1000)
    _say(app, 10_000)

    assert_whole_ramp(_wait_until_said(app, deliveries, 10_000), 10_000, SAID)
    expect(app.page.locator("#microphone-notice strong")).to_have_count(0)


@pytest.mark.parametrize("producer", CAPTURE_KIND_PARAMS)
def test_what_was_said_before_it_was_pulled_out_is_not_lost_without_a_word(app: AppHarness, producer: str) -> None:
    deliveries = _live(app, producer)
    hold(app)
    wait_for_phase(app, "begin")
    play(app, SAID, 0)
    app.page.wait_for_timeout(900)
    app.page.evaluate("() => __unplug()")
    app.page.wait_for_timeout(600)
    release(app)

    told, sent = False, list[list[int]]()
    for _ in range(80):
        told = app.page.locator("#microphone-notice strong").count() > 0
        sent = [samples for samples in _sent(app, deliveries) if -1 in samples]
        if told or sent:
            break
        app.page.wait_for_timeout(100)
    assert told or sent, "the message was dropped and nobody was told"
    print("UNPLUGGED_WHILE_HELD", producer, "sent" if sent else "told", flush=True)
    if sent:
        assert_whole_ramp(sent[0], 0, SAID)

    _say(app, 10_000)
    assert_whole_ramp(_wait_until_said(app, deliveries, 10_000), 10_000, SAID)


def test_with_no_microphone_left_the_person_is_told(app: AppHarness) -> None:
    deliveries = _live(app, "mstp")
    _say(app, 0)
    _wait_until_said(app, deliveries, 0)

    app.page.evaluate("() => { window.__noMicrophoneLeft = true; __unplug(); }")

    expect(app.page.locator("#microphone-notice[data-cause=microphone_unavailable] strong")).to_be_visible(timeout=8000)
    expect(app.page.locator("#microphone-retry")).to_be_visible()
