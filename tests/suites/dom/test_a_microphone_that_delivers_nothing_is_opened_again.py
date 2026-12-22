"""After the app was away, iOS can hand back a microphone that says it is live and delivers nothing.

Every later press then failed on the same microphone until the app was closed. One failed press is
unavoidable; the next one has to be recorded whole.
"""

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

_SILENT_ONCE = """() => {
  const media = navigator.mediaDevices, open = media.getUserMedia.bind(media);
  const silent = new WeakSet(), clone = MediaStreamTrack.prototype.clone;
  MediaStreamTrack.prototype.clone = function () {
    const copy = clone.call(this);
    if (silent.has(this)) silent.add(copy);
    return copy;
  };
  const connect = AudioContext.prototype.createMediaStreamSource;
  AudioContext.prototype.createMediaStreamSource = function (stream) {
    // A source that never starts gives the worklet no channel at all.
    if (silent.has(stream.getAudioTracks()[0])) window.__silentUsed = (window.__silentUsed ?? 0) + 1;
    return silent.has(stream.getAudioTracks()[0]) ? this.createConstantSource() : connect.call(this, stream);
  };
  window.__opened = 0;
  media.getUserMedia = async (...args) => {
    window.__opened += 1;
    const stream = (await open(...args)).clone();
    if (window.__opened === 1) silent.add(stream.getAudioTracks()[0]);
    return stream;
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


def test_the_press_after_a_silent_microphone_is_recorded(app: AppHarness) -> None:
    deliveries = _Deliveries(app)
    app.api["/api/voice/disconnect"] = {}
    open_ramp_microphone(app, "worklet", in_capture_context=True)
    go_live(app, "worklet")
    hold(app)
    wait_for_phase(app, "begin")
    play(app, 4000, 0)
    release(app)
    wait_for_phase(app, "end")
    app.page.evaluate(_SILENT_ONCE)
    _come_back(app)
    hold(app)
    app.page.wait_for_timeout(6_500)
    release(app)
    app.page.wait_for_timeout(2_000)
    print("DBG", app.page.evaluate("""() => JSON.stringify({marks: performance.getEntriesByName('capture.backend').map(e => [Math.round(e.startTime), e.detail.outcome, e.detail.capture_reason]), now: Math.round(performance.now()), used: window.__silentUsed ?? 0, opened: __opened, src: !!captureGraph?.source, graph: captureGraph?.kind ?? null, standby: !!captureStandbyGraph, mic: micTrack?.readyState ?? null, en: voiceMicrophoneEnabled, req: !!voiceMicrophoneRequest, live: voiceCaptureWasLive, turn: Turn.state + '/' + Turn.reason, un: captureUnavailable, rows: nativeRows.size, wait: captureGraph?.ledger?.waitingForMicrophone, notice: window.Companion?.state?.microphoneNotice})"""), flush=True)
    app.page.wait_for_function("() => __opened >= 2 && captureGraph?.source", timeout=8_000)
    app.page.wait_for_timeout(1_000)
    hold(app)
    app.page.wait_for_function(
        "() => captureGraph?.source && [...nativeRows.values()].some(row => !row.ended)", timeout=8_000
    )
    app.page.wait_for_timeout(300)
    app.page.evaluate("() => { void __rampMic.play(8000, 10000); }")
    app.page.wait_for_function("() => __rampMic.indexNow() >= 9_600", timeout=8_000)
    release(app)
    for _ in range(140):
        if _said_after(app, deliveries) >= 7_900:
            break
        app.page.wait_for_timeout(100)
    assert _said_after(app, deliveries) >= 7_900
