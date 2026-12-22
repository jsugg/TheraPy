"""A replaced microphone is heard at once, whatever the audio thread rendered in between.

The new track is wired in before the audio thread learns that it belongs to a new source. A
quantum rendered in that gap blocked everything after it for 2 s, and then the page gave the
native recorder up. The gap is normally shorter than one quantum, about 1 swap in 40; the
test holds the message back so that it always happens.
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
    wire_turns,
)
from tests.suites.dom.test_capture_graph_failure_recovery import (
    _Deliveries,  # pyright: ignore[reportPrivateUsage]
)

pytestmark = [pytest.mark.dom, pytest.mark.mstp]

_LATE_SOURCE_MESSAGE = """() => {
  const port = captureGraph.ledger.renderNode.port, post = port.postMessage.bind(port);
  let waiting = null;
  port.postMessage = (...args) => {
    if (args[0].port && !waiting) {
      waiting = [];
      setTimeout(() => { for (const held of waiting) post(...held); port.postMessage = post; }, 60);
    }
    if (waiting) waiting.push(args); else post(...args);
  };
}"""


def test_a_message_right_after_the_microphone_changes_is_sent_whole(app: AppHarness) -> None:
    open_ramp_microphone(app, "mstp")
    go_live(app, "mstp")
    deliveries = _Deliveries(app)
    app.page.evaluate(_LATE_SOURCE_MESSAGE)
    app.page.evaluate("""async () => {
      const stream = await navigator.mediaDevices.getUserMedia({audio: true});
      window.__newTrack = stream.getAudioTracks()[0];
      attachCaptureSource(stream);
    }""")
    app.page.wait_for_function("() => captureGraph?.source?.track === __newTrack", timeout=3_000)
    app.page.wait_for_timeout(400)
    hold(app)
    app.page.wait_for_timeout(200)
    play(app, 8000, 0)
    app.page.wait_for_timeout(700)
    release(app)
    app.page.wait_for_timeout(2_500)
    # A block the machine drops from the test microphone sends the message over HTTP instead.
    sent = [*wire_turns(app).values(), *(np.frombuffer(body, dtype="<i2").tolist() for _, body in deliveries.posted)]
    assert [[value for value in turn if value] for turn in sent] == [[-(index + 1) for index in range(8000)]]
    assert app.page.evaluate("() => captureGraph.kind") == "mstp", "the native recorder was given up"
