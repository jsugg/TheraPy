"""An explicitly latched v62 tap waits for live input before opening its turn."""

import pytest
from playwright.sync_api import expect

from tests.suites.dom.harness import WORKLET_ONLY, AppHarness
from tests.suites.dom.ramp_microphone import (
    assert_whole_ramp,
    play,
    wait_for_phase,
    wire_turns,
)
from tests.suites.dom.test_voice_timeout_turn_ownership import (
    STARTING,
    V61,
    _prepare,  # pyright: ignore[reportPrivateUsage]
)
from tests.suites.dom.test_voice_timeout_turn_ownership import (
    dom_browser as dom_browser,
)

pytestmark = [pytest.mark.dom, WORKLET_ONLY, pytest.mark.skipif(V61, reason="v62 capture ledger")]


def test_explicit_cold_tap_waits_for_pcm_without_opening_an_empty_turn(app: AppHarness) -> None:
    page = _prepare(app)
    page.evaluate("""() => document.dispatchEvent(
        new CustomEvent("therapy:voice-start", {detail: {mode: "tap"}})
    )""")
    page.wait_for_function("() => captureSource && captureGraph?.ledger?.renderNode")
    pending = page.evaluate("""() => ({
        id: externalNativeId, waiting: captureGraph.ledger.waitingForMicrophone,
        rows: nativeRows.size,
    })""")
    print("Explicit tap before PCM", pending)
    assert pending["id"]
    assert pending["waiting"] is True
    assert pending["rows"] == 0
    assert all(message["type"] != "audio_turn" for message in app.sent())
    expect(page.get_by_text(STARTING, exact=True)).to_be_visible()

    page.evaluate("() => captureGraph.ledger.renderNode.port.postMessage('test:open-input')")
    page.wait_for_function("""id => voiceCaptureWasLive && nativeRows.get(id)?.promoted
        && !captureGraph.ledger.waitingForMicrophone""", arg=pending["id"])
    wait_for_phase(app, "begin")
    play(app, 8_000, 0)
    page.wait_for_function("() => window.__rampMic.indexNow() >= 8_800")
    page.evaluate("""() => document.dispatchEvent(
        new CustomEvent("therapy:voice-end", {detail: {cancelled: false}})
    )""")
    wait_for_phase(app, "end")
    assert list(wire_turns(app)) == [pending["id"]]
    assert_whole_ramp(wire_turns(app)[pending["id"]], 0, 8_000)
