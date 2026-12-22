"""The account cover ends shipped dock gestures before a track is available."""

from os import getenv
from typing import Any

import pytest
from playwright.sync_api import Page

from tests.suites.dom.harness import AppHarness
from tests.suites.dom.test_capture_graph_failure_recovery import (
    _hold_the_rebuild,  # pyright: ignore[reportPrivateUsage]
)
from tests.suites.dom.test_typed_chat_without_microphone import (
    dom_browser as dom_browser,
)
from tests.suites.dom.test_v62_admission_device_lifetime import STORED, open_chat
from tests.suites.dom.test_v62_admission_revocation import COVER

pytestmark = pytest.mark.dom

GATE_DEVICE = """() => {
    review.deviceGate = new Promise(resolve => { review.deliver = resolve; });
}"""

STATE = """() => ({
    pending: pendingLedgerPress?.mode ?? null,
    activeRows: [...nativeRows.values()].filter(row => !row.ended).length,
    capturing: captureActive || review.states.slice(review.coverMark).includes(Turn.STATES.CAPTURING),
    mic: micTrack?.readyState ?? null,
    requests: review.requests,
    wire: __rtc.peers.flatMap(peer => peer.channels).flatMap(channel => channel.sent)
        .filter(raw => typeof raw === "string").map(raw => JSON.parse(raw))
        .filter(message => message.type === "audio_turn").map(message => message.phase),
})"""


def state(page: Page) -> dict[str, Any]:
    return page.evaluate(STATE)


def press(page: Page) -> None:
    box = page.locator("#mic").bounding_box()
    assert box is not None
    page.mouse.move(box["x"] + box["width"] / 2, box["y"] + box["height"] / 2)
    page.mouse.down()


@pytest.mark.parametrize("gesture", ["tap", "hold"])
def test_cover_ends_cold_rebuild_dock_press(app: AppHarness, gesture: str) -> None:
    page = open_chat(app)
    page.evaluate(GATE_DEVICE)
    _hold_the_rebuild(app)
    press(page)
    try:
        page.wait_for_function("() => pendingLedgerPress?.dockId && review.requests === 1")
        if gesture == "tap":
            page.mouse.up()
        page.wait_for_function("mode => pendingLedgerPress?.mode === mode", arg=gesture)
        page.evaluate(COVER, True)
        covered = state(page)
        page.evaluate("() => { review.coverMark = review.states.length; }")
        page.evaluate(COVER, False)
        page.evaluate("() => { review.deliver(); __releaseCaptureRebuild(); }")
        page.wait_for_function("() => captureGraph && review.tracks.length === review.requests")
        reopened = state(page)
    finally:
        if gesture == "hold":
            page.mouse.up()
    after = state(page)
    print("cold rebuild press", gesture, "covered", covered, "reopened", reopened, "after", after)
    assert covered["pending"] is None, "the cover left the rebuild dock's press pending"
    assert not after["capturing"]
    assert after["requests"] == 1
    assert after["mic"] is None
    assert not after["wire"]
    assert after["activeRows"] == 0
    assert page.evaluate(STORED) == [0, 0, 0, 0, 0]


@pytest.mark.skipif(getenv("THERAPY_TYPE_NOMIC_BROWSER") == "firefox",
                    reason="The Firefox routed worklet keeps this press on the cold path")
@pytest.mark.parametrize("gesture", ["tap", "hold"])
def test_second_cover_ends_dock_press_waiting_for_warm_microphone(
    app: AppHarness, gesture: str,
) -> None:
    page = open_chat(app)
    assert page.evaluate("() => startVoiceInput()") is True
    page.wait_for_function("() => voiceCaptureWasLive && captureGraph?.source?.track === micTrack")
    page.evaluate(COVER, True)
    page.evaluate(GATE_DEVICE)
    page.evaluate(COVER, False)
    page.wait_for_function("() => voiceMicrophoneRequest && review.requests === 2 && !micTrack")
    press(page)
    try:
        # The cover took the microphone, so the press waits for the next one.
        page.wait_for_function("() => captureGraph.ledger.waitingForMicrophone")
        if gesture == "tap":
            # A tap does not wait. It ends as not recorded.
            page.mouse.up()
        assert page.evaluate("""waiting => captureGraph.ledger.waitingForMicrophone === waiting
            && !micTrack && !!voiceMicrophoneRequest""", gesture == "hold")
        page.evaluate(COVER, True)
        covered = state(page)
        assert not page.evaluate("() => captureGraph.ledger.waitingForMicrophone"), (
            "the cover left the press waiting for the microphone"
        )
        page.evaluate("() => { review.coverMark = review.states.length; }")
        page.evaluate(COVER, False)
        page.evaluate("() => review.deliver()")
        page.wait_for_function("""() => review.requests === 3 && !voiceMicrophoneRequest
            && captureGraph?.source?.track === micTrack && micTrack?.readyState === 'live'""")
        reopened = state(page)
    finally:
        if gesture == "hold":
            page.mouse.up()
    after = state(page)
    print("second cover", gesture, "covered", covered, "reopened", reopened, "after", after)
    assert covered["activeRows"] == 0, "the cover left a row waiting for the microphone"
    assert after["activeRows"] == 0
    assert not after["capturing"]
    assert not covered["wire"]
    assert not after["wire"]
    assert page.evaluate(STORED) == [0, 0, 0, 0, 0]
