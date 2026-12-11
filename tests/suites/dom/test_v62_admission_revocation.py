"""Queued taps respect lifecycle boundaries and share devices with the dock."""

from os import getenv

import pytest

from tests.suites.dom.harness import AppHarness
from tests.suites.dom.test_typed_chat_without_microphone import (
    dom_browser as dom_browser,
)
from tests.suites.dom.test_v62_admission_device_lifetime import (
    GATE_HYDRATION,
    STATUS,
    cancel,
    observed,
    open_chat,
    queue,
)

pytestmark = pytest.mark.dom

COVER = """covered => {
    document.documentElement.classList.toggle("therapy-covered", covered);
    document.dispatchEvent(new Event(covered ? "therapy:covered" : "therapy:uncovered"));
}"""


@pytest.mark.parametrize("hydrate", ["while-covered", "after-uncover"])
def test_account_cover_revokes_a_tap_waiting_for_hydration(app: AppHarness, hydrate: str) -> None:
    page = open_chat(app)
    page.evaluate(GATE_HYDRATION)
    queue(app)
    page.evaluate(COVER, True)
    page.evaluate("() => __releaseCaptureRebuild()")
    if hydrate == "while-covered":
        page.evaluate("async () => { review.hydrate(true); await audioTurnOutboxHydration; }")
    covered = page.evaluate(STATUS)
    page.evaluate(COVER, False)
    if hydrate == "after-uncover":
        page.evaluate("() => review.hydrate(true)")
    admitted = page.evaluate("() => review.admission")
    print("cover", hydrate, "covered", covered, "admitted", admitted, "after", page.evaluate(STATUS))
    assert admitted is False
    assert covered["requests"] == 0
    assert observed(page)["requests"] == 0


@pytest.mark.skipif(getenv("THERAPY_TYPE_NOMIC_BROWSER") == "firefox",
                    reason="Firefox's routed worklet needs an arm before first PCM")
def test_dock_hold_shares_the_pending_taps_microphone_after_first_pcm(app: AppHarness) -> None:
    page = open_chat(app)
    page.evaluate("""() => {
        const settle = settleMicSenderRoute;
        const gate = new Promise(resolve => { review.releaseRoute = resolve; });
        settleMicSenderRoute = async route => {
            await gate;
            return settle(route);
        };
    }""")
    queue(app)
    page.wait_for_function("""() => micTrack && voiceMicrophoneRequest
        && voiceMicrophoneRequest.admission === pendingVoiceAdmission""")
    page.evaluate("() => { review.deviceRequest = voiceMicrophoneRequest; }")
    page.evaluate("() => __releaseCaptureRebuild()")
    page.wait_for_function("() => voiceCaptureWasLive && captureGraph?.source?.track === micTrack")
    box = page.locator("#mic").bounding_box()
    assert box is not None
    page.mouse.move(box["x"] + box["width"] / 2, box["y"] + box["height"] / 2)
    page.mouse.down()
    try:
        page.wait_for_function("""() => voiceMicrophoneRequest === review.deviceRequest
            && nativeRows.get(nativeGesture)?.promoted
            && captureGraph.source.track === review.tracks[0]""")
        cancel(page)
        state = page.evaluate("""() => ({
            track: review.tracks[0].readyState,
            source: captureGraph?.source?.track === review.tracks[0],
            aborted: review.deviceRequest.controller.signal.aborted,
            holding: nativeRows.get(nativeGesture)?.promoted,
            requests: review.requests,
        })""")
        print("dock still holding after tap cancel", state)
        assert state == {"track": "live", "source": True, "aborted": False, "holding": True, "requests": 1}
    finally:
        page.evaluate("() => review.releaseRoute()")
        page.mouse.up()
    assert page.evaluate("() => review.admission") is False


@pytest.mark.parametrize("entry", ["voice-disconnect", "hidden-page-disconnect"])
def test_hangup_entry_revokes_before_hydration_can_resume(app: AppHarness, entry: str) -> None:
    page = open_chat(app)
    page.evaluate(GATE_HYDRATION)
    queue(app)
    endpoint = "/api/voice/disconnect"
    if entry == "voice-disconnect":
        app.hang(endpoint)
        with page.expect_request("**/api/voice/disconnect?*"):
            page.evaluate("() => { review.hangup = disconnectVoice(); }")
        assert page.evaluate("() => hangUpInProgress()")
    else:
        page.evaluate("() => disconnectConversationForHiddenPage()")
        assert page.evaluate("() => pc === null")
    pending = page.evaluate("() => Boolean(pendingVoiceAdmission)")
    print("queued admission at", entry, pending)
    page.evaluate("() => { __releaseCaptureRebuild(); review.hydrate(true); }")
    admitted = page.evaluate("() => review.admission")
    if entry == "voice-disconnect":
        app.answer_held(endpoint, {})
        page.evaluate("() => review.hangup")
    assert not pending
    assert admitted is False
    assert observed(page)["requests"] == 0
