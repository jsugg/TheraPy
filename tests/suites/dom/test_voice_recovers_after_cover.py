"""An account cover retires interrupted capture and resets hands-free."""

from os import getenv

import pytest
from playwright.sync_api import Page
from playwright.sync_api import TimeoutError as PlaywrightTimeoutError

from tests.suites.dom.harness import LANE_CAPTURE_KIND, WORKLET_ONLY, AppHarness
from tests.suites.dom.ramp_microphone import wait_for_phase, wire_turns
from tests.suites.dom.test_typed_chat_without_microphone import (
    dom_browser as dom_browser,
)
from tests.suites.dom.test_v62_admission_revocation import COVER
from tests.suites.dom.test_v62_cover_ends_dock_gestures import GATE_DEVICE, press

pytestmark = pytest.mark.dom
V61 = bool(getenv("THERAPY_DOM_CAPTURE_V61"))
FIREFOX = getenv("THERAPY_TYPE_NOMIC_BROWSER") == "firefox"

OBSERVE_DEVICE = """() => {
    const get = navigator.mediaDevices.getUserMedia.bind(navigator.mediaDevices);
    window.review = {requests: 0, tracks: []};
    navigator.mediaDevices.getUserMedia = async options => {
        review.requests++;
        if (review.deviceGate) await review.deviceGate;
        const stream = await get(options);
        review.tracks.push(...stream.getTracks());
        return stream;
    };
}"""


def connect(app: AppHarness) -> Page:
    app.api["/api/voice/disconnect"] = {}
    app.api["/api/sessions"] = {"sessions": []}
    app.attempt_conversation()
    app.open_channel()
    app.drive("connected")
    app.page.evaluate(OBSERVE_DEVICE)
    return app.page


def warm_graph(page: Page) -> None:
    assert page.evaluate("() => startVoiceInput()") is True
    page.wait_for_function("() => micTrack?.readyState === 'live' && captureGraph?.source?.track === micTrack")


def first_fresh_hold_sends_pcm(app: AppHarness) -> None:
    page = app.page
    press(page)
    try:
        try:
            page.wait_for_function(
                "() => [...nativeRows.values()].some(row => row.promoted && !row.ended)", timeout=8000,
            )
        except PlaywrightTimeoutError:
            state = page.evaluate("""() => ({
                turn: Turn.state, failed: Boolean(audioTurnCaptureFailedBubble?.isConnected),
                graph: captureGraph?.kind, mic: micTrack?.readyState, rows: nativeRows.size,
            })""")
            pytest.fail(f"first hold after unlock never recorded: {state}")
        page.wait_for_timeout(1500)  # Hold the button long enough to record fake device audio.
    finally:
        page.mouse.up()
    wait_for_phase(app, "end", timeout=10000)
    messages = [message for message in app.sent_on_every_peer() if message.get("type") == "audio_turn"]
    phases = [message["phase"] for message in messages]
    pcm = wire_turns(app)
    print("first fresh hold", phases, "samples", [len(samples) for samples in pcm.values()])
    assert phases[0] == "begin"
    assert phases[-1] == "end"
    assert len({message["turn_id"] for message in messages}) == 1
    assert any(any(samples) for samples in pcm.values())


@pytest.mark.skipif(V61, reason="The v62 capture ledger owns graph retirement")
@pytest.mark.parametrize("covered", [True, False], ids=["cover", "no-cover"])
def test_reconnect_then_first_fresh_hold(app: AppHarness, covered: bool) -> None:
    page = connect(app)
    page.wait_for_function("() => Boolean(captureGraph?.ledger)")
    assert page.evaluate("() => captureGraph.kind") == LANE_CAPTURE_KIND
    warm_graph(page)
    page.evaluate(GATE_DEVICE)
    peers = page.evaluate("() => __rtc.peers.length")
    app.close_channel()
    page.evaluate("() => { startConversation().catch(observeConnectionRejection); }")
    page.wait_for_function("count => __rtc.peers.length > count", arg=peers)
    page.evaluate("""() => {
        if (micTrack || !captureGraph?.source) throw Error("expected a trackless graph kept by reconnect");
        review.before = captureGraph;
    }""")
    if covered:
        page.evaluate(COVER, True)
        page.evaluate(COVER, False)
    app.await_connection_attempt()
    app.drive("connected")
    app.open_channel()
    page.evaluate("() => review.deliver()")
    page.wait_for_function("""() => micTrack?.readyState === 'live'
        && captureGraph?.source?.track === micTrack""")
    if LANE_CAPTURE_KIND == "mstp":
        page.wait_for_timeout(1500)  # Let the replacement source advance the native frame clock.
    reused = page.evaluate("() => captureGraph === review.before")
    print("reconnect cover", covered, "producer", LANE_CAPTURE_KIND, "reused graph", reused)
    first_fresh_hold_sends_pcm(app)
    assert page.evaluate("() => captureGraph?.kind") == LANE_CAPTURE_KIND
    assert reused is (not covered)


@WORKLET_ONLY
@pytest.mark.skipif(V61 or FIREFOX, reason="Only the Chromium v62 lane reaches the warm wait")
@pytest.mark.parametrize("gesture", ["tap", "hold"])
def test_second_cover_then_first_fresh_hold(app: AppHarness, gesture: str) -> None:
    page = connect(app)
    warm_graph(page)
    page.wait_for_function("() => voiceCaptureWasLive")
    page.evaluate(COVER, True)
    page.evaluate(GATE_DEVICE)
    page.evaluate(COVER, False)
    page.wait_for_function("() => voiceMicrophoneRequest && review.requests === 2 && !micTrack")
    press(page)
    try:
        page.wait_for_function("() => pendingLedgerPress?.dockId || nativeRows.size > 0")
        if gesture == "tap":
            page.mouse.up()
        page.wait_for_function("() => [...nativeRows.values()].some(row => row.promoted && !row.ended)")
        page.evaluate(COVER, True)
        assert page.evaluate("() => [...nativeRows.values()].every(row => row.ended)")
        page.evaluate(COVER, False)
        page.evaluate("() => review.deliver()")
        page.wait_for_function("""() => review.requests === 3 && !voiceMicrophoneRequest
            && captureGraph?.source?.track === micTrack && micTrack?.readyState === 'live'""")
    finally:
        if gesture == "hold":
            page.mouse.up()
    first_fresh_hold_sends_pcm(app)


@pytest.mark.parametrize("grant", ["before-uncover", "after-uncover"])
def test_cover_switches_pending_hands_free_off(app: AppHarness, grant: str) -> None:
    page = connect(app)
    if not V61:
        page.wait_for_function("() => Boolean(captureGraph?.ledger)")
    page.evaluate(GATE_DEVICE)
    hands_free = page.locator("#hands-free")
    hands_free.click()
    page.wait_for_function("() => !pushToTalk && review.requests === 1")
    page.evaluate("() => { review.ready = voiceMicrophoneRequest.ready; review.peer = pc; }")
    page.evaluate(COVER, True)
    covered = hands_free.get_attribute("aria-pressed")
    if grant == "before-uncover":
        page.evaluate("() => review.deliver()")
        assert page.evaluate("() => review.ready") is False
    page.evaluate(COVER, False)
    if grant == "after-uncover":
        page.evaluate("() => review.deliver()")
        assert page.evaluate("() => review.ready") is False
    after = page.evaluate("""() => ({
        pushToTalk, button: document.getElementById("hands-free").getAttribute("aria-pressed"),
        halo: document.getElementById("mic").getAttribute("aria-pressed"),
        mic: micTrack?.readyState ?? null, requests: review.requests, samePeer: pc === review.peer,
        tracks: review.tracks.map(track => track.readyState),
    })""")
    print("hands-free", grant, "covered", covered, "after uncover", after)
    assert covered == "false"
    assert after == {
        "pushToTalk": True, "button": "false", "halo": "false", "mic": None,
        "requests": 1, "samePeer": True, "tracks": ["ended"],
    }
    hands_free.click()
    page.wait_for_function("""() => !pushToTalk && review.requests === 2
        && micTrack?.readyState === 'live' && micTrack.enabled
        && micSenderRoute?.sender?.track === (captureGraph?.ledger ? null : micTrack)
        && micInputPolicyReady()""")
