"""A stopped voice request must never record after outbox hydration resumes."""

from os import getenv

import pytest
from playwright.sync_api import Page, expect

from tests.suites.dom.harness import WORKLET_ONLY, AppHarness
from tests.suites.dom.ramp_microphone import open_ramp_microphone, play, wait_for_phase
from tests.suites.dom.scheduled_render_ramp import simulate_default_audio_rate
from tests.suites.dom.test_capture_graph_failure_recovery import (
    _hold_the_rebuild,  # pyright: ignore[reportPrivateUsage]
)
from tests.suites.dom.test_typed_chat_without_microphone import (
    dom_browser as dom_browser,
)

pytestmark = [
    pytest.mark.dom,
    WORKLET_ONLY,
    pytest.mark.skipif(bool(getenv("THERAPY_DOM_CAPTURE_V61")), reason="v62 capture ledger"),
]

QUEUE_START_ON_GRAPH_FAULT = """() => captureNode.addEventListener("processorerror", () => {
    if (captureGraph || !captureUnavailable) throw Error("expected the graph to be unavailable");
    const rehydrate = rehydrateAudioTurnOutbox;
    rehydrateAudioTurnOutbox = async () => {
        await new Promise(resolve => { window.__completeAdmissionHydration = resolve; });
        return rehydrate();
    };
    try {
        audioTurnOutboxHydration = hydrateAudioTurnOutbox();
    } finally {
        rehydrateAudioTurnOutbox = rehydrate;
    }
    const event = new CustomEvent("therapy:voice-start", {cancelable: true, detail: {mode: "tap"}});
    document.dispatchEvent(event);
    if (!event.detail.admission?.then || !pendingVoiceAdmission) throw Error("start did not wait for hydration");
    window.__queuedAdmission = event.detail.admission;
}, {once: true})"""

CAPTURE_STATE = """() => ({
    micRequests: __rampMic.requests,
    captureActive,
    buffered: bufferedTurnMode,
    external: externalNativeId,
    pending: Boolean(pendingVoiceAdmission),
    outbox: [...audioTurnOutbox.keys()],
})"""


def _cancel(page: Page) -> None:
    page.evaluate("""() => document.dispatchEvent(new CustomEvent("therapy:voice-end", {
        detail: {cancelled: true},
    }))""")


def _resolve_hydration(page: Page) -> bool:
    return page.evaluate("""async () => {
        __completeAdmissionHydration();
        return await __queuedAdmission;
    }""")


def _settle_graph(page: Page) -> None:
    page.evaluate("() => __releaseCaptureRebuild()")
    page.wait_for_function("() => captureGraph?.ledger && !captureGraphPromise")


@pytest.mark.parametrize("prior_draft", [False, True], ids=["no-draft", "draft"])
@pytest.mark.parametrize("rebuild_first", [False, True], ids=["blocked", "rebuilt"])
def test_cancelling_a_queued_tap_revokes_its_admission(
    app: AppHarness, rebuild_first: bool, prior_draft: bool,
) -> None:
    simulate_default_audio_rate(app, 16_000)
    open_ramp_microphone(app, "worklet", in_capture_context=True)
    page = app.page
    if prior_draft and not page.evaluate("() => typeof startVoiceInput === 'function'"):
        pytest.skip("The base clears a draft's cancellation when the next start arrives")
    app.start_conversation()
    app.open_channel()
    app.drive("connected")
    page.wait_for_function("() => captureGraph?.kind === 'worklet' && captureSource")
    assert page.evaluate("""() => {
        const event = new CustomEvent("therapy:voice-start", {detail: {mode: "tap"}, cancelable: true});
        document.dispatchEvent(event);
        return event.detail.admission;
    }""") is True
    old = page.evaluate("() => externalNativeId")
    assert old
    wait_for_phase(app, "begin")
    play(app, 8_000, 0)
    page.wait_for_function("id => nativeRows.get(id)?.sounded && __rampMic.indexNow() >= 8_800", arg=old)

    if not prior_draft:
        _cancel(page)
        page.wait_for_function("id => !nativeRows.has(id)", arg=old)
    page.evaluate(QUEUE_START_ON_GRAPH_FAULT)
    _hold_the_rebuild(app)
    card = page.locator("[data-voice-unsent]")
    if prior_draft:
        expect(card).to_have_count(1)
        assert page.evaluate("() => failedExternalNative?.id") == old
        _cancel(page)
    expect(card).to_have_count(0)
    pending = page.evaluate(CAPTURE_STATE)
    assert pending["pending"]

    if rebuild_first:
        _settle_graph(page)
    _cancel(page)
    after_cancel = page.evaluate(CAPTURE_STATE)
    if not rebuild_first:
        _settle_graph(page)
    admitted = _resolve_hydration(page)
    live = page.evaluate(CAPTURE_STATE)
    assert admitted is False, (pending, after_cancel, live)
    assert live == {**pending, "pending": False}
    assert all(
        message.get("turn_id") == old
        for message in app.sent_on_every_peer()
        if message["type"] == "audio_turn"
    )
    expect(card).to_have_count(0)


@pytest.mark.parametrize("hydrated", [False, True], ids=["hydrating", "waiting-for-device"])
def test_cancelling_a_queued_tap_does_not_open_a_cold_microphone(app: AppHarness, hydrated: bool) -> None:
    simulate_default_audio_rate(app, 16_000)
    open_ramp_microphone(app, "worklet", in_capture_context=True)
    page = app.page
    if not page.evaluate("() => typeof startVoiceInput === 'function'"):
        pytest.skip("The base acquires the microphone as part of connecting")
    app.attempt_conversation()
    app.open_channel()
    app.drive("connected")
    page.wait_for_function("() => captureGraph?.kind === 'worklet' && captureNode")
    before = page.evaluate(CAPTURE_STATE)
    assert before["micRequests"] == 0

    if hydrated:
        page.evaluate("""() => {
            const media = navigator.mediaDevices;
            const get = media.getUserMedia;
            media.getUserMedia = async (...args) => {
                await new Promise(resolve => { window.__deliverQueuedMicrophone = resolve; });
                const stream = await get(...args);
                window.__queuedMicrophoneTrack = stream.getAudioTracks()[0];
                return stream;
            };
        }""")
    page.evaluate(QUEUE_START_ON_GRAPH_FAULT)
    _hold_the_rebuild(app)
    if hydrated:
        page.evaluate("() => __completeAdmissionHydration()")
        page.wait_for_function("() => window.__deliverQueuedMicrophone")
    _cancel(page)
    page.evaluate("() => __releaseCaptureRebuild()")
    if hydrated:
        admitted = page.evaluate("""async () => {
            __deliverQueuedMicrophone();
            return await __queuedAdmission;
        }""")
        assert page.evaluate("() => __queuedMicrophoneTrack.readyState") == "ended"
        assert page.evaluate("() => micTrack") is None
        before["micRequests"] = 1
    else:
        admitted = _resolve_hydration(page)
    assert admitted is False
    assert page.evaluate(CAPTURE_STATE) == before
