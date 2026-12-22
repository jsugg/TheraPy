"""Cancelled voice admissions release their devices and cannot survive hang-up."""

from typing import Any

import pytest
from playwright.sync_api import Page

from tests.suites.dom.harness import AppHarness, use_capture_kind
from tests.suites.dom.test_capture_graph_failure_recovery import (
    _hold_the_rebuild,  # pyright: ignore[reportPrivateUsage]
)
from tests.suites.dom.test_typed_chat_without_microphone import (
    dom_browser as dom_browser,
)

pytestmark = pytest.mark.dom

START = """() => {
    const event = new CustomEvent("therapy:voice-start", {cancelable: true, detail: {mode: "tap"}});
    document.dispatchEvent(event);
    return event.detail.admission;
}"""

CANCEL = """() => document.dispatchEvent(new CustomEvent("therapy:voice-end", {
    detail: {cancelled: true},
}))"""

OBSERVE = """() => {
    const get = navigator.mediaDevices.getUserMedia.bind(navigator.mediaDevices);
    window.review = {requests: 0, tracks: [], inputs: [], states: [], legacyDB: audioTurnStorageDatabase};
    navigator.mediaDevices.getUserMedia = async (options) => {
        review.requests++;
        if (review.deviceGate) await review.deviceGate;
        const stream = await get(options);
        review.tracks.push(...stream.getTracks());
        return stream;
    };
    const input = applyNativeInput;
    applyNativeInput = (graph, event) => {
        if (["arm", "promote", "late-input"].includes(event.type)) review.inputs.push(event.type);
        return input(graph, event);
    };
    Turn.subscribe(state => review.states.push(state));
}"""

GATE_HYDRATION = """() => {
    audioTurnOutboxHydrationState = "pending";
    audioTurnOutboxHydration = new Promise(resolve => { review.hydrate = resolve; });
}"""

STATUS = """() => ({
    requests: review.requests,
    tracks: review.tracks.map(track => track.readyState),
    enabled: review.tracks.map(track => track.enabled),
    mic: micTrack?.readyState ?? null,
    buffered: bufferedTurnMode,
    capturing: captureActive || review.states.includes(Turn.STATES.CAPTURING),
    rows: [...audioTurnOutbox.keys(), ...nativeRows.keys()],
    inputs: review.inputs,
    pending: Boolean(pendingVoiceAdmission),
    wire: __rtc.channel()?.sent.filter(message => typeof message === "string"
      && JSON.parse(message).type === "audio_turn").length ?? 0,
})"""


def open_chat(app: AppHarness) -> Page:
    """A live chat on the worklet producer: these tests fail its node to queue an admission."""
    use_capture_kind(app, "worklet")
    app.api["/api/voice/disconnect"] = {}
    app.api["/api/sessions"] = {"sessions": []}
    app.attempt_conversation()
    app.open_channel()
    app.drive("connected")
    app.page.wait_for_function("() => captureGraph?.kind === 'worklet' && captureNode")
    app.page.evaluate(OBSERVE)
    return app.page


def queue(app: AppHarness) -> None:
    page = app.page
    page.evaluate(f"""() => captureNode.addEventListener("processorerror", () => {{
        review.admission = ({START})();
        review.queuedInFaultTask = Boolean(!captureGraph && captureUnavailable
          && review.admission?.then && pendingVoiceAdmission);
    }}, {{once: true}})""")
    _hold_the_rebuild(app)
    assert page.evaluate("() => review.queuedInFaultTask")


def cancel(page: Page) -> None:
    page.evaluate(CANCEL)


STORED = """async () => {
    const {openRecoveryDatabase} = await import("/capture-v62/recovery-store.js");
    const legacy = await review.legacyDB;
    const native = await openRecoveryDatabase();
    const counts = async (database, names) => {
        const tx = database.transaction(names, "readonly");
        return Promise.all(names.map(name => new Promise((resolve, reject) => {
            const request = tx.objectStore(name).count();
            request.onsuccess = () => resolve(request.result);
            request.onerror = () => reject(request.error);
        })));
    };
    try {
        return [...await counts(legacy, ["turns", "partials"]),
                ...await counts(native, ["records", "checkpoints", "publications"])];
    } finally {
        native.close();
    }
}"""


def observed(page: Page) -> dict[str, Any]:
    result: dict[str, Any] = page.evaluate(STATUS)
    print("observed", result)
    assert not result["capturing"]
    assert not result["rows"]
    assert not result["inputs"]
    assert not result["pending"]
    assert not result["buffered"]
    assert not result["wire"]
    assert page.evaluate(STORED) == [0, 0, 0, 0, 0]
    return result


def test_cancel_during_capture_setup_releases_the_sole_microphone(app: AppHarness) -> None:
    page = open_chat(app)
    queue(app)
    page.wait_for_function("() => !!micTrack && !!voiceMicrophoneRequest")
    page.evaluate("""() => {
        review.signal = voiceMicrophoneRequest.controller.signal;
        if (voiceMicrophoneRequest.admission !== pendingVoiceAdmission)
            throw Error("expected a single admission owner");
    }""")
    assert page.evaluate("() => !captureGraph && !!captureGraphPromise")

    cancel(page)
    after_cancel = page.evaluate(STATUS)
    page.evaluate("() => __releaseCaptureRebuild()")
    assert page.evaluate("() => review.admission") is False
    result = observed(page)
    aborted = page.evaluate("() => review.signal.aborted")
    assert after_cancel["tracks"] == ["ended"]
    assert (aborted, result["tracks"], result["mic"]) == (True, ["ended"], None)


@pytest.mark.parametrize("hold_disconnect", [False, True], ids=["completed", "in-flight"])
def test_hangup_between_gesture_and_request(app: AppHarness, hold_disconnect: bool) -> None:
    page = open_chat(app)
    page.evaluate(GATE_HYDRATION)
    queue(app)
    endpoint = "/api/voice/disconnect"
    if hold_disconnect:
        app.hang(endpoint)
    with page.expect_request("**/api/voice/disconnect?*"):
        page.evaluate("() => { review.hangup = endConversation(); }")
    if hold_disconnect:
        page.wait_for_function("() => hangUpInProgress()")
    else:
        page.evaluate("() => review.hangup")
        assert page.evaluate("() => !pc && !disconnectAttempt && !openSessionId")
    print("at hydration release", page.evaluate(STATUS))
    page.evaluate("() => { __releaseCaptureRebuild(); review.hydrate(true); }")
    admitted = page.evaluate("() => review.admission")
    state = page.evaluate(STATUS)
    print("after hydration", state, "admitted", admitted, "stored", page.evaluate(STORED))
    if hold_disconnect:
        page.wait_for_function("() => hangUpInProgress()")
        app.answer_held(endpoint, {})
        page.evaluate("() => review.hangup")
    assert admitted is False
    assert state["requests"] == 0
    observed(page)
