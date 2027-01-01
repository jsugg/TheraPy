"""Offline regression cases for the field, graph and trusted-hold drivers."""

import json
import re
import subprocess
from collections.abc import Callable
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest
from playwright.sync_api import Page, Response, Route

from tests.suites.e2e import (
    test_backgrounding_unmounting_and_switching_conversations_leave_no_voice_resources_behind as lifecycle,
)
from tests.suites.e2e import (
    test_reply_language_follows_each_utterance_when_the_language_changes_mid_conversation as language,
)
from tests.suites.e2e import (
    test_the_memory_workspace_never_says_it_has_settled_while_it_is_loading as workspace,
)
from tests.suites.e2e.test_the_field_session_of_2026_07_28_still_works_end_to_end import (
    _FIELD_PROBE,  # pyright: ignore[reportPrivateUsage]
)


def test_field_first_press_follows_the_recorder_attach() -> None:
    result = subprocess.run(
        ["node", "--input-type=module"],
        input="const probe = "
        + json.dumps(_FIELD_PROBE)
        + ";"
        + r"""
import assert from "node:assert/strict";
import vm from "node:vm";
globalThis.window = globalThis;
const destination = {stream: {getAudioTracks: () => [{id: "fixture", readyState: "live"}]}};
globalThis.AudioContext = class {
  createMediaStreamDestination() { return destination; }
  resume() {}
  decodeAudioData() { return {}; }
};
globalThis.__keepMicAlive = () => {};
globalThis.AudioWorkletNode = class {};
globalThis.HTMLMediaElement = class {};
globalThis.MediaStreamTrack = class {};
globalThis.RTCPeerConnection = class {};
globalThis.MutationObserver = class { observe() {} };
globalThis.PointerEvent = class {};
globalThis.requestAnimationFrame = () => {};
globalThis.startVoiceInput = async () => {};
Object.defineProperty(globalThis, "navigator", {value: {mediaDevices: {}}});
const events = [];
globalThis.Worker = class extends EventTarget {
  postMessage(message) { events.push(message.type); }
};
const mic = {
  getBoundingClientRect: () => ({left: 0, top: 0, width: 10, height: 10}),
  dispatchEvent: () => {
    events.push("press");
    worker.postMessage({type: "arm", mode: "manual", frameMapping: {sourceEpoch: "fixture"}});
  },
};
globalThis.document = Object.assign(new EventTarget(), {
  querySelector: () => null,
  getElementById: id => id === "mic" ? mic : {click: () => events.push("create")},
});
vm.runInThisContext(probe);
await window.__fieldPrepareFirstTwo({first: ["AA=="], second: ["AA=="]});
const worker = new window.Worker("/capture-v62/mic-capture-worker.js");
window.__fieldCreateAndStartFirstTwo();
await navigator.mediaDevices.getUserMedia();
worker.postMessage({type: "attach", source: 1});
assert.deepEqual(events, ["create", "attach"], "first press preceded a live recorder source");
worker.postMessage({type: "attach", source: 2, port: {}, sourceEpoch: "fixture"});
assert.deepEqual(events, ["create", "attach", "attach"], "press ran inside source attachment");
await Promise.resolve();
assert.deepEqual(events, ["create", "attach", "attach", "press", "arm"]);
const scenario = window.__fieldProbe.scenario.firstTwo;
assert.equal(scenario.error, null);
assert.equal(scenario.firstArm.source.id, 2);
assert.equal(scenario.firstArm.mappedEpoch, scenario.firstSource.epoch);
""",
        text=True,
        capture_output=True,
        check=False,
    )
    assert result.returncode == 0, result.stdout + result.stderr


def test_field_ac1_judges_the_producer_that_captured_each_turn() -> None:
    result = subprocess.run(
        ["node", "--input-type=module"],
        input="const probe = "
        + json.dumps(_FIELD_PROBE)
        + ";"
        + r"""
import assert from "node:assert/strict";
import vm from "node:vm";
globalThis.window = globalThis;
globalThis.AudioContext = class {
  createMediaStreamDestination() { return {stream: {getAudioTracks: () => []}}; }
  resume() {}
};
globalThis.__keepMicAlive = () => {};
globalThis.AudioWorkletNode = class { port = Object.assign(new EventTarget(), {postMessage() {}}); };
globalThis.HTMLMediaElement = class {};
globalThis.MediaStreamTrack = class {};
globalThis.RTCPeerConnection = class {};
globalThis.MutationObserver = class { observe() {} };
globalThis.PointerEvent = class {};
globalThis.requestAnimationFrame = () => {};
Object.defineProperty(globalThis, "navigator", {value: {mediaDevices: {}}});
globalThis.Worker = class extends EventTarget { postMessage() {} };
globalThis.document = Object.assign(new EventTarget(), {querySelector: () => null, getElementById: () => null});
vm.runInThisContext(probe);
const worker = new window.Worker("/capture-v62/mic-capture-worker.js");
const publish = (id, source) => {
  for (const data of [{type: "effect-start", id, effect: {type: "publication", id, source, rate: 16000}},
    {type: "effect-end", id}]) worker.dispatchEvent(new MessageEvent("message", {data}));
};
worker.postMessage({type: "attach", source: 1, readable: {}, nativeFrames: true});
publish("before-native-render", 1);
new window.AudioWorkletNode({sampleRate: 16000}, "capture-render", {processorOptions: {nativeFrames: true}});
worker.postMessage({type: "attach", source: 2, readable: {}, nativeFrames: true});
publish("native", 2);
publish("native-again", 2);
worker.postMessage({type: "attach", source: 3, port: {}});
publish("worklet-port", 3);
worker.postMessage({type: "attach", source: 2, port: {}});
publish("port-reusing-a-native-id", 2);
Object.defineProperty(window, "__therapyCaptureKind", {get: () => "worklet"});
assert.deepEqual(window.__fieldTrackProcessorRuns(), [false, true, true, false, false]);
""",
        text=True,
        capture_output=True,
        check=False,
    )
    assert result.returncode == 0, result.stdout + result.stderr


class _ReachedNetworkIdle(Exception):
    pass


@pytest.mark.parametrize("first_response_escaped", [False, True])
def test_workspace_keeps_interception_through_both_releases(
    first_response_escaped: bool,
) -> None:
    page = MagicMock(spec=Page)
    page.locator.return_value.get_attribute.return_value = "true"
    page.wait_for_load_state.side_effect = _ReachedNetworkIdle
    server = "http://example.invalid"
    first = MagicMock(spec=Route)
    first.request.url = f"{server}/api/graph?"
    second = MagicMock(spec=Route)
    second.request.url = f"{server}/api/graph?status=proposed"
    route_handler: Callable[[Route], None]
    response_handler: Callable[[Response], None]

    def register(
        match: Callable[[str], bool],
        handler: Callable[[Route], None],
        *,
        times: int | None = None,
    ) -> None:
        nonlocal route_handler
        assert times is None, (
            "interception expires before the held response is released"
        )
        assert match(first.request.url)
        assert match(second.request.url)
        assert not match(f"{server}/other/api/graph?")
        route_handler = handler

    def listen(event: str, handler: Callable[[Response], None]) -> None:
        nonlocal response_handler
        assert event == "response"
        response_handler = handler

    def browser_received(route: MagicMock) -> None:
        response = MagicMock(spec=Response)
        response.request = route.request
        response.url = route.request.url
        response_handler(response)

    def second_load_finished(*_args: object, **_kwargs: object) -> None:
        route_handler(first)
        route_handler(second)
        second.fulfill.assert_called_once_with(response=second.fetch.return_value)
        first.fulfill.assert_not_called()
        page.unroute.assert_not_called()
        if first_response_escaped:
            browser_received(first)

    def unroute(*_args: object) -> None:
        first.fulfill.assert_called_once_with(response=first.fetch.return_value)

    def fulfill_first(**_kwargs: object) -> None:
        browser_received(first)

    page.route.side_effect = register
    page.on.side_effect = listen
    page.wait_for_function.side_effect = second_load_finished
    page.unroute.side_effect = unroute
    first.fulfill.side_effect = fulfill_first
    if first_response_escaped:
        expected = pytest.raises(
            AssertionError, match="first graph response reached the browser"
        )
    else:
        expected = pytest.raises(_ReachedNetworkIdle)
    with patch.object(workspace, "expect"), expected:
        workspace.test_the_memory_workspace_never_says_it_has_settled_while_it_is_loading(
            page, server
        )
    if first_response_escaped:
        first.fulfill.assert_not_called()
    else:
        page.unroute.assert_called_once()


@pytest.mark.parametrize("carrier", ["navigation", "language"])
def test_trusted_holds_hover_the_live_halo_before_mouse_down(carrier: str) -> None:
    page = MagicMock(spec=Page)
    mic = page.locator.return_value
    mic.bounding_box.return_value = {"x": 0, "y": 0, "width": 10, "height": 10}
    actions: list[str] = []

    def hover(**_kwargs: object) -> None:
        actions.append("hover")

    mic.hover.side_effect = hover
    page.mouse.down.side_effect = lambda: actions.append("down")
    page.mouse.up.side_effect = lambda: actions.append("up")

    def evaluate(expression: str, *_args: object) -> object:
        if "__voiceHoldStarted" in expression:
            return "worker-turn"
        if "__voiceFixturePointerId" in expression:
            return 17
        if "__voiceGestures.length" in expression:
            return 0
        if "holdTrace.some" in expression:
            return True
        if "__micKeepAliveReport" in expression:
            return {"count": 1, "exact": True}
        if "listenerErrors" in expression:
            return None
        return None

    page.evaluate.side_effect = evaluate
    if carrier == "navigation":
        lifecycle._begin_held_recording(page, trusted=True)  # pyright: ignore[reportPrivateUsage]
        assert actions == ["hover", "down"]
    else:
        language.speak(page, "one_sentence_16k.wav")
        assert actions == ["hover", "down", "up"]
    page.mouse.move.assert_not_called()


def _extract_statement(source: str, pattern: str) -> str:
    match = re.search(pattern, source, flags=re.MULTILINE)
    assert match is not None, (
        f"listener pattern not found in capture-v62/app.js: {pattern}"
    )
    return match.group(0)


def test_field_ac10_probe_matches_capture_v62_lifecycle_listener() -> None:
    app_js = (
        Path(__file__).resolve().parents[3]
        / "src/therapy/server/static/capture-v62/app.js"
    ).read_text(encoding="utf-8")
    lifecycle_visibility = _extract_statement(
        app_js,
        r'^document\.addEventListener\("visibilitychange", event => \{[\s\S]*?^\}\);',
    )
    assert "parkVoiceCaptureForHiddenPage" in lifecycle_visibility
    telemetry_visibility = _extract_statement(
        app_js,
        r'^document\.addEventListener\("visibilitychange", \(\) => \{[\s\S]*?^\}\);',
    )
    assert "telemetry.flush" in telemetry_visibility
    pagehide_listener = _extract_statement(
        app_js,
        r'^window\.addEventListener\("pagehide", event => \{[\s\S]*?^\}\);',
    )
    freeze_listener = _extract_statement(
        app_js,
        r'^document\.addEventListener\("freeze",[^\n]+;',
    )
    result = subprocess.run(
        ["node", "--input-type=module"],
        input="const probe = "
        + json.dumps(_FIELD_PROBE)
        + ";\nconst listeners = "
        + json.dumps(
            {
                "keepAudioGraphOnHide": _extract_statement(
                    app_js, r"^function keepAudioGraphOnHide\(\) \{[\s\S]*?^\}"
                ),
                "lifecycleVisibility": lifecycle_visibility,
                "telemetryVisibility": telemetry_visibility,
                "pagehide": pagehide_listener,
                "freeze": freeze_listener,
            }
        )
        + ";\n"
        + r"""
import assert from "node:assert/strict";
import vm from "node:vm";

function installProbeEnvironment() {
  const windowTarget = new EventTarget();
  globalThis.window = globalThis;
  globalThis.addEventListener = (...args) =>
    EventTarget.prototype.addEventListener.apply(windowTarget, args);
  globalThis.AudioContext = class {
    createMediaStreamDestination() { return {stream: {getAudioTracks: () => []}}; }
    resume() {}
  };
  globalThis.__keepMicAlive = () => {};
  globalThis.AudioWorkletNode = class {};
  globalThis.HTMLMediaElement = class {};
  globalThis.MediaStreamTrack = class {};
  globalThis.RTCPeerConnection = class {};
  globalThis.MutationObserver = class { observe() {} };
  globalThis.PointerEvent = class {};
  globalThis.requestAnimationFrame = () => {};
  Object.defineProperty(globalThis, "navigator", {
    configurable: true,
    value: {mediaDevices: {}},
  });
  globalThis.Worker = class extends EventTarget { postMessage() {} };
  globalThis.document = Object.assign(new EventTarget(), {
    hidden: false,
    visibilityState: "visible",
    querySelector: () => null,
    getElementById: () => null,
  });
  vm.runInThisContext(probe);
}

installProbeEnvironment();

const hiddenCalls = [];
globalThis.disconnectConversationForHiddenPage = (event) => { hiddenCalls.push(event.type); };
globalThis.parkVoiceCaptureForHiddenPage = (event) => { hiddenCalls.push(event.type); };
globalThis.backgroundCapturePermitted = () => false;
vm.runInThisContext(listeners.keepAudioGraphOnHide);
const replyReads = [];
globalThis.scheduleHiddenReplyRead = () => replyReads.push(["schedule", document.visibilityState]);
globalThis.stopHiddenReplyRead = () => replyReads.push(["stop", document.visibilityState]);
globalThis.flushQueuedAudioTurns = () => {};
globalThis.startBackgroundIdleMonitor = () => {};
globalThis.stopBackgroundIdleMonitor = () => {};
globalThis.backgroundIdleDeparted = false;
globalThis.backgroundInterruptedLatchDraftId = null;
globalThis.backgroundLockNoticePending = false;
globalThis.backgroundMicInterrupted = false;
globalThis.captureGraph = null;
globalThis.pc = null;
globalThis.Reconnect = { recovering: false };
globalThis.telemetry = { flush: () => {} };
globalThis.pendingDurableAudioTurns = new Map();
globalThis.ensureUnsentAudioTurnDraftBubbles = () => {};
globalThis.hiddenPageDisconnect = null;
globalThis.conversationInterruptedByHide = false;
globalThis.prepareStandbyCaptureGraph = () => Promise.resolve();
globalThis.peerConnectionId = null;
globalThis.connectionAttempt = null;
globalThis.openSessionId = null;
globalThis.resumableSessionId = null;
globalThis.captureRuntime = { cutoff: () => {}, flushCheckpoints: () => {} };
globalThis.audioTurnOutbox = new Map();
globalThis.cancelConnectionAttempt = () => {};
globalThis.playLiveReplies = () => {};
globalThis.drainOwedArchivedReplies = () => Promise.resolve();
globalThis.isHardLocked = () => false;

// Register unrelated visibilitychange listeners + pagehide + freeze: none should count.
vm.runInThisContext(listeners.telemetryVisibility);
function acknowledgeLandingsAwaitingView() {}
document.addEventListener("visibilitychange", acknowledgeLandingsAwaitingView);
vm.runInThisContext(listeners.pagehide);
vm.runInThisContext(listeners.freeze);
assert.equal(
  window.__fieldProbe.lifecycleListenerAdds,
  0,
  "unrelated visibilitychange, pagehide, and freeze listeners must not match",
);

// Register capture-v62/app.js's real visibilitychange lifecycle listener: must match once.
vm.runInThisContext(listeners.lifecycleVisibility);
assert.equal(
  window.__fieldProbe.lifecycleListenerAdds,
  1,
  "capture-v62/app.js lifecycle visibilitychange listener must match once",
);

document.hidden = true;
document.visibilityState = "hidden";
document.dispatchEvent(new Event("visibilitychange"));
document.hidden = false;
document.visibilityState = "visible";
document.dispatchEvent(new Event("visibilitychange"));

assert.deepEqual(hiddenCalls, ["visibilitychange"]);
assert.deepEqual(replyReads, [["schedule", "hidden"], ["stop", "visible"]]);
assert.deepEqual(
  window.__fieldProbe.lifecycleExecutions.map((entry) => entry.state),
  ["hidden", "visible"],
);

// Legacy VoiceDock.endGestureForLifecycle listener must still be recognized if registered.
document.addEventListener("visibilitychange", () => {
  window.VoiceDock?.endGestureForLifecycle();
});
assert.equal(window.__fieldProbe.lifecycleListenerAdds, 2);
""",
        text=True,
        capture_output=True,
        check=False,
    )
    assert result.returncode == 0, result.stdout + result.stderr
