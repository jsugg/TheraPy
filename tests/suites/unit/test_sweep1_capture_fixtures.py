"""Exercise capture test instruments with protocol messages and no browser."""

from __future__ import annotations

import shutil
import subprocess

import pytest

from tests.suites.dom.capture_boundary_observer import DOM_CAPTURE_BOUNDARY_PROBE
from tests.suites.e2e.test_reply_language_follows_each_utterance_when_the_language_changes_mid_conversation import (  # noqa: E501
    INSTRUMENT,
)


def _check_node(instrument: str, scenario: str) -> None:
    node = shutil.which("node")
    if node is None:
        pytest.skip("requires the host Node runtime")
    result = subprocess.run(
        [node, "-e", scenario],
        input=instrument,
        capture_output=True,
        text=True,
        check=False,
        timeout=10,
    )
    assert result.returncode == 0, result.stderr or result.stdout


def test_v62_boundary_pairs_the_live_render_source_with_its_own_released_turn() -> None:
    _check_node(
        DOM_CAPTURE_BOUNDARY_PROBE,
        r"""
const assert = require("node:assert/strict");
const fs = require("node:fs");
class Track { kind = "audio"; clone() { return new Track(); } }
class AudioNode { connect() {} }
class AudioContext {
  createMediaStreamSource() { return new AudioNode(); }
}
class AudioWorkletNode extends AudioNode { port = {postMessage() {}}; }
class Worker extends EventTarget {
  postMessage() {}
  emit(data) { this.dispatchEvent(new MessageEvent("message", {data})); }
}
class HTMLElement { hidden = true; }
const mic = {dispatchEvent() { worker.postMessage({type: "release", id: "held"}); }};
Object.assign(globalThis, {
  window: globalThis, addEventListener() {}, AudioContext, AudioNode, AudioWorkletNode,
  MediaStreamTrack: Track, Worker, HTMLElement, PointerEvent: Event,
  __ac1Probe: {scenario: {started: true, pointerReleased: true}},
  document: {
    getElementById: () => mic,
    addEventListener: (_name, listener) => { globalThis.pointerUp = listener; },
  },
});
eval(fs.readFileSync(0, "utf8"));
const context = new window.AudioContext();
const render = new window.AudioWorkletNode(context, "capture-render");
context.createMediaStreamSource({getTracks: () => [new Track()]}).connect(render);
const worker = new window.Worker("/capture-v62/mic-capture-worker.js");
render.port.postMessage({type: "attach", source: 1, sourceEpoch: "render-1", port: {}});
worker.postMessage({type: "attach", source: 1, sourceEpoch: "render-1", timeKind: "render", port: {}});
worker.postMessage({type: "arm", id: "held"});
worker.postMessage({type: "arm", id: "other"});
pointerUp({target: new HTMLElement(), pointerId: 71});
worker.emit({type: "effect-start", id: 19, effect: {type: "publication", id: "other", source: 1, pcm: {length: 1}}});
worker.emit({type: "pcm", id: 19, part: 0, offset: 0, pcm: Int16Array.of(99)});
worker.emit({type: "effect-end", id: 19});
assert.equal(window.__ac1CaptureBoundaryComplete(), false);
worker.emit({type: "effect-start", id: 20, effect: {type: "publication", id: "held", source: 1, pcm: {length: 2}}});
worker.emit({type: "pcm", id: 20, part: 0, offset: 0, pcm: Int16Array.of(11, 12)});
assert.equal(window.__ac1CaptureBoundaryComplete(), false);
worker.emit({type: "effect-end", id: 20});
assert.equal(window.__ac1CaptureBoundaryComplete(), true);
const snapshot = window.__ac1CaptureBoundarySnapshot();
const run = snapshot.runs.find(run => run.turnId === "held");
assert.ok(run, "the run must retain its v62 turn ID");
assert.equal(run.pcm, Buffer.from(Int16Array.of(11, 12).buffer).toString("base64"));
assert.equal(run.sourceIdsAtStart.length, 1, "the live render source must be attached");
assert.deepEqual(run.sourceIds, run.sourceIdsAtStart);
assert.equal(run.trackIds.length, 1);
assert.ok(run.startOrdinal < snapshot.pointerReleaseOrdinal);
assert.ok(run.stopOrdinal > snapshot.pointerReleaseOrdinal);
""",
    )


def test_mic_handout_does_not_wait_for_a_trusted_playback_gesture() -> None:
    _check_node(
        INSTRUMENT,
        r"""
const assert = require("node:assert/strict");
const fs = require("node:fs");
class Track {
  kind = "audio";
  readyState = "live";
  stop() { this.readyState = "ended"; }
}
const mic = {contains: target => target === mic};
const handlers = new Map();
let resumeCalls = 0;
let sourceStarts = 0;
let resumed;
const running = new Promise(resolve => { resumed = resolve; });
class AudioContext {
  createMediaStreamDestination() {
    const track = new Track();
    return {stream: {getAudioTracks: () => [track]}};
  }
  createConstantSource() { return {connect() {}, start() {}}; }
  createGain() { return {gain: {}, connect() {}}; }
  createAnalyser() { return {}; }
  resume() { resumeCalls += 1; return running; }
  async decodeAudioData() { return {length: 16}; }
  createBufferSource() {
    return {
      connect() {},
      addEventListener(_name, done) { this.done = done; },
      start() { sourceStarts += 1; this.done(); },
    };
  }
}
Object.assign(globalThis, {
  window: globalThis, AudioContext, MediaStreamTrack: Track,
  RTCPeerConnection: class {}, Worker: class {},
  document: {
    getElementById: () => mic,
    addEventListener: (name, callback) => handlers.set(name, callback),
  },
});
Object.defineProperty(globalThis, "navigator", {
  value: {mediaDevices: {}, userAgent: "Mozilla/5.0 Chrome/138.0.0.0"},
});
eval(fs.readFileSync(0, "utf8"));
(async () => {
  const pending = Symbol("still waiting");
  const handout = () => Promise.race([
    navigator.mediaDevices.getUserMedia(),
    new Promise(resolve => setImmediate(() => resolve(pending))),
  ]);
  const first = await handout();
  assert.notEqual(first, pending, "getUserMedia waited for AudioContext.resume()");
  assert.equal(resumeCalls, 0);
  const track = first.getAudioTracks()[0];
  assert.equal(track.readyState, "live");
  track.stop();
  const second = await handout();
  assert.notEqual(second, pending);
  assert.notEqual(second.getAudioTracks()[0], track);
  assert.equal(window.__micHandouts, 2);
  assert.equal(window.__micRemints, 2);
  handlers.get("pointerdown")({target: mic, isTrusted: true, pointerId: 1});
  assert.equal(resumeCalls, 1, "resume must start inside the trusted pointerdown");
  resumed();
  const played = await Promise.race([
    window.__playVoiceFixture("AQ=="),
    new Promise(resolve => setImmediate(() => resolve(pending))),
  ]);
  assert.notEqual(played, pending, "fixture playback never completed");
  assert.equal(sourceStarts, 1);
})().catch(error => { console.error(error); process.exitCode = 1; });
""",
    )
