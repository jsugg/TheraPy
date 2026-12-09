"""Offline controls for the two-utterance carrier's capture path."""

from __future__ import annotations

import json
import subprocess
from typing import cast
from unittest.mock import Mock

import pytest
from playwright.sync_api import Page

from tests.suites.e2e.test_two_utterances_sent_less_than_two_seconds_apart_both_arrive_in_order import (
    _TWO_UTTERANCE_PROBE,  # pyright: ignore[reportPrivateUsage]
    _assert_track_processor_capture_path,  # pyright: ignore[reportPrivateUsage]
)

_AUDIO_GRAPH_STUBS = """
import assert from "node:assert/strict";
import {resolveObjectURL} from "node:buffer";
import {createCaptureCore} from "./src/therapy/server/static/capture-v62/capture-core.js";

globalThis.window = globalThis;
window.location = {href: "https://carrier.invalid/"};
window.document = new EventTarget();
Object.defineProperty(window, "navigator", {value: {mediaDevices: {}}});
window.__keepMicAlive = () => {};
window.AudioNode = class {
  connect(target) { return target; }
  disconnect() {}
};
window.MediaStreamTrack = class { clone() { return new MediaStreamTrack(); } };
window.MediaStreamAudioDestinationNode = class extends AudioNode {
  track = new MediaStreamTrack();
  stream = {getAudioTracks: () => [this.track]};
};
window.AudioContext = class {
  sampleRate = 16000;
  createMediaStreamDestination() { return new MediaStreamAudioDestinationNode(); }
  createMediaStreamSource() { return new AudioNode(); }
};
window.AudioWorkletNode = class extends AudioNode {
  port = Object.assign(new EventTarget(), {postMessage() {}});
};
const openedTracks = [];
window.MediaStreamTrackProcessor = class {
  constructor({track}) {
    this.readable = {
      getReader() {
        openedTracks.push(track);
        return {read: () => new Promise(() => {}), cancel: async () => {}, releaseLock() {}};
      },
    };
  }
};
window.Worker = class extends EventTarget {
  scope = new EventTarget();
  core = createCaptureCore({post() {}, host: "worker"});
  constructor(url) {
    super();
    this.scope.postMessage = data => this.dispatchEvent(new MessageEvent("message", {data}));
    this.ready = this.loadInputObserver(url);
  }
  async loadInputObserver(url) {
    if (!url.startsWith("blob:")) return;
    const entry = await resolveObjectURL(url).text();
    const [, observerUrl] = /^import ("[^"]+");/.exec(entry);
    const observer = await resolveObjectURL(JSON.parse(observerUrl)).text();
    Function("self", observer)(this.scope);
  }
  postMessage(message) {
    if (message.type === "attach" || message.type === "detach") {
      const data = {...message};
      this.scope.dispatchEvent(new MessageEvent("message", {data}));
      this.core.receive(data);
    }
  }
  terminate() {}
};
window.RTCPeerConnection = class {};
"""

_RENDER_REPLAY = """
const context = new AudioContext();
const nativeRender = () => new AudioWorkletNode(context, "capture-render", {
  processorOptions: {nativeFrames: true},
});
const render = nativeRender();
const worker = new Worker("/capture-v62/mic-capture-worker.js");
await worker.ready;
const [mic] = (await navigator.mediaDevices.getUserMedia()).getAudioTracks();
const source = track => context.createMediaStreamSource({getAudioTracks: () => [track]});
const attach = (destination, id, extra = {}) => {
  const readable = new MediaStreamTrackProcessor({track: destination.track}).readable;
  worker.postMessage({type: "attach", source: id, readable, ...extra});
};

const input = source(mic.clone());
const foreign = source(new MediaStreamTrack());
let output = context.createMediaStreamDestination();
input.connect(render);
render.connect(output, 1);

const reroute = change => {
  if (change === "foreign-input") {
    input.disconnect();
    foreign.connect(render);
  } else if (change === "injected-input") {
    input.disconnect();
    source(mic.clone()).connect(render);
  } else if (change === "mixed-render-inputs") {
    foreign.connect(render);
  } else if (change === "disconnected-render-output") {
    render.disconnect(output, 1, 0);
    foreign.connect(output);
  } else if (change === "mixed-destination-inputs") {
    foreign.connect(output);
  }
};

if (["foreign-replacement", "foreign-reattachment", "injected-replacement"].includes(scenario)) {
  attach(output, scenario === "foreign-reattachment" ? 7 : 6);
  input.disconnect();
  render.disconnect(output);
  output = context.createMediaStreamDestination();
  const replacement = scenario === "injected-replacement" ? source(mic.clone()) : foreign;
  replacement.connect(render);
  render.connect(output, 1);
} else if (scenario === "reattach-after-foreign-publication") {
  reroute("foreign-input");
} else {
  nativeRender();
  reroute(scenario);
}
const existingOutput = scenario === "active-source-id-reuse"
  ? context.createMediaStreamDestination() : null;
if (existingOutput) {
  foreign.connect(existingOutput);
  attach(existingOutput, 7);
}
const fallback = scenario === "port-and-readable" ? new MessageChannel() : null;
attach(output, 7, fallback ? {port: fallback.port2} : {});
if (existingOutput) assert.deepEqual(openedTracks, [existingOutput.track]);
if (fallback) {
  assert.deepEqual(openedTracks, []);
  assert.equal(typeof fallback.port2.onmessage, "function");
  fallback.port1.close();
  fallback.port2.close();
}
if (scenario === "live-render") assert.deepEqual(openedTracks, [output.track]);
if (scenario.startsWith("post-attach-")) reroute(scenario.slice("post-attach-".length));

for (const id of [1, 2]) {
  const turn = `turn-${id}`;
  worker.postMessage({type: "arm", id: turn});
  worker.postMessage({type: "release", id: turn});
  if (id === 1 && scenario === "restored-render-during-tail") {
    foreign.connect(render);
    foreign.disconnect(render);
  }
  worker.dispatchEvent(new MessageEvent("message", {data: {
    type: "effect-start", id, effect: {type: "publication", id: turn, rate: 16000, source: 7},
  }}));
  worker.dispatchEvent(new MessageEvent("message", {data: {
    type: "pcm", id, pcm: new Int16Array([3, 4]),
  }}));
  worker.dispatchEvent(new MessageEvent("message", {data: {type: "effect-end", id}}));
  worker.dispatchEvent(new MessageEvent("message", {data: {
    type: "effect", effect: {type: "sealed", id: turn},
  }}));
}
if (scenario === "reattach-after-foreign-publication") {
  worker.postMessage({type: "detach", source: 7});
  foreign.disconnect(render);
  input.connect(render);
  attach(output, 7);
}
if (scenario === "teardown-after-publication") {
  input.disconnect();
  render.disconnect(output);
  worker.postMessage({type: "detach", source: 7});
}
console.log(JSON.stringify(window.__twoUtteranceSnapshot()));
"""


def _assert_capture_path(
    kind: str | None, extra_nodes: list[dict[str, object]], *, source: int = 7
) -> None:
    page = Mock(spec=Page)
    page.evaluate.return_value = kind
    nodes: list[dict[str, object]] = [
        {"processor": "capture-v62", "injectedAttached": True, "injectedSources": [7]},
        {"processor": "capture-clock-quantum"},
        *extra_nodes,
    ]
    _assert_track_processor_capture_path(
        cast("Page", page),
        {"workletRuns": [{"node": 0, "source": source, "injectedAtPublication": source == 7}]},
        nodes,
    )


def _native_render(*, connected: bool = True) -> dict[str, object]:
    return {
        "processor": "capture-render",
        "sampleRate": 16_000,
        "nativeFrames": True,
        "inputConnected": connected,
        "attachedToMstp": connected,
    }


def test_native_mstp_accepts_its_render_node_and_source_free_standby() -> None:
    _assert_capture_path("mstp", [_native_render(), _native_render(connected=False)])


@pytest.mark.parametrize("kind", [None, "worklet"])
def test_capture_path_requires_mstp(kind: str | None) -> None:
    with pytest.raises(AssertionError):
        _assert_capture_path(kind, [_native_render()])


@pytest.mark.parametrize(
    "node",
    [
        {"processor": "capture-worklet", "sampleRate": 16_000},
        {**_native_render(), "nativeFrames": False, "attachedToMstp": False},
        {**_native_render(), "attachedToMstp": False},
        {**_native_render(), "sampleRate": 48_000},
    ],
    ids=["legacy-fallback", "render-fallback", "unowned-render", "wrong-rate"],
)
def test_mstp_rejects_an_extra_capture_path(node: dict[str, object]) -> None:
    with pytest.raises(AssertionError, match="real 16 kHz"):
        _assert_capture_path("mstp", [_native_render(), node])


def test_worker_cannot_publish_from_an_unowned_source() -> None:
    with pytest.raises(AssertionError, match=r"assert 8 in \[7\]"):
        _assert_capture_path("mstp", [], source=8)


def _replay_native_render(scenario: str) -> tuple[dict[str, object], list[dict[str, object]]]:
    source = (
        _AUDIO_GRAPH_STUBS + _TWO_UTTERANCE_PROBE
        + f"\nconst scenario = {json.dumps(scenario)};\n" + _RENDER_REPLAY
    )
    replay = subprocess.run(
        ["node", "--input-type=module"], input=source, text=True,
        capture_output=True, check=True, timeout=10,
    )
    capture = cast("dict[str, object]", json.loads(replay.stdout))
    runs = cast("list[dict[str, object]]", capture["workletRuns"])
    assert [(run["source"], run["done"], run["samples"]) for run in runs] == [
        (7, True, 2), (7, True, 2),
    ]
    return capture, cast("list[dict[str, object]]", capture["workletNodes"])


@pytest.mark.parametrize(
    "scenario",
    ["live-render", "injected-replacement", "post-attach-injected-input", "teardown-after-publication"],
)
def test_native_render_accepts_live_injected_audio(scenario: str) -> None:
    capture, nodes = _replay_native_render(scenario)
    page = Mock(spec=Page)
    page.evaluate.return_value = "mstp"
    _assert_track_processor_capture_path(cast("Page", page), capture, nodes)


@pytest.mark.parametrize(
    "scenario",
    [
        "foreign-replacement",
        "foreign-reattachment",
        "mixed-render-inputs",
        "disconnected-render-output",
        "mixed-destination-inputs",
        "post-attach-foreign-input",
        "post-attach-mixed-render-inputs",
        "post-attach-disconnected-render-output",
        "post-attach-mixed-destination-inputs",
        "reattach-after-foreign-publication",
        "restored-render-during-tail",
        "active-source-id-reuse",
        "port-and-readable",
    ],
)
def test_native_render_rejects_unowned_publications(scenario: str) -> None:
    capture, nodes = _replay_native_render(scenario)
    page = Mock(spec=Page)
    page.evaluate.return_value = "mstp"
    with pytest.raises(AssertionError):
        _assert_track_processor_capture_path(cast("Page", page), capture, nodes)
