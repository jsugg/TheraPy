"""Offline counterexamples for the live v62 observers."""

from __future__ import annotations

import ast
import json
import subprocess
from pathlib import Path

import pytest

from tests.suites.e2e.test_a_transcribed_utterance_is_never_answered_with_a_failure_reply import (
    _REAL_AUDIO_AND_WIRE_PROBE,  # pyright: ignore[reportPrivateUsage]
)
from tests.suites.e2e.test_backgrounding_unmounting_and_switching_conversations_leave_no_voice_resources_behind import (
    _DURABLE_CAPTURE_IDS,  # pyright: ignore[reportPrivateUsage]
    _LIFECYCLE_PROBE,  # pyright: ignore[reportPrivateUsage]
)
from tests.suites.e2e.voice_helpers import V62_CAPTURE_PROBE

_ROOT = Path(__file__).parents[3]
_LIFECYCLE = _ROOT / "tests/suites/e2e/test_backgrounding_unmounting_and_switching_conversations_leave_no_voice_resources_behind.py"


def _node(source: str) -> None:
    result = subprocess.run(["node", "--input-type=module"], input=source, text=True,
                            capture_output=True, cwd=_ROOT, check=False)
    assert result.returncode == 0, result.stdout + result.stderr


def _navigation_observer() -> str:
    scripts = [node.value for node in ast.walk(ast.parse(_LIFECYCLE.read_text()))
               if isinstance(node, ast.Constant) and isinstance(node.value, str)
               and "const deadline = window.__navigationStarted" in node.value]
    assert len(scripts) == 1
    return scripts[0]


@pytest.mark.parametrize("defect", ["worker", "peer", "channel", "track", "clone", "generator", "context", "none"])
def test_navigation_requires_application_release_even_when_native_resources_close(defect: str) -> None:
    _node("const observe = " + _navigation_observer() + "; const defect = " + json.dumps(defect) + ";" + r"""
import assert from 'node:assert/strict';
globalThis.window = {__navigationStarted: 0};
let now = 0;
globalThis.performance = {now: () => now};
globalThis.setTimeout = callback => { now = 2001; callback(); };
const row = (kind, key, readyState) => ({[key]: defect === kind ? 0 : 1, readyState,
  closeSettled: true, closeRejected: false});
window.__departingSnapshot = () => ({
  workers: [row('worker', 'terminateCalls', 'closed')],
  peers: [row('peer', 'closeCalls', 'closed')],
  channels: [row('channel', 'closeCalls', 'closed')],
  tracks: [row('track', 'stopCalls', 'ended')],
  clones: [row('clone', 'stopCalls', 'ended')],
  generators: [row('generator', 'stopCalls', 'ended')],
  contexts: [row('context', 'closeCalls', 'closed'),
    {fixtureOwned: true, closeCalls: 0, readyState: 'closed'}],
});
const result = await observe(false);
assert.equal(result.withinDeadline, defect === 'none', JSON.stringify(result));
""")


def test_departing_snapshot_keeps_fixture_context_ownership() -> None:
    probe = json.dumps(_REAL_AUDIO_AND_WIRE_PROBE + _LIFECYCLE_PROBE)
    _node("const observe = " + _navigation_observer() + "; const probe = " + probe + ";" + r"""
import assert from 'node:assert/strict';
import vm from 'node:vm';
globalThis.window = globalThis;
window.location = {pathname: '/'};
window.document = new EventTarget();
Object.defineProperty(window, 'navigator', {value: {mediaDevices: {}}});
window.RTCPeerConnection = class {};
window.MediaStreamTrack = class {};
window.AudioWorkletNode = class {};
window.Worker = class {};
window.AudioContext = class extends EventTarget {
  state = 'running';
  createAnalyser() {}
  createMediaStreamSource() {}
  close() {}
  createMediaStreamDestination() {
    return {stream: {getTracks: () => [], getAudioTracks: () => []}};
  }
};
window.__keepMicAlive = () => {};
vm.runInThisContext(probe);

await navigator.mediaDevices.getUserMedia();
window.__departingSnapshot = window.__voiceLifecycleSnapshot;
assert.equal(window.__departingSnapshot().contexts[0].fixtureOwned, true);
window.__voiceAudioContext.state = 'closed';
delete window.__voiceAudioContext;
const fixture = window.__departingSnapshot().contexts[0];
assert.equal(fixture.fixtureOwned, true, JSON.stringify(fixture));
assert.equal(fixture.closeCalls, 0);

let now = 0;
window.performance = {now: () => now};
window.setTimeout = callback => { now = 2001; callback(); };
window.__navigationStarted = 0;
assert.equal((await observe(false)).withinDeadline, true);

const appContext = new AudioContext();
appContext.state = 'closed';
window.__voiceAudioContext = appContext;
const result = await observe(false);
assert.equal(result.snapshot.contexts[1].fixtureOwned, false);
assert.equal(result.snapshot.contexts[1].closeCalls, 0);
assert.equal(result.withinDeadline, false, JSON.stringify(result));
""")


def test_native_marked_processor_source_is_traced_back_to_its_clone() -> None:
    _node("const probe = " + json.dumps(_LIFECYCLE_PROBE) + ";" + r"""
import assert from 'node:assert/strict';
import vm from 'node:vm';
globalThis.window = globalThis;
window.location = {pathname: '/'};
window.document = new EventTarget();
window.RTCPeerConnection = class {};
window.MediaStreamTrack = class {
  readyState = 'live';
  clone() { return new MediaStreamTrack(); }
  stop() {}
};
window.MediaStream = class {
  constructor(tracks) { this.tracks = tracks; }
  getTracks() { return this.tracks; }
  getAudioTracks() { return this.tracks; }
};
Object.defineProperty(window, 'navigator', {value: {mediaDevices: {
  getUserMedia: async () => new MediaStream([new MediaStreamTrack()]),
}}});
window.AudioContext = class extends EventTarget {
  state = 'running';
  createAnalyser() {}
  createMediaStreamSource() { return {connect: node => node, disconnect() {}}; }
  close() {}
};
window.AudioWorkletNode = class { connect(node) { return node; } };
window.MediaStreamAudioDestinationNode = class {
  stream = new MediaStream([new MediaStreamTrack()]);
};
window.MediaStreamTrackProcessor = class { readable = {}; };
window.Worker = class { postMessage() {} terminate() {} };
vm.runInThisContext(probe);

const [microphone] = (await navigator.mediaDevices.getUserMedia()).getTracks();
const clone = microphone.clone();
const context = new AudioContext();
const node = new AudioWorkletNode(context, 'capture-render');
context.createMediaStreamSource(new MediaStream([clone])).connect(node);
const unrelated = new MediaStreamAudioDestinationNode(context);
const destination = new MediaStreamAudioDestinationNode(context);
node.connect(destination, 1);
const worker = new Worker('/static/capture-v62/mic-capture-worker.js');
const attach = track => {
  const {readable} = new MediaStreamTrackProcessor({track});
  worker.postMessage({type: 'attach', readable}, [readable]);
};
attach(unrelated.stream.getAudioTracks()[0]);
assert.deepEqual(window.__voiceLifecycleSnapshot().workers[0].sources, []);
attach(destination.stream.getAudioTracks()[0]);
const snapshot = window.__voiceLifecycleSnapshot();
assert.deepEqual(snapshot.workers[0].sources.map(({kind, trackIds, cloneIds}) => ({kind, trackIds, cloneIds})),
  [{kind: 'local', trackIds: [snapshot.tracks[0].id], cloneIds: [snapshot.clones[0].id]}]);
""")


def test_render_context_source_on_a_clone_reads_as_its_microphone() -> None:
    _node("const probe = " + json.dumps(_LIFECYCLE_PROBE) + ";" + r"""
import assert from 'node:assert/strict';
import vm from 'node:vm';
globalThis.window = globalThis;
window.location = {pathname: '/'};
window.document = new EventTarget();
window.RTCPeerConnection = class {};
window.MediaStreamTrack = class {
  readyState = 'live';
  clone() { return new MediaStreamTrack(); }
  stop() {}
};
window.MediaStream = class {
  constructor(tracks) { this.tracks = tracks; }
  getTracks() { return this.tracks; }
  getAudioTracks() { return this.tracks; }
};
Object.defineProperty(window, 'navigator', {value: {mediaDevices: {
  getUserMedia: async () => new MediaStream([new MediaStreamTrack()]),
}}});
window.AudioContext = class extends EventTarget {
  state = 'running';
  createAnalyser() {}
  createMediaStreamSource() { return {connect: node => node, disconnect() {}}; }
  close() {}
};
window.AudioWorkletNode = class { connect(node) { return node; } };
window.Worker = class { postMessage() {} terminate() {} };
vm.runInThisContext(probe);

const [microphone] = (await navigator.mediaDevices.getUserMedia()).getTracks();
const clone = microphone.clone();
const context = new AudioContext();
const node = new AudioWorkletNode(context, 'capture-render');
context.createMediaStreamSource(new MediaStream([clone])).connect(node);
context.createMediaStreamSource(new MediaStream([new MediaStreamTrack()])).connect(node);
const snapshot = window.__voiceLifecycleSnapshot();
assert.deepEqual(snapshot.contexts[0].sources.map(({kind, trackIds, cloneIds}) => ({kind, trackIds, cloneIds})), [
  {kind: 'local', trackIds: [snapshot.tracks[0].id], cloneIds: [snapshot.clones[0].id]},
  {kind: 'unknown', trackIds: [null], cloneIds: [null]},
]);
""")


def _mstp_switch_checks(*, render_clones: list[int | None], supplied: bool) -> dict[str, bool]:
    from tests.suites.e2e.test_backgrounding_unmounting_and_switching_conversations_leave_no_voice_resources_behind import (  # noqa: PLC0415
        _switch_payload,  # pyright: ignore[reportPrivateUsage]
    )

    empty: dict[str, list[object]] = {
        key: [] for key in ("peers", "channels", "tracks", "contexts", "workers", "clones", "generators")
    }
    render = {"id": 50, "kind": "local", "trackIds": [10] * len(render_clones),
              "cloneIds": render_clones, "generatorIds": [None] * len(render_clones),
              "ownerPeerIds": [], "connectTargets": ["worklet"],
              "disconnectCalls": 0}
    worker_source = {"id": 51, "kind": "local", "trackIds": [10], "cloneIds": [22],
                     "renderContextId": 30 if supplied else None,
                     "renderSourceIds": [50] if supplied else []}
    snapshot = {
        **empty,
        "tracks": [{"id": 10, "stopCalls": 0, "readyState": "live"}],
        "clones": [{"id": 22, "stopCalls": 0, "readyState": "live"}],
        "contexts": [{"id": 30, "closeCalls": 0, "readyState": "running",
                      "sources": [render], "worklets": [{"id": 31}]}],
        "workers": [{"id": 40, "terminateCalls": 0, "sources": [worker_source]}],
    }
    return _switch_payload({**empty, "listenerAdds": 0}, snapshot, capture_kind="mstp")["checks"]  # type: ignore[return-value]


def test_switch_gate_accepts_a_render_graph_fed_only_by_the_workers_clone() -> None:
    assert _mstp_switch_checks(render_clones=[22], supplied=True)["one_live_capture_edge"]


def test_switch_gate_rejects_a_render_source_mixing_a_replacement_mic_with_the_clone() -> None:
    assert not _mstp_switch_checks(render_clones=[None, 22], supplied=True)["one_live_capture_edge"]


def test_switch_gate_rejects_a_worker_reading_the_clone_beside_a_separate_render_graph() -> None:
    assert not _mstp_switch_checks(render_clones=[22], supplied=False)["one_live_capture_edge"]


_IDB = r"""
import assert from 'node:assert/strict';
const root = 'file://' + process.cwd() + '/src/therapy/server/static';
const {RecoveryStore} = await import(root + '/capture-v62/recovery-store.js');
const rows = Object.fromEntries(['records', 'revocations', 'checkpoints', 'checkpoint-pcm', 'publications']
  .map(name => [name, []]));
const db = {close() {}, objectStoreNames: {contains: name => name in rows},
  transaction(names, mode) {
    const tx = {objectStore(name) {
      const request = value => {
        const req = {};
        queueMicrotask(() => {req.result = structuredClone(value); req.onsuccess?.();});
        return req;
      };
      const store = {
        getAll: () => request(rows[name]),
        getAllKeys: () => request(rows[name].map(row => row.id)),
        get: id => request(rows[name].find(row => row.id === id)),
        getKey: id => request(rows[name].find(row => row.id === id)?.id),
        put(row) {assert.equal(mode, 'readwrite');
          rows[name] = rows[name].filter(old => old.id !== row.id); rows[name].push(structuredClone(row));},
        index(index) {return {
          getKey: id => request(rows[name].find(row => index === 'originals'
            ? row.ids?.includes(id) : row.id === id)?.id),
          getAll: id => request(rows[name].filter(row => row.id === id)),
        };},
      };
      return store;
    }, abort() {queueMicrotask(() => tx.onabort?.());}};
    setImmediate(() => tx.oncomplete?.());
    return tx;
  },
};
globalThis.indexedDB = {databases: async () => [{name: 'therapy-voice-capture-v62'}],
  open() {const req = {}; queueMicrotask(() => {req.result = db; req.onsuccess();}); return req;}};
const held = new Map();
Object.defineProperty(globalThis.navigator, 'locks', {configurable: true, value: {
  async request(name, options, callback) {
    const mode = options.mode ?? 'exclusive', current = held.get(name);
    if (current && (mode === 'exclusive' || current.mode === 'exclusive')) {
      assert.equal(options.ifAvailable, true, 'waiting for a held lock is not modelled');
      return callback(null);
    }
    held.set(name, {mode, count: (current?.count ?? 0) + 1});
    try {return await callback({name, mode});} finally {if (--held.get(name).count === 0) held.delete(name);}
  },
}});
const retry = async () => {
  const store = new RecoveryStore({open: async () => db, newId: () => 'retry'});
  try {await store.ready; return await store.prepareRetry('original');} finally {store.close();}
};
"""


@pytest.mark.parametrize("scenario", ["missing-ids", "conflicting-digest", "pinned-checkpoint", "valid-draft"])
def test_durable_reader_agrees_with_shipped_retry(scenario: str) -> None:
    reader = _DURABLE_CAPTURE_IDS.replace('import("/', 'import(root + "/')
    _node(_IDB + "const scenario = " + json.dumps(scenario) + "; const read = " + reader + ";" + r"""
const pcm = new Int16Array(8).fill(100), id = 'original', owner = 'owner', session = 'session';
const createdAt = Date.now();
if (scenario === 'pinned-checkpoint') {
  rows.checkpoints.push({id, owner, session, createdAt, granted: true, epoch: 'e', revision: 1,
    rate: 16000, checkpointProofVersion: 1, releaseUs: null, first: 0, end: 8, safe: {first: 0, end: 8}});
  rows['checkpoint-pcm'].push({id, first: 0, pcm});
} else {
  const row = {id, ids: [id], owner, session, createdAt, draftPcmVersion: 1,
    effect: {type: 'draft', disposition: 'unsent-partial', granted: true, rate: 16000, pcm}};
  if (scenario === 'missing-ids') delete row.ids;
  if (scenario === 'conflicting-digest') row.intent = {turnId: 'retry', recoveryId: id,
    owner, session, createdAt, explicit: true, rate: 16000, pcm, digest: 'conflicting-digest'};
  rows.records.push(row);
}
const before = await read();
const first = await retry();
const after = await read();
const second = await retry();
const valid = scenario === 'pinned-checkpoint' || scenario === 'valid-draft';
assert.equal(Boolean(first), valid);
assert.equal(Boolean(second), valid);
assert.deepEqual(before, valid ? ['original'] : [], 'before retry');
assert.deepEqual(after, valid ? ['original'] : [], 'after retry');
if (valid) {assert.equal(second.turnId, first.turnId); assert.equal(second.pcm.length, 8);}
""")


@pytest.mark.parametrize("span", ["raw", "part", "valid"])
def test_malformed_manifest_preserves_pending_like_shipped_session(span: str) -> None:
    _node("const probe = " + json.dumps(V62_CAPTURE_PROBE) + "; const span = " + json.dumps(span) + ";" + r"""
import assert from 'node:assert/strict';
import vm from 'node:vm';
const {CaptureSession} = await import('file://' + process.cwd() + '/src/therapy/server/static/capture-v62/capture-session.js');
class Worker extends EventTarget {
  postMessage() {}
  emit(data) {this.dispatchEvent(new MessageEvent('message', {data}));}
}
globalThis.window = {Worker};
vm.runInThisContext(probe);
const worker = new window.Worker('/capture-v62/mic-capture-worker.js');
const effects = [];
new CaptureSession({worker, route: () => ({}), onEffect: effect => effects.push(effect)});
worker.emit({type: 'effect', effect: {type: 'armed', id: 'a'}});
const effect = {type: 'draft', id: 'a', pcm: {length: 2}};
if (span === 'raw') effect.raw = {first: 0, end: 2};
if (span === 'part') effect.parts = [{first: 0, end: 2}];
worker.emit({type: 'effect-start', id: 'x', effect});
worker.emit({type: 'pcm', id: 'x', part: 0, offset: 0, pcm: new Int16Array([12, 13])});
assert.deepEqual(window.__v62CaptureProbe.ledgerPending(), ['a']);
worker.emit({type: 'effect-end', id: 'x'});
const valid = span === 'valid';
assert.equal(effects.some(effect => effect.type === 'draft'), valid);
assert.equal(effects.some(effect => effect.reason === 'invalid_worker_effect'), !valid);
assert.deepEqual(window.__v62CaptureProbe.ledgerPending(), valid ? [] : ['a']);
assert.equal(window.__v62CaptureProbe.workerErrors.length > 0, !valid);
""")
