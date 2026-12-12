import test from "node:test";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { decodeText, encodeText } from "../../../src/therapy/server/static/capture-v62/stream-wire.js";
import { OrderedDispatch } from "../../../src/therapy/server/static/capture-v62/ordered-dispatch.js";
import { CaptureRuntime } from "../../../src/therapy/server/static/capture-v62/capture-runtime.js";
import { TurnLedger } from "../../../src/therapy/server/static/capture-v62/turn-ledger.js";

const onset = { client_session_epoch_id: "abc-def", onset_mono_ms: 12.375 };

test("voice stream begin carries the capture clock across encoding and decoding", () => {
  const fixture = JSON.parse(readFileSync(new URL("../../fixtures/voice_stream_v2/text.json", import.meta.url)));
  const begin = fixture.valid.find(({name}) => name === "turn_begin_mstp").message;
  assert.deepEqual(decodeText(encodeText({ ...begin, ...onset })), { ...begin, ...onset });
  assert.throws(() => encodeText({ ...begin, onset_mono_ms: 12.375 }), /client_session_epoch_id/);
  assert.throws(() => encodeText({ ...begin, ...onset, onset_mono_ms: -1 }), /onset_mono_ms/);
});

test("recorded capture clock survives release and is sent on the canonical HTTP and fallback starts", async () => {
  const sent = [];
  const posted = [];
  const dispatch = new OrderedDispatch({ post: async (turn) => { posted.push(turn); return false; } });
  const lease = {};
  dispatch.join({ v62: [], legacy: [] });
  dispatch.setPeer({ lease, owner: "page", session: "session",
    channel: { readyState: "open", bufferedAmount: 0, send: (data) => sent.push(JSON.parse(data)) },
  });
  dispatch.allowPosts(lease);
  dispatch.reserve({ id: "recorded", owner: "page", session: "session", onset });
  dispatch.admit("recorded");
  dispatch.released("recorded");
  assert.equal(dispatch.publish({
    id: "recorded", owner: "page", session: "session", digest: "sealed", rate: 16000, pcm: new Int16Array([5]),
  }), true);
  assert.equal(sent[0].type, "audio_turn");
  assert.equal(sent[0].phase, "begin");
  assert.equal(sent[0].onset_mono_ms, onset.onset_mono_ms);
  assert.equal(sent[0].client_session_epoch_id, onset.client_session_epoch_id);
  assert.deepEqual(posted[0].onset, onset);
});

async function withRuntime(bounds, check) {
  const onsets = [];
  const runtime = new CaptureRuntime({
    store: { ready: Promise.resolve(false), storageState: "never-opened", subscribe: () => () => {} },
    legacy: [], route: () => ({ owner: "page", session: "session" }), onEffect: () => {},
    captureOnset: clockUs => { onsets.push(clockUs); },
  });
  class Worker extends EventTarget {
    postMessage() {}
    terminate() {}
  }
  const graph = runtime.graph({
    worker: new Worker(), admit: () => true, requestFrame: () => {}, createProcessor: () => null,
    acquireClock: () => ({ promise: bounds ? Promise.resolve(bounds) : new Promise(() => {}), release: () => {} }),
  });
  const track = { readyState: "live", clone: () => ({ readyState: "live", stop: () => {} }) };
  try {
    const source = graph.attach({ getAudioTracks: () => [track] });
    await runtime.ready;
    check({ graph, onsets, source });
  } finally {
    runtime.close();
  }
}

test("manual dock onset reaches the receipt clock unchanged", async () => {
  await withRuntime(null, ({ graph, onsets }) => {
    graph.input({ type: "arm", id: "manual", mode: "manual", pressUs: 123_456, deliveredUs: 124_000 });
    assert.deepEqual(onsets, [123_456]);
  });
});

test("a calibrated hands-free onset uses the lower bound, including exactly 250 ms of uncertainty", async () => {
  await withRuntime({ lowerUs: 1_000_000, upperUs: 1_250_000 }, ({ graph, onsets, source }) => {
    graph.input({ type: "arm", id: "auto", mode: "auto", source, nativeUs: 155_000, deliveredUs: 1_500_000 });
    assert.deepEqual(onsets, [1_155_000]);
  });
});

test("uncalibrated, overly wide, and retired-source onsets reach the receipt clock without a timestamp", async () => {
  await withRuntime(null, ({ graph, onsets, source }) => {
    graph.input({ type: "arm", id: "unproved", mode: "auto", source, nativeUs: 55_000, deliveredUs: 2_000_000 });
    assert.deepEqual(onsets, [undefined]);
  });
  await withRuntime({ lowerUs: 1_000_000, upperUs: 1_250_001 }, ({ graph, onsets, source }) => {
    graph.input({ type: "arm", id: "wide", mode: "auto", source, nativeUs: 55_000, deliveredUs: 2_000_000 });
    assert.deepEqual(onsets, [undefined]);
  });
  await withRuntime({ lowerUs: 1_000_000, upperUs: 1_100_000 }, ({ graph, onsets, source }) => {
    graph.detach();
    graph.input({ type: "arm", id: "stale", mode: "auto", source, nativeUs: 55_000, deliveredUs: 2_000_000 });
    assert.deepEqual(onsets, [undefined]);
  });
});

test("native-marked hands-free evidence uses the raw microphone sample instead of its delayed render frame", () => {
  const ledger = new TurnLedger();
  const source = 1, frameEpoch = "render", sourceEpoch = "mic";
  ledger.accept({ type: "attach", source, epoch: "reader", atUs: 1_000_000, timeKind: "render",
    rate: 16_000, nativeFrames: true, relayTimeOriginUs: 1_000_000, frameEpoch, sourceEpoch });
  ledger.accept({ type: "native-raw-span", source, first: 0, end: 160, timestampUs: 100_000,
    clockEndUs: 110_000, rate: 16_000, losses: [], timestampRealm: "ticks", readAtUs: 1_110_000,
    observedUs: 1_110_000, ordinal: 1, clockEpoch: 0 });
  ledger.accept({ type: "read", source, rate: 16_000, pcm: new Int16Array(160), frameEpoch, sourceEpoch,
    frameBlocks: [{ firstFrame: 15_200, length: 160, present: true, relayFirst: 0 }] });
  assert.equal(ledger.nativeOnsetBounds(source, 80), undefined);
  ledger.accept({ type: "native-relay-clock", source, lowerUs: 999_000, upperUs: 1_001_000 });
  assert.deepEqual(ledger.nativeOnsetBounds(source, 80), {
    sourceEpoch, frameEpoch, lowerUs: 1_104_000, upperUs: 1_110_000,
  });
  ledger.accept({ type: "native-relay-clock-failed", source });
  assert.equal(ledger.nativeOnsetBounds(source, 80), undefined);
});
