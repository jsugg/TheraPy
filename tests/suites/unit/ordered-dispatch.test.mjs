import assert from "node:assert/strict";
import {createHash} from "node:crypto";
import {readFileSync} from "node:fs";
import test from "node:test";
import {setImmediate as tick} from "node:timers/promises";
import {runInNewContext} from "node:vm";

import {OrderedDispatch} from "../../../src/therapy/server/static/capture-v62/ordered-dispatch.js";
import {VoiceOutbox} from "../../../src/therapy/server/static/capture-v62/voice-outbox.js";

const app = readFileSync(new URL("../../../src/therapy/server/static/capture-v62/app.js", import.meta.url), "utf8");
const uploadFunctions = app.match(/^(?:async )?function (?:postKeptRecording|postReleasedTurn|uploadVoiceTurn)\([\s\S]*?^\}/gm);
const route = {owner: "page", session: "session"};

function appUploads(requests) {
  // Run the shipped upload functions with just the page and network dependencies they use.
  return runInNewContext(`${uploadFunctions.join("\n")}\n({postKeptRecording, postReleasedTurn});`, {
    navigator: {onLine: true},
    voiceAccountId: () => null,
    URLSearchParams,
    inFlightVoiceUploads: new Set(),
    fetch: async (url, {method}) => {
      requests.push({url: new URL(url, "https://therapy.test"), method});
      return {ok: true};
    },
  });
}

function peer(lease) {
  const sent = [];
  return {lease, ...route, sent, channel: {readyState: "open", send: text => sent.push(JSON.parse(text))}};
}

function intent(captureMode) {
  return {id: "turn", ...route, digest: "sealed", rate: 16000, pcm: new Int16Array([1, 2, 3]),
    ...(captureMode === undefined ? {} : {captureMode})};
}

for (const [label, reservedMode, intentMode, expected] of [
  ["hands-free", "hands_free", "manual", "hands_free"],
  ["manual", undefined, "manual", "manual"],
  ["legacy", undefined, undefined, undefined],
  ["invalid mode", undefined, "other", undefined],
]) {
  test(`${label} live release sends the expected capture_mode on its voice POST`, () => {
    const requests = [];
    const callbacks = [];
    const {postReleasedTurn} = appUploads(requests);
    const dispatch = new OrderedDispatch({post: turn => {
      callbacks.push(turn);
      return postReleasedTurn(turn);
    }});
    dispatch.join({v62: [], legacy: []});
    dispatch.setPeer(peer("live"));
    dispatch.allowPosts("live");
    assert.equal(dispatch.reserve({id: "turn", ...route, captureMode: reservedMode}), true);
    dispatch.released("turn");
    assert.equal(dispatch.publish(intent(intentMode)), true);

    assert.equal(callbacks.length, 1);
    assert.equal(requests.length, 1);
    const [{url, method}] = requests;
    assert.equal(method, "POST");
    assert.equal(url.pathname, "/api/sessions/session/voice-turns/turn");
    assert.equal(url.searchParams.get("existing"), "1");
    assert.equal(callbacks[0].captureMode, expected);
    assert.equal(Object.hasOwn(callbacks[0], "captureMode"), expected !== undefined);
    assert.equal(url.searchParams.get("capture_mode"), expected ?? null);
  });
}

for (const captureMode of ["hands_free", "manual", undefined]) {
  const label = captureMode ?? "legacy";
  test(`${label} restored intent keeps its capture mode on channel replay after reconnect`, () => {
    const dispatch = new OrderedDispatch();
    const first = peer("first");
    dispatch.setPeer(first);
    assert.equal(dispatch.join({v62: [{...intent(captureMode), ordinal: 1, attempted: true}], legacy: []}), true);
    const replacement = peer("replacement");
    dispatch.setPeer(replacement);
    dispatch.allowPosts(replacement.lease);

    for (const {sent} of [first, replacement]) {
      assert.deepEqual(sent.map(frame => frame.phase), ["begin", "chunk", "end"]);
      assert.equal(sent[0].capture_mode, captureMode);
      assert.equal(Object.hasOwn(sent[0], "capture_mode"), captureMode !== undefined);
    }
  });

  test(`${label} recovered publication keeps its capture mode on the outbox POST`, async () => {
    const requests = [];
    const settled = [];
    const {postKeptRecording} = appUploads(requests);
    const publication = {...intent(captureMode), settle: outcome => settled.push(outcome)};
    const outbox = new VoiceOutbox({
      store: {items: () => [], subscribe: () => () => {}},
      route: () => route,
      publications: async () => [publication],
      post: postKeptRecording,
    });
    try {
      await tick();
      assert.deepEqual(settled, ["accepted"]);
      assert.equal(requests.length, 1);
      assert.equal(requests[0].url.searchParams.get("capture_mode"), captureMode ?? null);
    } finally {
      outbox.close();
    }
  });
}

const streamRoute = {...route, session: "a".repeat(32)};
const streamCaps = ["voice_stream_v2", "voice_stream_v2_meta"];
const streamCapture = {
  kind: "worklet",
  settings: {echoCancellation: null, noiseSuppression: null, autoGainControl: null, sampleRate: 48000, channelCount: 1},
  browser: {family: "safari-ios", version: "18.1"},
  resampler: {id: "capture-v61-sinc16", version: "1"},
  build: "therapy-shell-test",
};

async function streaming({stored = true, postAccepted = false} = {}) {
  const {VoiceStreamTransport} = await import("../../../src/therapy/server/static/capture-v62/voice-stream-transport.js");
  const {pcmDigest} = await import("../../../src/therapy/server/static/capture-v62/capture-pcm.js");
  const sent = [];
  const postCalls = [];
  const states = [];
  const socket = {readyState: 1, send: x => sent.push(typeof x === "string" ? JSON.parse(x) : x), close() {}};
  const stream = new VoiceStreamTransport({url: "ws://example.test/api/voice/stream", createSocket: () => socket,
    sha256: samples => createHash("sha256").update(Buffer.from(samples.buffer, samples.byteOffset, samples.byteLength)).digest("hex"),
  });
  const dispatch = new OrderedDispatch({stream, onState: state => states.push(state), post: turn => {
    postCalls.push(turn);
    return postAccepted;
  }});
  const dc = {...peer("stream-peer"), ...streamRoute};
  dispatch.join({v62: [], legacy: []});
  dispatch.setPeer(dc);
  dispatch.allowPosts(dc.lease);
  dispatch.allowStream(dc.lease, streamCaps, stored);
  socket.onopen();
  const say = msg => socket.onmessage({data: JSON.stringify(msg)});
  say({type: "hello", version: 1, capabilities: streamCaps});
  const pcm = Int16Array.from({length: 3300}, (_, i) => i - 1400);
  const staged = {...streamRoute, id: "turn", rate: 16000, pcm, digest: await pcmDigest(pcm), captureMode: "hands_free"};
  dispatch.reserve(staged);
  const active = dispatch.provisional(staged.id, streamCapture);
  const release = async () => {
    dispatch.released(staged.id);
    assert.equal(dispatch.publish(staged, {capture: streamCapture}), true);
    await tick();
  };
  return {dispatch, dc, sent, say, staged, active, release, postCalls, states, stop: () => dispatch.stopPosting()};
}

test("WS audio leaves the DataChannel opening until durable acceptance, then ends posted", async () => {
  const h = await streaming();
  try {
    assert.equal(h.active, true);
    h.say({type: "turn_progress", turn_id: h.staged.id, acked_samples: 0});
    h.dispatch.streamPcm(h.staged.id, h.staged.pcm.subarray(0, 1600));
    assert.deepEqual(h.sent.map(x => x.type ?? "pcm"), ["hello", "turn_begin", "pcm"]);
    assert.equal(h.states.some(x => x.type === "attempted"), false);
    await h.release();
    assert.equal(h.sent.at(-1).sha256, h.staged.digest);
    assert.deepEqual(h.dc.sent.map(x => x.phase), ["begin"]);
    assert.deepEqual(h.postCalls, []);
    h.say({type: "audio_turn_ack", turn_id: h.staged.id, status: "accepted",
      acceptance: "durable_audio", session_id: streamRoute.session});
    assert.deepEqual(h.dc.sent.map(x => x.phase), ["begin", "end"]);
    assert.equal(h.dc.sent.at(-1).posted, true);
    assert.equal(h.states.at(-1).type, "accepted");
  } finally { h.stop(); }
});

test("Turn 1 on an unstored conversation follows existing POST 404 then DataChannel", async () => {
  const h = await streaming({stored: false});
  try {
    assert.equal(h.active, false);
    await h.release();
    assert.deepEqual(h.sent.map(x => x.type), ["hello"]);
    assert.equal(h.postCalls[0].id, h.staged.id);
    assert.deepEqual(h.dc.sent.map(x => x.phase), ["begin", "chunk", "end"]);
  } finally { h.stop(); }
});

test("session_not_stored on a racing release follows the same-turn POST/DataChannel fallback", async () => {
  const h = await streaming();
  try {
    h.say({type: "turn_progress", turn_id: h.staged.id, acked_samples: 0});
    await h.release();
    h.say({type: "audio_turn_ack", turn_id: h.staged.id, status: "rejected", reason: "session_not_stored"});
    await tick();
    assert.deepEqual(h.postCalls.map(x => x.id), ["turn"]);
    assert.deepEqual(h.postCalls[0].pcm, h.staged.pcm);
    assert.deepEqual(h.dc.sent.map(x => x.phase), ["begin", "chunk", "end"]);
    assert.equal(h.dc.sent.at(-1).posted, undefined);
  } finally { h.stop(); }
});

for (const reason of ["conversation_deleted", "account_mismatch", "stale"]) {
  test(`terminal ${reason} closes the opening without POST or DataChannel PCM`, async () => {
    const h = await streaming();
    try {
      if (reason === "account_mismatch") {
        h.say({type: "turn_progress", turn_id: h.staged.id, acked_samples: 0, refused: reason});
      } else {
        h.say({type: "turn_progress", turn_id: h.staged.id, acked_samples: 0});
      }
      await h.release();
      if (reason !== "account_mismatch") {
        h.say({type: "audio_turn_ack", turn_id: h.staged.id, status: "rejected", reason});
      }
      assert.equal(h.postCalls.length, 0);
      assert.deepEqual(h.dc.sent.map(x => x.phase), ["begin", "end"]);
      assert.equal(h.dc.sent.at(-1).posted, undefined);
      assert.equal(h.states.at(-1).type, "rejected");
      assert.equal(h.states.at(-1).reason, reason);
    } finally { h.stop(); }
  });
}

test("CaptureRuntime sends the proved cut only after durable staging at the current input revision", async () => {
  const {CaptureRuntime} = await import("../../../src/therapy/server/static/capture-v62/capture-runtime.js");
  const {VoiceStreamTransport} = await import("../../../src/therapy/server/static/capture-v62/voice-stream-transport.js");
  const digest = samples => createHash("sha256").update(Buffer.from(samples.buffer, samples.byteOffset, samples.byteLength)).digest("hex");
  const pcm = new Int16Array(1700).fill(42);
  const sent = [];
  const posts = [];
  const socket = {readyState: 1, close() {}, send: data => sent.push(typeof data === "string" ? JSON.parse(data) : data)};
  const transport = new VoiceStreamTransport({url: "ws://example.test/api/voice/stream", createSocket: () => socket, sha256: digest});
  let finishStage;
  const store = {ready: Promise.resolve(true), storageState: "open", subscribe: () => () => {},
    publications: async () => [], markPublicationAttempted: async () => true, markRecoveryEnd() {},
    stagePublication: candidate => new Promise(resolve => {
      finishStage = () => resolve({...candidate, digest: digest(candidate.pcm)});
    }),
  };
  const runtime = new CaptureRuntime({store, legacy: [], route: () => streamRoute, stream: transport, onEffect() {}});
  const worker = new EventTarget();
  worker.postMessage = input => posts.push(input);
  worker.terminate = () => {};
  const fromWorker = data => worker.dispatchEvent(new MessageEvent("message", {data}));
  const graph = runtime.graph({worker, admit: () => true, streamCapture: () => streamCapture,
    timers: {start: () => 0, clear() {}}, requestFrame() {}});
  try {
    assert.equal(await runtime.ready, true);
    const dc = {...peer("runtime"), ...streamRoute};
    runtime.setPeer(dc);
    runtime.allowStream(dc.lease, streamCaps, true);
    socket.onopen();
    const say = msg => socket.onmessage({data: JSON.stringify(msg)});
    say({type: "hello", version: 1, capabilities: streamCaps});
    graph.input({type: "arm", id: "turn", mode: "manual", pressUs: 0, deliveredUs: 0});
    graph.input({type: "promote", id: "turn", mode: "hold"});
    await tick();
    assert.ok(posts.some(input => input.type === "stream-capture" && input.enabled));
    say({type: "turn_progress", turn_id: "turn", acked_samples: 0});
    fromWorker({type: "stream-pcm", effect: {id: "turn", source: 1, rate: 16000, first: 0, pcm: pcm.subarray(0, 1600)}});
    assert.deepEqual(sent.map(x => x.type ?? "pcm"), ["hello", "turn_begin", "pcm"]);
    graph.input({type: "release", id: "turn", atUs: 100000});
    const proposal = {type: "publication", id: "turn", ...streamRoute, source: 1,
      first: 0, pcm, nativeRate: 16000, rate: 16000, revision: posts.at(-1).revision};
    fromWorker({type: "effect", effect: proposal});
    assert.equal(typeof finishStage, "function");
    await tick();
    assert.equal(sent.some(x => x.type === "turn_end"), false);
    assert.equal(posts.some(x => x.type === "published"), false);

    // Another revision arrives while staging. The old stored bytes cannot publish.
    graph.input({type: "bind-session", ...streamRoute});
    finishStage();
    await tick();
    assert.equal(sent.some(x => x.type === "turn_end"), false);
    assert.equal(posts.some(x => x.type === "published"), false);

    fromWorker({type: "effect", effect: {...proposal, revision: posts.at(-1).revision}});
    finishStage();
    await tick();
    assert.equal(sent.at(-1).sha256, digest(pcm));
    assert.ok(posts.some(x => x.type === "published"));
  } finally { runtime.close(); }
});

test("stopPosting moves a released WS turn to its original DataChannel opening without an HTTP request", async () => {
  const h = await streaming();
  h.say({type: "turn_progress", turn_id: h.staged.id, acked_samples: 0});
  await h.release();
  h.stop();
  assert.deepEqual(h.postCalls, []);
  assert.deepEqual(h.dc.sent.map(x => x.phase), ["begin", "chunk", "end"]);
  assert.equal(h.dc.sent.at(-1).posted, undefined);
});

test("a POST fallback closes posted only after the existing route accepts", async () => {
  const h = await streaming({postAccepted: true});
  try {
    await h.release();
    h.say({type: "turn_progress", turn_id: h.staged.id, acked_samples: 0, refused: "warming"});
    assert.deepEqual(h.dc.sent.map(x => x.phase), ["begin"]);
    await tick();
    assert.deepEqual(h.dc.sent.map(x => x.phase), ["begin", "end"]);
    assert.equal(h.dc.sent.at(-1).posted, true);
    assert.equal(h.postCalls.length, 1);
  } finally { h.stop(); }
});
