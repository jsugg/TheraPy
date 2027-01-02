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
      assert.equal(sent[0].live, false);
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

async function streaming({stored = true, firstTurn = false, mode = "hands_free", postAccepted = false, pauseCheck = false} = {}) {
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
  dispatch.allowStream(dc.lease, firstTurn ? [...streamCaps, "voice_stream_v2_first_turn"] : streamCaps, stored);
  socket.onopen();
  const say = msg => socket.onmessage({data: JSON.stringify(msg)});
  say({type: "hello", version: 1, capabilities: pauseCheck ? [...streamCaps, "voice_stream_v2_pause_check"] : streamCaps});
  const pcm = Int16Array.from({length: 3300}, (_, i) => i - 1400);
  const staged = {...streamRoute, id: "turn", rate: 16000, pcm, digest: await pcmDigest(pcm), captureMode: mode};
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

for (const mode of ["hands_free", "manual"]) {
  test(`first ${mode} turn streams before release and waits for durable acceptance`, async () => {
    const h = await streaming({stored: false, firstTurn: true, mode});
    try {
      assert.equal(h.active, true);
      const begin = h.sent[1];
      assert.equal(begin.live, true);
      assert.equal(begin.existing, true);
      assert.equal(begin.capture_mode, mode);
      h.say({type: "turn_progress", turn_id: h.staged.id, acked_samples: 0});
      assert.equal(h.dispatch.streamPcm(h.staged.id, h.staged.pcm.subarray(0, 1600)), true);
      assert.deepEqual(h.sent.map(x => x.type ?? "pcm"), ["hello", "turn_begin", "pcm"]);
      await h.release();
      assert.equal(h.sent.at(-1).sha256, h.staged.digest);
      assert.deepEqual(h.dc.sent.map(x => x.phase), ["begin"]);
      h.say({type: "audio_turn_ack", turn_id: h.staged.id, status: "accepted",
        acceptance: "durable_audio", session_id: streamRoute.session});
      assert.deepEqual(h.dc.sent.map(x => x.phase), ["begin", "end"]);
      assert.equal(h.dc.sent.at(-1).posted, true);
      assert.deepEqual(h.postCalls, []);
      assert.equal(h.states.at(-1).type, "accepted");
    } finally { h.stop(); }
  });
}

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

test("hang-up names a released unacknowledged WS turn immediately and delays completed-end until publish finishes", async () => {
  const {VoiceStreamTransport} = await import("../../../src/therapy/server/static/capture-v62/voice-stream-transport.js");
  let resolveDigest;
  const sent = [];
  const socket = {readyState: 1, close() {}, send: data => sent.push(typeof data === "string" ? JSON.parse(data) : data)};
  const transport = new VoiceStreamTransport({
    url: "ws://example.test/api/voice/stream",
    createSocket: () => socket,
    sha256: () => new Promise(resolve => { resolveDigest = resolve; }),
  });
  const states = [];
  const dc = {...peer("hangup"), ...streamRoute};
  const dispatch = new OrderedDispatch({stream: transport, onState: state => states.push(state)});
  dispatch.join({v62: [], legacy: []});
  dispatch.setPeer(dc);
  dispatch.allowStream(dc.lease, streamCaps, true);
  socket.onopen();
  const say = msg => socket.onmessage({data: JSON.stringify(msg)});
  say({type: "hello", version: 1, capabilities: streamCaps});
  const pcm = new Int16Array(1800).fill(5);
  const digest = createHash("sha256").update(Buffer.from(pcm.buffer)).digest("hex");
  const staged = {id: "turn-hangup", ...streamRoute, digest, rate: 16000, pcm, captureMode: "hands_free"};
  dispatch.reserve({id: staged.id, ...streamRoute, captureMode: "hands_free", live: true});
  assert.equal(dispatch.provisional(staged.id, streamCapture, () => {}), true);
  try {
    // Admission is delayed (no turn_progress yet) and sha256 is pending.
    dispatch.released(staged.id);
    assert.equal(dispatch.publish(staged, {capture: streamCapture}), true);
    assert.deepEqual(dispatch.pendingEndIds(dc.lease), [staged.id],
      "disconnect must name the released WS turn before admission or ACK");
    assert.equal(states.some(s => s.type === "completed-end"), false,
      "completed-end must not fire before async WS publish finishes");
    resolveDigest(digest);
    await tick();
    assert.equal(states.some(s => s.type === "completed-end" && s.id === staged.id), true);
    assert.deepEqual(dispatch.pendingEndIds(dc.lease), [staged.id]);
    say({type: "turn_progress", turn_id: staged.id, acked_samples: 0});
    assert.equal(sent.at(-1).type, "turn_end");
    assert.deepEqual(dispatch.pendingEndIds(dc.lease), [staged.id]);
    say({type: "audio_turn_ack", turn_id: staged.id, status: "accepted", acceptance: "durable_audio", session_id: streamRoute.session});
    assert.deepEqual(dispatch.pendingEndIds(dc.lease), []);
  } finally { dispatch.stopPosting(); }
});

test("typed messages wait behind in-flight WS voice uploads and across HTTP POST fallback", async () => {
  // Verify the shipped app.js upload barrier registers WS publications and stays held through fallback.
  assert.match(app, /registerInFlightStreamUpload|stream-publishing/);
  const barrierFn = app.match(
    /function (?:matchingInFlightVoiceUploads|registerInFlightStreamUpload|resolveInFlightStreamUpload)\([\s\S]*?^\}/gm,
  );
  assert.ok(barrierFn && barrierFn.length >= 3, "expected WS upload barrier helpers in app.js");
  const env = runInNewContext(
    `const inFlightVoiceUploads = new Set(); const inFlightStreamUploads = new Map();
     let openSessionId = ${JSON.stringify(streamRoute.session)};
     let conversationOwnershipToken = ${JSON.stringify(streamRoute.owner)};
     ${barrierFn.join("\n")}
     ({inFlightVoiceUploads, matchingInFlightVoiceUploads, registerInFlightStreamUpload, resolveInFlightStreamUpload,
       setOpen: s => { openSessionId = s; }});`,
    {},
  );
  const h = await streaming({postAccepted: true});
  try {
    h.say({type: "turn_progress", turn_id: h.staged.id, acked_samples: 0});
    assert.equal(h.dispatch.publish(h.staged, {capture: streamCapture}), true);
    const startEvent = h.states.find(s => s.type === "stream-publishing");
    assert.ok(startEvent, "OrderedDispatch must emit stream-publishing synchronously on publish");
    env.registerInFlightStreamUpload(startEvent.id, startEvent.session, startEvent.owner);
    const waiting = env.matchingInFlightVoiceUploads();
    assert.equal(waiting.length, 1);
    let barrierCleared = false;
    void Promise.allSettled(waiting).then(() => { barrierCleared = true; });
    await tick();
    assert.equal(barrierCleared, false, "typed message must wait while WS upload is unacknowledged");
    // Switch to another session: barrier must NOT block the other session.
    env.setOpen("c".repeat(32));
    assert.equal(env.matchingInFlightVoiceUploads().length, 0);
    env.setOpen(streamRoute.session);
    assert.equal(env.matchingInFlightVoiceUploads().length, 1);
    // WS durable ACK releases the barrier.
    h.say({type: "audio_turn_ack", turn_id: h.staged.id, status: "accepted",
      acceptance: "durable_audio", session_id: streamRoute.session});
    env.resolveInFlightStreamUpload(h.staged.id);
    await tick();
    assert.equal(barrierCleared, true);
    assert.equal(env.matchingInFlightVoiceUploads().length, 0);
  } finally { h.stop(); }

  // Now verify the barrier stays held across WS -> delayed HTTP POST fallback until acceptance.
  let finishPost;
  const fallbackStates = [];
  const {VoiceStreamTransport} = await import("../../../src/therapy/server/static/capture-v62/voice-stream-transport.js");
  const fbSocket = {readyState: 1, close() {}, send() {}};
  const fbTransport = new VoiceStreamTransport({
    url: "ws://example.test/api/voice/stream",
    createSocket: () => fbSocket,
    sha256: s => createHash("sha256").update(Buffer.from(s.buffer, s.byteOffset, s.byteLength)).digest("hex"),
  });
  const fbDc = {...peer("fb-barrier"), ...streamRoute};
  const fbDispatch = new OrderedDispatch({
    stream: fbTransport,
    post: () => new Promise(resolve => { finishPost = resolve; }),
    onState: state => {
      fallbackStates.push(state);
      if (state.type === "stream-publishing") env.registerInFlightStreamUpload(state.id, state.session, state.owner);
      if (["accepted", "rejected", "omitted", "publication-failed", "publication-manual", "stream-upload-ended"].includes(state.type)
        || (state.type === "completed-end" && !state.stream && !state.posted)) {
        env.resolveInFlightStreamUpload(state.id);
      }
    },
  });
  fbDispatch.join({v62: [], legacy: []});
  fbDispatch.setPeer(fbDc);
  fbDispatch.allowPosts(fbDc.lease);
  fbDispatch.allowStream(fbDc.lease, streamCaps, true);
  fbSocket.onopen();
  const fbSay = msg => fbSocket.onmessage({data: JSON.stringify(msg)});
  fbSay({type: "hello", version: 1, capabilities: streamCaps});
  const fbPcm = new Int16Array(1600).fill(3);
  const fbDigest = createHash("sha256").update(Buffer.from(fbPcm.buffer)).digest("hex");
  const fbTurn = {id: "turn-fb", ...streamRoute, digest: fbDigest, rate: 16000, pcm: fbPcm, captureMode: "manual"};
  fbDispatch.reserve({id: fbTurn.id, ...streamRoute, captureMode: "manual", live: true});
  assert.equal(fbDispatch.provisional(fbTurn.id, streamCapture, () => {}), true);
  try {
    fbDispatch.released(fbTurn.id);
    assert.equal(fbDispatch.publish(fbTurn, {capture: streamCapture}), true);
    const fbWaiting = env.matchingInFlightVoiceUploads();
    assert.equal(fbWaiting.length, 1);
    let fbCleared = false;
    void Promise.allSettled(fbWaiting).then(() => { fbCleared = true; });
    fbSay({type: "turn_progress", turn_id: fbTurn.id, acked_samples: 0, refused: "warming"});
    await tick();
    assert.equal(typeof finishPost, "function", "expected fallback HTTP POST to start");
    assert.equal(fbCleared, false, "barrier must remain held while fallback HTTP POST is in flight");
    finishPost(true);
    await tick();
    assert.equal(fbCleared, true, "barrier must release once fallback HTTP POST settles");
    assert.equal(env.matchingInFlightVoiceUploads().length, 0);
  } finally { fbDispatch.stopPosting(); }

  // Also verify disconnect (setPeer(null)) during a WS -> HTTP POST fallback releases the barrier immediately.
  let finishDiscPost;
  const discSocket = {readyState: 1, close() {}, send() {}};
  const discTransport = new VoiceStreamTransport({
    url: "ws://example.test/api/voice/stream",
    createSocket: () => discSocket,
    sha256: s => createHash("sha256").update(Buffer.from(s.buffer, s.byteOffset, s.byteLength)).digest("hex"),
  });
  const discDc = {...peer("disc-barrier"), ...streamRoute};
  const discDispatch = new OrderedDispatch({
    stream: discTransport,
    post: () => new Promise(resolve => { finishDiscPost = resolve; }),
    onState: state => {
      if (state.type === "stream-publishing") env.registerInFlightStreamUpload(state.id, state.session, state.owner);
      if (["accepted", "rejected", "omitted", "publication-failed", "publication-manual", "stream-upload-ended"].includes(state.type)
        || (state.type === "completed-end" && !state.stream && !state.posted)) {
        env.resolveInFlightStreamUpload(state.id);
      }
    },
  });
  discDispatch.join({v62: [], legacy: []});
  discDispatch.setPeer(discDc);
  discDispatch.allowPosts(discDc.lease);
  discDispatch.allowStream(discDc.lease, streamCaps, true);
  discSocket.onopen();
  const discSay = msg => discSocket.onmessage({data: JSON.stringify(msg)});
  discSay({type: "hello", version: 1, capabilities: streamCaps});
  const discTurn = {id: "turn-disc-fb", ...streamRoute, digest: fbDigest, rate: 16000, pcm: fbPcm, captureMode: "manual"};
  discDispatch.reserve({id: discTurn.id, ...streamRoute, captureMode: "manual", live: true});
  assert.equal(discDispatch.provisional(discTurn.id, streamCapture, () => {}), true);
  try {
    discDispatch.released(discTurn.id);
    assert.equal(discDispatch.publish(discTurn, {capture: streamCapture}), true);
    const discWaiting = env.matchingInFlightVoiceUploads();
    assert.equal(discWaiting.length, 1);
    let discCleared = false;
    void Promise.allSettled(discWaiting).then(() => { discCleared = true; });
    discSay({type: "turn_progress", turn_id: discTurn.id, acked_samples: 0, refused: "warming"});
    await tick();
    assert.equal(typeof finishDiscPost, "function", "expected fallback HTTP POST to start before disconnect");
    assert.equal(discCleared, false);
    discDispatch.setPeer(null);
    await tick();
    assert.equal(discCleared, true, "disconnect during WS -> HTTP POST fallback must release the upload barrier");
    assert.equal(env.matchingInFlightVoiceUploads().length, 0);
    finishDiscPost(false);
    await tick();
  } finally { discDispatch.stopPosting(); }
});

test("locked early WS rejection releases awaiting-empty DataChannel slot on rejected/locked for the next turn", async () => {
  const h = await streaming();
  try {
    h.say({type: "turn_progress", turn_id: h.staged.id, acked_samples: 0, refused: "locked"});
    assert.deepEqual(h.dc.sent.map(x => x.phase), ["begin", "end"]);
    // Server answers the empty DataChannel close with rejected/locked (not rejected/empty).
    assert.equal(
      h.dispatch.ack({type: "audio_turn_ack", turn_id: h.staged.id, status: "rejected", reason: "locked"}, h.dc.lease),
      true,
    );
    // Settle the rejected first turn on publish, then publish a second turn on the same DataChannel lease.
    await h.release();
    assert.equal(h.states.at(-1).type, "rejected");
    const secondPcm = new Int16Array(1600).fill(9);
    const secondDigest = createHash("sha256").update(Buffer.from(secondPcm.buffer)).digest("hex");
    const second = {id: "turn-2", ...streamRoute, digest: secondDigest, rate: 16000, pcm: secondPcm, captureMode: "manual"};
    assert.equal(h.dispatch.reserve({id: second.id, ...streamRoute, captureMode: "manual", live: true}), true);
    assert.equal(h.dc.sent.some(x => x.turn_id === second.id && x.phase === "begin"), true,
      "subsequent recording must open on the same DataChannel lease after rejected/locked closure");
  } finally { h.stop(); }
});

test("pause checks use only the active provisional turn's streamed range", async () => {
  const h = await streaming({pauseCheck: true});
  const {id, pcm} = h.staged;
  const span = {firstSample: 100, endSample: 1600};
  try {
    assert.equal(h.dispatch.pauseCheck(id, 1, span), null);
    h.say({type: "turn_progress", turn_id: id, acked_samples: 0});
    assert.equal(h.dispatch.streamPcm(id, pcm, {source: 1, first: 4800, rate: 48000}), true);
    const pending = h.dispatch.pauseCheck(id, 2, span);
    assert.deepEqual(h.sent.at(-1), {type: "turn_pause_check", turn_id: id, check_id: 2,
      first_sample: 100, end_sample: 1600});
    h.say({type: "turn_pause_result", turn_id: id, check_id: 2, status: "ok", decision: "extend", probability: 0.25});
    assert.deepEqual(await pending, {decision: "extend", probability: 0.25, provenance: "model"});
    h.dispatch.cancelProvisional(id);
    assert.equal(h.dispatch.pauseCheck(id, 3, span), null);
  } finally {
    h.stop();
  }
});

test("a manual hold delayed by another upload is live only on its original peer", () => {
  for (const reconnect of [false, true]) {
    const dispatch = new OrderedDispatch();
    const first = peer("first");
    dispatch.join({v62: [], legacy: []});
    dispatch.setPeer(first);
    first.channel.bufferedAmount = 5 * 1024 * 1024;
    dispatch.reserve({id: "turn", ...route, live: false});
    dispatch.admit("turn", "manual");
    dispatch.released("turn");
    const current = reconnect ? peer("second") : first;
    if (reconnect) dispatch.setPeer(current);
    first.channel.bufferedAmount = 0;
    assert.equal(dispatch.publish(intent("manual")), true);
    const begin = current.sent.find(m => m.turn_id === "turn" && m.phase === "begin");
    assert.equal(begin.live, !reconnect);
    const retry = peer("retry");
    dispatch.setPeer(retry);
    assert.equal(retry.sent[0].live, false);
  }
});

test("a manual release before late admission cannot interrupt a replacement peer", () => {
  const dispatch = new OrderedDispatch();
  dispatch.join({v62: [], legacy: []});
  dispatch.setPeer(peer("first"));
  dispatch.reserve({id: "turn", ...route, live: false});
  dispatch.setPeer(null);
  dispatch.released("turn");
  const next = peer("second");
  dispatch.setPeer(next);
  dispatch.admit("turn", "manual");
  assert.equal(dispatch.publish(intent("manual")), true);
  assert.equal(next.sent.find(m => m.phase === "begin").live, false);
});

test("a manual hold replayed on a replacement peer while still held stays live", () => {
  const dispatch = new OrderedDispatch();
  const first = peer("first");
  dispatch.join({v62: [], legacy: []});
  dispatch.setPeer(first);
  dispatch.reserve({id: "turn", ...route, captureMode: "manual", live: true});
  dispatch.admit("turn", "manual");
  assert.equal(first.sent.find(m => m.phase === "begin")?.live, true);
  const second = peer("second");
  dispatch.setPeer(second);
  assert.equal(second.sent.find(m => m.phase === "begin")?.live, true);
});

test("turn checks back off after two failures, ignore aborts and admit one recovery trial", async t => {
  const {CaptureRuntime} = await import("../../../src/therapy/server/static/capture-v62/capture-runtime.js");
  let now = 0;
  t.mock.method(performance, "now", () => now);
  let attempts = 0;
  let answer = () => ({provenance: "error"});
  const runtime = new CaptureRuntime({
    store: {storageState: "never-opened", subscribe: () => () => {}}, legacy: [], route: () => route,
    checkTurn: () => { attempts++; return answer(); }, onEffect() {},
  });
  t.after(() => runtime.close());
  const results = [];
  const worker = new EventTarget();
  worker.postMessage = event => { if (event.type === "turn-check-result") results.push(event.provenance); };
  worker.terminate = () => {};
  runtime.graph({worker, timers: {start: () => 0, clear() {}}, requestFrame() {}});
  assert.ok(await runtime.ready);
  const emit = effect => worker.dispatchEvent(new MessageEvent("message", {data: {type: "effect", effect}}));
  let checkId = 0;
  const probe = async () => {
    emit({type: "turn-check", id: "turn", checkId: ++checkId, pcm: new ArrayBuffer(2)});
    await tick();
  };
  const cancel = async (id = checkId, expired = false) => {
    emit({type: "turn-check-cancel", checkId: id, expired});
    await tick();
  };
  await probe();
  answer = () => new Promise(() => {});
  await probe();
  await cancel();
  answer = () => ({provenance: "unavailable"});
  await probe();
  now = 14999;
  await probe();
  assert.equal(attempts, 3);
  assert.deepEqual(results, ["error", "abort", "unavailable", "circuit_open"]);
  now++;
  answer = () => new Promise(() => {});
  await probe();
  await probe();
  assert.equal(attempts, 4);
  await cancel(checkId - 1);
  answer = () => "extend";
  await probe();
  assert.equal(results.at(-1), "legacy");
  answer = () => ({provenance: "offline"});
  await probe();
  await probe();
  await probe();
  assert.equal(attempts, 7);
  runtime.setPeer(peer("reconnected"));
  await probe();
  assert.equal(attempts, 8);
  answer = () => new Promise(() => {});
  await probe();
  await cancel(checkId, true);
  assert.equal(results.at(-1), "timeout");
  await probe();
  assert.equal(attempts, 9);
});

test("only a pending live manual recording renews the handoff on its original peer", t => {
  t.mock.timers.enable({apis: ["setInterval", "setTimeout"]});
  let elapsed = 0;
  const tick = () => { elapsed += 2000; t.mock.timers.tick(2000); };
  const sent = [];
  const ctx = {
    channel: {send: data => sent.push(JSON.parse(data))},
    USER_SPEAKING_HEARTBEAT_MS: 2000, MANUAL_HANDOFF_LIMIT_MS: 45000,
    conversationOwnershipToken: "owner", userSpeaking: null, liveReplyStartedAt: null, silencingTurnId: null,
    nativeRows: new Map(), waitingAudioTurnBubbles: new Map(), audioTurnOutbox: new Map(),
    voiceNoticesDeferred: new Map(), window: {}, document: {hidden: false},
    performance: {now: () => elapsed}, setInterval, clearInterval, setTimeout, clearTimeout,
    interruptLivePlayout() {}, restoreReplyAfterHandsFree() {}, cancelTtfaWait() {},
    isActiveChannel: (candidate = ctx.channel) => candidate === ctx.channel,
  };
  const source = app.match(/^function (?:sendUserSpeaking|userSpeakingBegan|userSpeakingEnded|renewManualHandoff)\([\s\S]*?^\}/gm);
  const {begin, end} = runInNewContext(source.join("\n") + "\n({begin:userSpeakingBegan,end:userSpeakingEnded})", ctx);
  function release(id, mode = "manual") {
    ctx.nativeRows.set(id, {});
    begin(id, mode);
    end(id, "endpoint");
    ctx.waitingAudioTurnBubbles.set(id, {});
  }
  const renewals = () => sent.filter(m => m.reason === "sending");
  release("held");
  tick();
  ctx.nativeRows.delete("held");
  tick(); // Retained draft awaiting its HTTP POST.
  ctx.waitingAudioTurnBubbles.delete("held");
  ctx.audioTurnOutbox.set("held", {ledger:true});
  tick(); // A published recording awaiting acceptance.
  ctx.audioTurnOutbox.delete("held");
  tick();
  assert.deepEqual(renewals().map(m => [m.active, m.turn_id, m.seq]), [
    [false, "held", 3], [false, "held", 4], [false, "held", 5],
  ]);
  release("auto", "hands_free");
  tick();
  release("old-peer");
  ctx.channel = {...ctx.channel};
  tick();
  release("old-owner");
  ctx.conversationOwnershipToken = "next";
  tick();
  release("failed");
  ctx.nativeRows.delete("failed");
  ctx.waitingAudioTurnBubbles.delete("failed");
  ctx.audioTurnOutbox.set("failed", {undelivered:true});
  tick();
  assert.equal(renewals().length, 3);
  release("silent");
  ctx.nativeRows.get("silent").cancelHandoff();
  tick();
  assert.equal(sent.at(-1).reason, "cancelled");
  assert.equal(renewals().length, 3);
  release("abandoned");
  for (let i = 0; i < 24; i++) tick();
  const limit = renewals().length;
  assert.equal(limit, 3 + 22, "a pending upload renews up to the 45 s server cap");
  tick();
  assert.equal(renewals().length, limit);
});

test("rejected/incomplete on an awaiting-empty POST closure releases the slot for the next turn", async () => {
  const dc = [];
  const states = [];
  const lease = "lease-1";
  const channel = {readyState: "open", bufferedAmount: 0, send: text => dc.push(JSON.parse(text))};
  const dispatch = new OrderedDispatch({onState: state => states.push(state), post: async () => true});
  assert.equal(dispatch.join({v62: [], legacy: []}), true);
  dispatch.setPeer({...route, lease, channel});
  dispatch.allowPosts(lease);
  const turnA = {...intent("hands_free"), id: "turn-a"};
  const turnB = {...intent("manual"), id: "turn-b"};
  assert.equal(dispatch.reserve(turnA), true);
  dispatch.released(turnA.id);
  assert.equal(dispatch.publish(turnA), true);
  await tick();
  assert.equal(dc.at(-1).phase, "end");
  assert.equal(dc.at(-1).posted, true);
  assert.equal(
    dispatch.ack({type: "audio_turn_ack", turn_id: turnA.id, status: "rejected", reason: "incomplete"}, lease),
    true,
  );
  assert.equal(dispatch.reserve(turnB), true);
  dispatch.released(turnB.id);
  assert.equal(dispatch.publish(turnB), true);
  await tick();
  assert.deepEqual(states.filter(s => s.type === "accepted").map(s => s.id), [turnA.id, turnB.id]);
});

test("same-lease retry after incomplete PCM and 503 fallback recovers both turns byte-exact", async () => {
  const dc = [];
  const states = [];
  const lease = "lease-1";
  const channel = {readyState: "open", bufferedAmount: 0, send: text => dc.push(JSON.parse(text))};
  const dispatch = new OrderedDispatch({onState: state => states.push(state), post: async () => false});
  assert.equal(dispatch.join({v62: [], legacy: []}), true);
  dispatch.setPeer({...route, lease, channel});
  dispatch.allowPosts(lease);
  const pcmA = Int16Array.from({length: 13056}, (_, i) => i + 1);
  const pcmB = Int16Array.from({length: 13056}, (_, i) => -(i + 1));
  const digestOf = pcm => createHash("sha256").update(Buffer.from(pcm.buffer, pcm.byteOffset, pcm.byteLength)).digest("hex");
  const turnA = {...route, id: "turn-a", pcm: pcmA, digest: digestOf(pcmA), rate: 16000, captureMode: "hands_free"};
  const turnB = {...route, id: "turn-b", pcm: pcmB, digest: digestOf(pcmB), rate: 16000, captureMode: "manual"};
  const durable = turn => ({
    type: "audio_turn_ack", turn_id: turn.id, session_id: turn.session, status: "accepted", acceptance: "durable_audio",
  });
  const pcmOf = frames => Buffer.concat(
    frames.filter(f => f.phase === "chunk").map(f => Buffer.from(f.pcm, "base64")),
  );

  assert.equal(dispatch.reserve(turnA), true);
  dispatch.released(turnA.id);
  assert.equal(dispatch.publish(turnA), true);
  await tick();
  assert.equal(dispatch.reserve(turnB), true);
  dispatch.released(turnB.id);
  assert.equal(dispatch.publish(turnB), false);
  assert.equal(dc.at(-1).turn_id, turnB.id);
  assert.equal(dc.at(-1).phase, "begin");

  assert.equal(
    dispatch.ack({type: "audio_turn_ack", turn_id: turnA.id, status: "rejected", reason: "incomplete"}, lease),
    false,
  );
  assert.equal(dispatch.letOthersPass(turnA.id), true);
  assert.equal(dispatch.retry(turnA.id), true);
  await tick();
  assert.equal(dispatch.publish(turnB), true);
  await tick();

  // Turn B's POST returned 503 while Turn A waits to replay: B must close its empty opening so A can retry.
  assert.equal(dc.at(-1).turn_id, turnB.id);
  assert.equal(dc.at(-1).phase, "end");
  assert.equal(dc.at(-1).seq, 1);
  const beforeReplay = dc.length;
  assert.equal(
    dispatch.ack({type: "audio_turn_ack", turn_id: turnB.id, status: "rejected", reason: "empty"}, lease),
    true,
  );
  const replayA = dc.slice(beforeReplay).filter(f => f.turn_id === turnA.id);
  assert.deepEqual(replayA.map(f => f.phase), ["begin", "chunk", "chunk", "chunk", "end"]);
  assert.deepEqual(pcmOf(replayA), Buffer.from(pcmA.buffer));
  assert.equal(dispatch.ack(durable(turnA), lease), true);
  const sentB = dc.slice(beforeReplay).filter(f => f.turn_id === turnB.id);
  assert.deepEqual(sentB.map(f => f.phase), ["begin", "chunk", "chunk", "chunk", "end"]);
  assert.deepEqual(pcmOf(sentB), Buffer.from(pcmB.buffer));
  assert.equal(dispatch.ack(durable(turnB), lease), true);
  assert.deepEqual(states.filter(s => s.type === "accepted").map(s => s.id), [turnA.id, turnB.id]);
});

test("a released draft waits for the same conversation's streaming receipt", async () => {
  const h = await streaming();
  try {
    h.say({type: "turn_progress", turn_id: h.staged.id, acked_samples: 0});
    await h.release();
    for (const [id, session] of [["B", streamRoute.session], ["C", "b".repeat(32)]]) {
      h.dispatch.reserve({...streamRoute, id, session, live: false});
      assert.equal(h.dispatch.handOver(id), true);
    }
    assert.equal(h.dispatch.blocksRecovery("B"), true);
    assert.equal(h.dispatch.blocksRecovery("C"), false);
    h.say({type: "audio_turn_ack", turn_id: h.staged.id, status: "accepted",
      acceptance: "durable_audio", session_id: streamRoute.session});
    assert.equal(h.dispatch.blocksRecovery("B"), false);
  } finally { h.stop(); }
});

test("after reopen only an earlier pending replay holds a recovered draft", () => {
  const createdAt = Date.now();
  const draft = {...route, id: "draft", createdAt};
  const waiting = id => id === "turn";
  const dispatch = new OrderedDispatch();
  dispatch.join({v62: [{...intent("hands_free"), ordinal: 1, attempted: true, createdAt}], legacy: []});
  dispatch.setPeer(peer("replacement"));
  const blocked = (record = draft) => dispatch.blocksRecovery(record.id, record, waiting);
  assert.equal(blocked(), true);
  assert.equal(blocked({...draft, createdAt: createdAt - 1}), false);
  assert.equal(blocked({...draft, session: "other"}), false);
  assert.equal(blocked({...draft, id: "turn"}), false);
  dispatch.setPeer(null);
  assert.equal(blocked(), true);
  assert.equal(dispatch.blocksRecovery(draft.id, draft, () => false), false);
  assert.equal(dispatch.letOthersPass("turn"), true);
  assert.equal(blocked(), false);
});
