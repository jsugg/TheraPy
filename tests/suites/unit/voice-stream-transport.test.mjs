import assert from "node:assert/strict";
import test from "node:test";

import {pcmDigest} from "../../../src/therapy/server/static/capture-v62/capture-pcm.js";
import {decodeBinary, EMPTY_SHA256} from "../../../src/therapy/server/static/capture-v62/stream-wire.js";

const transportModule = new URL("../../../src/therapy/server/static/capture-v62/voice-stream-transport.js", import.meta.url);
const caps = ["voice_stream_v2", "voice_stream_v2_meta"];
const session = "1234567890abcdef1234567890abcdef";
const capture = {
  kind: "mstp",
  settings: {echoCancellation: true, noiseSuppression: false, autoGainControl: null, sampleRate: 48000, channelCount: 1},
  browser: {family: "chrome-android", version: "131.0"},
  resampler: {id: "capture-v61-sinc16", version: "1"},
  build: "therapy-shell-test",
};
const meta = {id: "turn", session, capture, captureMode: "hands_free", accountId: "owner",
  ownerGeneration: "generation", live: true, onset: {client_session_epoch_id: "epoch", onset_mono_ms: 11.5}};
const pcm = length => Int16Array.from({length}, (_, i) => (i * 79) % 40000 - 20000);
const progress = (acked_samples = 0, refused) => ({type: "turn_progress", turn_id: meta.id, acked_samples, refused});
const ack = (status, extra = {}) => ({type: "audio_turn_ack", turn_id: meta.id, status, ...extra});

async function harness() {
  const {VoiceStreamTransport} = await import(transportModule);
  const sockets = [];
  const result = [];
  let now = 0;
  let serial = 0;
  const scheduled = new Map();
  const timers = {
    start(callback, delay) {
      const id = ++serial;
      scheduled.set(id, {callback, at: now + delay});
      return id;
    },
    clear: id => scheduled.delete(id),
  };
  const transport = new VoiceStreamTransport({
    url: "ws://example.test/api/voice/stream", timers, now: () => now, sha256: pcmDigest,
    createSocket(url) {
      assert.equal(url, "ws://example.test/api/voice/stream");
      const socket = {
        sent: [], readyState: 0, close() { this.readyState = 3; },
        open() { this.readyState = 1; this.onopen(); },
        say(message) { this.onmessage({data: JSON.stringify(message)}); },
        drop(code) { this.readyState = 3; this.onclose({code}); },
        send(value) { this.sent.push(typeof value === "string" ? JSON.parse(value) : decodeBinary(value)); },
      };
      sockets.push(socket);
      return socket;
    },
  });
  const advance = ms => {
    const end = now + ms;
    while (scheduled.size) {
      const [id, next] = [...scheduled.entries()].sort((a, b) => a[1].at - b[1].at)[0];
      if (next.at > end) break;
      now = next.at;
      scheduled.delete(id);
      next.callback();
    }
    now = end;
  };
  const hello = (socket = sockets.at(-1), capabilities = caps, version = 1) => {
    socket.open();
    socket.say({type: "hello", version, capabilities});
    return socket;
  };
  return {transport, sockets, result, advance, hello,
    begin: (route = meta) => transport.begin(route, outcome => result.push(outcome)),
    connect() { transport.negotiate(caps); return hello(); },
    publish: async (samples, firstSample = 0, digest) => transport.publish(meta.id,
      {pcm: samples, digest: digest ?? await pcmDigest(samples)}, firstSample),
  };
}

test("both capabilities must be present on the DataChannel and socket hello", async () => {
  const h = await harness();
  h.transport.negotiate([caps[0]]);
  assert.equal(h.sockets.length, 0);
  h.transport.negotiate(caps);
  assert.equal(h.begin(), false);
  const socket = h.hello(undefined, [caps[0]]);
  assert.equal(h.begin(), false);
  assert.deepEqual(socket.sent.map(x => x.type), ["hello"]);
});

test("open and hello share a 5000 ms deadline, with no connection loop", async () => {
  for (const open of [true, false]) {
    const h = await harness();
    h.transport.negotiate(caps);
    const socket = h.sockets[0];
    if (open) socket.open();
    h.advance(4999);
    assert.equal(socket.readyState, open ? 1 : 0);
    h.advance(1);
    assert.equal(socket.readyState, 3);
    h.advance(60_000);
    assert.equal(h.begin(), false);
    assert.equal(h.sockets.length, 1);
  }
});

test("positive admission is required before binary, marks, capture and end", async () => {
  const h = await harness();
  const socket = h.connect();
  const data = pcm(1800);
  assert.equal(h.begin(), true);
  assert.deepEqual(socket.sent[1], {
    type: "turn_begin", turn_id: "turn", session_id: session, slot: 0, rate: 16000,
    live: true, capture, ...meta.onset, capture_mode: "hands_free", account_id: "owner",
    owner_generation: "generation", existing: true,
  });
  h.transport.append(meta.id, data);
  h.transport.mark(meta.id, "reply_playing", 0, 1600);
  h.transport.changeCapture(meta.id, {...capture, build: "next"});
  await h.publish(data);
  assert.deepEqual(socket.sent.map(x => x.type), ["hello", "turn_begin"]);
  socket.say(progress());
  assert.deepEqual(socket.sent.slice(2).map(x => x.type ?? x.pcm.length),
    [1600, "turn_mark", 200, "turn_capture", "turn_end"]);
  assert.deepEqual(socket.sent[2].pcm, data.subarray(0, 1600));
  assert.deepEqual(socket.sent[4].pcm, data.subarray(1600));
});

test("short frames precede gap and capture boundaries and finishing flushes the tail", async () => {
  const h = await harness();
  const socket = h.connect();
  h.begin();
  socket.say(progress());
  const data = pcm(3500);
  h.transport.append(meta.id, data.subarray(0, 800));
  h.transport.mark(meta.id, "gap", 800, 960);
  h.transport.append(meta.id, data.subarray(800, 2800));
  assert.deepEqual(socket.sent.slice(2).map(x => x.type ?? x.pcm.length), [800, "turn_mark", 1600]);
  await h.publish(data);
  assert.deepEqual(socket.sent.slice(2).map(x => x.type ?? x.pcm.length), [800, "turn_mark", 1600, 1100, "turn_end"]);
  assert.equal(socket.sent.at(-1).end_sample, 3660);
});

test("a staged clean prefix trim stores exactly the sealed slice", async () => {
  const h = await harness();
  const socket = h.connect();
  h.begin();
  socket.say(progress());
  const data = pcm(3700);
  h.transport.append(meta.id, data.subarray(0, 3200));
  assert.equal(socket.sent.some(x => x.type === "turn_end"), false);
  assert.equal(await h.publish(data.subarray(123), 123), true);
  assert.deepEqual(socket.sent.at(-1), {type: "turn_end", turn_id: meta.id, first_sample: 123,
    end_sample: 3700, sha256: await pcmDigest(data.subarray(123))});
  assert.deepEqual(socket.sent.at(-2).pcm, data.subarray(3200));
});

test("a divergent sealed sample or digest cancels the spool and falls back", async () => {
  for (const badDigest of [false, true]) {
    const h = await harness();
    const socket = h.connect();
    h.begin();
    socket.say(progress());
    const data = pcm(2000);
    h.transport.append(meta.id, data);
    const final = data.slice();
    if (!badDigest) final[513]++;
    assert.equal(await h.publish(final, 0, badDigest ? EMPTY_SHA256 : undefined), false);
    assert.equal(h.result[0].type, "fallback");
    assert.deepEqual(socket.sent.slice(-2), [
      {type: "turn_mark", turn_id: meta.id, kind: "cancelled", first_sample: 0, end_sample: 1600},
      {type: "turn_end", turn_id: meta.id, first_sample: 0, end_sample: 0, sha256: EMPTY_SHA256},
    ]);
  }
});

test("warming at admission releases the slot with no PCM, end, or reconnect", async () => {
  const h = await harness();
  const socket = h.connect();
  h.begin();
  const data = pcm(2000);
  h.transport.append(meta.id, data);
  await h.publish(data);
  socket.say(progress(0, "warming"));
  assert.equal(h.result[0].type, "fallback");
  assert.deepEqual(socket.sent.map(x => x.type), ["hello", "turn_begin"]);
  h.advance(60_000);
  assert.equal(h.sockets.length, 1);
  assert.equal(h.begin({...meta, id: "successor"}), true);
  assert.equal(socket.sent.at(-1).slot, 0);
});

test("close 4400 on the current socket disables streaming for the page", async () => {
  const h = await harness();
  const socket = h.connect();
  h.begin();
  socket.say(progress());
  socket.drop(4400);
  assert.equal(h.result[0]?.type, "fallback");
  h.advance(60_000);
  h.transport.negotiate(caps);
  assert.equal(h.sockets.length, 1);
  assert.equal(h.begin(), false);
});

test("restart resumes on a fresh socket and ignores a stale 4400", async () => {
  const h = await harness();
  const old = h.connect();
  h.begin();
  old.say(progress());
  const data = pcm(3500);
  h.transport.append(meta.id, data.subarray(0, 1600));
  h.transport.changeCapture(meta.id, {...capture, build: "next"});
  h.transport.append(meta.id, data.subarray(1600));
  old.drop(1012);
  h.advance(1000);
  const socket = h.hello();
  assert.notEqual(socket, old);
  old.drop(4400);
  assert.deepEqual(socket.sent.map(x => x.type), ["hello", "turn_resume"]);
  socket.say(progress(1600));
  assert.deepEqual(socket.sent.slice(2).map(x => x.type ?? x.first_sample), ["turn_capture", 1600]);
  assert.deepEqual(socket.sent.at(-1).pcm, data.subarray(1600, 3200));
  await h.publish(data);
  socket.say(ack("accepted", {acceptance: "durable_audio", session_id: session}));
  assert.equal(h.result[0].type, "accepted");
});

test("gap, overlap and incomplete replay from the reported frontier", async () => {
  const h = await harness();
  const socket = h.connect();
  h.begin();
  const data = pcm(3300);
  h.transport.append(meta.id, data);
  socket.say(progress());
  for (const refusal of ["gap", "overlap"]) {
    const before = socket.sent.length;
    socket.say(progress(1600, refusal));
    assert.deepEqual(socket.sent.slice(before).map(x => x.first_sample), [1600]);
  }
  await h.publish(data);
  const before = socket.sent.length;
  socket.say(progress(3200, "incomplete"));
  assert.deepEqual(socket.sent.slice(before).map(x => x.type ?? x.first_sample), [3200, "turn_end"]);
});

test("fresh progress keeps a turn alive and a silent upload falls back", async () => {
  const h = await harness();
  const socket = h.connect();
  h.begin();
  for (let i = 0; i < 35; i++) {
    h.advance(1000);
    socket.say(progress());
    assert.equal(h.transport.draining(meta.id), true);
  }
  h.advance(10_001);
  assert.equal(h.transport.draining(meta.id), false);
  assert.equal(h.result[0].type, "fallback");
});

test("four slots stay exclusive until a cancelled turn receives its empty acknowledgement", async () => {
  const h = await harness();
  const socket = h.connect();
  for (const id of ["turn", "two", "three", "four"]) assert.equal(h.begin({...meta, id}), true);
  assert.equal(h.begin({...meta, id: "five"}), false);
  h.transport.cancel(meta.id);
  assert.equal(h.begin({...meta, id: "five"}), false);
  socket.say(progress());
  assert.equal(socket.sent.at(-1).sha256, EMPTY_SHA256);
  assert.equal(h.begin({...meta, id: "five"}), false);
  socket.say(ack("rejected", {reason: "empty"}));
  assert.equal(h.begin({...meta, id: "five"}), true);
  assert.equal(socket.sent.at(-1).slot, 0);
});

test("wire-invalid IDs and metadata leave the turn on the existing transport", async () => {
  const h = await harness();
  const socket = h.connect();
  assert.equal(h.begin({...meta, id: "µ"}), false);
  assert.equal(h.begin({...meta, session: "not-canonical"}), false);
  assert.equal(h.begin({...meta, capture: {...capture, settings: {...capture.settings, deviceId: "x"}}}), false);
  assert.deepEqual(socket.sent.map(x => x.type), ["hello"]);
});

test("the capture core streams only enabled and proved ownership with one resampler", async () => {
  const {createCaptureCore} = await import("../../../src/therapy/server/static/capture-v62/capture-core.js");
  const {normalizePcm} = await import("../../../src/therapy/server/static/capture-v62/capture-pcm.js");
  const data = pcm(24000);
  const run = (enable, proved) => {
    const sent = [];
    const port = {postMessage() {}, close() {}};
    const core = createCaptureCore({host: "test", post: message => sent.push(message)});
    const send = event => core.receive(event);
    send({type: "attach", source: 1, epoch: "e", timeKind: "render", rate: 48000, port,
      frameEpoch: "f", sourceEpoch: "s", tailUs: 0, atUs: 0});
    send({type: "arm", id: "turn", owner: "owner", session, pressUs: 0, deliveredUs: 0, mode: "auto",
      ...(proved ? {pressSample: 0} : {})});
    send({type: "promote", id: "turn", mode: "hands-free"});
    if (enable) send({type: "stream-capture", id: "turn", enabled: true});
    send({type: "policy", id: "turn", granted: true});
    for (let first = 0; first < data.length; first += 960) {
      port.onmessage({data: {type: "render-batch", protocolVersion: 4, sequence: first / 960 + 1,
        pcm: data.slice(first, first + 960), samples: 960, filled: 1, frames: Float64Array.of(first),
        lengths: Uint32Array.of(960), present: Uint8Array.of(1), frameEpoch: "f", sourceEpoch: "s"}});
    }
    send({type: "cancel", id: "turn", atUs: 1_000_000, frameMapping: {epoch: "f", sourceEpoch: "s",
      mappingValid: true, frameLow: data.length, frameHigh: data.length}});
    return sent.filter(message => message.type === "stream-pcm").map(message => message.effect);
  };

  assert.deepEqual(run(false, true), []);
  assert.deepEqual(run(true, false), []);
  const chunks = run(true, true);
  assert.ok(chunks.length >= 2);
  assert.equal(chunks[0].first, 0);
  const samples = chunks.flatMap(({pcm: chunk}) => [...chunk]);
  assert.deepEqual(samples, [...normalizePcm(data, 48000).subarray(0, samples.length)]);
});

test("unsupported hello versions and close 4426 keep the page on its existing transport", async () => {
  for (const unsupportedHello of [true, false]) {
    const h = await harness();
    h.transport.negotiate(caps);
    const socket = h.hello(undefined, caps, unsupportedHello ? 2 : 1);
    if (!unsupportedHello) {
      h.begin();
      socket.drop(4426);
      assert.equal(h.result[0].type, "fallback");
    }
    h.advance(60_000);
    assert.equal(h.begin(), false);
    assert.equal(h.sockets.length, 1);
  }
});

test("restart falls back promptly upon release while the socket is down and reaps the provisional slot", async () => {
  const h = await harness();
  const socket = h.connect();
  h.begin();
  socket.say(progress());
  h.transport.append(meta.id, pcm(1600));
  socket.drop(1001);
  h.transport.release(meta.id);
  assert.equal(h.result[0].type, "fallback");
  h.advance(1000);
  const next = h.hello();
  assert.equal(next.sent.at(-1).type, "turn_resume");
  next.say(progress(1600));
  assert.deepEqual(next.sent.slice(-2).map(entry => entry.type), ["turn_mark", "turn_end"]);
  assert.equal(next.sent.at(-1).sha256, EMPTY_SHA256);
});

test("an unknown live turn reopens from sample zero once and waits for fresh admission", async () => {
  const h = await harness();
  const socket = h.connect();
  h.begin();
  h.transport.append(meta.id, pcm(1600));
  socket.say(progress());
  const firstCount = socket.sent.length;
  socket.say(progress(0, "unknown_turn"));
  assert.deepEqual(socket.sent.slice(firstCount).map(entry => entry.type), ["turn_begin"]);
  socket.say(progress());
  assert.equal(socket.sent.at(-1).first_sample, 0);
  socket.say(progress(0, "unknown_turn"));
  assert.equal(h.result[0].type, "fallback");
  assert.equal(socket.sent.filter(entry => entry.type === "turn_begin").length, 2);
});

test("a successful resume may receive a durable acknowledgement directly", async () => {
  const h = await harness();
  const socket = h.connect();
  h.begin();
  socket.drop(1012);
  h.advance(1000);
  const next = h.hello();
  next.say(ack("accepted", {session_id: session, acceptance: "durable_audio"}));
  assert.equal(h.result[0].type, "accepted");
  assert.deepEqual(next.sent.map(entry => entry.type), ["hello", "turn_resume"]);
});

test("transport limit refusals cease PCM and close the bound slot before fallback", async () => {
  for (const reason of ["busy", "capacity", "too_long", "too_many_records", "frame_size", "idle"]) {
    const h = await harness();
    const socket = h.connect();
    h.begin();
    socket.say(progress());
    h.transport.append(meta.id, pcm(3200));
    socket.say(progress(1600, reason));
    assert.equal(h.result[0].type, "fallback");
    assert.equal(socket.sent.at(-1).sha256, EMPTY_SHA256);
    assert.equal(h.transport.append(meta.id, pcm(1600)), false);
    assert.equal(socket.sent.filter(entry => entry.pcm).length, 2);
  }
});

test("retryable storage, warming and digest failures return the immutable turn to fallback", async () => {
  for (const reason of ["digest_mismatch", "warming", "storage_full", "storage_unavailable"]) {
    const h = await harness();
    const socket = h.connect();
    h.begin();
    socket.say(progress());
    await h.publish(pcm(1700));
    socket.say(ack("retryable", {reason}));
    assert.equal(h.result[0].type, "fallback");
    assert.equal(h.transport.draining(meta.id), false);
  }
});

test("a cancellation inside pending PCM is replayable and keeps only the uncancelled samples", async () => {
  const h = await harness();
  const socket = h.connect();
  h.begin();
  socket.say(progress());
  const data = pcm(1900);
  h.transport.append(meta.id, data.subarray(0, 1000));
  h.transport.mark(meta.id, "cancelled", 400, 600);
  assert.deepEqual(socket.sent.map(entry => entry.type), ["hello", "turn_begin"]);
  h.transport.append(meta.id, data.subarray(1000));
  const kept = new Int16Array(1700);
  kept.set(data.subarray(0, 400));
  kept.set(data.subarray(600), 400);
  assert.equal(await h.publish(kept), true);
  assert.deepEqual(socket.sent.slice(2).map(entry => entry.type ?? entry.pcm.length), [1600, "turn_mark", 300, "turn_end"]);
  assert.equal(socket.sent.at(-1).end_sample, 1900);
  assert.equal(socket.sent.at(-1).sha256, await pcmDigest(kept));
});

test("a released turn with turn_end survives 1001/1012 disconnect and resumes for direct ACK or replay", async () => {
  for (const mode of ["direct-ack", "replay-end", "unknown-fallback"]) {
    const h = await harness();
    const socket = h.connect();
    h.begin();
    socket.say(progress());
    const audio = pcm(3200);
    assert.equal(await h.publish(audio), true);
    assert.equal(socket.sent.at(-1).type, "turn_end");
    socket.drop(mode === "direct-ack" ? 1012 : 1001);
    assert.deepEqual(h.result, [], `${mode}: must not fall back before trying turn_resume`);
    h.advance(1000);
    const next = h.hello();
    assert.deepEqual(next.sent.map(entry => entry.type), ["hello", "turn_resume"]);
    if (mode === "direct-ack") {
      next.say(ack("accepted", {session_id: session, acceptance: "durable_audio"}));
      assert.equal(h.result[0]?.type, "accepted");
    } else if (mode === "replay-end") {
      next.say(progress(1600));
      assert.deepEqual(next.sent.slice(2).map(entry => entry.type ?? entry.pcm.length), [1600, "turn_end"]);
      next.say(ack("accepted", {session_id: session, acceptance: "durable_audio"}));
      assert.equal(h.result[0]?.type, "accepted");
    } else {
      next.say(progress(0, "unknown_turn"));
      assert.equal(h.result[0]?.type, "fallback");
    }
  }
});

test("transport-limit refused turns are never resumed after reconnect", async () => {
  for (const reason of ["busy", "capacity", "too_long", "too_many_records", "frame_size", "idle"]) {
    const h = await harness();
    const socket = h.connect();
    h.begin();
    socket.say(progress());
    h.transport.append(meta.id, pcm(1600));
    socket.say(progress(1600, reason));
    assert.equal(h.result[0]?.type, "fallback");
    // Socket drops before empty turn_end ack returns.
    socket.drop(1001);
    h.advance(1000);
    const next = h.hello();
    assert.deepEqual(next.sent.map(entry => entry.type), ["hello"], `${reason} turn must not be resumed`);
  }
});

test("reply_playing provenance follows capture sample positions and extends through sealed release tail", async () => {
  const {createCaptureCore} = await import("../../../src/therapy/server/static/capture-v62/capture-core.js");
  const {OrderedDispatch} = await import("../../../src/therapy/server/static/capture-v62/ordered-dispatch.js");
  const data = pcm(9600);
  const posted = [];
  const port = {postMessage() {}, close() {}};
  const core = createCaptureCore({host: "test", post: message => posted.push(message)});
  const send = event => core.receive(event);
  // Start with replyPlaying=true during [0, 3200), false during [3200, 6400), true during [6400, 9600) through release.
  // tailUs=250_000 (4000 samples at 16 kHz) withholds provisional PCM past the first playback transition!
  send({type: "meter-policy", replyPlaying: true});
  send({type: "attach", source: 1, epoch: "e", timeKind: "render", rate: 16000, port,
    frameEpoch: "f", sourceEpoch: "s", tailUs: 250_000, atUs: 0});
  send({type: "arm", id: meta.id, owner: "owner", session, pressUs: 0, deliveredUs: 0, mode: "auto", pressSample: 0});
  send({type: "promote", id: meta.id, mode: "hands-free"});
  send({type: "stream-capture", id: meta.id, enabled: true});
  send({type: "policy", id: meta.id, granted: true});
  const feedBlock = first => {
    port.onmessage({data: {type: "render-batch", protocolVersion: 4, sequence: first / 320 + 1,
      pcm: data.slice(first, first + 320), samples: 320, filled: 1, frames: Float64Array.of(first),
      lengths: Uint32Array.of(320), present: Uint8Array.of(1), frameEpoch: "f", sourceEpoch: "s"}});
  };
  for (let first = 0; first < 3200; first += 320) feedBlock(first);
  // Playback stops at sample 3200 BEFORE provisionalPcm releases [0, 3200)!
  send({type: "meter-policy", replyPlaying: false});
  for (let first = 3200; first < 6400; first += 320) feedBlock(first);
  // Playback resumes at sample 6400 and stays true through release at 9600!
  send({type: "meter-policy", replyPlaying: true});
  for (let first = 6400; first < 9600; first += 320) feedBlock(first);
  send({type: "release", id: meta.id, atUs: 600_000, releaseSample: 9600,
    frameMapping: {epoch: "f", sourceEpoch: "s", mappingValid: true, frameLow: 9600, frameHigh: 9600}});
  // Feed one more block past release so publication seals cleanly.
  port.onmessage({data: {type: "render-batch", protocolVersion: 4, sequence: 31,
    pcm: new Int16Array(320), samples: 320, filled: 1, frames: Float64Array.of(9600),
    lengths: Uint32Array.of(320), present: Uint8Array.of(1), frameEpoch: "f", sourceEpoch: "s"}});
  send({type: "barrier", atUs: 1_200_000});
  // Drain chunked PCM transfers from capture-core.
  let pubEffect = null;
  let pubPcm = null;
  for (let i = 0; i < posted.length; i++) {
    const msg = posted[i];
    if (msg.type === "effect-start" && msg.effect.type === "publication") {
      pubEffect = msg.effect;
      pubPcm = new Int16Array(msg.effect.pcm.length);
    } else if (msg.type === "pcm" && pubPcm) {
      pubPcm.set(msg.pcm, msg.offset);
      send({type: "pcm-accepted", id: msg.id});
    } else if (msg.type === "effect" && msg.effect.type === "publication") {
      pubEffect = msg.effect;
      pubPcm = msg.effect.pcm;
    }
  }
  assert.ok(pubEffect && pubPcm, "expected publication effect from capture-core");

  const h = await harness();
  const socket = h.connect();
  const dcSent = [];
  const dc = {lease: "dc", owner: "owner", session, channel: {readyState: "open", send: text => dcSent.push(JSON.parse(text))}};
  const {promise: endSent, resolve: onEndSent} = Promise.withResolvers();
  const dispatch = new OrderedDispatch({
    stream: h.transport,
    onState: state => { if (state.type === "completed-end") onEndSent(state); },
  });
  dispatch.join({v62: [], legacy: []});
  dispatch.setPeer(dc);
  dispatch.allowStream(dc.lease, caps, true);
  dispatch.reserve({id: meta.id, owner: "owner", session, captureMode: "hands_free", live: true});
  assert.equal(dispatch.provisional(meta.id, capture, () => {}), true);
  socket.say(progress());
  const streamChunks = posted.filter(m => m.type === "stream-pcm").map(m => m.effect);
  assert.ok(streamChunks.length > 0, "expected live provisional chunks");
  for (const chunk of streamChunks) {
    assert.equal(dispatch.streamPcm(meta.id, chunk.pcm, chunk), true);
  }
  const digest = await pcmDigest(pubPcm);
  assert.equal(dispatch.publish({id: meta.id, owner: "owner", session, digest, rate: 16000, pcm: pubPcm, captureMode: "hands_free"},
    {capture, source: pubEffect.source, first: pubEffect.first, nativeRate: pubEffect.nativeRate, replyMarks: pubEffect.replyMarks}), true);
  assert.equal(pubEffect.id, meta.id);
  send({type: "published", id: pubEffect.id, revision: pubEffect.revision});
  const sealed = posted.filter(m => m.type === "effect" && m.effect.type === "sealed" && m.effect.id === meta.id);
  assert.deepEqual(sealed.map(({effect: e}) => [e.revision, e.first, e.end]),
    [[pubEffect.revision, pubEffect.first, pubEffect.end]]);
  await endSent;
  assert.equal(socket.sent.at(-1).type, "turn_end");
  assert.equal(socket.sent.at(-1).end_sample, 9600);
  const replyMarks = socket.sent.filter(m => m.type === "turn_mark" && m.kind === "reply_playing")
    .map(m => [m.first_sample, m.end_sample]);
  assert.deepEqual(replyMarks, [[0, 3200], [6400, 9600]]);
});

const pauseCaps = [...caps, "voice_stream_v2_pause_check"];
const pauseSpan = {firstSample: 20, endSample: 1600};
const pauseResult = (check_id, status, result = {}) =>
  ({type: "turn_pause_result", turn_id: meta.id, check_id, status, ...result});

test("pause checks require the socket capability, admission and a sent frontier", async () => {
  for (const capabilities of [caps, pauseCaps]) {
    const h = await harness();
    h.transport.negotiate(caps);
    const socket = h.hello(undefined, capabilities);
    h.begin();
    h.transport.append(meta.id, pcm(1599));
    assert.equal(h.transport.pauseCheck(meta.id, 1, pauseSpan), null);
    socket.say(progress());
    assert.equal(h.transport.pauseCheck(meta.id, 1, pauseSpan), null);
    assert.equal(socket.sent.filter(item => item.pcm).length, 0, "the probe flushed a short frame");
    h.transport.append(meta.id, pcm(1));
    const result = h.transport.pauseCheck(meta.id, 2, pauseSpan);
    if (capabilities === caps) {
      assert.equal(result, null);
      assert.equal(socket.sent.some(item => item.type === "turn_pause_check"), false);
    } else {
      assert.deepEqual(socket.sent.at(-1), {type: "turn_pause_check", turn_id: meta.id,
        check_id: 2, first_sample: 20, end_sample: 1600});
      socket.say(pauseResult(1, "ok", {decision: "extend", probability: 0.25}));
      socket.say(pauseResult(2, "ok", {decision: "commit", probability: 0.75}));
      assert.deepEqual(await result, {decision: "commit", probability: 0.75, provenance: "model"});
    }
    h.transport.stop();
  }
});

test("only incomplete or unsendable checks fall back to the original HTTP PCM", async () => {
  const {turnDecisionWithProvenance} = await import("../../../src/therapy/server/static/capture-v62/capture-runtime.js");
  for (const outcome of ["incomplete", "unsent", "unavailable", "disconnect", "timeout"]) {
    const h = await harness();
    h.transport.negotiate(caps);
    const socket = h.hello(undefined, pauseCaps);
    h.begin();
    socket.say(progress());
    h.transport.append(meta.id, pcm(1600));
    const httpPcm = pcm(1200).buffer;
    const model = {decision: "extend", probability: 0.15, provenance: "model"};
    let uploads = 0;
    const result = turnDecisionWithProvenance(input => {
      assert.equal(input, httpPcm);
      uploads++;
      return model;
    }, httpPcm, 100, undefined, {inBand: signal => {
      if (outcome === "unsent") socket.send = () => { throw new Error("closed before send"); };
      const pending = h.transport.pauseCheck(meta.id, 3, pauseSpan, signal);
      if (outcome === "unsent") return pending;
      assert.equal(socket.sent.at(-1).type, "turn_pause_check");
      assert.ok(pending);
      if (outcome === "disconnect") socket.drop(1001);
      else if (outcome !== "timeout") socket.say(pauseResult(3, outcome));
      return pending;
    }});
    if (["disconnect", "unavailable", "timeout"].includes(outcome)) {
      const provenance = outcome === "disconnect" ? "unavailable" : outcome;
      assert.deepEqual(await result, {decision: "commit", probability: null, provenance});
      assert.equal(uploads, 0);
    } else {
      assert.deepEqual(await result, model);
      assert.equal(uploads, 1);
    }
    h.transport.stop();
  }
});

test("aborted and abandoned checks resolve without Promise.withResolvers or a server answer", async t => {
  const withResolvers = Promise.withResolvers;
  t.after(() => { Promise.withResolvers = withResolvers; });
  Promise.withResolvers = undefined;
  const h = await harness();
  h.transport.negotiate(caps);
  const socket = h.hello(undefined, pauseCaps);
  h.begin();
  socket.say(progress());
  h.transport.append(meta.id, pcm(1600));
  const controller = new AbortController();
  const aborted = h.transport.pauseCheck(meta.id, 1, pauseSpan, controller.signal);
  controller.abort();
  assert.equal(await aborted, null);
  const abandoned = h.transport.pauseCheck(meta.id, 2, pauseSpan);
  h.transport.cancel(meta.id);
  assert.deepEqual(await abandoned, {provenance: "unavailable"});
  h.transport.stop();
});

test("repeated synchronous send exceptions on turn_begin exhaust reconnect backoff instead of storming", async () => {
  const {VoiceStreamTransport} = await import(transportModule);
  const {OrderedDispatch} = await import("../../../src/therapy/server/static/capture-v62/ordered-dispatch.js");
  let now = 0;
  let serial = 0;
  const scheduled = new Map();
  const timers = {
    start(callback, delay) {
      const id = ++serial;
      scheduled.set(id, {callback, at: now + delay});
      return id;
    },
    clear: id => scheduled.delete(id),
  };
  const advance = ms => {
    const end = now + ms;
    for (;;) {
      const next = [...scheduled.entries()]
        .filter(([, entry]) => entry.at <= end)
        .sort((a, b) => a[1].at - b[1].at || a[0] - b[0])[0];
      if (!next) break;
      scheduled.delete(next[0]);
      now = next[1].at;
      next[1].callback();
    }
    now = end;
  };

  // Case 1: transport-level — even if every onReady immediately calls begin() and send() throws
  // synchronously after hello, #retry must NOT reset before onReady/turn admission so backoff
  // is bounded at initial connect + 3 BACKOFF_MS retries = 4 attempts total.
  let socketsCreated = 0;
  let beginAttempts = 0;
  let transport;
  transport = new VoiceStreamTransport({
    url: "ws://example.test/api/voice/stream",
    timers,
    now: () => now,
    sha256: pcmDigest,
    createSocket() {
      socketsCreated++;
      const s = {
        readyState: 0,
        bufferedAmount: 0,
        send(data) {
          if (typeof data === "string") {
            const msg = JSON.parse(data);
            if (msg.type === "turn_begin" || msg.type === "turn_resume") {
              beginAttempts++;
              throw new Error("injected synchronous send failure");
            }
          }
        },
        close() { s.readyState = 3; },
      };
      timers.start(() => {
        if (s.readyState !== 0) return;
        s.readyState = 1;
        s.onopen?.();
        timers.start(() => {
          if (s.readyState !== 1) return;
          s.onmessage?.({data: JSON.stringify({type: "hello", version: 1, capabilities: caps})});
        }, 5);
      }, 5);
      return s;
    },
    onReady() {
      transport.begin({...meta, id: `turn-${socketsCreated}`}, () => {});
    },
  });
  transport.negotiate(caps);
  advance(54_000);
  assert.equal(socketsCreated, 4, `expected bounded reconnects (4), got ${socketsCreated}`);
  assert.equal(beginAttempts, 4, `expected bounded turn_begin attempts (4), got ${beginAttempts}`);
  assert.equal(transport.ready, false);

  // Case 2: OrderedDispatch excludes a turn whose stream.begin() fails synchronously so the same turn
  // never re-attempts provisional streaming on reconnects.
  let dispatchBegins = 0;
  let dispatchSockets = 0;
  let dTransport;
  let dDispatch;
  dTransport = new VoiceStreamTransport({
    url: "ws://example.test/api/voice/stream",
    timers,
    now: () => now,
    sha256: pcmDigest,
    createSocket() {
      dispatchSockets++;
      const s = {
        readyState: 0,
        bufferedAmount: 0,
        send(data) {
          if (typeof data === "string") {
            const msg = JSON.parse(data);
            if (msg.type === "turn_begin" || msg.type === "turn_resume") {
              dispatchBegins++;
              throw new Error("injected synchronous send failure");
            }
          }
        },
        close() { s.readyState = 3; },
      };
      timers.start(() => {
        if (s.readyState !== 0) return;
        s.readyState = 1;
        s.onopen?.();
        timers.start(() => {
          if (s.readyState !== 1) return;
          s.onmessage?.({data: JSON.stringify({type: "hello", version: 1, capabilities: caps})});
        }, 5);
      }, 5);
      return s;
    },
    onReady() { dDispatch.pump(); },
  });
  const dcSent = [];
  const dc = {lease: "dc-1", owner: "owner", session, channel: {readyState: "open", send: text => dcSent.push(JSON.parse(text))}};
  dDispatch = new OrderedDispatch({stream: dTransport});
  dDispatch.join({v62: [], legacy: []});
  dDispatch.setPeer(dc);
  dDispatch.allowStream(dc.lease, caps, true);
  advance(20);
  dDispatch.reserve({id: "live-turn", owner: "owner", session, captureMode: "manual", live: false});
  dDispatch.admit("live-turn", "manual", () => {
    dDispatch.provisional("live-turn", capture, () => {});
  });
  advance(54_000);
  assert.equal(dispatchBegins, 1, `a live turn whose stream.begin() threw must be excluded after 1 attempt, got ${dispatchBegins}`);
  assert.equal(dispatchSockets, 2, `after excluding the failed turn, transport should reconnect cleanly once without looping, got ${dispatchSockets}`);
  dTransport.stop();

  // Case 3: a single transient send failure followed by a healthy admitted turn restores retry budget.
  let transientSockets = 0;
  let activeSocket = null;
  let failOnce = true;
  const tTransport = new VoiceStreamTransport({
    url: "ws://example.test/api/voice/stream",
    timers,
    now: () => now,
    sha256: pcmDigest,
    createSocket() {
      transientSockets++;
      const s = {
        readyState: 0,
        bufferedAmount: 0,
        send(data) {
          if (typeof data === "string") {
            const msg = JSON.parse(data);
            if (msg.type === "turn_begin" && failOnce) {
              failOnce = false;
              throw new Error("transient send failure");
            }
          }
        },
        close() { s.readyState = 3; },
      };
      activeSocket = s;
      timers.start(() => {
        if (s.readyState !== 0) return;
        s.readyState = 1;
        s.onopen?.();
        timers.start(() => {
          if (s.readyState !== 1) return;
          s.onmessage?.({data: JSON.stringify({type: "hello", version: 1, capabilities: caps})});
        }, 5);
      }, 5);
      return s;
    },
  });
  tTransport.negotiate(caps);
  advance(20);
  assert.equal(tTransport.begin({...meta, id: "transient-1"}, () => {}), false);
  advance(150);
  assert.equal(tTransport.ready, true);
  assert.equal(tTransport.begin({...meta, id: "healthy-2"}, () => {}), true);
  activeSocket.onmessage({data: JSON.stringify({type: "turn_progress", turn_id: "healthy-2", acked_samples: 0})});
  activeSocket.onmessage({data: JSON.stringify({type: "audio_turn_ack", turn_id: "healthy-2", session_id: session, status: "accepted", acceptance: "durable_audio"})});
  // Drop idle socket 3 times later; retry budget was reset by healthy admission.
  for (let i = 0; i < 3; i++) {
    activeSocket.onclose({code: 1006});
    advance(150);
    assert.equal(tTransport.ready, true);
  }
  assert.equal(transientSockets, 5);
  tTransport.stop();
});

for (const failure of ["pcm", "turn_end", "disconnect"]) {
  test(`resuming without progress after ${failure} exhausts the retry budget`, async () => {
    const h = await harness();
    const data = pcm(1600);
    const admit = socket => {
      const send = socket.send.bind(socket);
      socket.send = value => {
        if ((typeof value === "string" ? JSON.parse(value).type : "pcm") === failure) throw Error(failure);
        send(value);
      };
      socket.say(progress());
      if (failure === "disconnect") socket.drop(1006);
    };
    const first = h.connect();
    h.begin();
    admit(first);
    h.transport.append(meta.id, data);
    if (failure === "turn_end") await h.publish(data);
    for (const delay of [100, 300, 900]) {
      const count = h.sockets.length;
      h.advance(delay - 1);
      assert.equal(h.sockets.length, count);
      h.advance(1);
      const socket = h.hello();
      assert.equal(socket.sent.at(-1).type, "turn_resume");
      admit(socket);
    }
    h.advance(54_000);
    assert.equal(h.sockets.length, 4);
    assert.deepEqual(h.result, [{type: "fallback"}]);
  });
}

test("a resumed recording earns a new retry budget only when its acknowledged audio advances", async () => {
  const h = await harness();
  const first = h.connect();
  h.begin();
  first.say(progress());
  const data = pcm(3200);
  h.transport.append(meta.id, data);
  first.say(progress(1600));
  first.drop(1006);
  h.advance(100);
  const stalled = h.hello();
  stalled.say(progress(1600));
  stalled.drop(1006);
  h.advance(299);
  assert.equal(h.sockets.length, 2);
  h.advance(1);
  const moving = h.hello();
  moving.say(progress(1600));
  moving.say(progress(3200));
  moving.drop(1006);
  h.advance(100);
  assert.equal(h.sockets.length, 4);
  const last = h.hello();
  last.say(progress(3200));
  await h.publish(data);
  assert.deepEqual(last.sent.map(m => m.type), ["hello", "turn_resume", "turn_end"]);
  last.say(ack("accepted", {session_id: session, acceptance: "durable_audio"}));
  assert.deepEqual(h.result, [{type: "accepted"}]);
});

test("durable acceptance on the last resume restores streaming for the next turn", async () => {
  const h = await harness();
  let socket = h.connect();
  h.begin();
  socket.say(progress());
  await h.publish(pcm(1600));
  for (const delay of [100, 300, 900]) {
    socket.drop(1006);
    h.advance(delay);
    socket = h.hello();
    if (delay < 900) socket.say(progress());
  }
  socket.say(ack("accepted", {session_id: session, acceptance: "durable_audio"}));
  assert.deepEqual(h.result, [{type: "accepted"}]);
  socket.drop(1006);
  h.advance(100);
  assert.equal(h.sockets.length, 5);
  h.hello();
  assert.equal(h.begin({...meta, id: "next"}), true);
  h.transport.stop();
});
