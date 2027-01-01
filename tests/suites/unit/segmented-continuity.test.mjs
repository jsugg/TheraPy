import assert from "node:assert/strict";
import test from "node:test";
import {setImmediate as tick} from "node:timers/promises";

import {createCaptureCore} from "../../../src/therapy/server/static/capture-v62/capture-core.js";
import {CAPTURE_RATE, normalizePcm} from "../../../src/therapy/server/static/capture-v62/capture-pcm.js";
import {OrderedDispatch} from "../../../src/therapy/server/static/capture-v62/ordered-dispatch.js";
import {VoiceOutbox} from "../../../src/therapy/server/static/capture-v62/voice-outbox.js";

const SESSION = "a".repeat(32);

function makeWaveform(samples, rate) {
  const out = new Int16Array(samples);
  for (let i = 0; i < samples; i++) {
    // Rich multi-harmonic non-periodic signal so any dropped, duplicated,
    // zero-filled, or resampler-reset sample at a segment boundary shows up immediately.
    const t = i / rate;
    const v = 0.45 * Math.sin(2 * Math.PI * 317 * t)
      + 0.30 * Math.sin(2 * Math.PI * 997 * t + 0.3)
      + 0.15 * Math.cos(2 * Math.PI * 1741 * t);
    out[i] = Math.max(-32767, Math.min(32767, Math.round(v * 24000)));
  }
  return out;
}

function concatInt16(arrays) {
  const total = arrays.reduce((sum, arr) => sum + arr.length, 0);
  const out = new Int16Array(total);
  let offset = 0;
  for (const arr of arrays) {
    out.set(arr, offset);
    offset += arr.length;
  }
  return out;
}

function buildCoreHarness() {
  const effects = [];
  const transfers = new Map();
  let core;
  const post = message => {
    if (message.type === "effect") {
      effects.push(message.effect);
      return;
    }
    if (message.type === "effect-start") {
      transfers.set(message.id, {manifest: message.effect, parts: new Map()});
      return;
    }
    if (message.type === "pcm") {
      const transfer = transfers.get(message.id);
      if (transfer) {
        let buf = transfer.parts.get(message.part);
        if (!buf) {
          buf = [];
          transfer.parts.set(message.part, buf);
        }
        buf.push({offset: message.offset, pcm: message.pcm});
      }
      core.receive({type: "pcm-accepted", id: message.id});
      return;
    }
    if (message.type === "effect-end") {
      const transfer = transfers.get(message.id);
      transfers.delete(message.id);
      if (!transfer) return;
      let partIndex = 0;
      const reassemble = spec => {
        const chunks = transfer.parts.get(partIndex++) ?? [];
        const full = new Int16Array(spec.length);
        for (const chunk of chunks) full.set(chunk.pcm, chunk.offset);
        return full;
      };
      const eff = {...transfer.manifest};
      if (eff.pcm) eff.pcm = reassemble(eff.pcm);
      if (eff.raw?.pcm) eff.raw = {...eff.raw, pcm: reassemble(eff.raw.pcm)};
      if (eff.parts) eff.parts = eff.parts.map(p => ({...p, pcm: reassemble(p.pcm)}));
      effects.push(eff);
    }
  };
  core = createCaptureCore({host: "test", post});
  return {core, effects};
}

for (const rate of [48000, 44100]) {
  test(`multi-segment rollover at ${rate} Hz matches single-pass normalizePcm bit-for-bit`, () => {
    const {core, effects} = buildCoreHarness();
    const port = {postMessage() {}, close() {}};
    const block = 128;
    const totalBlocks = Math.ceil((rate * 0.73) / block); // ~730 ms -> 3 rolled 200ms segments + 130ms tail
    const totalSamples = totalBlocks * block;
    const signal = makeWaveform((totalBlocks + 1) * block, rate);

    core.receive({type: "segment-policy", enabled: true});
    core.receive({type: "meter-policy", segmentSeconds: 0.2});
    core.receive({
      type: "attach", source: 1, epoch: "e1", timeKind: "render", rate, port,
      frameEpoch: "f1", sourceEpoch: "s1", tailUs: 0, atUs: 0,
    });
    core.receive({
      type: "arm", id: "latch-1", owner: "page", session: SESSION, pressUs: 0, deliveredUs: 0,
      mode: "manual", latched: true,
      frameMapping: {epoch: "f1", sourceEpoch: "s1", mappingValid: true, frameLow: 0, frameHigh: 0},
    });
    core.receive({type: "promote", id: "latch-1", mode: "hold", latched: true});
    core.receive({type: "policy", id: "latch-1", granted: true});

    for (let b = 0; b < totalBlocks; b++) {
      const first = b * block;
      port.onmessage({
        data: {
          type: "render-batch", protocolVersion: 4, sequence: b + 1,
          pcm: signal.slice(first, first + block), samples: block, filled: 1,
          frames: Float64Array.of(first), lengths: Uint32Array.of(block),
          present: Uint8Array.of(1), frameEpoch: "f1", sourceEpoch: "s1",
        },
      });
    }

    const segments = effects.filter(e => e.type === "segment-ready");
    assert.equal(segments.length, 3, `expected 3 rolled segments at ${rate} Hz, got ${segments.length}`);
    assert.deepEqual(segments.map(s => s.segmentIndex), [0, 1, 2]);

    // Release at the end of block `totalBlocks - 1`, then feed one more quantum so frame coverage advances.
    const releaseUs = Math.round((totalSamples * 1_000_000) / rate);
    core.receive({
      type: "release", id: "latch-1", atUs: releaseUs,
      frameMapping: {epoch: "f1", sourceEpoch: "s1", mappingValid: true, frameLow: totalSamples, frameHigh: totalSamples},
    });
    port.onmessage({
      data: {
        type: "render-batch", protocolVersion: 4, sequence: totalBlocks + 1,
        pcm: signal.slice(totalSamples, totalSamples + block), samples: block, filled: 1,
        frames: Float64Array.of(totalSamples), lengths: Uint32Array.of(block),
        present: Uint8Array.of(1), frameEpoch: "f1", sourceEpoch: "s1",
      },
    });
    core.receive({type: "input-barrier", atUs: releaseUs + 200_000});

    const pubs = effects.filter(e => e.type === "publication");
    assert.equal(pubs.length, 1, "expected final publication after release");
    assert.equal(pubs[0].segmentCount, 3);
    assert.equal(pubs[0].rate, CAPTURE_RATE);

    const stitched = concatInt16([...segments.map(s => s.pcm), pubs[0].pcm]);
    const oracle = normalizePcm(signal.subarray(0, pubs[0].end), rate);
    assert.equal(stitched.length, oracle.length, `stitched length ${stitched.length} != oracle ${oracle.length}`);
    assert.deepEqual(stitched, oracle, `stitched PCM diverged from single-pass reference at ${rate} Hz`);

    core.receive({type: "published", id: "latch-1", revision: pubs[0].revision});
    assert.ok(effects.some(e => e.type === "sealed" && e.id === "latch-1"));
    core.receive({type: "detach", source: 1});
  });
}

test("rolloverLatched refuses to commit zero-filled gaps and flags segmentFault as draft", () => {
  const {core, effects} = buildCoreHarness();
  const port = {postMessage() {}, close() {}};
  const rate = 48000;
  const block = 128;
  const totalBlocks = Math.ceil((rate * 0.5) / block);
  const signal = makeWaveform((totalBlocks + 1) * block, rate);

  core.receive({type: "segment-policy", enabled: true});
  core.receive({type: "meter-policy", segmentSeconds: 0.2});
  core.receive({
    type: "attach", source: 1, epoch: "e1", timeKind: "render", rate, port,
    frameEpoch: "f1", sourceEpoch: "s1", tailUs: 0, atUs: 0,
  });
  core.receive({
    type: "arm", id: "lossy-1", owner: "page", session: SESSION, pressUs: 0, deliveredUs: 0,
    mode: "manual", latched: true,
    frameMapping: {epoch: "f1", sourceEpoch: "s1", mappingValid: true, frameLow: 0, frameHigh: 0},
  });
  core.receive({type: "promote", id: "lossy-1", mode: "hold", latched: true});
  core.receive({type: "policy", id: "lossy-1", granted: true});

  let seq = 0;
  for (let b = 0; b < totalBlocks; b++) {
    const first = b * block;
    // Inject a dropped render quantum (missing frame at block 10 with continuous sequence).
    if (b === 10) continue;
    port.onmessage({
      data: {
        type: "render-batch", protocolVersion: 4, sequence: ++seq,
        pcm: signal.slice(first, first + block), samples: block, filled: 1,
        frames: Float64Array.of(first), lengths: Uint32Array.of(block),
        present: Uint8Array.of(1), dropped: b === 11 ? 1 : 0,
        frameEpoch: "f1", sourceEpoch: "s1",
      },
    });
  }

  assert.equal(
    effects.filter(e => e.type === "segment-ready").length,
    0,
    "rollover must refuse to commit a segment with a dropped render block",
  );

  const endFrame = totalBlocks * block;
  const releaseUs = Math.round((endFrame * 1_000_000) / rate);
  core.receive({
    type: "release", id: "lossy-1", atUs: releaseUs,
    frameMapping: {epoch: "f1", sourceEpoch: "s1", mappingValid: true, frameLow: endFrame, frameHigh: endFrame},
  });
  port.onmessage({
    data: {
      type: "render-batch", protocolVersion: 4, sequence: ++seq,
      pcm: signal.slice(endFrame, endFrame + block), samples: block, filled: 1,
      frames: Float64Array.of(endFrame), lengths: Uint32Array.of(block),
      present: Uint8Array.of(1), frameEpoch: "f1", sourceEpoch: "s1",
    },
  });
  core.receive({type: "input-barrier", atUs: releaseUs + 200_000});

  assert.equal(effects.filter(e => e.type === "publication").length, 0);
  const drafts = effects.filter(e => e.type === "draft" && e.id === "lossy-1");
  assert.equal(drafts.length, 1);
  assert.equal(drafts[0].segmentFault, "producer_drop");
  core.receive({type: "detach", source: 1});
});

test("VoiceOutbox preserves interrupted latched and segmentFault drafts instead of auto-discarding", async () => {
  const discarded = [];
  const posted = [];
  const records = [
    {
      durable: true,
      sending: false,
      record: {
        id: "interrupted-latch",
        owner: "page",
        session: SESSION,
        createdAt: Date.now(),
        effect: {type: "draft", disposition: "unsent-partial", latched: true, segmentCount: 2, pcm: new Int16Array([1, 2])},
      },
    },
    {
      durable: true,
      sending: false,
      record: {
        id: "faulted-seg",
        owner: "page",
        session: SESSION,
        createdAt: Date.now(),
        effect: {type: "draft", disposition: "unsent-incomplete", segmentFault: "producer_drop", segmentCount: 1, pcm: new Int16Array([3, 4])},
      },
    },
    {
      durable: true,
      sending: false,
      record: {
        id: "released-silent-tail",
        owner: "page",
        session: SESSION,
        createdAt: Date.now(),
        effect: {type: "draft", disposition: "unsent-incomplete", segmentCount: 2, pcm: new Int16Array(0)},
      },
    },
  ];
  const store = {
    storageState: "durable",
    subscribe: () => () => {},
    items: () => records,
    discard: id => discarded.push(id),
    prepareDelivery: async (id, session) => ({
      turnId: id, session, pcm: new Int16Array(0), persona: "luna", accountId: null,
      captureMode: "manual", segmentCount: 2,
    }),
  };
  const outbox = new VoiceOutbox({
    store,
    publications: async () => [],
    route: () => ({owner: "page", session: SESSION}),
    accountId: () => null,
    post: async intent => {
      posted.push(intent);
      return "accepted";
    },
    settled: () => {},
  });
  outbox.pump();
  await tick();
  await tick();
  outbox.close();

  assert.deepEqual(
    posted.map(p => ({id: p.id, segmentCount: p.segmentCount})),
    [{id: "released-silent-tail", segmentCount: 2}],
  );
  assert.deepEqual(
    discarded,
    ["released-silent-tail"],
    "interrupted latched and segmentFault drafts must NEVER be auto-discarded by VoiceOutbox",
  );
});

test("OrderedDispatch routes segmented intents strictly via finalize HTTP and rearms backoff on peer swap", async () => {
  const posts = [];
  const streamBegins = [];
  let postResult = false;
  const dispatch = new OrderedDispatch({
    post: async intent => {
      posts.push(intent);
      return postResult;
    },
    stream: {
      ready: true,
      supportsPauseCheck: false,
      negotiate() {},
      begin(row) { streamBegins.push(row.id); return true; },
      append() { return true; },
      publish: async () => true,
      release() {},
      cancel() {},
      stop() {},
      draining: () => false,
    },
  });
  dispatch.join({v62: [], legacy: []});
  const peer1 = {lease: "p1", owner: "page", session: SESSION, channel: {readyState: "open", send() {}}};
  dispatch.setPeer(peer1);
  dispatch.allowStream("p1", ["voice_stream_v2"], true);
  dispatch.reserve({id: "seg-turn", owner: "page", session: SESSION, captureMode: "manual", live: true});

  const published = dispatch.publish({
    id: "seg-turn",
    owner: "page",
    session: SESSION,
    digest: "d1",
    rate: CAPTURE_RATE,
    pcm: new Int16Array(0), // Empty final tail is valid when segmentCount > 0
    segmentCount: 2,
    captureMode: "manual",
  });
  assert.equal(published, true);
  assert.deepEqual(streamBegins, [], "segmented intent must never open WS v2 stream");
  await tick();
  assert.equal(posts.length, 1, "first finalize attempt should fire immediately");
  assert.equal(posts[0].segmentCount, 2);

  // While backed off after transient failure, swapping to a new peer MUST rearm and retry immediately!
  postResult = true;
  const peer2 = {lease: "p2", owner: "page", session: SESSION, channel: {readyState: "open", send() {}}};
  dispatch.setPeer(peer2);
  await tick();
  await tick();
  assert.equal(posts.length, 2, "peer swap must rearm backed-off segmented finalize");
});
