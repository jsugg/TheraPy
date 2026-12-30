// Hands-free Smart Turn endpointing in the capture core: a pause asks whether the thought is
// complete, the recording stays open while it is asked, and the cut is always the pause's own.
import assert from 'node:assert/strict';
import test, {after} from 'node:test';
import {readFileSync} from 'node:fs';
import {MessageChannel} from 'node:worker_threads';
import {createCaptureCore} from '../../../src/therapy/server/static/capture-v62/capture-core.js';
import {turnDecision, SMART_TURN_TIMEOUT_MS} from '../../../src/therapy/server/static/capture-v62/capture-runtime.js';
import {loadSileroVad, VAD_FRAME} from '../../../src/therapy/server/static/capture-v62/silero-vad.js';
import {PcmResampler, floatToPcm16} from '../../../src/therapy/server/static/capture-v61/mic-capture-pcm.js';
import {encodeMuLaw, normalizePcm} from '../../../src/therapy/server/static/capture-v62/capture-pcm.js';

const STATIC = new URL('../../../src/therapy/server/static/', import.meta.url);
const AUDIO = new URL('../../data/audio/', import.meta.url);
const silero = loadSileroVad({model: readFileSync(new URL('vendor/vad/silero_vad_v6.onnx', STATIC))});
const rigs = [];
after(() => { for (const r of rigs) r.close(); });

const settle = () => new Promise(resolve => setImmediate(resolve));
const sleep = ms => new Promise(resolve => setTimeout(resolve, ms));
const POLICIES = {quick: [700, 1800], normal: [1200, 3200], patient: [2500, 5000], extra_patient: [4000, 8000]};

// One render source fed sample-exact PCM16, with the page's part played the way voice-dock.js
// and capture-runtime.js play it: an onset arms a hands-free turn, an endpoint releases it, and
// each turn-check is answered by `answer(check, index)` after `lag` batches. `smartTurn: false`
// is a page with no checker wired.
function rig(rate, {loadVad = () => silero, smartTurn = true, endpoint = 'normal', answer = () => 'commit', lag = 2,
  gesture = 'hands-free', handsFree = true, simulateRequestTimeout = false, earlyCommitThreshold, stream = false} = {}) {
  const effects = [], input = [], checks = [], queued = [];
  let receiving = null;
  let runner = null, revision = 0, open = null, turns = 0, seenOnsets = 0, seenEndpoints = 0;
  const core = createCaptureCore({host: 'test', loadVad: () => {
    const loading = loadVad();
    Promise.resolve(loading).then(value => { runner = value; }, () => {});
    return loading;
  }, post(message, transfer) {
    if (message.type === 'effect' || message.type === 'effect-start') {
      const effect = {...message.effect, atSample: input.length, atMs: performance.now()};
      effects.push(effect);
      if (message.type === 'effect-start') receiving = effect.received = [];
      if (message.effect.type === 'turn-check') {
        assert.ok(message.effect.pcm instanceof ArrayBuffer, 'turn-check PCM is not an ArrayBuffer');
        assert.ok(transfer?.includes(message.effect.pcm), 'turn-check PCM is not transferred');
        const check = {...message.effect, atSample: input.length, atMs: performance.now()};
        checks.push(check);
        const budget = Math.ceil((check.timeoutMs ?? 350) * rate / 128000);
        const overdue = simulateRequestTimeout && lag > budget;
        const decision = overdue ? 'commit' : answer(check, checks.length - 1);
        if (decision !== null) queued.push({check, decision, due: overdue ? budget : lag});
      }
    }
    if (message.type === 'stream-pcm') effects.push({...message.effect, type: 'stream-pcm'});
    if (message.type === 'pcm') {
      receiving.push(...message.pcm);
      core.receive({type: 'pcm-accepted', id: message.id});
    }
  }});
  const {port1, port2} = new MessageChannel();
  core.receive({type: 'attach', source: 1, epoch: 'e', timeKind: 'render', rate, port: port1,
    frameEpoch: 'f', sourceEpoch: 's', tailUs: 100000, atUs: 0});
  const [endpointMs, endpointCapMs] = POLICIES[endpoint];
  core.receive({type: 'meter-policy', handsFree, endpointMs, endpointCapMs, earlyCommitThreshold, ...(smartTurn ? {smartTurn: true} : {})});
  const send = event => core.receive({...event, revision: ++revision});
  let seenPublications = 0;
  const page = () => {
    // The page takes each publication as the dispatcher does, which ends its turn's proposals.
    const publications = effects.filter(e => e.type === 'publication');
    for (; seenPublications < publications.length; seenPublications++) {
      const publication = publications[seenPublications];
      if (publication.revision !== revision) continue;
      publication.published = true;
      core.receive({type: 'published', id: publication.id, revision});
    }
    for (const item of queued) if (item.due-- === 0) {
      const result = typeof item.decision === 'string' ? {decision: item.decision} : item.decision;
      core.receive({type: 'turn-check-result', id: item.check.id, checkId: item.check.checkId, ...result});
    }
    queued.splice(0, queued.length, ...queued.filter(item => item.due >= 0));
    const onsets = r.detector('onset'), endpoints = r.detector('endpoint');
    for (; seenOnsets < onsets.length; seenOnsets++) {
      if (gesture !== 'hands-free' || open) continue;
      const onset = onsets[seenOnsets];
      open = `T${++turns}`;
      send({type: 'arm', id: open, mode: 'auto', owner: 'o', session: 's', nativeUs: onset.nativeUs, source: 1,
        deliveredUs: onset.nativeUs, pressSample: onset.sample});
      send({type: 'promote', id: open, mode: 'hands-free'});
      if (stream) send({type: 'stream-capture', id: open, enabled: true});
      send({type: 'policy', id: open, granted: true});
    }
    for (; seenEndpoints < endpoints.length; seenEndpoints++) {
      if (!open) continue;
      const endpoint = endpoints[seenEndpoints];
      send({type: 'release', id: open, nativeUs: endpoint.nativeUs, source: 1, releaseSample: endpoint.sample});
      open = null;
    }
  };
  let sequence = 0, closed = false;
  const pending = [];
  const r = {
    rate, effects, input, checks, core,
    get at() { return input.length + pending.length; },
    async ready() {
      for (let i = 0; i < 200 && !r.vadState(); i++) await sleep(5);
      return r.vadState();
    },
    vadState() { return effects.findLast(e => e.type === 'diagnostic' && e.name === 'capture.vad')?.state; },
    // A push-to-talk tap: the owner's press opens the turn before any word, and an endpoint ends it.
    tap() {
      open = `T${++turns}`;
      send({type: 'arm', id: open, mode: 'manual', owner: 'o', session: 's', pressSample: input.length,
        nativeUs: 0, source: 1, deliveredUs: 0});
      send({type: 'promote', id: open, mode: 'tap'});
      send({type: 'policy', id: open, granted: true});
    },
    async feed(pcm, {realTime = false} = {}) {
      const start = {atSample: input.length, atMs: performance.now()};
      for (const value of pcm) pending.push(value);
      while (pending.length >= 128) {
        const batch = Int16Array.from(pending.splice(0, 128));
        const first = input.length;
        input.push(...batch);
        port1.onmessage({data: {type: 'render-batch', protocolVersion: 4, sequence: ++sequence, pcm: batch,
          samples: 128, filled: 1, frames: Float64Array.of(first), lengths: Uint32Array.of(128),
          present: Uint8Array.of(1), frameEpoch: 'f', sourceEpoch: 's'}});
        await runner?.idle?.();
        await settle();
        page();
        if (realTime) {
          // Pace by sample position so processing time does not accumulate between microphone batches.
          const anchor = checks.at(-1) ?? start;
          const next = anchor.atMs + (input.length + 128 - anchor.atSample) * 1000 / rate;
          if (next > performance.now()) await sleep(Math.ceil(next - performance.now()));
        }
      }
      await runner?.idle?.();
      await settle();
      page();
    },
    detector(edge) { return effects.filter(e => e.type === 'detector' && e.edge === edge); },
    // Every turn sealed, with the samples it published.
    async finish() {
      if (open) {
        send({type: 'release', id: open, atUs: 1e12, source: 1, releaseSample: input.length});
        open = null;
      }
      await r.feed(new Int16Array(Math.round(rate * 0.3)));
      core.receive({type: 'input-barrier', atUs: 1e12});
      await settle();
      page();
      r.close();
      return effects.filter(e => e.type === 'publication' && e.published)
        .map(publication => ({...publication, pcm: publication.received}));
    },
    faults() { return effects.filter(e => e.type === 'fault'); },
    close() {
      if (closed) return;
      closed = true;
      core.receive({type: 'detach', source: 1});
      port2.close();
    },
  };
  rigs.push(r);
  return r;
}

function wav(name) {
  const bytes = readFileSync(new URL(name, AUDIO));
  let at = 12, data = null;
  while (at < bytes.length) {
    const id = bytes.toString('ascii', at, at + 4), size = bytes.readUInt32LE(at + 4);
    if (id === 'fmt ') assert.equal(bytes.readUInt32LE(at + 12), 16000);
    if (id === 'data') data = new Int16Array(bytes.buffer.slice(bytes.byteOffset + at + 8, bytes.byteOffset + at + 8 + size));
    at += 8 + size + (size & 1);
  }
  return data;
}

const silence = (rate, ms) => new Int16Array(Math.round(rate * ms / 1000));
const at = (pcm, rate) => rate === 16000 ? pcm : new PcmResampler(16000, rate).push(pcm);
const tone = (rate, ms) => floatToPcm16(Float32Array.from({length: Math.round(rate * ms / 1000)},
  (_, i) => 0.18 * Math.SQRT2 * Math.sin(2 * Math.PI * 440 * i / rate)));
const audibleRange = (pcm, offset) => {
  const loud = v => Math.abs(v) > 0.01 * 32768;
  let last = pcm.length - 1;
  while (last >= 0 && !loud(pcm[last])) last--;
  return [offset + pcm.findIndex(loud), offset + last + 1];
};

// A runner whose stream scores frame k as probs[k], so every edge lands on a known frame.
function scripted(probs) {
  let queue = Promise.resolve();
  return () => Promise.resolve({
    stream() {
      let k = 0;
      return {run() {
        const index = k++;
        const result = queue.then(() => probs[index] ?? 0);
        queue = result;
        return result;
      }};
    },
    idle: () => queue,
  });
}
const run = (value, count) => Array(count).fill(value);

// The published turns must be the input itself, at the capture rate: no sample changed,
// dropped, repeated or added.
function assertLossless(r, turn) {
  const expected = normalizePcm(Int16Array.from(r.input.slice(turn.first, turn.end)), r.rate);
  assert.equal(turn.pcm.length, expected.length, 'a turn published another length than it spans');
  const differs = turn.pcm.findIndex((value, i) => value !== expected[i]);
  assert.equal(differs, -1, `published PCM differs from the input at sample ${differs} of the turn`);
}

for (const rate of [16000, 48000]) {
  test(`${rate} Hz: "extend" keeps one thought with a 1.8 s pause in one recording, sample for sample`, async () => {
    const speech1 = at(wav('one_sentence_16k.wav'), rate), speech2 = at(wav('dia-largo.wav'), rate);
    const play = async r => {
      assert.equal(await r.ready(), 'ready');
      await r.feed(silence(rate, 500));
      const first = audibleRange(speech1, r.at);
      await r.feed(speech1);
      await r.feed(silence(rate, 1800));
      const second = audibleRange(speech2, r.at);
      await r.feed(speech2);
      await r.feed(silence(rate, 2500));
      return [first, second];
    };

    // Without Smart Turn the static timer cuts the thought in two at the pause.
    const unchecked = rig(rate, {smartTurn: false});
    await play(unchecked);
    assert.equal((await unchecked.finish()).length, 2, 'the fixture does not reproduce the split');

    const r = rig(rate, {answer: (check, index) => index === 0 ? 'extend' : 'commit'});
    const [[start], [, end]] = await play(r);
    const turns = await r.finish();
    assert.deepEqual(r.faults(), []);
    assert.equal(r.checks.length, 2, JSON.stringify(r.checks.map(c => c.atSample)));
    assert.equal(turns.length, 1, `one thought became ${turns.length} recordings`);
    const [turn] = turns;
    assert.ok(turn.first <= start, `the turn starts at ${turn.first}, after its first syllable at ${start}`);
    assert.ok(turn.end >= end, `the turn ends at ${turn.end}, before its last syllable at ${end}`);
    assertLossless(r, turn);
    // The check hears the open turn at 16 kHz, up to the pause onset, at most 6 s of it.
    for (const check of r.checks) {
      assert.equal(check.pcm.byteLength % 2, 0);
      assert.ok(check.pcm.byteLength > 0 && check.pcm.byteLength <= 6 * 16000 * 2, `${check.pcm.byteLength} bytes`);
      assert.equal(check.id, 'T1');
    }
    const heard = new Int16Array(r.checks[0].pcm);
    const lastVoice = unchecked.detector('endpoint')[0].sample - frames(1200) * rate / 16000;
    const source = Int16Array.from(r.input.slice(0, lastVoice));
    const expected = rate === 16000 ? source : new PcmResampler(rate, 16000).push(source);
    const tail = Math.min(heard.length, expected.length) - 400;
    const offset = expected.length - heard.length;
    let energy = 0, error = 0;
    for (let i = 0; i < tail; i++) {
      energy += expected[offset + i] ** 2;
      error += (heard[i] - expected[offset + i]) ** 2;
    }
    assert.ok(energy > 0 && error / energy < 1e-3, `the check heard other audio than the turn (${error / energy})`);
  });
}

test('the energy detector, when the VAD cannot load, keeps the thought in one recording the same way', async () => {
  const play = async r => {
    assert.equal(await r.ready(), 'failed');
    await r.feed(silence(16000, 500));
    await r.feed(tone(16000, 600));
    await r.feed(silence(16000, 1800));
    await r.feed(tone(16000, 600));
    await r.feed(silence(16000, 2500));
  };
  const failing = () => Promise.reject(new Error('wasm blocked'));
  const unchecked = rig(16000, {loadVad: failing, smartTurn: false});
  await play(unchecked);
  assert.equal((await unchecked.finish()).length, 2);
  const r = rig(16000, {loadVad: failing, answer: (check, index) => index === 0 ? 'extend' : 'commit'});
  await play(r);
  const turns = await r.finish();
  assert.equal(r.checks.length, 2);
  assert.equal(turns.length, 1);
  assertLossless(r, turns[0]);
});

// Scripted: an onset at frame 1, voice through frame 5, then quiet.
const VOICED = [0, ...run(0.9, 5)];
const LAST_VOICE = VOICED.length * VAD_FRAME;
const frames = ms => Math.ceil(ms * 16 / VAD_FRAME) * VAD_FRAME;

test('the browser sends the golden µ-law codes and only the last six seconds', () => {
  const tail = Int16Array.of(0, 1000, -1000, 32767, -32768);
  const samples = new Int16Array(8 * 16000);
  samples.fill(15000, 0, 2 * 16000);
  samples.set(tail, samples.length - tail.length);
  const encoded = encodeMuLaw(samples.buffer);
  assert.equal(encoded.length, 6 * 16000);
  assert.ok(encoded.subarray(0, -tail.length).every(code => code === 0xff));
  assert.deepEqual([...encoded.subarray(-tail.length)], [0xff, 0xce, 0x4e, 0x80, 0x00]);
});

async function scriptedTurn(options, {quietMs = 7000, realTime = false} = {}) {
  const r = rig(16000, {loadVad: scripted([...VOICED, ...run(0, 1000)]), ...options});
  assert.equal(await r.ready(), 'ready');
  await r.feed(tone(16000, VOICED.length * 32));
  await r.feed(silence(16000, quietMs), {realTime});
  return r;
}

for (const latency of [650, 965, 1167]) test(`a ${latency} ms response keeps a 1.8 s thinking pause inside one recording`, async () => {
  const probs = [...VOICED, ...run(0, 56), ...run(0.9, 20), ...run(0, 80)];
  const r = rig(16000, {loadVad: scripted(probs), lag: Math.ceil(latency / 8),
    simulateRequestTimeout: true, answer: (_check, index) => index === 0 ? 'extend' : 'commit'});
  assert.equal(await r.ready(), 'ready');
  await r.feed(tone(16000, VOICED.length * 32));
  await r.feed(silence(16000, 56 * 32));
  await r.feed(tone(16000, 20 * 32));
  await r.feed(silence(16000, 80 * 32));
  const turns = await r.finish();
  assert.equal(turns.length, 1, 'the slow probe split one thought into two recordings');
  assert.equal(r.checks.length, 2);
  assert.equal(r.checks[0].atSample, LAST_VOICE + frames(500));
  assert.equal(turns[0].end, (VOICED.length + 56 + 20) * VAD_FRAME + frames(1200));
  assertLossless(r, turns[0]);
});

test('resuming at about 700 ms aborts the probe and ignores its late commit', async () => {
  const probs = [...VOICED, ...run(0, 22), ...run(0.9, 20), ...run(0, 80)];
  const r = rig(16000, {loadVad: scripted(probs), lag: Math.ceil(650 / 8)});
  assert.equal(await r.ready(), 'ready');
  await r.feed(tone(16000, probs.length * 32));
  assert.equal(r.checks.length, 2);
  const [cancelled] = r.effects.filter(e => e.type === 'turn-check-cancel');
  assert.equal(cancelled?.checkId, r.checks[0].checkId);
  assert.equal(cancelled.atSample, (VOICED.length + 23) * VAD_FRAME);
  const turns = await r.finish();
  assert.equal(turns.length, 1);
  assert.equal(turns[0].end, (VOICED.length + 22 + 20) * VAD_FRAME + frames(1200));
  assertLossless(r, turns[0]);
});

test('a commit received within 700 ms adds no endpoint latency', async () => {
  const r = await scriptedTurn({lag: Math.ceil(650 / 8)});
  assert.equal(r.checks[0].atSample, LAST_VOICE + frames(500));
  const [ended] = r.detector('endpoint');
  const boundary = LAST_VOICE + frames(1200);
  assert.equal(ended.atSample, boundary);
  assert.equal(ended.sample, boundary);
});

for (const [name, [endpointMs]] of Object.entries(POLICIES)) {
  test(`${name}: "commit" seals at the pause's own sample, with no silence past it`, async () => {
    const reference = await scriptedTurn({endpoint: name, smartTurn: false});
    const [unchecked] = reference.detector('endpoint');
    assert.equal(unchecked.sample, LAST_VOICE + frames(endpointMs));
    // The answer comes 40 batches (320 ms) of audio after the early probe.
    const r = await scriptedTurn({endpoint: name, answer: () => 'commit', lag: 40});
    const endpoints = r.detector('endpoint');
    assert.equal(endpoints.length, 1);
    assert.equal(r.checks.length, 1);
    assert.equal(r.checks[0].atSample, LAST_VOICE + frames(500));
    assert.ok(endpoints[0].atSample >= r.checks[0].atSample + 40 * 128, 'the turn ended before the answer');
    assert.equal(endpoints[0].sample, unchecked.sample, 'the cut moved off the pause');
    assert.equal(endpoints[0].nativeUs, unchecked.nativeUs);
    const [turn] = await r.finish();
    assert.equal(turn.end, unchecked.sample);
    assertLossless(r, turn);
  });

  test(`${name}: "extend" with nothing more said seals at the cap, cut at the pause`, async () => {
    const [, capMs] = POLICIES[name];
    const reference = await scriptedTurn({endpoint: name, smartTurn: false});
    const [unchecked] = reference.detector('endpoint');
    const r = await scriptedTurn({endpoint: name, answer: () => 'extend'}, {quietMs: capMs + 200});
    const endpoints = r.detector('endpoint');
    assert.equal(endpoints.length, 1, 'the extended turn never ended');
    assert.equal(r.checks.length, 1, 'the cap asked again');
    assert.equal(endpoints[0].sample, unchecked.sample, 'the cut moved off the pause');
    const capSample = LAST_VOICE + frames(capMs);
    assert.ok(endpoints[0].atSample >= capSample && endpoints[0].atSample < capSample + 2 * VAD_FRAME,
      `ended with ${endpoints[0].atSample} samples read, the cap is at ${capSample}`);
    const [turn] = await r.finish();
    assert.equal(turn.end, unchecked.sample);
  });
}

for (const [endpoint, [base, cap]] of Object.entries(POLICIES)) {
  test(`${endpoint}: failed and pending checks wait for captured quiet, preserving the original cut`, async () => {
    const fallback = Math.min(base + 800, cap);
    for (const provenance of ['offline', 'unavailable', 'timeout', 'error', null]) {
      const r = await scriptedTurn({endpoint, lag: provenance === 'error' ? Math.ceil((base - 250) / 8) : 2,
        answer: () => provenance && {decision: 'commit', provenance}}, {quietMs: fallback + 200});
      const [cut] = r.detector('endpoint');
      assert.equal(cut?.atSample, LAST_VOICE + frames(fallback), provenance);
      assert.equal(cut.sample, LAST_VOICE + frames(base));
      assert.equal(r.checks[0].timeoutMs, fallback - 500);
      if (provenance === null) assert.equal(r.effects.find(e => e.type === 'turn-check-cancel')?.expired, true);
      r.close();
    }
  });
}

test('a delayed page cannot force an endpoint while microphone frames are paused', async () => {
  const r = await scriptedTurn({answer: () => null}, {quietMs: 1300});
  await sleep(320);
  assert.equal(r.detector('endpoint').length, 0);
  await r.feed(silence(16000, 800));
  assert.equal(r.detector('endpoint')[0].atSample, LAST_VOICE + frames(2000));
});

test('a check the page never answers fails open to the pause within its bound', async () => {
  const reference = await scriptedTurn({smartTurn: false});
  const [unchecked] = reference.detector('endpoint');
  const r = await scriptedTurn({answer: () => null}, {quietMs: 2400, realTime: true});
  assert.equal(r.checks.length, 1);
  const endpoints = r.detector('endpoint');
  assert.equal(endpoints.length, 1, 'a hung check held the recording open');
  assert.equal(SMART_TURN_TIMEOUT_MS, 1500);
  assert.equal(endpoints[0].atSample, LAST_VOICE + frames(2000));
  const waited = endpoints[0].atMs - r.checks[0].atMs;
  assert.ok(waited >= SMART_TURN_TIMEOUT_MS && waited <= SMART_TURN_TIMEOUT_MS + 200, `failed open after ${waited} ms`);
  assert.equal(endpoints[0].sample, unchecked.sample);
});

test('the page turns timeout, error, offline and any odd answer into "commit", and only "extend" into extend', async () => {
  const hung = () => new Promise(() => {});
  const started = performance.now();
  assert.equal(await turnDecision(hung, new ArrayBuffer(2)), 'commit');
  const waited = performance.now() - started;
  assert.ok(waited >= SMART_TURN_TIMEOUT_MS - 5 && waited < SMART_TURN_TIMEOUT_MS + 100, `${waited} ms`);
  let aborted = false;
  await turnDecision((pcm, signal) => new Promise(() => { signal.addEventListener('abort', () => { aborted = true; }); }),
    new ArrayBuffer(2));
  assert.ok(aborted, 'the hung request was never aborted');
  assert.equal(await turnDecision(() => Promise.reject(new TypeError('offline')), new ArrayBuffer(2)), 'commit');
  assert.equal(await turnDecision(() => { throw new Error('sync'); }, new ArrayBuffer(2)), 'commit');
  for (const odd of [undefined, null, 'EXTEND', {decision: 'extend'}, 'maybe']) {
    assert.equal(await turnDecision(() => Promise.resolve(odd), new ArrayBuffer(2)), 'commit', String(odd));
  }
  assert.equal(await turnDecision(() => Promise.resolve('extend'), new ArrayBuffer(2)), 'extend');
  assert.equal(await turnDecision(() => Promise.resolve('commit'), new ArrayBuffer(2)), 'commit');
});

test('cancelling a probe aborts its pending upload immediately', async () => {
  const controller = new AbortController();
  let upload;
  const pending = turnDecision((_pcm, signal) => {
    upload = signal;
    return new Promise(() => {});
  }, new ArrayBuffer(2), SMART_TURN_TIMEOUT_MS, controller);
  await settle();
  assert.equal(upload.aborted, false);
  controller.abort();
  assert.equal(upload.aborted, true);
  assert.equal(await pending, 'commit');
});

test('a stale "commit" for a pause the owner spoke through never cuts the resumed speech', async () => {
  // Voice, a pause long enough to ask, voice again before the answer, then a pause that ends it.
  const probs = [...VOICED, ...run(0, 43), ...run(0.9, 30), ...run(0, 200)];
  const r = rig(16000, {loadVad: scripted(probs), lag: 117, answer: () => 'commit'});
  assert.equal(await r.ready(), 'ready');
  await r.feed(tone(16000, probs.length * 32));
  const endpoints = r.detector('endpoint');
  assert.equal(r.checks.length, 2);
  assert.notEqual(r.checks[0].checkId, r.checks[1].checkId);
  assert.equal(endpoints.length, 1, JSON.stringify(endpoints.map(e => e.sample)));
  const resumedEnd = (VOICED.length + 43 + 30) * VAD_FRAME;
  assert.equal(endpoints[0].sample, resumedEnd + frames(1200), 'the turn was cut at the first pause');
  const turns = await r.finish();
  assert.equal(turns.length, 1);
  assertLossless(r, turns[0]);
});

test('skipped circuit-open probes preserve the ninth pause and the remaining network budget', async () => {
  const pause = [...run(0, 45), ...run(0.9, 10)];
  const probs = [...VOICED, ...Array(10).fill(pause).flat(), ...run(0, 100)];
  const r = rig(16000, {loadVad: scripted(probs), answer: (_, i) =>
    i < 2 ? {provenance: 'unavailable'} : i < 9 ? {provenance: 'circuit_open'} : 'extend'});
  assert.equal(await r.ready(), 'ready');
  await r.feed(tone(16000, (VOICED.length + 10 * pause.length) * 32));
  assert.equal(r.detector('endpoint').length, 0);
  assert.equal(r.checks.length, 10);
  assert.ok(r.checks.every(c => c.id === 'T1'));
  await r.feed(silence(16000, 3400));
  const [turn] = await r.finish();
  assertLossless(r, turn);
});

test('each pause of one monologue asks again, up to eight, then the static timer ends it', async () => {
  const pause = [...run(0, 45), ...run(0.9, 10)];
  const probs = [...VOICED, ...Array(12).fill(pause).flat(), ...run(0, 200)];
  const r = rig(16000, {loadVad: scripted(probs), answer: () => 'extend'});
  assert.equal(await r.ready(), 'ready');
  await r.feed(tone(16000, (VOICED.length + 8 * pause.length + 45) * 32));
  assert.equal(r.detector('onset').length, 1);
  assert.equal(r.checks.length, 8);
  assert.equal(new Set(r.checks.map(c => c.checkId)).size, 8);
  assert.ok(r.checks.every(c => c.id === 'T1'));
  const ninthPause = (VOICED.length + 8 * pause.length) * VAD_FRAME;
  assert.deepEqual(r.detector('endpoint').map(e => e.sample), [ninthPause + frames(1200)]);
});

test('push-to-talk taps never ask, in either listening mode, and end exactly where they did', async () => {
  for (const handsFree of [false, true]) {
    const reference = rig(16000, {loadVad: scripted([...VOICED, ...run(0, 1000)]), gesture: 'tap', smartTurn: false, handsFree});
    const r = rig(16000, {loadVad: scripted([...VOICED, ...run(0, 1000)]), gesture: 'tap', handsFree});
    for (const each of [reference, r]) {
      if (handsFree) assert.equal(await each.ready(), 'ready');
      each.tap();
      await each.feed(tone(16000, VOICED.length * 32));
      await each.feed(silence(16000, 4000));
    }
    assert.deepEqual(r.checks, [], `hands-free ${handsFree}: a tap asked Smart Turn`);
    assert.deepEqual(r.detector('endpoint').map(e => e.sample), reference.detector('endpoint').map(e => e.sample));
  }
});

test('a turn the microphone stops feeding during a check still ends, at the pause', async () => {
  const reference = await scriptedTurn({smartTurn: false});
  const [unchecked] = reference.detector('endpoint');
  const r = rig(16000, {loadVad: scripted([...VOICED, ...run(0, 1000)]), answer: () => 'extend'});
  assert.equal(await r.ready(), 'ready');
  await r.feed(tone(16000, VOICED.length * 32));
  await r.feed(silence(16000, 1300));
  assert.equal(r.checks.length, 1);
  await sleep(1200 + 150 + 200);
  assert.deepEqual(r.detector('endpoint').map(e => e.sample), [unchecked.sample]);
});

const confidentCommit = {decision: 'commit', probability: 0.99, provenance: 'model'};

test('normal early commit waits for 700 ms and seals the current quiet sample', async () => {
  for (const lag of [2, 40]) {
    const r = await scriptedTurn({earlyCommitThreshold: 0.98, answer: () => confidentCommit, lag}, {quietMs: 1500});
    const [cut] = r.detector('endpoint');
    const readyAt = r.checks[0].atSample + lag * 128;
    assert.equal(cut.sample, Math.max(LAST_VOICE + frames(700), Math.floor(readyAt / VAD_FRAME) * VAD_FRAME));
    const [turn] = await r.finish();
    assert.equal(turn.end, cut.sample);
    assertLossless(r, turn);
  }
});

test('only normal with an explicit threshold and confident model provenance cuts early', async () => {
  const cases = [
    ...[undefined, null, true, 0, -1, 1.01, Infinity, NaN, '0.98'].map(earlyCommitThreshold =>
      ({earlyCommitThreshold})),
    ...['quick', 'patient', 'extra_patient'].map(endpoint => ({endpoint, earlyCommitThreshold: 0.98})),
    ...['timeout', 'abort', 'offline', 'error', 'legacy'].map(provenance =>
      ({earlyCommitThreshold: 0.98, answer: () => ({...confidentCommit, provenance})})),
    {earlyCommitThreshold: 0.98, answer: () => 'commit'},
    {earlyCommitThreshold: 0.98, answer: () => ({...confidentCommit, decision: 'cut'})},
    {earlyCommitThreshold: 0.98, answer: () => ({...confidentCommit, probability: 0.97})},
    {earlyCommitThreshold: 0.98, answer: () => ({...confidentCommit, probability: Infinity})},
  ];
  for (const options of cases) {
    const r = await scriptedTurn({answer: () => confidentCommit, ...options}, {quietMs: 4300});
    assert.deepEqual(r.detector('endpoint').map(e => e.sample),
      [LAST_VOICE + frames(POLICIES[options.endpoint ?? 'normal'][0])], JSON.stringify(options));
    r.close();
  }
});

test('speech before the early commit floor preserves the whole recording', async () => {
  const probs = [...VOICED, ...run(0, 20), ...run(0.9, 10), ...run(0, 50)];
  const r = rig(16000, {loadVad: scripted(probs), earlyCommitThreshold: 0.98, answer: () => confidentCommit});
  assert.equal(await r.ready(), 'ready');
  await r.feed(tone(16000, probs.length * 32));
  const turns = await r.finish();
  assert.equal(turns.length, 1);
  assert.equal(turns[0].end, (VOICED.length + 30) * VAD_FRAME + frames(700));
  assertLossless(r, turns[0]);
});

test('a streamed probe names the exact last-voice sample and retains byte-identical WS and HTTP fallback audio', async () => {
  for (const rate of [16000, 44100, 48000]) {
    // 1.5 s leading silence forces a nonzero look-back offset (`first > 0`) on stream-pcm.
    const leadFrames = Math.round(1500 / 32);
    const probs = [...run(0, leadFrames), ...VOICED, ...run(0, 60)];
    const r = rig(rate, {stream: true, loadVad: scripted(probs)});
    assert.equal(await r.ready(), 'ready');
    await r.feed(silence(rate, leadFrames * 32));
    await r.feed(tone(rate, VOICED.length * 32));
    await r.feed(silence(rate, 1300));
    const chunks = r.effects.filter(e => e.type === 'stream-pcm');
    assert.ok(chunks.length > 0, `${rate} Hz: expected live stream-pcm chunks`);
    const first = chunks[0].first;
    assert.ok(first > 0, `${rate} Hz: expected nonzero look-back offset, got ${first}`);
    const streamed = Int16Array.from(chunks.flatMap(chunk => [...chunk.pcm]));
    const [probe] = r.checks;
    assert.ok(probe?.streamSpan, `${rate} Hz: expected streamSpan on probe`);
    const {firstSample, endSample} = probe.streamSpan;
    const expectedEnd = (leadFrames + VOICED.length) * VAD_FRAME - Math.round(first * 16000 / rate);
    assert.equal(firstSample, 0, `${rate} Hz: firstSample`);
    assert.equal(endSample, expectedEnd, `${rate} Hz: endSample`);
    const wsSlice = streamed.slice(firstSample, endSample);
    const httpPcm = new Int16Array(probe.pcm);
    assert.deepEqual([...httpPcm], [...wsSlice], `${rate} Hz: HTTP fallback PCM diverged from WS spooled slice`);
    assert.deepEqual([...encodeMuLaw(probe.pcm)], [...encodeMuLaw(wsSlice.buffer)],
      `${rate} Hz: HTTP fallback mu-law diverged from WS spooled mu-law`);
  }
});

test('native relay stall padding cannot defeat the 700 ms early-commit floor', () => markedPause(false));
test('a degraded pause needs two seconds of captured quiet despite 300 ms of relay padding', () => markedPause(true));

async function markedPause(degraded) {
  const MOD = 2 ** 24;
  const tag = index => (index % MOD + 1) / MOD;
  const effects = [];
  const checks = [];
  const queued = [];
  let runner = null;
  let revision = 0;
  let open = null;
  let seenOnsets = 0;
  let seenEndpoints = 0;
  const quietBeforeResume = degraded ? 55 : 21;
  const stallPadding = degraded ? 4800 : 512;
  const probs = [...VOICED, ...run(0, quietBeforeResume), ...run(0.9, 10), ...run(0, 70)];
  const answer = degraded ? {provenance: 'unavailable', decision: 'commit'} : confidentCommit;
  const core = createCaptureCore({
    host: 'test',
    loadVad: () => {
      const loading = scripted(probs)();
      loading.then(value => { runner = value; }, () => {});
      return loading;
    },
    post(message) {
      if (message.type === 'effect' || message.type === 'effect-start') {
        effects.push(message.effect);
        if (message.effect.type === 'turn-check') {
          checks.push(message.effect);
          queued.push({check: message.effect, due: 1});
        }
      }
      if (message.type === 'pcm') core.receive({type: 'pcm-accepted', id: message.id});
    },
  });
  let controller;
  core.receive({
    type: 'attach', source: 1, epoch: 'e', timeKind: 'render', nativeFrames: true, sourceMarkers: true,
    frameEpoch: 'f', sourceEpoch: 's', frameAnchor: 0, rate: 16000, tailUs: 100000, atUs: 0,
    readable: new ReadableStream({start(c) { controller = c; }}),
  });
  const [endpointMs, endpointCapMs] = POLICIES.normal;
  core.receive({type: 'meter-policy', handsFree: true, endpointMs, endpointCapMs, smartTurn: true, earlyCommitThreshold: 0.98});
  for (let i = 0; i < 100 && !effects.some(e => e.type === 'diagnostic' && e.name === 'capture.vad'); i++) await sleep(5);

  const send = event => core.receive({...event, revision: ++revision});
  const stepPage = () => {
    for (const item of queued) if (item.due-- === 0) {
      core.receive({type: 'turn-check-result', id: item.check.id, checkId: item.check.checkId, ...answer});
    }
    queued.splice(0, queued.length, ...queued.filter(item => item.due >= 0));
    const onsets = effects.filter(e => e.type === 'detector' && e.edge === 'onset');
    for (; seenOnsets < onsets.length; seenOnsets++) {
      if (open) continue;
      const onset = onsets[seenOnsets];
      open = 'T1';
      send({type: 'arm', id: open, mode: 'auto', owner: 'o', session: 's', nativeUs: onset.nativeUs, source: 1,
        deliveredUs: onset.nativeUs, pressSample: onset.sample});
      send({type: 'promote', id: open, mode: 'hands-free'});
      send({type: 'policy', id: open, granted: true});
    }
    const endpoints = effects.filter(e => e.type === 'detector' && e.edge === 'endpoint');
    for (; seenEndpoints < endpoints.length; seenEndpoints++) {
      if (!open) continue;
      const ep = endpoints[seenEndpoints];
      send({type: 'release', id: open, nativeUs: ep.nativeUs, source: 1, releaseSample: ep.sample});
      open = null;
    }
  };

  let renderFrame = 0;
  let capturedSample = 0;
  const pushMarked = async (count, {padding = false, voicedTone = false} = {}) => {
    for (let offset = 0; offset < count; offset += 128) {
      const len = Math.min(128, count - offset);
      core.receive({
        type: 'native-block', source: 1,
        block: {epoch: 'f', sourceEpoch: 's', firstFrame: renderFrame, rawFirstFrame: renderFrame, length: len, present: true},
      });
      const pcmPlane = new Float32Array(len);
      if (voicedTone) {
        for (let i = 0; i < len; i++) pcmPlane[i] = 0.2 * Math.sin(2 * Math.PI * 440 * (capturedSample + i) / 16000);
      }
      const frameTags = Float32Array.from({length: len}, (_, i) => tag(renderFrame + i));
      const sourceTags = padding
        ? new Float32Array(len) // 0 => WebAudio stall padding stripped by NativeFrameAssembler
        : Float32Array.from({length: len}, (_, i) => tag(capturedSample + i));
      const planes = [pcmPlane, frameTags, sourceTags];
      controller.enqueue({
        sampleRate: 16000, numberOfChannels: 3, numberOfFrames: len, timestamp: renderFrame * 62.5,
        copyTo(channel, {planeIndex}) { channel.set(planes[planeIndex]); }, close() {},
      });
      renderFrame += len;
      if (!padding) capturedSample += len;
      await runner?.idle?.();
      await settle();
      stepPage();
    }
  };

  try {
    await pushMarked(VOICED.length * VAD_FRAME, {voicedTone: true});
    await pushMarked((quietBeforeResume - 1) * VAD_FRAME);
    await pushMarked(stallPadding, {padding: true});
    await pushMarked(VAD_FRAME);
    assert.equal(checks.length, 1);
    assert.equal(effects.filter(e => e.edge === 'endpoint').length, 0,
      'stall padding counted as captured microphone silence');
    await pushMarked(10 * VAD_FRAME, {voicedTone: true});
    await pushMarked((degraded ? 62 : 21) * VAD_FRAME);
    assert.equal(effects.filter(e => e.edge === 'endpoint').length, 0);
    await pushMarked(VAD_FRAME);
    const finalEndpoints = effects.filter(e => e.type === 'detector' && e.edge === 'endpoint');
    assert.equal(finalEndpoints.length, 1);
    const resumedLastVoice = (VOICED.length + quietBeforeResume + 10) * VAD_FRAME;
    assert.equal(finalEndpoints[0].sample, resumedLastVoice + frames(degraded ? 1200 : 700));
  } finally {
    controller.close();
    core.receive({type: 'detach', source: 1});
  }
}

test('turn decision preserves model confidence and failure provenance through one budget', async () => {
  const {turnDecisionWithProvenance} = await import('../../../src/therapy/server/static/capture-v62/capture-runtime.js');
  const pcm = new ArrayBuffer(2);
  let uploads = 0;
  const check = input => { assert.equal(input, pcm); uploads++; return confidentCommit; };
  assert.deepEqual(await turnDecisionWithProvenance(check, pcm, 100, undefined,
    {inBand: () => confidentCommit}), confidentCommit);
  assert.equal(uploads, 0);
  for (const inBand of [() => null, () => { throw new Error('disconnected'); }]) {
    assert.deepEqual(await turnDecisionWithProvenance(check, pcm, 100, undefined, {inBand}), confidentCommit);
  }
  assert.equal(uploads, 2);
  const controller = new AbortController();
  const pending = turnDecisionWithProvenance(check, pcm, 100, controller, {inBand: () => new Promise(() => {})});
  await settle();
  controller.abort();
  assert.deepEqual(await pending, {decision: 'commit', probability: null, provenance: 'abort'});
  const started = performance.now();
  let fallbackSignal;
  const result = await turnDecisionWithProvenance(async (_input, signal) => {
    fallbackSignal = signal;
    await sleep(200);
    return confidentCommit;
  }, pcm, 160, undefined, {inBand: async () => { await sleep(100); return null; }});
  assert.deepEqual(result, {decision: 'commit', probability: null, provenance: 'timeout'});
  assert.ok(fallbackSignal?.aborted);
  assert.ok(performance.now() - started < 240);
  assert.equal(uploads, 2);
  assert.deepEqual(await turnDecisionWithProvenance(() => 'extend', pcm),
    {decision: 'extend', probability: null, provenance: 'legacy'});
  assert.deepEqual(await turnDecisionWithProvenance(() => { throw new Error('network'); }, pcm),
    {decision: 'commit', probability: null, provenance: 'error'});
  const offline = {decision: 'commit', probability: null, provenance: 'offline'};
  assert.deepEqual(await turnDecisionWithProvenance(() => offline, pcm), offline);
});

test('resuming before a held HTTP deadline records abort even when the deadline then passes', async t => {
  t.mock.timers.enable({apis: ['setTimeout']});
  const {turnDecisionWithProvenance} = await import('../../../src/therapy/server/static/capture-v62/capture-runtime.js');
  const controller = new AbortController();
  let started = false;
  const pending = turnDecisionWithProvenance(() => {
    started = true;
    return new Promise(() => {});
  }, new ArrayBuffer(2), 1500, controller);
  await settle();
  assert.ok(started);
  t.mock.timers.tick(1499);
  controller.abort('abort');
  t.mock.timers.tick(1);
  assert.equal((await pending).provenance, 'abort');
});

test('late circuit-open results refund probes even after speech resumes', async () => {
  const pause = [...run(0, 16), ...run(0.9, 10)];
  const probs = [...VOICED, ...Array(8).fill(pause).flat(), ...run(0, 47), ...run(0.9, 10), ...run(0, 100)];
  const r = rig(16000, {loadVad: scripted(probs), lag: 8, answer: () => ({provenance: 'circuit_open'})});
  assert.equal(await r.ready(), 'ready');
  await r.feed(tone(16000, (VOICED.length + 8 * pause.length + 57) * 32));
  assert.equal(r.effects.filter(e => e.type === 'turn-check-cancel').length, 8);
  assert.equal(r.detector('endpoint').length, 0);
  assert.equal(r.checks.length, 9);
  await r.feed(silence(16000, 3400));
  const [turn] = await r.finish();
  assertLossless(r, turn);
});

function croppedWav(name) {
  const raw = wav(name);
  const [first, end] = audibleRange(raw, 0);
  return raw.slice(first, end);
}

const failedVad = () => Promise.reject(new Error('wasm blocked'));
const noAnswer = () => null;
const unavailable = () => ({decision: 'commit', provenance: 'unavailable'});

function fallbackGapPlayer() {
  const speech1 = croppedWav('one_sentence_16k.wav');
  const speech2 = croppedWav('dia-largo.wav');
  return async (lead, gapMs, answer) => {
    const r = rig(16000, {loadVad: failedVad, answer});
    assert.equal(await r.ready(), 'failed');
    const gapSamples = Math.round(16000 * gapMs / 1000);
    const tailSamples = Math.round(16000 * 2.5);
    const clip = new Int16Array(lead + speech1.length + gapSamples + speech2.length + tailSamples);
    clip.set(speech1, lead);
    clip.set(speech2, lead + speech1.length + gapSamples);
    await r.feed(clip);
    const turns = await r.finish();
    const firstEnd = lead + speech1.length;
    const secondStart = firstEnd + gapSamples;
    return {r, turns, firstStart: lead, firstEnd, secondStart, secondEnd: secondStart + speech2.length};
  };
}

test('Smart Turn fallback keeps both words through 1800 ms and splits at 2100 ms', async () => {
  const playGap = fallbackGapPlayer();
  for (const [lead, gapMs, answer, expected] of [
    [7286, 1800, noAnswer, 1],
    [7321, 1800, unavailable, 1],
    [7286, 2100, noAnswer, 2],
  ]) {
    const {r, turns, firstStart, firstEnd, secondStart, secondEnd} = await playGap(lead, gapMs, answer);
    assert.deepEqual(r.faults(), []);
    assert.equal(turns.length, expected, `lead=${lead} gap=${gapMs}ms: turn lengths ${turns.map(t => t.pcm.length)}`);
    assert.equal(r.checks.length, 2);
    assert.ok(turns[0].first <= firstStart && turns[0].end >= firstEnd);
    assert.ok(turns.at(-1).first <= secondStart && turns.at(-1).end >= secondEnd);
    for (const turn of turns) assertLossless(r, turn);
  }
});

test('16 kHz energy fallback keeps a 1.8 s pause in one turn across lead=7264..7328 and still splits >2.0 s silence', async () => {
  const playGap = fallbackGapPlayer();
  // Every single-sample phase across lead=7264..7328 must stay 1 lossless turn on 1.8 s gap
  // when Smart Turn gives no answer, is unavailable, or extends.
  const extendThenCommit = (_check, index) => (index === 0 ? {decision: 'extend', provenance: 'model'} : 'commit');

  for (let lead = 7264; lead <= 7328; lead++) {
    for (const [label, answer] of [['no-answer', noAnswer], ['unavailable', unavailable]]) {
      const {r, turns, firstStart, secondEnd} = await playGap(lead, 1800, answer);
      assert.deepEqual(r.faults(), [], `${label} lead=${lead}: unexpected faults`);
      assert.equal(turns.length, 1,
        `${label} lead=${lead}: split 1.8 s pause into ${turns.length} turns ` +
        `(lengths=${JSON.stringify(turns.map(t => t.pcm.length))}, ` +
        `checks=${JSON.stringify(r.checks.map(c => c.atSample))}, ` +
        `edges=${JSON.stringify(r.detector('endpoint').map(e => [e.atSample, e.sample]))})`);
      assert.equal(r.checks.length, 2, `${label} lead=${lead}: expected 2 pause checks`);
      assert.ok(turns[0].first <= firstStart && turns[0].end >= secondEnd,
        `${label} lead=${lead}: turn span [${turns[0].first}, ${turns[0].end}) missed [${firstStart}, ${secondEnd})`);
      assertLossless(r, turns[0]);
    }
  }

  for (const lead of [7264, 7285, 7286, 7300, 7321, 7322, 7328]) {
    const {r, turns, firstStart, secondEnd} = await playGap(lead, 1800, extendThenCommit);
    assert.equal(turns.length, 1, `extend lead=${lead}: expected 1 turn`);
    assert.equal(r.checks.length, 2, `extend lead=${lead}: expected 2 checks`);
    assert.ok(turns[0].first <= firstStart && turns[0].end >= secondEnd);
    assertLossless(r, turns[0]);
  }

  // Real >2.0 s silence must still split into 2 lossless turns at the same boundary phases.
  for (const lead of [7285, 7286, 7321, 7322]) {
    for (const gapMs of [2100, 2800]) {
      for (const [label, answer] of [['no-answer', noAnswer], ['unavailable', unavailable]]) {
        const {r, turns} = await playGap(lead, gapMs, answer);
        assert.equal(turns.length, 2, `${label} lead=${lead} gap=${gapMs}ms: expected 2 turns, got ${turns.length}`);
        for (const turn of turns) assertLossless(r, turn);
      }
    }
  }

  // Raising active ZCR for 16 kHz fricatives must still let Nyquist hiss end an open turn at 16 kHz and 48 kHz,
  // and keep 48 kHz rate-scaled below broadband white noise (~0.50 ZCR).
  for (const rate of [16000, 48000]) {
    const r = rig(rate, {loadVad: failedVad, smartTurn: false});
    assert.equal(await r.ready(), 'failed');
    await r.feed(silence(rate, 500));
    await r.feed(tone(rate, 400));
    const hiss = floatToPcm16(Float32Array.from({length: Math.round(rate * 1.6)}, (_, i) => (i % 2 ? 0.15 : -0.15)));
    await r.feed(hiss);
    const turns = await r.finish();
    assert.equal(r.detector('endpoint').length, 1, `${rate} Hz: Nyquist hiss prevented turn endpoint`);
    assert.equal(turns.length, 1);
  }
  {
    const rate = 48000;
    const r = rig(rate, {loadVad: failedVad, smartTurn: false});
    assert.equal(await r.ready(), 'failed');
    await r.feed(silence(rate, 500));
    await r.feed(tone(rate, 400));
    let state = 0x12345678;
    const white = floatToPcm16(Float32Array.from({length: Math.round(rate * 1.6)}, () => {
      state ^= state << 13;
      state ^= state >>> 17;
      state ^= state << 5;
      return (((state >>> 0) / 0x100000000) * 2 - 1) * 0.2;
    }));
    await r.feed(white);
    const turns = await r.finish();
    assert.equal(r.detector('endpoint').length, 1, '48000 Hz: broadband white noise prevented turn endpoint');
    assert.equal(turns.length, 1);
  }
});
