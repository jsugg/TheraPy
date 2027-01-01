import assert from 'node:assert/strict';
import test, {after} from 'node:test';
import {readFileSync} from 'node:fs';
import {MessageChannel} from 'node:worker_threads';
import {createCaptureCore} from '../../../src/therapy/server/static/capture-v62/capture-core.js';
import {loadSileroVad, VAD_FRAME} from '../../../src/therapy/server/static/capture-v62/silero-vad.js';
import {PcmResampler, floatToPcm16} from '../../../src/therapy/server/static/capture-v61/mic-capture-pcm.js';

const STATIC = new URL('../../../src/therapy/server/static/', import.meta.url);
const AUDIO = new URL('../../data/audio/', import.meta.url);
const model = readFileSync(new URL('vendor/vad/silero_vad_v6.onnx', STATIC));
const silero = loadSileroVad({model});
const rigs = [];
after(() => { for (const r of rigs) r.close(); });

const settle = () => new Promise(resolve => setImmediate(resolve));

// A core with one render source, fed sample-exact PCM16 in 128-sample batches. `paced` waits for
// the VAD between batches, as a real-time source gives it time to.
function rig(rate, {loadVad, handsFree = true} = {}) {
  const effects = [], payload = [], input = [];
  let runner = null, loads = 0;
  const core = createCaptureCore({host: 'test', loadVad: loadVad && (() => {
    loads++;
    const loading = loadVad();
    Promise.resolve(loading).then(value => { runner = value; }, () => {});
    return loading;
  }), post(message) {
    if (message.type === 'effect' || message.type === 'effect-start') effects.push(message.effect);
    if (message.type === 'pcm') {
      payload.push(...message.pcm);
      core.receive({type: 'pcm-accepted', id: message.id});
    }
  }});
  const {port1, port2} = new MessageChannel();
  core.receive({type: 'attach', source: 1, epoch: 'e', timeKind: 'render', rate, port: port1,
    frameEpoch: 'f', sourceEpoch: 's', tailUs: 100000, atUs: 0});
  let sequence = 0, closed = false;
  const pending = [];
  const r = {
    rate, effects, payload, input, core,
    get at() { return input.length + pending.length; },
    get loads() { return loads; },
    policy(fields) { core.receive({type: 'meter-policy', ...fields}); },
    async ready() {
      for (let i = 0; i < 200 && !r.vadState(); i++) await new Promise(resolve => setTimeout(resolve, 5));
      return r.vadState();
    },
    vadState() { return effects.findLast(e => e.type === 'diagnostic' && e.name === 'capture.vad')?.state; },
    async feed(pcm, {paced = true, each} = {}) {
      for (const value of pcm) pending.push(value);
      while (pending.length >= 128) {
        const batch = Int16Array.from(pending.splice(0, 128));
        const first = input.length;
        input.push(...batch);
        port1.onmessage({data: {type: 'render-batch', protocolVersion: 4, sequence: ++sequence, pcm: batch,
          samples: 128, filled: 1, frames: Float64Array.of(first), lengths: Uint32Array.of(128),
          present: Uint8Array.of(1), frameEpoch: 'f', sourceEpoch: 's'}});
        if (paced) {
          await runner?.idle?.();
          await settle();
        }
        each?.();
      }
      await runner?.idle?.();
      await settle();
    },
    detector(edge) { return effects.filter(e => e.type === 'detector' && e.edge === edge); },
    edges() {
      return effects.filter(e => e.type === 'detector' && e.edge !== 'endpoint')
        .map(e => e.edge === 'barge-candidate' ? `duck:${e.active}` : e.edge);
    },
    faults() { return effects.filter(e => e.type === 'fault'); },
    close() {
      if (closed) return;
      closed = true;
      core.receive({type: 'detach', source: 1});
      port2.close();
    },
  };
  if (handsFree) r.policy({handsFree: true});
  rigs.push(r);
  return r;
}

function wav(name) {
  const bytes = readFileSync(new URL(name, AUDIO));
  let at = 12, data = null, rate = 0;
  while (at < bytes.length) {
    const id = bytes.toString('ascii', at, at + 4), size = bytes.readUInt32LE(at + 4);
    if (id === 'fmt ') {
      assert.equal(bytes.readUInt16LE(at + 10), 1, `${name} is not mono`);
      rate = bytes.readUInt32LE(at + 12);
      assert.equal(bytes.readUInt16LE(at + 22), 16);
    }
    if (id === 'data') data = new Int16Array(bytes.buffer.slice(bytes.byteOffset + at + 8, bytes.byteOffset + at + 8 + size));
    at += 8 + size + (size & 1);
  }
  assert.equal(rate, 16000);
  return data;
}

const pcm16 = floats => floatToPcm16(Float32Array.from(floats));
const silence = ms => new Int16Array(16 * ms);
const at16 = (pcm, rate) => rate === 16000 ? pcm : new PcmResampler(16000, rate).push(pcm);
const scaled = (pcm, gain) => Int16Array.from(pcm, v => Math.max(-32768, Math.min(32767, Math.round(v * gain))));
const concat = (...parts) => {
  const out = new Int16Array(parts.reduce((n, p) => n + p.length, 0));
  let at = 0;
  for (const p of parts) { out.set(p, at); at += p.length; }
  return out;
};
const tone = (rate, ms, hz, rms) => pcm16(Array.from({length: Math.round(rate * ms / 1000)},
  (_, i) => rms * Math.SQRT2 * Math.sin(2 * Math.PI * hz * i / rate)));
const quiet = (rate, ms) => new Int16Array(Math.round(rate * ms / 1000));

// Silero's own frame scores for a 16 kHz clip, and the 180 Hz high-passed RMS of each frame.
async function frames(pcm) {
  const stream = (await silero).stream();
  const alpha = 1 / (1 + 2 * Math.PI * 180 / 16000);
  let x0 = 0, y0 = 0;
  const out = [];
  for (let at = 0; at + VAD_FRAME <= pcm.length; at += VAD_FRAME) {
    const frame = Float32Array.from(pcm.subarray(at, at + VAD_FRAME), v => v / 32768);
    let squares = 0;
    for (const x of frame) { y0 = alpha * (y0 + x - x0); x0 = x; squares += y0 * y0; }
    out.push({prob: await stream.run(frame), rms: Math.sqrt(squares / VAD_FRAME)});
  }
  return out;
}

// The spec's candidate: the first frame of the first run that reaches `count` voiced frames with
// at most one dip.
function confirmingStart(scores, voiced, count) {
  let start = null, hits = 0, dips = 0;
  for (const [index, score] of scores.entries()) {
    if (start === null) {
      if (!voiced(score)) continue;
      [start, hits, dips] = [index, 0, 0];
    }
    if (voiced(score)) hits++;
    else if (++dips > 1) { start = null; continue; }
    if (hits >= count) return start;
  }
  return -1;
}

function noises(rate) {
  let seed = 7;
  const random = () => (seed = (seed * 1103515245 + 12345) % 2 ** 31) / 2 ** 31;
  const gauss = () => Math.sqrt(-2 * Math.log(random() + 1e-12)) * Math.cos(2 * Math.PI * random());
  const n = ms => Math.round(rate * ms / 1000);
  const burst = (ms, gap, count, shape) => concat(...Array.from({length: count}, () =>
    concat(pcm16(Array.from({length: n(ms)}, (_, i) => shape(i))), quiet(rate, gap))));
  let pink = [0, 0, 0];
  return {
    claps: burst(20, 280, 6, i => 0.8 * gauss() * Math.exp(-i / (rate / 266))),
    clicks: burst(50, 350, 5, i => 0.2 * Math.sin(2 * Math.PI * 1000 * i / rate)),
    dishes: burst(150, 200, 4, i => 0.4 * Math.exp(-30 * i / rate)
      * (Math.sin(2 * Math.PI * 3100 * i / rate) + 0.6 * Math.sin(2 * Math.PI * 5200 * i / rate))),
    'white noise': pcm16(Array.from({length: n(3000)}, () => 0.1 * gauss())),
    'pink noise': pcm16(Array.from({length: n(3000)}, () => {
      const white = gauss();
      pink = [0.997 * pink[0] + 0.029 * white, 0.985 * pink[1] + 0.032 * white, 0.95 * pink[2] + 0.048 * white];
      return 0.6 * (pink[0] + pink[1] + pink[2] + 0.1 * white);
    })),
    '40 Hz thump': tone(rate, 400, 40, 0.35),
    '440 Hz hum': tone(rate, 1500, 440, 0.18),
    'chair squeak': pcm16(Array.from({length: n(800)}, (_, i) => 0.25 * Math.sin(2 * Math.PI * (400 * i / rate + 300 * (i / rate) ** 2)))),
  };
}

const SPEECH = ['one_sentence_16k.wav', 'dia-largo.wav', 'hola-alder.wav'];
const RATES = [16000, 48000];

for (const rate of RATES) for (const [name, noise] of Object.entries(noises(rate))) for (const replyPlaying of [false, true]) {
  test(`${rate} Hz: ${name} opens no turn and ducks nothing (reply playing: ${replyPlaying})`, async () => {
    const r = rig(rate, {loadVad: () => silero});
    assert.equal(await r.ready(), 'ready');
    r.policy({replyPlaying});
    await r.feed(quiet(rate, 500));
    await r.feed(noise);
    await r.feed(quiet(rate, 1500));
    r.close();
    assert.deepEqual(r.edges(), []);
    assert.deepEqual(r.faults(), []);
  });
}

test('the energy gate alone opens on a hum and a squeak; Silero does not', async () => {
  for (const name of ['440 Hz hum', 'chair squeak']) {
    const r = rig(16000, {handsFree: false});
    await r.feed(quiet(16000, 500));
    await r.feed(noises(16000)[name]);
    await r.feed(quiet(16000, 1500));
    r.close();
    assert.equal(r.detector('onset').length, 1, `${name}: the fallback detector is not what rejects it`);
  }
});

for (const name of SPEECH) {
  test(`16 kHz: ${name} opens at its first voiced frame and the turn is the input, byte for byte`, async () => {
    const speech = wav(name);
    const scores = await frames(concat(silence(500), speech));
    const first = confirmingStart(scores, s => s.prob >= 0.55, 5);
    assert.ok(first > 0, 'the clip has no word');
    const r = rig(16000, {loadVad: () => silero});
    assert.equal(await r.ready(), 'ready');
    await r.feed(silence(500));
    const audible = r.at + speech.findIndex(v => Math.abs(v) > 0.01 * 32768);
    // The page arms the turn as soon as the worker reports its onset.
    const arm = () => {
      const [onset] = r.detector('onset');
      if (!onset || r.armed) return;
      r.armed = true;
      r.core.receive({type: 'arm', id: 'R', mode: 'auto', owner: 'o', session: 's', nativeUs: onset.nativeUs,
        source: 1, deliveredUs: onset.nativeUs, pressSample: onset.sample, revision: 1});
      r.core.receive({type: 'promote', id: 'R', mode: 'hands-free', revision: 2});
      r.core.receive({type: 'policy', id: 'R', granted: true, revision: 3});
    };
    await r.feed(speech, {each: arm});
    await r.feed(silence(1500), {each: arm});
    const onsets = r.detector('onset');
    assert.equal(onsets.length, 1, JSON.stringify(onsets));
    assert.equal(onsets[0].sample, (first + 1) * VAD_FRAME, 'the onset is not stamped at the first voiced frame');
    assert.ok(onsets[0].sample - audible < 8 * VAD_FRAME, 'the onset is late for its opening syllable');
    const [endpoint] = r.detector('endpoint');
    assert.ok(endpoint, 'the turn never ended');
    r.core.receive({type: 'release', id: 'R', nativeUs: endpoint.nativeUs, source: 1,
      releaseSample: endpoint.sample, revision: 4});
    await r.feed(silence(300));
    r.core.receive({type: 'input-barrier', atUs: 1e12});
    r.close();
    const publication = r.effects.find(e => e.type === 'publication' && e.id === 'R');
    assert.ok(publication, JSON.stringify(r.effects.filter(e => !['level', 'detector'].includes(e.type))));
    assert.ok(publication.first <= audible, `the turn starts at ${publication.first}, after the opening syllable at ${audible}`);
    assert.ok(publication.end >= 8000 + speech.length);
    assert.equal(r.payload.length, publication.end - publication.first);
    const differs = r.payload.findIndex((value, i) => value !== r.input[publication.first + i]);
    assert.equal(differs, -1, `published PCM differs from the captured input at sample ${publication.first + differs}`);
    const {id, revision, first: start, end} = publication;
    r.core.receive({type: 'published', id, revision});
    const sealed = r.effects.filter(e => e.type === 'sealed' && e.id === id);
    assert.deepEqual(sealed.map(e => [e.revision, e.first, e.end]), [[revision, start, end]]);
  });
}

for (const name of SPEECH) {
  test(`48 kHz: ${name} opens within a frame of its first voiced frame`, async () => {
    const speech = wav(name);
    const scores = await frames(concat(silence(500), speech));
    const first = confirmingStart(scores, s => s.prob >= 0.55, 5);
    const r = rig(48000, {loadVad: () => silero});
    assert.equal(await r.ready(), 'ready');
    await r.feed(quiet(48000, 500));
    const audible = r.at + 3 * speech.findIndex(v => Math.abs(v) > 0.01 * 32768);
    await r.feed(at16(speech, 48000));
    await r.feed(quiet(48000, 1500));
    r.close();
    const onsets = r.detector('onset');
    assert.equal(onsets.length, 1, JSON.stringify(onsets));
    assert.ok(Math.abs(onsets[0].sample - 3 * (first + 1) * VAD_FRAME) <= 3 * VAD_FRAME, JSON.stringify({onsets, first}));
    assert.ok(onsets[0].sample - audible < 3 * 8 * VAD_FRAME);
    assert.equal(r.detector('endpoint').length, 1);
  });
}

test('loud speech over a playing reply ducks it, then barges in from its first voiced frame', async () => {
  const speech = wav('dia-largo.wav');
  const scores = await frames(concat(silence(500), speech));
  const first = confirmingStart(scores, s => s.prob >= 0.8 && s.rms >= 0.06, 10);
  assert.ok(first > 0);
  const r = rig(16000, {loadVad: () => silero});
  assert.equal(await r.ready(), 'ready');
  r.policy({replyPlaying: true});
  await r.feed(silence(500));
  await r.feed(speech);
  await r.feed(silence(1500));
  r.close();
  const onsets = r.detector('onset');
  assert.equal(onsets.length, 1, JSON.stringify(onsets));
  assert.equal(onsets[0].sample, (first + 1) * VAD_FRAME);
  const edges = r.edges(), at = edges.indexOf('onset');
  assert.deepEqual(edges.slice(at - 1, at + 2), ['duck:true', 'onset', 'duck:false'], edges.join());
});

test('a short word over a playing reply ducks it and gives it back without cutting it', async () => {
  const speech = concat(silence(500), wav('dia-largo.wav'));
  const scores = await frames(speech);
  const voiced = s => s.prob >= 0.8 && s.rms >= 0.06;
  const first = scores.findIndex(voiced);
  const word = speech.subarray(first * VAD_FRAME, (first + 6) * VAD_FRAME);
  assert.ok(scores.slice(first, first + 6).filter(voiced).length >= 2, 'the excerpt is too soft to duck');
  const r = rig(16000, {loadVad: () => silero});
  assert.equal(await r.ready(), 'ready');
  r.policy({replyPlaying: true});
  await r.feed(silence(512 / 16));
  await r.feed(word);
  await r.feed(silence(1500));
  r.close();
  assert.deepEqual(r.edges(), ['duck:true', 'duck:false']);
});

test('soft speech opens a turn when nothing plays, but never over a playing reply', async () => {
  const speech = scaled(wav('dia-largo.wav'), 0.25);
  const scores = await frames(concat(silence(500), speech));
  assert.ok(scores.some(s => s.prob >= 0.8), 'Silero must still hear the soft speech');
  assert.ok(!scores.some(s => s.rms >= 0.06), 'the soft speech is not soft');
  for (const replyPlaying of [false, true]) {
    const r = rig(16000, {loadVad: () => silero});
    assert.equal(await r.ready(), 'ready');
    r.policy({replyPlaying});
    await r.feed(silence(500));
    await r.feed(speech);
    await r.feed(silence(1500));
    r.close();
    assert.equal(r.detector('onset').length, replyPlaying ? 0 : 1, `reply playing: ${replyPlaying}`);
    if (replyPlaying) assert.deepEqual(r.edges(), []);
  }
});

// A runner whose stream scores frame k as probs[k], so each threshold is pinned exactly.
function scripted(probs, {fail = Infinity} = {}) {
  let queue = Promise.resolve();
  return () => Promise.resolve({
    stream() {
      let k = 0;
      return {run() {
        const index = k++;
        const result = queue.then(() => {
          if (index >= fail) throw new Error('inference failed');
          return probs[index] ?? 0;
        });
        queue = result.catch(() => {});
        return result;
      }};
    },
    idle: () => queue,
  });
}

const run = (value, count) => Array(count).fill(value);

async function scriptedRig(probs, {replyPlaying = false, rms = 0.18, endpointMs, fail} = {}) {
  const r = rig(16000, {loadVad: scripted(probs, {fail})});
  assert.equal(await r.ready(), 'ready');
  r.policy({replyPlaying, ...(endpointMs ? {endpointMs} : {})});
  await r.feed(tone(16000, probs.length * 32 + 3000, 440, rms));
  r.close();
  return r;
}

test('idle: five frames at 0.55 open at the first one', async () => {
  const r = await scriptedRig([0, 0, 0, ...run(0.55, 5)]);
  assert.deepEqual(r.detector('onset').map(e => e.sample), [4 * VAD_FRAME]);
  assert.deepEqual(r.edges(), ['onset']);
});

test('idle: 0.54 is not voice, and four frames are not a word', async () => {
  assert.deepEqual((await scriptedRig([0, ...run(0.54, 40)])).detector('onset'), []);
  assert.deepEqual((await scriptedRig([0, ...run(0.99, 4)])).detector('onset'), []);
});

test('idle: one dip keeps the candidate, a second resets it', async () => {
  const one = await scriptedRig([0, 0.9, 0.9, 0.1, 0.9, 0.9, 0.9]);
  assert.deepEqual(one.detector('onset').map(e => e.sample), [2 * VAD_FRAME]);
  const two = await scriptedRig([0, 0.9, 0.1, 0.9, 0.1, 0.9, 0.9, 0.9, 0]);
  assert.deepEqual(two.detector('onset'), []);
});

test('reply playing: ten frames at 0.80 barge in at the first one, ducking from the second', async () => {
  const r = await scriptedRig([0, 0, ...run(0.8, 10)], {replyPlaying: true});
  assert.deepEqual(r.detector('onset').map(e => e.sample), [3 * VAD_FRAME]);
  assert.deepEqual(r.edges(), ['duck:true', 'onset', 'duck:false']);
});

test('reply playing: 0.79 never barges in, nine frames duck and restore', async () => {
  assert.deepEqual((await scriptedRig([0, ...run(0.79, 40)], {replyPlaying: true})).edges(), []);
  assert.deepEqual((await scriptedRig([0, ...run(0.95, 9)], {replyPlaying: true})).edges(), ['duck:true', 'duck:false']);
  assert.deepEqual((await scriptedRig([0, 0.95, 0], {replyPlaying: true})).edges(), []);
});

test('reply playing: speech too soft in the speech band never barges in', async () => {
  const r = await scriptedRig([0, ...run(0.99, 40)], {replyPlaying: true, rms: 0.05});
  assert.deepEqual(r.edges(), []);
});

test('an active turn holds through 0.40 and ends one endpoint after it', async () => {
  const r = await scriptedRig([0, ...run(0.9, 5), ...run(0.4, 60), ...run(0.39, 60)], {endpointMs: 700});
  assert.equal(r.detector('onset').length, 1);
  const [endpoint] = r.detector('endpoint');
  assert.ok(endpoint, 'the turn never ended');
  assert.equal(endpoint.sample, (1 + 5 + 60) * VAD_FRAME + Math.ceil(700 * 16 / VAD_FRAME) * VAD_FRAME);
});

test('the endpoint policy keeps its own timing under the neural detector', async () => {
  const r = await scriptedRig([0, ...run(0.9, 5), ...run(0, 200)], {endpointMs: 2500});
  const [onset] = r.detector('onset');
  const [endpoint] = r.detector('endpoint');
  assert.equal(endpoint.sample - (onset.sample + 4 * VAD_FRAME), Math.ceil(2500 * 16 / VAD_FRAME) * VAD_FRAME);
});

// Fallback: the energy detector, with the same edges, whenever the neural one is not running.
async function energyOnsets(rate, options) {
  const r = rig(rate, options);
  if (options.loadVad) await r.ready();
  await r.feed(quiet(rate, 1000));
  await r.feed(tone(rate, 400, 440, 0.18));
  await r.feed(quiet(rate, 2000));
  r.close();
  assert.deepEqual(r.faults(), []);
  return r.effects.filter(e => e.type === 'detector');
}

for (const rate of RATES) {
  test(`${rate} Hz: while the model loads, and when it cannot, the energy detector runs unchanged`, async () => {
    const reference = await energyOnsets(rate, {handsFree: false});
    assert.equal(reference.filter(e => e.edge === 'onset').length, 1);
    const pending = rig(rate, {loadVad: () => new Promise(() => {})});
    await pending.feed(quiet(rate, 1000));
    await pending.feed(tone(rate, 400, 440, 0.18));
    await pending.feed(quiet(rate, 2000));
    pending.close();
    assert.deepEqual(pending.effects.filter(e => e.type === 'detector'), reference, 'loading');
    assert.equal(pending.vadState(), undefined);
    for (const failure of [() => Promise.reject(new Error('wasm blocked')), () => { throw new Error('no import'); }]) {
      const r = rig(rate, {loadVad: failure});
      assert.equal(await r.ready(), 'failed');
      await r.feed(quiet(rate, 1000));
      await r.feed(tone(rate, 400, 440, 0.18));
      await r.feed(quiet(rate, 2000));
      r.close();
      assert.deepEqual(r.effects.filter(e => e.type === 'detector'), reference, 'failed');
      assert.deepEqual(r.faults(), []);
    }
  });
}

test('inference that fails mid-stream hands the source back to the energy detector', async () => {
  const r = rig(16000, {loadVad: scripted([], {fail: 20})});
  assert.equal(await r.ready(), 'ready');
  await r.feed(silence(1000));
  const speech = r.at;
  await r.feed(tone(16000, 400, 440, 0.18));
  await r.feed(silence(2000));
  r.close();
  assert.deepEqual(r.detector('onset').map(e => e.sample), [speech + 800]);
  assert.deepEqual(r.faults(), []);
  assert.deepEqual(r.effects.filter(e => e.type === 'diagnostic' && e.name === 'capture.vad').map(e => e.state + (e.reason ?? '')),
    ['ready', 'fallbackinference']);
});

test('a word already being confirmed when the model arrives still opens', async () => {
  let arrive;
  const r = rig(16000, {loadVad: () => new Promise(resolve => { arrive = resolve; })});
  await r.feed(silence(1000));
  const speech = r.at;
  await r.feed(tone(16000, 60, 440, 0.18));
  arrive(scripted([])());
  assert.equal(await r.ready(), 'ready');
  await r.feed(tone(16000, 340, 440, 0.18));
  await r.feed(silence(2000));
  r.close();
  assert.deepEqual(r.detector('onset').map(e => e.sample), [speech + 800]);
  assert.equal(r.detector('endpoint').length, 1);
});

test('a VAD that cannot keep up is not queued without bound', async () => {
  let runs = 0;
  const slow = () => Promise.resolve({
    stream: () => ({run: () => { runs++; return new Promise(() => {}); }}),
    idle: () => Promise.resolve(),
  });
  const r = rig(16000, {loadVad: slow});
  assert.equal(await r.ready(), 'ready');
  await r.feed(silence(1000), {paced: false});
  const speech = r.at;
  await r.feed(tone(16000, 400, 440, 0.18), {paced: false});
  await r.feed(silence(2000), {paced: false});
  r.close();
  assert.ok(runs <= 8, `${runs} frames queued behind a stalled inference`);
  assert.deepEqual(r.detector('onset').map(e => e.sample), [speech + 800]);
  assert.ok(r.effects.some(e => e.type === 'diagnostic' && e.name === 'capture.vad' && e.state === 'fallback'));
});

test('the model loads only for hands-free, once', async () => {
  const r = rig(16000, {loadVad: () => silero, handsFree: false});
  r.policy({endpointMs: 700});
  r.policy({replyPlaying: true});
  r.policy({replyPlaying: false});
  await r.feed(silence(500));
  assert.equal(r.loads, 0, 'push-to-talk loaded the model');
  r.policy({handsFree: true, endpointMs: 1200});
  r.policy({handsFree: true, endpointMs: 700});
  assert.equal(await r.ready(), 'ready');
  r.policy({handsFree: true});
  assert.equal(r.loads, 1);
  r.policy({handsFree: false});
  await r.feed(silence(500));
  const speech = r.at;
  await r.feed(tone(16000, 400, 440, 0.18));
  await r.feed(silence(2000));
  r.close();
  assert.deepEqual(r.detector('onset').map(e => e.sample), [speech + 800], 'hands-free off still ran the neural detector');
});

test('a turn the VAD opens on the last frame before the microphone stalls still ends', async () => {
  const r = rig(16000, {loadVad: scripted([0, ...run(0.9, 5)])});
  assert.equal(await r.ready(), 'ready');
  r.policy({endpointMs: 700});
  await r.feed(tone(16000, 6 * 32, 440, 0.18));
  assert.equal(r.detector('onset').length, 1);
  await new Promise(resolve => setTimeout(resolve, 700 + 150 + 200));
  r.close();
  assert.equal(r.detector('endpoint').length, 1, 'the turn stayed open with no audio arriving');
});

test('a VAD that throws can never fault the capture', async () => {
  const broken = () => Promise.resolve({stream() { throw new Error('no stream'); }, idle: () => Promise.resolve()});
  const r = rig(16000, {loadVad: broken});
  assert.equal(await r.ready(), 'ready');
  await r.feed(silence(1000));
  const speech = r.at;
  await r.feed(tone(16000, 400, 440, 0.18));
  await r.feed(silence(2000));
  r.close();
  assert.deepEqual(r.faults(), []);
  assert.deepEqual(r.detector('onset').map(e => e.sample), [speech + 800]);
});
