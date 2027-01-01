import assert from 'node:assert/strict';
import test, {after} from 'node:test';
import {MessageChannel} from 'node:worker_threads';
import {createCaptureCore} from '../../../src/therapy/server/static/capture-v62/capture-core.js';
import {floatToPcm16} from '../../../src/therapy/server/static/capture-v61/mic-capture-pcm.js';

const rigs = [];
after(() => { for (const r of rigs) r.close(); });

// THERAPY_VAD_FALLBACK runs every case in hands-free with the neural VAD still loading or failed.
const FALLBACK = {
  loading: () => new Promise(() => {}),
  failed: () => { throw new Error('the VAD did not load'); },
}[process.env.THERAPY_VAD_FALLBACK];

function seal(r, {id, revision, first, end}) {
  r.core.receive({type: 'published', id, revision});
  const sealed = r.effects.filter(e => e.type === 'sealed' && e.id === id);
  assert.deepEqual(sealed.map(e => [e.revision, e.first, e.end]), [[revision, first, end]], 'publication was not sealed');
}

function rig(rate) {
  const effects = [], payload = [], input = [];
  const core = createCaptureCore({host: 'test', loadVad: FALLBACK, post(message) {
    if (message.type === 'effect' || message.type === 'effect-start') effects.push(message.effect);
    if (message.type === 'pcm') {
      payload.push(...message.pcm);
      core.receive({type: 'pcm-accepted', id: message.id});
    }
  }});
  const {port1, port2} = new MessageChannel();
  core.receive({type: 'attach', source: 1, epoch: 'e', timeKind: 'render', rate, port: port1,
    frameEpoch: 'f', sourceEpoch: 's', tailUs: 100000, atUs: 0});
  if (FALLBACK) core.receive({type: 'meter-policy', handsFree: true});
  let sequence = 0, at = 0, closed = false;
  const pending = [];
  const window = Math.round(rate / 20);
  const r = {
    rate, window, effects, payload, input, core,
    get at() { return at; },
    policy(fields) { core.receive({type: 'meter-policy', ...fields}); },
    // Segments are sample-exact; the producer still delivers whole 128-sample blocks.
    feed(ms, signal) {
      const end = at + Math.round(rate * ms / 1000);
      for (; at < end; at++) pending.push(signal(at));
      while (pending.length >= 128) {
        const pcm = floatToPcm16(Float32Array.from(pending.splice(0, 128)));
        const first = input.length;
        input.push(...pcm);
        port1.onmessage({data: {type: 'render-batch', protocolVersion: 4, sequence: ++sequence, pcm,
          samples: 128, filled: 1, frames: Float64Array.of(first), lengths: Uint32Array.of(128),
          present: Uint8Array.of(1), frameEpoch: 'f', sourceEpoch: 's'}});
      }
    },
    detector(edge) { return effects.filter(e => e.type === 'detector' && e.edge === edge); },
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

// The edge's time and sample name the same window: its clock offset matches the endpoint's.
function assertSameWindowClock(r, onset) {
  const [endpoint] = r.detector('endpoint');
  assert.ok(endpoint, 'no endpoint to calibrate the clock');
  const offset = edge => edge.nativeUs - edge.sample * 1e6 / r.rate;
  assert.ok(Math.abs(offset(onset) - offset(endpoint)) < 1, JSON.stringify({onset, endpoint}));
}

const silence = () => 0;
const tone = (rate, hz, rms) => i => rms * Math.SQRT2 * Math.sin(2 * Math.PI * hz * i / rate);
const hiss = rms => i => (i % 2 ? rms : -rms);
const RATES = [16000, 48000];

// Bursts start on a 50 ms window boundary, so a burst of k windows fills exactly k windows.
for (const rate of RATES) for (const replyPlaying of [false, true]) for (const ms of [50, 100]) {
  test(`${rate} Hz: a ${ms} ms click does not open a turn (reply playing: ${replyPlaying})`, () => {
    const r = rig(rate);
    r.policy({replyPlaying});
    r.feed(1000, silence);
    r.feed(ms, tone(rate, 1000, 0.15));
    r.feed(2000, silence);
    r.close();
    assert.deepEqual(r.detector('onset'), []);
  });
}

for (const rate of RATES) {
  test(`${rate} Hz: a 40 Hz thump is below the speech band`, () => {
    const r = rig(rate);
    r.feed(1000, silence);
    r.feed(400, tone(rate, 40, 0.25));
    r.feed(1000, silence);
    r.close();
    assert.deepEqual(r.detector('onset'), []);
  });

  test(`${rate} Hz: hiss crossing zero on every sample is not speech`, () => {
    const r = rig(rate);
    r.feed(1000, silence);
    r.feed(400, hiss(0.15));
    r.feed(1000, silence);
    r.close();
    assert.deepEqual(r.detector('onset'), []);
  });

  test(`${rate} Hz: sustained speech opens at its first window, not at confirmation`, () => {
    const r = rig(rate);
    r.feed(1000, silence);
    const speech = r.at;
    r.feed(400, tone(rate, 440, 0.18));
    r.feed(2000, silence);
    r.close();
    const onsets = r.detector('onset');
    assert.equal(onsets.length, 1, JSON.stringify(onsets));
    assert.equal(onsets[0].sample, speech + r.window, 'onset is stamped at the end of the first voiced window');
    assertSameWindowClock(r, onsets[0]);
    assert.deepEqual(r.detector('barge-candidate'), [], 'nothing ducks while no reply plays');
  });

  test(`${rate} Hz: soft echo of a playing reply never interrupts it`, () => {
    const r = rig(rate);
    r.policy({replyPlaying: true});
    r.feed(1000, silence);
    r.feed(1000, tone(rate, 440, 0.08));
    r.feed(1000, silence);
    r.close();
    assert.deepEqual(r.detector('onset'), []);
    assert.deepEqual(r.detector('barge-candidate'), []);
  });

  test(`${rate} Hz: a 200 ms burst over a playing reply ducks it and then restores it`, () => {
    const r = rig(rate);
    r.policy({replyPlaying: true});
    r.feed(1000, silence);
    r.feed(200, tone(rate, 440, 0.18));
    r.feed(1000, silence);
    r.close();
    assert.deepEqual(r.detector('onset'), []);
    assert.deepEqual(r.detector('barge-candidate').map(e => e.active), [true, false]);
  });

  test(`${rate} Hz: sustained speech over a playing reply barges in from its first window`, () => {
    const r = rig(rate);
    r.policy({replyPlaying: true});
    r.feed(1000, silence);
    const speech = r.at;
    r.feed(400, tone(rate, 440, 0.18));
    r.feed(2000, silence);
    r.close();
    const onsets = r.detector('onset');
    assert.equal(onsets.length, 1, JSON.stringify(onsets));
    assert.equal(onsets[0].sample, speech + r.window);
    assertSameWindowClock(r, onsets[0]);
    const edges = r.effects.filter(e => e.type === 'detector').map(e => e.edge === 'barge-candidate' ? `duck:${e.active}` : e.edge);
    assert.deepEqual(edges.slice(0, 3), ['duck:true', 'onset', 'duck:false']);
  });

  test(`${rate} Hz: a steady fan raises the noise floor; a gust stays quiet, speech still opens`, () => {
    const r = rig(rate);
    const fan = tone(rate, 300, 0.04);
    r.feed(10000, fan);
    r.feed(400, tone(rate, 300, 0.075));
    r.feed(1000, fan);
    assert.deepEqual(r.detector('onset'), [], 'the fan and its gust opened a turn');
    const speech = r.at;
    const voice = tone(rate, 440, 0.2);
    r.feed(400, i => fan(i) + voice(i));
    r.feed(2000, fan);
    r.close();
    const onsets = r.detector('onset');
    assert.equal(onsets.length, 1, JSON.stringify(onsets));
    assert.equal(onsets[0].sample, speech + r.window);
  });

  test(`${rate} Hz: an endpoint policy update keeps the reply state and the reverse`, () => {
    const r = rig(rate);
    r.policy({replyPlaying: true});
    r.policy({endpointMs: 700});
    r.feed(1000, silence);
    r.feed(1000, tone(rate, 440, 0.08));
    assert.deepEqual(r.detector('onset'), [], 'endpointMs alone cleared replyPlaying');
    r.policy({replyPlaying: false});
    r.feed(1000, silence);
    const speech = r.at;
    r.feed(400, tone(rate, 440, 0.18));
    r.feed(2000, silence);
    r.close();
    const [onset] = r.detector('onset');
    const [endpoint] = r.detector('endpoint');
    assert.equal(onset?.sample, speech + r.window);
    assert.equal(endpoint?.sample, speech + 8 * r.window + 14 * r.window, 'replyPlaying alone cleared endpointMs');
  });

  test(`${rate} Hz: a soft stretch inside an utterance does not end it`, () => {
    const r = rig(rate);
    r.policy({endpointMs: 700});
    r.feed(1000, silence);
    r.feed(300, tone(rate, 440, 0.18));
    r.feed(1500, tone(rate, 440, 0.05));
    const before = r.detector('endpoint').length;
    r.feed(1500, silence);
    r.close();
    assert.equal(before, 0, 'a mid-sentence soft stretch ended the turn');
    assert.equal(r.detector('endpoint').length, 1);
  });
}

for (const rate of RATES) {
  test(`${rate} Hz: taps 50 ms apart are not a word`, () => {
    const r = rig(rate);
    r.feed(1000, silence);
    for (let tap = 0; tap < 4; tap++) {
      r.feed(50, tone(rate, 1000, 0.15));
      r.feed(50, silence);
    }
    r.feed(1000, silence);
    r.close();
    assert.deepEqual(r.detector('onset'), []);
  });

  test(`${rate} Hz: one quiet window inside a word does not lose its opening`, () => {
    const r = rig(rate);
    r.feed(1000, silence);
    const speech = r.at;
    r.feed(50, tone(rate, 440, 0.18));
    r.feed(50, silence);
    r.feed(100, tone(rate, 440, 0.18));
    r.feed(2000, silence);
    r.close();
    const onsets = r.detector('onset');
    assert.equal(onsets.length, 1, JSON.stringify(onsets));
    assert.equal(onsets[0].sample, speech + r.window);
  });
}

test('the published turn is the unfiltered input, from before its first word', () => {
  const rate = 16000;
  const r = rig(rate);
  r.policy({replyPlaying: true});
  const noise = i => 0.01 * Math.sin(i * 12.9898);
  r.feed(1000, noise);
  const speech = r.at;
  const voice = tone(rate, 440, 0.18);
  r.feed(400, i => noise(i) + voice(i) + 0.05);
  const speechEnd = r.at;
  const [onset] = r.detector('onset');
  assert.ok(onset, 'speech over a playing reply opened no turn');
  r.core.receive({type: 'arm', id: 'R', mode: 'auto', owner: 'o', session: 's', nativeUs: onset.nativeUs,
    source: 1, deliveredUs: onset.nativeUs, pressSample: onset.sample, revision: 1});
  r.core.receive({type: 'promote', id: 'R', mode: 'hands-free', revision: 2});
  r.core.receive({type: 'policy', id: 'R', granted: true, revision: 3});
  r.policy({replyPlaying: false});
  r.feed(1600, noise);
  const [endpoint] = r.detector('endpoint');
  assert.ok(endpoint, 'the turn never ended');
  r.core.receive({type: 'release', id: 'R', nativeUs: endpoint.nativeUs, source: 1,
    releaseSample: endpoint.sample, revision: 4});
  r.feed(300, noise);
  r.core.receive({type: 'input-barrier', atUs: 1e12});
  r.close();
  const publication = r.effects.find(e => e.type === 'publication' && e.id === 'R');
  assert.ok(publication, JSON.stringify(r.effects.filter(e => !['level', 'detector'].includes(e.type))));
  assert.ok(publication.first <= speech && publication.end >= speechEnd, JSON.stringify({publication, speech, speechEnd}));
  assert.equal(r.payload.length, publication.end - publication.first);
  const differs = r.payload.findIndex((value, i) => value !== r.input[publication.first + i]);
  assert.equal(differs, -1, `published PCM differs from the captured input at sample ${publication.first + differs}`);
  seal(r, publication);
});

for (const rate of [16000, 48000]) {
  test(`sustained speaker echo during replyPlaying never ratchets noiseFloor to deafen barge-in (${rate} Hz)`, () => {
    const r = rig(rate);
    r.policy({replyPlaying: true});
    // 4 seconds of soft companion echo (0.08 RMS) below barge-in threshold (0.11).
    r.feed(4000, tone(rate, 440, 0.08));
    assert.equal(r.detector('onset').length, 0, 'soft echo must not trigger onset');
    // User then barges in at normal 0.18 RMS for 400 ms: must still confirm.
    const speechStart = r.at;
    r.feed(400, tone(rate, 440, 0.18));
    const onsets = r.detector('onset');
    assert.equal(onsets.length, 1, 'barge-in was deafened by noiseFloor ratcheting to playback echo');
    assert.ok(Math.abs(onsets[0].sample - speechStart) <= Math.round(rate / 20),
      `onset drifted: got ${onsets[0].sample}, expected ~${speechStart}`);
    r.close();
  });
}

test('turning hands-free off mid-turn resets detector state and emits no stale endpoint', () => {
  const rate = 16000;
  const r = rig(rate);
  r.policy({handsFree: true, endpointMs: 1200});
  r.feed(500, silence);
  r.feed(400, tone(rate, 440, 0.18));
  const [onset] = r.detector('onset');
  assert.ok(onset, 'speech opened no hands-free turn');
  r.core.receive({type: 'arm', id: 'hf-1', mode: 'auto', owner: 'o', session: 's',
    nativeUs: onset.nativeUs, source: 1, deliveredUs: onset.nativeUs, pressSample: onset.sample, revision: 1});
  r.core.receive({type: 'promote', id: 'hf-1', mode: 'hands-free', revision: 2});
  r.core.receive({type: 'cancel', id: 'hf-1', atUs: onset.nativeUs + 400_000, revision: 3});
  r.policy({handsFree: false});
  r.feed(2000, silence);
  r.close();
  assert.deepEqual(r.detector('endpoint'), [], 'stale endpoint fired after hands-free turned off');
});

test('releasing a hands-free turn via page clock publishes captured PCM and resets detector', () => {
  const rate = 16000;
  const r = rig(rate);
  r.policy({handsFree: true, endpointMs: 1200});
  r.feed(500, silence);
  const speechStart = r.at;
  r.feed(500, tone(rate, 440, 0.18));
  const [onset] = r.detector('onset');
  assert.ok(onset, 'speech opened no hands-free turn');
  r.core.receive({type: 'arm', id: 'hf-close', mode: 'auto', owner: 'o', session: 's',
    nativeUs: onset.nativeUs, source: 1, deliveredUs: onset.nativeUs, pressSample: onset.sample, revision: 1});
  r.core.receive({type: 'promote', id: 'hf-close', mode: 'hands-free', revision: 2});
  r.core.receive({type: 'policy', id: 'hf-close', granted: true, revision: 3});
  const releaseFrame = r.at;
  const releaseUs = Math.round(releaseFrame * 1e6 / rate);
  r.core.receive({
    type: 'release', id: 'hf-close', atUs: releaseUs, revision: 4,
    frameMapping: {
      markId: 'hf-close', epoch: 'f', sourceEpoch: 's',
      frameLow: releaseFrame - 128, frameHigh: releaseFrame,
      mappingValid: true, mappingPending: false, lowerKnown: true,
    },
  });
  r.policy({handsFree: false});
  r.feed(200, silence);
  r.core.receive({type: 'input-barrier', atUs: releaseUs + 200_000});
  r.feed(1800, silence);
  r.close();
  const publication = r.effects.find(e => e.type === 'publication' && e.id === 'hf-close');
  assert.ok(publication, JSON.stringify(r.effects.filter(e => !['level', 'detector'].includes(e.type))));
  assert.ok(publication.first <= speechStart && publication.end >= releaseFrame,
    JSON.stringify({publication, speechStart, releaseFrame}));
  assert.equal(r.payload.length, publication.end - publication.first);
  const differs = r.payload.findIndex((value, i) => value !== r.input[publication.first + i]);
  assert.equal(differs, -1, `published PCM differs from captured input at sample ${publication.first + differs}`);
  seal(r, publication);
  assert.deepEqual(r.detector('endpoint'), [], 'stale endpoint fired after UI-released hands-free close');
});

test('re-enabling hands-free after sound while off still detects fresh speech onset', () => {
  const rate = 16000;
  const r = rig(rate);
  r.policy({handsFree: true, endpointMs: 1200});
  r.feed(300, silence);
  r.policy({handsFree: false});
  // Sound arrives while hands-free is off; must not leave lastVoiceUs latched.
  r.feed(400, tone(rate, 440, 0.18));
  r.feed(300, silence);
  r.policy({handsFree: true});
  const before = r.detector('onset').length;
  r.feed(400, tone(rate, 440, 0.18));
  r.close();
  assert.equal(r.detector('onset').length, before + 1, 're-enabled hands-free missed speech onset');
});

test('turning hands-free off while a manual tap is open still endpoints the tap on silence', () => {
  const rate = 16000;
  const r = rig(rate);
  r.policy({handsFree: true, endpointMs: 1200});
  r.feed(300, silence);
  r.core.receive({type: 'arm', id: 'tap-1', mode: 'manual', owner: 'o', session: 's',
    pressUs: 300_000, deliveredUs: 300_000, source: 1, revision: 1});
  r.core.receive({type: 'promote', id: 'tap-1', mode: 'tap', revision: 2});
  r.feed(400, tone(rate, 440, 0.18));
  r.policy({handsFree: false});
  r.feed(2000, silence);
  r.close();
  assert.equal(r.detector('endpoint').length, 1, 'manual tap lost silence endpointing when hands-free turned off');
});
