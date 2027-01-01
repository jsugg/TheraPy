import assert from 'node:assert/strict';
import {test} from 'node:test';
import {createCaptureCore} from '../../../src/therapy/server/static/capture-v62/capture-core.js';
import {TurnLedger} from '../../../src/therapy/server/static/capture-v62/turn-ledger.js';
import {PcmResampler, floatToPcm16} from '../../../src/therapy/server/static/capture-v61/mic-capture-pcm.js';

const RATES = [8000, 11025, 15999, 16000, 16001, 22050, 24000, 32000, 44100, 48000, 96000];
const TAG_SCALE = 2 ** 24;
const FINAL = ['discarded', 'not-recorded', 'draft', 'publication'];
const ready = async () => {
  await new Promise(setImmediate);
  await new Promise(setImmediate);
};

function capture(t, rate, {observeRecovered = false, deferAttach = false} = {}) {
  t.mock.timers.enable({apis: ['setTimeout']});
  let elapsed = 0;
  t.mock.method(performance, 'now', () => elapsed);
  const AudioData = globalThis.AudioData;
  globalThis.AudioData = class {
    constructor(init) { Object.assign(this, init); }
    close() {}
  };
  t.after(() => { globalThis.AudioData = AudioData; });

  let raw, rendered, consumed = 0, frame = 0, played = 0;
  const recovered = [], dropped = [];
  if (observeRecovered) {
    const accept = TurnLedger.prototype.accept;
    t.mock.method(TurnLedger.prototype, 'accept', function (event) {
      for (const part of event.recoveredPcm ?? []) recovered.push({first: part.first, pcm: part.pcm, original: part.pcm.slice()});
      return accept.call(this, event);
    });
  }
  const origin = performance.timeOrigin * 1000;
  const written = [], effects = [], reads = [], transfers = new Map();
  const core = createCaptureCore({host: 'test', post(message) {
    if (message.type === 'effect') effects.push({effect: message.effect, pcm: []});
    if (message.type === 'effect-start') {
      const entry = {effect: message.effect, pcm: []};
      effects.push(entry);
      transfers.set(message.id, entry);
    }
    if (message.type === 'pcm') {
      transfers.get(message.id).pcm.push(...message.pcm);
      core.receive({type: 'pcm-accepted', id: message.id});
    }
    if (message.type === 'effect-end') transfers.delete(message.id);
  }});
  const send = event => core.receive(event);
  const now = () => origin + elapsed * 1000;
  const mapping = (id, at) => ({epoch: 'f', sourceEpoch: 's', markId: id, frameLow: at, frameHigh: at,
    lowerKnown: true, mappingValid: true});
  const attach = () => send({type: 'attach', source: 1, epoch: 's', sourceEpoch: 's', frameEpoch: 'f', frameAnchor: 0,
    rate: 16000, tailUs: 100000, atUs: now(), relayTimeOriginUs: origin, timeKind: 'render',
    nativeFrames: true, sourceMarkers: true,
    readable: new ReadableStream({start(controller) { rendered = controller; }}),
    relayReadable: new ReadableStream({start(controller) { raw = controller; }}),
    relayWritable: new WritableStream({write(chunk) { written.push(chunk); }})});
  if (!deferAttach) attach();
  t.after(() => send({type: 'detach', source: 1}));

  const size = Math.floor(rate / 100);
  const pacing = new PcmResampler(rate);
  const signal = Float32Array.from({length: size * 150}, (_, i) =>
    0.4 * Math.sin(i * 0.121) + 0.18 * Math.cos(i * 0.077) + 0.07 * Math.sin(i * 1.29));
  const plane = (chunk, index) => chunk.data.subarray(index * chunk.numberOfFrames, (index + 1) * chunk.numberOfFrames);
  async function advance(ms) {
    elapsed += ms;
    t.mock.timers.tick(ms);
    await ready();
  }
  async function push(length = size) {
    const first = consumed;
    consumed += length;
    raw.enqueue({sampleRate: rate, numberOfChannels: 1, numberOfFrames: length,
      timestamp: Math.round(first * 1e6 / rate),
      copyTo(channel) {
        channel.set(signal.subarray(first, first + length));
        reads.push({at: now(), end: Math.round(consumed * 16000 / rate)});
      }, close() {}});
    await ready();
    await advance(10);
  }
  async function render(pcm, markers) {
    const end = frame + pcm.length;
    for (let first = Math.ceil(frame / 128) * 128; first < end; first += 128) {
      send({type: 'native-block', source: 1, block: {epoch: 'f', sourceEpoch: 's',
        firstFrame: first, rawFirstFrame: first, length: 128, present: true}});
    }
    const tags = Float32Array.from({length: pcm.length}, (_, i) => (frame + i + 1) / TAG_SCALE);
    const planes = [pcm, tags, markers];
    rendered.enqueue({sampleRate: 16000, numberOfChannels: 3, numberOfFrames: pcm.length,
      timestamp: frame * 62.5, copyTo(channel, {planeIndex}) { channel.set(planes[planeIndex]); }, close() {}});
    frame = end;
    await ready();
  }
  async function play(lag = 0, drop = () => false) {
    const limit = lag ? Math.floor(pacing.supportedOutputCount(consumed) / 160) - lag : Infinity;
    while (played < Math.min(written.length, limit)) {
      const chunk = written[played++];
      const markers = plane(chunk, 1);
      const first = Math.round(markers[0] * TAG_SCALE) - 1;
      if (drop(first, first + markers.length)) dropped.push([first, first + markers.length]);
      else await render(plane(chunk, 0), markers);
    }
  }
  async function packets(count, lag = 0, drop) {
    for (let i = 0; i < count; i++) {
      await push();
      await play(lag, drop);
    }
  }
  function arm(id, mode, at, start, grant = true) {
    send({type: 'arm', id, owner: 'o', session: 's', mode, deliveredUs: at,
      ...(mode === 'auto' ? {source: 1, nativeUs: at - origin, pressSample: start}
        : {pressUs: at, frameMapping: mapping('press' + id, start)})});
    send({type: 'promote', id, ...(mode === 'auto' ? {mode: 'hands-free'} : {})});
    if (grant) send({type: 'policy', id, granted: true});
  }
  function release(id, mode, at, end) {
    send({type: 'release', id, atUs: at, ...(mode === 'auto' ? {releaseSample: end}
      : {frameMapping: mapping('release' + id, end)})});
  }
  function cancel(id, atUs, end) {
    send({type: 'cancel', id, atUs, frameMapping: mapping('cancel' + id, end)});
  }
  function checkpoint(id) {
    const first = effects.length;
    send({type: 'checkpoint', id, atUs: now()});
    const written = effects.slice(first).find(({effect}) => effect.type === 'checkpoint');
    if (written) send({type: 'checkpoint-ack', id, checkpointRevision: written.effect.revision, committed: true});
  }
  const finish = id => send({type: 'deadline', id, atUs: origin + 80_000_000});
  const final = id => effects.find(({effect}) => effect.id === id && FINAL.includes(effect.type));
  const outputs = () => effects.filter(({effect, pcm}) => pcm.length &&
    ['draft', 'publication', 'checkpoint', 'overlap'].includes(effect.type));
  const reference = () => written.flatMap(chunk => Array.from(floatToPcm16(plane(chunk, 0))));
  return {send, attach, origin, effects, now, advance, push, play, packets, render, arm, release, cancel, checkpoint, finish,
    final, outputs, reference, recovered, dropped, size, get frame() { return frame; }, get last() { return reads.at(-1); }};
}

function windowKey(pcm, first, width) {
  let hash = 2166136261;
  for (let i = first; i < first + width; i++) hash = Math.imul(hash ^ pcm[i], 16777619);
  return hash;
}

function matches(pcm, reference, first, end) {
  const width = Math.min(8, end - first);
  assert.ok(width >= 4 && end <= reference.length, `observable raw interval [${first}, ${end}) in ${reference.length}`);
  const windows = new Map();
  for (let i = first; i <= end - width; i++) {
    const key = windowKey(reference, i, width);
    const offsets = windows.get(key) ?? [];
    offsets.push(i);
    windows.set(key, offsets);
  }
  const offsets = new Set();
  for (let i = 0; i <= pcm.length - width; i++) {
    for (const candidate of windows.get(windowKey(pcm, i, width)) ?? []) {
      if (reference.slice(candidate, candidate + width).every((value, j) => value === pcm[i + j])) {
        for (let j = 0; j < width; j++) offsets.add(candidate + j);
      }
    }
  }
  return offsets.size;
}

function keepsOwn(c, id, first, end) {
  const turn = c.final(id);
  assert.ok(turn && ['publication', 'draft'].includes(turn.effect.type), `${id} produces audible output`);
  assert.equal(matches(turn.pcm, c.reference(), first, end), end - first,
    `${id} keeps all its PCM in [${first}, ${end})`);
}

function keepsOpening(c, id, first) {
  const turn = c.final(id);
  assert.deepEqual(turn.pcm.slice(0, 32), c.reference().slice(first, first + 32),
    `${id} starts with the original PCM at raw sample ${first}`);
}

function excludes(t, c, id, first, end) {
  assert.ok(['discarded', 'not-recorded'].includes(c.final(id)?.effect.type), `${id} terminates without output`);
  const ref = c.reference();
  const hits = c.outputs().map(({effect, pcm}) => [effect.id, effect.type, matches(pcm, ref, first, end)]);
  t.diagnostic(JSON.stringify({excluded: [first, end], hits}));
  assert.deepEqual(hits.filter(([, , count]) => count), [], 'cancelled or refused PCM reached a draft, publication or checkpoint');
}

const shardRate = process.env.CANCEL_RAW_RATE;
if (shardRate) assert.ok(RATES.includes(Number(shardRate)), `unsupported test rate ${shardRate}`);
for (const rate of shardRate ? [Number(shardRate)] : RATES) {
  test(`F19-1 S4 ${rate} Hz hands-free look-back excludes the cancelled converter suffix after input resumes`, async t => {
    const c = capture(t, rate);
    await c.packets(40);
    assert.ok(c.last, 'native relay copied microphone input');
    const resampler = new PcmResampler(rate);
    resampler.consumed = 40 * c.size;
    const extra = rate === 16000 ? 32 : Array.from({length: 6 * c.size}, (_, i) => i + 1)
      .find(length => resampler.supportedOutputCount(length) % 640 === 0);
    assert.ok(extra > 0, 'fixture has a short suffix waiting for relay output');
    const readAt = c.now();
    await c.push(extra);
    await c.play();
    const boundary = c.frame, rawEnd = c.last.end;
    assert.ok(rawEnd - boundary >= 8 && rawEnd - boundary <= 64, 'fixture isolates a short unrendered suffix');
    c.arm('A', 'hold', readAt - 8000, boundary - 128);
    c.cancel('A', readAt + 1, boundary);
    await c.packets(8);
    const press = rawEnd + 160, end = press + 640;
    c.arm('B', 'auto', c.now(), press);
    c.release('B', 'auto', c.now(), end);
    await c.packets(4);
    assert.equal(c.final('B')?.effect.type, 'publication');
    assert.equal(c.final('B').effect.end, end, 'hands-free publication keeps its sample-exact END');
    keepsOwn(c, 'B', press, end);
    excludes(t, c, 'A', boundary, rawEnd);
    assert.deepEqual(c.final('B').pcm, c.reference().slice(rawEnd, end));
  });

  for (const mode of ['auto', 'hold']) {
    test(`F19-1 S7 ${rate} Hz next ${mode} excludes a cancelled hold with renderer lag`, async t => {
      const c = capture(t, rate);
      await c.packets(28, 4);
      assert.ok(c.last, 'native relay copied microphone input');
      c.arm('A', 'hold', c.now(), c.frame);
      await c.packets(20, 4);
      const cut = c.frame;
      const rawEnd = c.last.end;
      await c.advance(1);
      assert.ok(c.last.at + 1 < c.now(),
        'cancel is strictly between the last read and the next read at the current clock');
      c.cancel('A', c.last.at + 1, cut);
      if (mode === 'auto') await c.packets(10, 4);
      const press = mode === 'auto' ? c.frame : cut + 16;
      c.arm('B', mode, c.now(), press);
      await c.packets(32, 4);
      c.checkpoint('B');
      const release = mode === 'auto' ? press + 3200 : c.frame;
      c.release('B', mode, c.now(), release);
      await c.packets(13);
      if (!c.final('B')) c.finish('B');
      keepsOwn(c, 'B', mode === 'auto' ? press : rawEnd, release);
      excludes(t, c, 'A', cut, rawEnd);
      keepsOpening(c, 'B', rawEnd);
    });
  }

  test(`S6e ${rate} Hz start-up excludes first read at cancelled END tie after resume`, async t => {
    const c = capture(t, rate);
    c.arm('A', 'hold', c.origin, 0);
    await c.push(Math.round(2 * rate / 1000));
    assert.equal(c.last.at, c.origin);
    const end = c.last.end;
    assert.equal(end, 32);
    c.cancel('A', c.last.at, 0);
    await c.render(new Float32Array(128), new Float32Array(128));
    c.arm('B', 'hold', c.last.at + 2, 128);
    await c.packets(6);
    c.release('B', 'hold', c.last.at + 1, c.frame);
    if (!c.final('B')) c.finish('B');
    await c.packets(4);
    keepsOwn(c, 'B', end, 480);
    excludes(t, c, 'A', 0, end);
    keepsOpening(c, 'B', end);
  });

  for (const mode of ['hold', 'auto']) for (const ending of ['cancel', 'refuse']) {
    test(`O22-1 ${rate} Hz hands-free publication excludes an earlier ${mode} with late ${ending}`, async t => {
      const c = capture(t, rate);
      c.arm('A', mode, c.origin, 0, ending !== 'refuse');
      await c.packets(12);
      const boundary = mode === 'auto' ? c.frame + 160 : c.last.end;
      const release = c.last.at + 1;
      c.release('A', mode, release, mode === 'auto' ? boundary : c.frame);
      c.arm('B', 'auto', release + 1, boundary);
      await c.push();
      c.checkpoint('B');
      if (ending === 'refuse') c.send({type: 'policy', id: 'A', granted: false, atUs: c.now()});
      else c.cancel('A', c.now(), mode === 'auto' ? boundary : c.frame);
      await c.packets(8);
      c.checkpoint('B');
      c.release('B', 'auto', c.now(), boundary + 640);
      await c.packets(4);
      assert.equal(c.final('B')?.effect.type, 'publication');
      assert.equal(c.final('B').effect.end, boundary + 640, 'hands-free publication keeps its sample-exact END');
      keepsOwn(c, 'B', boundary, boundary + 640);
      excludes(t, c, 'A', 0, boundary);
      assert.deepEqual(c.final('B').pcm, c.reference().slice(boundary, boundary + 640));
    });
  }

  test(`O22-2 ${rate} Hz earlier hold draft excludes late-refused successor`, async t => {
    const c = capture(t, rate);
    c.arm('A', 'hold', c.origin, 0);
    await c.packets(6);
    const first = c.last.end;
    c.release('A', 'hold', c.last.at + 1, c.frame);
    c.arm('B', 'hold', c.last.at + 2, c.frame, false);
    await c.packets(6);
    const end = c.last.end, endFrame = c.frame;
    c.release('B', 'hold', c.last.at + 1, endFrame);
    c.arm('C', 'hold', c.last.at + 2, endFrame);
    await c.push();
    c.send({type: 'policy', id: 'B', granted: false, atUs: c.now()});
    c.release('C', 'hold', c.now() + 1, endFrame + 160);
    c.finish('A');
    c.finish('C');
    await c.packets(4);
    assert.equal(c.final('A')?.effect.type, 'draft');
    keepsOwn(c, 'A', 0, first);
    keepsOwn(c, 'C', end + 48, end + 88);
    excludes(t, c, 'B', first, end);
    assert.deepEqual(c.final('A').pcm, c.reference().slice(0, first));
    keepsOpening(c, 'C', end);
  });

  test(`F20-3 ${rate} Hz cancelled dropped post-press reads are scrubbed before any outcome`, async t => {
    const c = capture(t, rate, {observeRecovered: true});
    await c.packets(23);
    const first = c.last.end;
    c.arm('A', 'hold', c.now() - 1, c.frame);
    const drop = (low, high) => low < first + 128 && high > first - 128;
    await c.packets(3, 0, drop);
    const end = c.last.end;
    c.cancel('A', c.last.at + 1, c.frame);
    c.arm('B', 'hold', c.now(), c.frame + 16);
    await c.packets(8);
    c.checkpoint('B');
    c.release('B', 'hold', c.now(), c.frame);
    await c.packets(12);
    if (!c.final('B')) c.finish('B');
    keepsOwn(c, 'B', end + 320, end + 640);
    const droppedRanges = c.dropped.map(([low, high]) => [Math.max(low, first), Math.min(high, end)])
      .filter(([low, high]) => high - low >= 8);
    assert.ok(droppedRanges.length, 'fixture drops a relay packet with cancelled post-press input');
    for (const [low, high] of droppedRanges) excludes(t, c, 'A', low, high);
    const dropped = c.recovered.flatMap(({first: at, pcm, original}) => Array.from(original, (value, i) =>
      ({at: at + i, value, kept: pcm[i]})).filter(sample => sample.value !== 0 &&
        droppedRanges.some(([low, high]) => sample.at >= low && sample.at < high)));
    t.diagnostic(JSON.stringify({recovered: dropped.length, unzeroed: dropped.filter(sample => sample.kept).length}));
    assert.equal(dropped.filter(sample => sample.kept).length, 0, 'recovered part kept cancelled post-press PCM in memory');
  });
}

test('reload during an unresolved verdict keeps the successor checkpoint outside the contested range', async t => {
  const c = capture(t, 16000);
  c.arm('A', 'auto', c.origin, 0, false);
  await c.packets(16);
  const boundary = c.frame;
  c.release('A', 'auto', c.last.at + 1, boundary);
  c.arm('B', 'auto', c.last.at + 2, boundary);
  await c.packets(16);
  const available = c.frame;
  c.checkpoint('B');

  // Reload can only recover what the checkpoint sink received before the verdict.
  const durable = structuredClone(c.outputs().filter(({effect}) => effect.type === 'checkpoint' && effect.id === 'B'));
  assert.equal(durable.length, 1, 'the disjoint portion was written before reload');
  const [{effect, pcm}] = durable;
  assert.equal(effect.raw.first, boundary);
  assert.equal(effect.raw.end, available);
  assert.deepEqual(pcm, c.reference().slice(boundary, available));
});

test('an earlier checkpoint stops at a later refused raw press', async t => {
  const c = capture(t, 16000);
  c.arm('A', 'hold', c.origin, 0);
  await c.packets(6);
  const cutoff = c.last.end;
  c.release('A', 'hold', c.last.at + 1, c.frame);
  c.arm('B', 'hold', c.last.at + 2, c.frame, false);
  await c.packets(6);
  c.release('B', 'hold', c.last.at + 1, c.frame);
  c.send({type:'policy', id:'B', granted:false, atUs:c.now()});
  c.checkpoint('A');
  const checkpoint = c.outputs().find(({effect}) => effect.id === 'A' && effect.type === 'checkpoint');
  assert.ok(checkpoint);
  assert.equal(checkpoint.effect.raw.end, cutoff);
  assert.deepEqual(checkpoint.pcm, c.reference().slice(0, cutoff));
});

test('cached publication is replaced before its memory-only handoff when a delayed successor arm arrives', async t => {
  const c = capture(t, 16000);
  c.arm('A', 'hold', c.origin, 0);
  await c.packets(8);
  const cutoff = c.last.end;
  c.release('A', 'hold', c.last.at + 1, c.frame);
  const press = c.last.at + 2, frame = c.frame;
  await c.packets(25);
  c.send({type:'input-barrier', atUs:c.now()});
  const initial = c.outputs().find(({effect}) => effect.id === 'A' && effect.type === 'publication');
  assert.ok(initial?.effect.end > cutoff, 'fixture produces a proposal before the successor arm');
  c.arm('B', 'hold', press, frame, false);
  const updated = c.outputs().filter(({effect}) => effect.id === 'A' && effect.type === 'publication').at(-1);
  assert.equal(updated?.effect.end, cutoff, 'proposal recomputes the successor boundary');
  c.send({type:'retain-publication', id:'A', revision:updated.effect.revision, atUs:c.now()});
  const draft = c.outputs().find(({effect}) => effect.id === 'A' && effect.type === 'draft');
  assert.equal(draft?.effect.memoryOnly, true);
  assert.deepEqual(draft.pcm, c.reference().slice(0, cutoff));
});

test('nativeStartupOpening does not copy an earlier refusal during source startup', async t => {
  const c = capture(t, 16000, {deferAttach:true});
  c.send({type:'arm', id:'A', owner:'o', session:'s', mode:'auto', pressUs:c.origin, deliveredUs:c.origin, pressSample:0});
  c.send({type:'promote', id:'A', mode:'hands-free'});
  c.release('A', 'auto', c.origin + 1, 32);
  c.send({type:'arm', id:'B', owner:'o', session:'s', mode:'hold', pressUs:c.origin+2, deliveredUs:c.origin+2,
    frameMapping:{sourceEpoch:null, mappingPending:true}});
  c.send({type:'promote', id:'B'});
  c.send({type:'policy', id:'B', granted:true});
  await c.advance(1);
  c.attach();
  await c.push(32);
  c.send({type:'policy', id:'A', granted:false, atUs:c.now()});
  await c.packets(8);
  c.release('B', 'hold', c.last.at+1, c.frame);
  c.finish('B');
  keepsOwn(c, 'B', 32, 640);
  keepsOpening(c, 'B', 32);
  excludes(t, c, 'A', 0, 32);
});

for (const rate of shardRate ? [Number(shardRate)] : [16000, 48000]) {
  if (![16000, 48000].includes(rate)) continue;
  for (const gapMs of [0, 30, 60, 90, 130]) for (const verdict of ['cancel', 'refuse', 'grant']) {
    test(`P10 ${rate} Hz publication before successor ${verdict} at +${gapMs} ms`, async t => {
      const c = capture(t, rate);
      const sent = [];
      let scanned = 0;
      function publish() {
        for (; scanned < c.effects.length; scanned++) {
          const output = c.effects[scanned];
          if (output.effect.type !== 'publication') continue;
          sent.push(output);
          c.send({type:'published', id:output.effect.id, revision:output.effect.revision});
        }
      }
      c.arm('A', 'hold', c.origin, 0);
      await c.packets(6);
      c.release('A', 'hold', c.last.at + 1, c.frame);
      await c.packets(gapMs / 10);
      const boundary = c.last.end;
      c.arm('B', 'hold', c.last.at + 2, c.frame, verdict !== 'refuse');
      await c.packets(25);
      c.send({type:'input-barrier', atUs:c.now()});
      publish();
      assert.equal(sent.length, 1, 'A sends before the verdict');
      assert.equal(sent[0].effect.id, 'A');
      const bEnd = c.last.end;
      const beforeVerdict = c.reference();
      assert.ok(sent[0].pcm.length <= boundary, 'A sends none of B’s input');
      assert.deepEqual(sent[0].pcm, beforeVerdict.slice(0, sent[0].pcm.length));
      assert.ok(c.effects.some(({effect}) => effect.type === 'sealed' && effect.id === 'A'));
      if (verdict === 'cancel') c.cancel('B', c.now(), c.frame);
      if (verdict === 'refuse') c.send({type:'policy', id:'B', granted:false, atUs:c.now()});
      if (verdict === 'grant') c.release('B', 'hold', c.last.at + 1, c.frame);
      await c.packets(25);
      c.send({type:'input-barrier', atUs:c.now()});
      publish();
      if (verdict === 'grant') {
        assert.equal(sent.length, 2);
        assert.equal(sent[1].effect.id, 'B');
        if (gapMs < 130) assert.equal(sent[1].effect.first, boundary, 'B starts at its raw press');
        assert.ok(sent[1].effect.first <= boundary, 'B retains the start of its own input');
        assert.ok(sent[0].effect.end <= sent[1].effect.first, 'publications do not overlap');
        assert.deepEqual(sent[1].pcm, c.reference().slice(sent[1].effect.first, sent[1].effect.end));
        assert.ok(sent[1].effect.end >= bEnd);
      } else {
        assert.equal(sent.length, 1, 'B never sends');
      }
    });
  }

  test(`P14 ${rate} Hz earlier checkpoint persists only its prefix while the later verdict is pending`, async t => {
    const c = capture(t, rate);
    c.arm('A', 'hold', c.origin, 0);
    await c.packets(6);
    c.checkpoint('A');
    const boundary = c.last.end;
    c.release('A', 'hold', c.last.at + 1, c.frame);
    c.arm('B', 'hold', c.last.at + 2, c.frame, false);
    await c.packets(12);
    c.checkpoint('A');
    const checkpoints = c.outputs().filter(({effect}) => effect.type === 'checkpoint' && effect.id === 'A');
    assert.ok(checkpoints.length);
    assert.deepEqual(checkpoints.flatMap(({pcm}) => pcm), c.reference().slice(0, boundary));
  });
}

for (const rate of shardRate ? [Number(shardRate)] : [11025, 16000, 44100, 48000]) {
  if (![11025, 16000, 44100, 48000].includes(rate)) continue;
  for (const verdict of ['cancel', 'refuse']) {
    test(`P12 ${rate} Hz ${verdict} resolves a future END after a dropped relay block`, async t => {
      const c = capture(t, rate);
      await c.packets(10);
      const press = c.frame;
      c.arm('A', 'auto', c.now(), press, verdict !== 'refuse');
      await c.packets(20, 6);
      const delivered = c.frame;
      const end = delivered + Math.floor((c.last.end - delivered) / 2);
      c.release('A', 'auto', c.now(), end);
      c.arm('B', 'auto', c.now() + 1, end);
      if (verdict === 'cancel') c.cancel('A', c.now(), end);
      else c.send({type:'policy', id:'A', granted:false, atUs:c.now()});
      let skipped = false;
      const drop = (low, high) => !skipped && low >= delivered && high <= end && (skipped = true);
      await c.play(0, drop);
      await c.packets(10);
      assert.equal(c.dropped.length, 1);
      const [lo, hi] = c.dropped[0];
      const rawEnd = end + hi - lo;
      const bEnd = end + 1600;
      c.release('B', 'auto', c.now(), bEnd);
      await c.packets(8);
      if (!c.final('B')) c.finish('B');
      excludes(t, c, 'A', press, rawEnd);
      keepsOwn(c, 'B', rawEnd, bEnd + hi - lo);
      keepsOpening(c, 'B', rawEnd);
    });
  }
}

for (const rate of shardRate ? [Number(shardRate)] : [16000, 48000]) {
  if (![16000, 48000].includes(rate)) continue;
  for (const gapMs of [0, 30, 60, 90, 130]) {
    test(`P10 ${rate} Hz a granted successor sends the predecessor's capped tail exactly once at +${gapMs} ms`, async t => {
      const c = capture(t, rate);
      const sent = [];
      let scanned = 0;
      function publish() {
        for (; scanned < c.effects.length; scanned++) {
          const output = c.effects[scanned];
          if (output.effect.type !== 'publication') continue;
          sent.push(output);
          c.send({type:'published', id:output.effect.id, revision:output.effect.revision});
        }
      }
      c.arm('A', 'hold', c.origin, 0);
      await c.packets(6);
      c.release('A', 'hold', c.last.at + 1, c.frame);
      await c.packets(gapMs / 10);
      const boundary = c.last.end;
      c.arm('B', 'hold', c.last.at + 2, c.frame);
      await c.packets(25);
      c.send({type:'input-barrier', atUs:c.now()});
      publish();
      c.release('B', 'hold', c.last.at + 1, c.frame);
      await c.packets(25);
      c.send({type:'input-barrier', atUs:c.now()});
      publish();
      assert.deepEqual(sent.map(({effect}) => effect.id), ['A', 'B']);
      const [a, b] = sent;
      assert.equal(a.effect.first, 0);
      assert.deepEqual(a.pcm, c.reference().slice(0, a.effect.end));
      assert.deepEqual(b.pcm, c.reference().slice(b.effect.first, b.effect.end));
      if (gapMs < 130) {
        assert.equal(a.effect.end, boundary, 'A ends at B’s raw press');
        assert.equal(b.effect.first, boundary, 'B opens where A ended');
      }
    });
  }

  for (const ending of ['cancel', 'refuse']) {
    test(`END ${rate} Hz a later hold keeps its PCM after a hands-free ${ending} END leaves the ring`, async t => {
      const c = capture(t, rate);
      await c.packets(10);
      const press = c.frame;
      c.arm('A', 'auto', c.now(), press, ending !== 'refuse');
      await c.packets(20);
      const end = c.frame;
      c.release('A', 'auto', c.now(), end);
      if (ending === 'refuse') c.send({type:'policy', id:'A', granted:false, atUs:c.now()});
      else c.send({type:'cancel', id:'A', atUs:c.now(), frameMapping:{epoch:'f', sourceEpoch:'s', markId:'cancelA',
        frameLow:end, frameHigh:end, lowerKnown:true, mappingValid:false, mappingPending:true}});
      await c.packets(60);
      const first = c.frame;
      c.arm('B', 'hold', c.now(), first);
      await c.packets(20);
      c.release('B', 'hold', c.last.at + 1, c.frame);
      const own = c.last.end;
      await c.packets(13);
      if (!c.final('B')) c.finish('B');
      keepsOwn(c, 'B', first + 160, own);
      excludes(t, c, 'A', press, end);
    });
  }
}

for (const ending of ['cancel', 'refuse']) {
  test(`an earlier hold stops at a later hands-free ${ending} whose END is not delivered before a stop`, async t => {
    const c = capture(t, 16000);
    c.arm('P', 'hold', c.origin, 0);
    await c.packets(12);
    const own = c.last.end;
    const release = c.last.at + 1;
    c.release('P', 'hold', release, c.frame);
    const press = c.frame;
    c.arm('A', 'auto', release + 1, press, ending !== 'refuse');
    c.release('A', 'auto', release + 2, press + 3200);
    await c.packets(4);
    const end = c.last.end;
    if (ending === 'refuse') c.send({type:'policy', id:'A', granted:false, atUs:c.now()});
    else c.cancel('A', c.now(), press + 3200);
    c.send({type:'flush', source:1, reason:'suspend'});
    await c.advance(10);
    if (!c.final('P')) c.finish('P');
    keepsOwn(c, 'P', 0, own);
    excludes(t, c, 'A', press, end);
  });
}

test('a cancel without a timestamp keeps the read at its clock value in the erasure', async t => {
  const c = capture(t, 16000);
  await c.packets(10);
  const press = c.frame;
  c.arm('A', 'auto', c.now(), press);
  await c.packets(10);
  c.send({type:'cancel', id:'A', nativeUs:c.now() - c.origin, source:1, releaseSample:c.frame, reason:'sender_not_ready'});
  await c.push();
  await c.play();
  const end = c.last.end;
  await c.packets(4);
  const bPress = c.frame;
  c.arm('B', 'auto', c.now(), bPress);
  c.release('B', 'auto', c.now(), bPress + 640);
  await c.packets(8);
  assert.equal(c.final('B')?.effect.type, 'publication');
  assert.equal(c.final('B').effect.first, end, 'B’s look-back stops at the erased END-tie read');
  keepsOwn(c, 'B', bPress, bPress + 640);
  excludes(t, c, 'A', press, end);
});

for (const rate of shardRate ? [Number(shardRate)] : [16000, 44100, 48000]) {
  if (![16000, 44100, 48000].includes(rate)) continue;
  for (const ending of ['cancel', 'refuse']) {
    test(`N1 ${rate} Hz an earlier publication excludes a later take ${ending === 'cancel' ? 'cancelled' : 'refused'} before its press frame is delivered`, async t => {
      const c = capture(t, rate);
      const sent = [];
      let scanned = 0;
      function publish() {
        for (; scanned < c.effects.length; scanned++) {
          const output = c.effects[scanned];
          if (output.effect.type !== 'publication') continue;
          sent.push(output);
          c.send({type:'published', id:output.effect.id, revision:output.effect.revision});
        }
      }
      c.arm('A', 'hold', c.origin, 0);
      await c.packets(6);
      c.release('A', 'hold', c.last.at + 1, c.frame);
      await c.packets(3);
      const bFirst = c.last.end;
      c.arm('B', 'hold', c.last.at + 2, bFirst, ending === 'cancel');
      const at = c.now() + 1;
      if (ending === 'cancel') c.cancel('B', at, c.frame);
      else c.send({type:'policy', id:'B', granted:false, atUs:at});
      await c.push();
      const bEnd = c.last.end;
      await c.play();
      await c.packets(24);
      c.send({type:'input-barrier', atUs:c.now()});
      publish();
      assert.deepEqual(sent.map(({effect}) => effect.id), ['A']);
      const [a] = sent;
      assert.equal(matches(a.pcm, c.reference(), bFirst, bEnd), 0, 'A sends none of B’s input');
      assert.equal(a.effect.end, bFirst, 'A keeps its tail up to B’s press');
      assert.deepEqual(a.pcm, c.reference().slice(0, a.effect.end));
    });
  }
}

for (const ending of ['cancel', 'refuse']) {
  test(`a hands-free ${ending} END still bounds the retained raw tail after the ring reclaims it`, async t => {
    let ledger = null;
    const accept = TurnLedger.prototype.accept;
    t.mock.method(TurnLedger.prototype, 'accept', function (event) {
      ledger = this;
      return accept.call(this, event);
    });
    const c = capture(t, 16000);
    await c.packets(10);
    const press = c.frame;
    c.arm('A', 'auto', c.now(), press, ending !== 'refuse');
    await c.packets(20);
    const end = c.frame;
    c.release('A', 'auto', c.now(), end);
    if (ending === 'refuse') c.send({type:'policy', id:'A', granted:false, atUs:c.now()});
    else c.send({type:'cancel', id:'A', atUs:c.now(), frameMapping:{epoch:'f', sourceEpoch:'s', markId:'cancelA',
      frameLow:end, frameHigh:end, lowerKnown:true, mappingValid:false, mappingPending:true}});
    await c.packets(60);
    assert.equal(c.final('A')?.effect.type, ending === 'refuse' ? 'not-recorded' : 'discarded');
    assert.ok(ledger.nativeRelayTailState(1).retainedThrough >= end, 'the erased range stays released from the raw tail');
  });
}

test('a successor checkpoint written before its predecessor publishes does not repeat the predecessor’s sent tail', {
  todo: 'BACKLOG O1 (RCANCEL2): the checkpoint floors at the predecessor’s release read, below the end F1 lets the predecessor send',
}, async t => {
  const c = capture(t, 16000);
  const sent = [];
  let scanned = 0;
  function publish() {
    for (; scanned < c.effects.length; scanned++) {
      const output = c.effects[scanned];
      if (output.effect.type !== 'publication') continue;
      sent.push(output);
      c.send({type:'published', id:output.effect.id, revision:output.effect.revision});
    }
  }
  c.arm('A', 'hold', c.origin, 0);
  await c.packets(6, 3);
  c.release('A', 'hold', c.last.at + 1, c.frame);
  await c.packets(3, 3);
  c.arm('B', 'hold', c.last.at + 2, c.frame);
  await c.packets(8, 3);
  c.checkpoint('B');
  await c.packets(17, 3);
  c.send({type:'input-barrier', atUs:c.now()});
  publish();
  const a = sent.find(({effect}) => effect.id === 'A');
  const checkpoint = c.outputs().find(({effect}) => effect.type === 'checkpoint' && effect.id === 'B');
  assert.ok(a && checkpoint);
  assert.ok(checkpoint.effect.raw.first >= a.effect.end,
    `B's checkpoint starts at ${checkpoint.effect.raw.first}, inside A's sent [0, ${a.effect.end})`);
});
