import assert from 'node:assert/strict';
import {test} from 'node:test';
import {createCaptureCore} from '../../../src/therapy/server/static/capture-v62/capture-core.js';

const MOD = 2 ** 24;
const tags = (first, length) => Float32Array.from({length}, (_, i) => ((first + i) % MOD + 1) / MOD);
const block = first => ({epoch: 'f', sourceEpoch: 's', firstFrame: first, rawFirstFrame: first, length: 128, present: true});
const mark = (id, frame) => ({epoch: 'f', sourceEpoch: 's', markId: id, frameLow: frame, frameHigh: frame, lowerKnown: true, mappingValid: true});
const settle = () => new Promise(setImmediate);
const plane = (chunk, index) => Array.from(chunk.data.subarray(index * chunk.numberOfFrames, (index + 1) * chunk.numberOfFrames));

function setupNativeRelay(t, {clockTimeoutMs = 5_000} = {}) {
  t.mock.timers.enable({apis: ['setTimeout']});
  let elapsed = 0;
  t.mock.method(performance, 'now', () => elapsed);
  const savedAudioData = globalThis.AudioData;
  globalThis.AudioData = class {
    constructor(init) { Object.assign(this, init); }
    close() {}
  };
  t.after(() => { globalThis.AudioData = savedAudioData; });

  const timeOriginUs = performance.timeOrigin * 1000;
  const effects = [];
  const core = createCaptureCore({
    host: 'test',
    post(message) {
      if (message.type === 'effect' || message.type === 'effect-start') {
        effects.push(message.effect);
      }
      if (message.type === 'pcm') {
        core.receive({type: 'pcm-accepted', id: message.id});
      }
    },
  });
  const send = event => core.receive(event);
  const advance = async ms => {
    elapsed += ms;
    t.mock.timers.tick(ms);
    await settle();
    await settle();
  };
  send({type: 'enable-checkpoints'});

  const attach = (source, {holdCounter = false} = {}) => {
    const frameEpoch = 'f';
    const sourceEpoch = `source-${source}`;
    let raw, input, rendered = 0, rawFrames = 0;
    const written = [];
    const pendingCounterReplies = [];
    const counter = new MessageChannel();
    counter.port1.onmessage = ({data}) => {
      const receipt = data === 'snapshot' ? {count: 0, total: rawFrames, live: true} : 0;
      const reply = () => counter.port1.postMessage(receipt);
      if (holdCounter) pendingCounterReplies.push(reply);
      else reply();
    };
    t.after(() => { counter.port1.close(); counter.port2.close(); });
    send({
      type: 'attach',
      source,
      epoch: sourceEpoch,
      timeKind: 'render',
      nativeFrames: true,
      sourceMarkers: true,
      frameEpoch,
      sourceEpoch,
      frameAnchor: 0,
      rate: 16000,
      tailUs: 100000,
      atUs: timeOriginUs,
      relayTimeOriginUs: timeOriginUs,
      relayClockTimeoutMs: clockTimeoutMs,
      relayCounterPort: counter.port2,
      readable: new ReadableStream({start(controller) { input = controller; }}),
      relayReadable: new ReadableStream({start(controller) { raw = controller; }}),
      relayWritable: new WritableStream({write(frame) { written.push(frame); }}),
    });
    t.after(() => send({type: 'detach', source}));

    let played = 0;
    const pushAndRender = async (pcm, timestampUs) => {
      rawFrames++;
      raw.enqueue({
        sampleRate: 16000,
        numberOfChannels: 1,
        numberOfFrames: pcm.length,
        timestamp: timestampUs,
        copyTo(channel) { channel.set(pcm); },
        close() {},
      });
      await settle();
      await settle();
      while (played < written.length) {
        const chunk = written[played++];
        const ch0 = plane(chunk, 0);
        const ch1 = plane(chunk, 1);
        const end = rendered + ch0.length;
        for (let first = Math.ceil(rendered / 128) * 128; first < end; first += 128) {
          send({type: 'native-block', source, block: {...block(first), sourceEpoch}});
        }
        const planes = [ch0, tags(rendered, ch0.length), ch1];
        input.enqueue({
          sampleRate: 16000,
          numberOfChannels: 3,
          numberOfFrames: ch0.length,
          timestamp: rendered * 62.5,
          copyTo(channel, {planeIndex}) { channel.set(planes[planeIndex]); },
          close() {},
        });
        rendered = end;
        await settle();
        await settle();
      }
    };

    const armHold = (id, pressFrame = 0) => {
      const pressUs = timeOriginUs + elapsed * 1000;
      const bracket = (markId, frame) => ({...mark(markId, frame), sourceEpoch});
      send({
        type: 'arm',
        id,
        mode: 'hold',
        owner: 'owner-1',
        session: 'session-1',
        pressUs,
        deliveredUs: pressUs,
        frameMapping: bracket('arm', pressFrame),
      });
      send({type: 'promote', id, mode: 'hold'});
      send({type: 'policy', id, granted: true});
    };

    const flushCounter = async () => {
      while (pendingCounterReplies.length) {
        pendingCounterReplies.shift()();
        await settle();
        await settle();
      }
    };

    return {source, sourceEpoch, pushAndRender, armHold, flushCounter, bracket: (id, frame) => ({...mark(id, frame), sourceEpoch})};
  };

  const checkpointsFor = id => effects.filter(e => e.type === 'checkpoint' && e.id === id);
  const proveClock = (source, offsetUs = timeOriginUs - TICKS_BASE) => {
    const now = timeOriginUs + elapsed * 1000;
    send({type: 'native-relay-clock', source, lowerUs: offsetUs - 1000, upperUs: offsetUs + 1000, atUs: now});
  };
  return {send, attach, advance, effects, checkpointsFor, proveClock, timeOriginUs};
}

const SOUND_512 = Float32Array.from({length: 512}, () => 0.35);
const TICKS_BASE = 9_000_000_000;

test('proving native-relay-clock after first checkpoint-ack immediately refreshes to a safe checkpoint', async t => {
  const c = setupNativeRelay(t);
  const relay = c.attach(1);
  // Tick-realm timestamps (far from timeOriginUs) require native-relay-clock proof.
  relay.armHold('T1', 0);
  await relay.pushAndRender(SOUND_512, TICKS_BASE);
  await relay.pushAndRender(SOUND_512, TICKS_BASE + 32_000);
  await c.advance(100);

  const beforeClock = c.checkpointsFor('T1');
  assert.equal(beforeClock.length, 1);
  assert.equal(beforeClock[0].safe, null);
  assert.equal(beforeClock[0].retryProved, false);

  c.send({type: 'checkpoint-ack', id: 'T1', checkpointRevision: beforeClock[0].revision, committed: true});
  await settle();

  // Proving the relay clock 10ms later must immediately emit safe revision 2 (well before 2000ms).
  await c.advance(10);
  c.proveClock(1);
  await settle();

  const afterClock = c.checkpointsFor('T1');
  assert.equal(afterClock.length, 2, 'must refresh first unsafe checkpoint as soon as relay clock proves');
  assert.equal(afterClock[1].revision, 2);
  assert.ok(afterClock[1].safe && afterClock[1].safe.end > afterClock[1].safe.first, afterClock[1]);
  assert.equal(afterClock[1].retryProved, true);
});

test('proving native-relay-clock while first checkpoint write is in flight refreshes immediately on checkpoint-ack', async t => {
  const c = setupNativeRelay(t);
  const relay = c.attach(1);
  relay.armHold('T2', 0);
  await relay.pushAndRender(SOUND_512, TICKS_BASE);
  await relay.pushAndRender(SOUND_512, TICKS_BASE + 32_000);
  await c.advance(100);

  const first = c.checkpointsFor('T2');
  assert.equal(first.length, 1);
  assert.equal(first[0].safe, null);

  // Clock becomes proved BEFORE checkpoint-ack returns (write still in flight).
  c.proveClock(1);
  await settle();
  assert.equal(c.checkpointsFor('T2').length, 1, 'must not overlap an in-flight checkpoint write');

  // Once ack completes revision 1, revision 2 must emit immediately with safe proof.
  c.send({type: 'checkpoint-ack', id: 'T2', checkpointRevision: first[0].revision, committed: true});
  await settle();

  const afterAck = c.checkpointsFor('T2');
  assert.equal(afterAck.length, 2, 'must refresh immediately after in-flight unsafe checkpoint acks');
  assert.equal(afterAck[1].revision, 2);
  assert.ok(afterAck[1].safe && afterAck[1].safe.end > afterAck[1].safe.first);
  assert.equal(afterAck[1].retryProved, true);
});

test('rejected or withheld clock never refreshes an unsafe checkpoint', async t => {
  const c = setupNativeRelay(t);
  const relay = c.attach(1);
  relay.armHold('T3', 0);
  await relay.pushAndRender(SOUND_512, TICKS_BASE);
  await relay.pushAndRender(SOUND_512, TICKS_BASE + 32_000);
  await c.advance(100);

  const first = c.checkpointsFor('T3');
  assert.equal(first.length, 1);
  assert.equal(first[0].safe, null);
  c.send({type: 'checkpoint-ack', id: 'T3', checkpointRevision: first[0].revision, committed: true});

  c.send({type: 'native-relay-clock', source: 1, rejected: true, reason: 'clock_unavailable'});
  await settle();
  assert.equal(c.checkpointsFor('T3').length, 1, 'rejected clock must not trigger a checkpoint refresh');
  assert.equal(c.checkpointsFor('T3')[0].safe, null);
});

test('out-of-range native-relay-clock bounds never refresh an unsafe checkpoint', async t => {
  const c = setupNativeRelay(t);
  const relay = c.attach(1);
  relay.armHold('T3b', 0);
  await relay.pushAndRender(SOUND_512, TICKS_BASE);
  await relay.pushAndRender(SOUND_512, TICKS_BASE + 32_000);
  await c.advance(100);

  const first = c.checkpointsFor('T3b');
  assert.equal(first.length, 1);
  assert.equal(first[0].safe, null);
  c.send({type: 'checkpoint-ack', id: 'T3b', checkpointRevision: first[0].revision, committed: true});

  // Bogus offset that fails TurnLedger's plausibility bounds.
  c.proveClock(1, 0);
  await settle();
  assert.equal(c.checkpointsFor('T3b').length, 1, 'unproved out-of-range clock must not refresh');
  assert.equal(c.checkpointsFor('T3b')[0].safe, null);
});

test('proving clock on an unrelated source does not refresh a turn on another source', async t => {
  const c = setupNativeRelay(t);
  const relay1 = c.attach(1);
  relay1.armHold('T4', 0);
  await relay1.pushAndRender(SOUND_512, TICKS_BASE);
  await relay1.pushAndRender(SOUND_512, TICKS_BASE + 32_000);
  const relay2 = c.attach(2);
  await relay2.pushAndRender(SOUND_512, TICKS_BASE);
  await c.advance(100);

  const first = c.checkpointsFor('T4');
  assert.equal(first.length, 1);
  assert.equal(first[0].safe, null);
  c.send({type: 'checkpoint-ack', id: 'T4', checkpointRevision: first[0].revision, committed: true});

  // Proving source 2 must NOT refresh turn T4 on source 1.
  c.proveClock(2);
  await settle();
  assert.equal(c.checkpointsFor('T4').length, 1);

  // Proving source 1 DOES refresh turn T4.
  c.proveClock(1);
  await settle();
  const after = c.checkpointsFor('T4');
  assert.equal(after.length, 2);
  assert.equal(after[1].retryProved, true);
});

for (const [mode, label] of [
  ['cancel', 'cancelled'],
  ['release', 'released'],
  ['release-inflight', 'released-while-in-flight'],
]) {
  test(`${label} turn is never refreshed when clock proves late`, async t => {
    const c = setupNativeRelay(t);
    const relay = c.attach(1);
    const id = `T-${mode}`;
    relay.armHold(id, 0);
    await relay.pushAndRender(SOUND_512, TICKS_BASE);
    await relay.pushAndRender(SOUND_512, TICKS_BASE + 32_000);
    await c.advance(100);

    const first = c.checkpointsFor(id);
    assert.equal(first.length, 1);
    assert.equal(first[0].safe, null);

    if (mode === 'release-inflight') {
      // Clock proves while write is in flight, then turn releases BEFORE ack arrives.
      c.proveClock(1);
      c.send({type: 'release', id, atUs: c.timeOriginUs + 150_000, frameMapping: relay.bracket('rel', 1024)});
      c.send({type: 'checkpoint-ack', id, checkpointRevision: first[0].revision, committed: true});
    } else {
      c.send({type: 'checkpoint-ack', id, checkpointRevision: first[0].revision, committed: true});
      if (mode === 'cancel') {
        c.send({type: 'cancel', id, atUs: c.timeOriginUs + 150_000});
      } else {
        c.send({type: 'release', id, atUs: c.timeOriginUs + 150_000, frameMapping: relay.bracket('rel', 1024)});
      }
      await settle();
      c.proveClock(1);
    }
    await settle();
    assert.equal(
      c.checkpointsFor(id).length,
      1,
      `${label} turn must not receive a late clock-triggered checkpoint refresh`
    );
  });
}

test('discard-counter receipt arriving after clock proof refreshes unsafe checkpoint before 300ms', async t => {
  const c = setupNativeRelay(t);
  const relay = c.attach(1, {holdCounter: true});
  relay.armHold('T-counter', 0);
  await relay.pushAndRender(SOUND_512, TICKS_BASE);
  await relay.pushAndRender(SOUND_512, TICKS_BASE + 32_000);
  await c.advance(100);

  const first = c.checkpointsFor('T-counter');
  assert.equal(first.length, 1);
  assert.equal(first[0].safe, null);
  c.send({type: 'checkpoint-ack', id: 'T-counter', checkpointRevision: first[0].revision, committed: true});
  await settle();

  // Clock proves first, while counter receipt has not arrived yet.
  await c.advance(20);
  c.proveClock(1);
  await settle();
  // Must NOT emit a wasted unsafe revision 2 while counter coverage is still missing.
  assert.equal(c.checkpointsFor('T-counter').length, 1);

  // Valid discard-counter receipt arrives at 150ms (well before 300ms unload & 2000ms timer).
  await c.advance(30);
  await relay.flushCounter();

  const afterCounter = c.checkpointsFor('T-counter');
  assert.equal(afterCounter.length, 2, 'counter receipt after clock proof must immediately emit safe checkpoint');
  assert.equal(afterCounter[1].revision, 2);
  assert.ok(afterCounter[1].safe && afterCounter[1].safe.end > afterCounter[1].safe.first, afterCounter[1]);
  assert.equal(afterCounter[1].retryProved, true);
});

test('counter receipt arriving while unsafe revision 1 is in flight after clock proof refreshes on ack', async t => {
  const c = setupNativeRelay(t);
  const relay = c.attach(1, {holdCounter: true});
  relay.armHold('T-counter-inflight', 0);
  await relay.pushAndRender(SOUND_512, TICKS_BASE);
  await relay.pushAndRender(SOUND_512, TICKS_BASE + 32_000);
  await c.advance(100);

  const first = c.checkpointsFor('T-counter-inflight');
  assert.equal(first.length, 1);
  assert.equal(first[0].safe, null);

  // Clock proves while rev 1 write is still in flight and counter receipt is still pending.
  await c.advance(20);
  c.proveClock(1);
  await settle();
  assert.equal(c.checkpointsFor('T-counter-inflight').length, 1);

  // Ack arrives before counter receipt: must still wait for counter without emitting unsafe rev 2.
  c.send({type: 'checkpoint-ack', id: 'T-counter-inflight', checkpointRevision: first[0].revision, committed: true});
  await settle();
  assert.equal(c.checkpointsFor('T-counter-inflight').length, 1);

  // Valid counter receipt arrives before 300ms unload: must immediately emit safe rev 2.
  await c.advance(30);
  await relay.flushCounter();
  const after = c.checkpointsFor('T-counter-inflight');
  assert.equal(after.length, 2);
  assert.equal(after[1].revision, 2);
  assert.equal(after[1].retryProved, true);
});

test('first checkpoint emitted already clock-proved but awaiting counter refreshes on counter receipt', async t => {
  const c = setupNativeRelay(t);
  const relay = c.attach(1, {holdCounter: true});
  relay.armHold('T-counter-only', 0);
  await relay.pushAndRender(SOUND_512, TICKS_BASE);
  await relay.pushAndRender(SOUND_512, TICKS_BASE + 32_000);
  // Clock proves BEFORE first checkpoint fires at 100ms, while counter receipt is still held.
  c.proveClock(1);
  await c.advance(100);

  const first = c.checkpointsFor('T-counter-only');
  assert.equal(first.length, 1);
  assert.equal(first[0].safe, null, 'rev 1 must be unsafe while counter receipt is missing');

  // Counter arrives while rev 1 is still in flight, then ack arrives -> rev 2 refreshes safe.
  await c.advance(20);
  await relay.flushCounter();
  assert.equal(c.checkpointsFor('T-counter-only').length, 1);

  c.send({type: 'checkpoint-ack', id: 'T-counter-only', checkpointRevision: first[0].revision, committed: true});
  await settle();
  const after = c.checkpointsFor('T-counter-only');
  assert.equal(after.length, 2);
  assert.equal(after[1].revision, 2);
  assert.equal(after[1].retryProved, true);
});
