import assert from 'node:assert/strict';
import {test} from 'node:test';
import {createCaptureCore} from '../../../src/therapy/server/static/capture-v62/capture-core.js';

const rates = process.argv[2] === undefined ? [16_000, 44_100, 48_000] : [Number(process.argv[2])];
const quantum = 128;
const inputAt = frame => 1000 + frame % 251;

for (const rate of rates) test(`a ${rate} Hz sounded hold commits a contiguous prefix every two seconds`, t => {
  const period = 2 * rate;
  t.mock.timers.enable({apis: ['setTimeout']});
  let elapsedMs = 0;
  t.mock.method(performance, 'now', () => elapsedMs);
  const startUs = performance.timeOrigin * 1000;
  const port = {postMessage() {}, close() {}};
  const pending = new Map();
  const committed = [];
  let durableEnd = 0, largestWrite = 0, largestPacket = 0, worstLag = 0;
  let ack;

  const core = createCaptureCore({host: 'test', post(message) {
    if (message.type === 'effect-start' && message.effect.type === 'checkpoint') {
      pending.set(message.id, {effect: message.effect, received: 0});
    }
    const transfer = pending.get(message.id);
    if (message.type === 'pcm') {
      if (transfer) {
        const {pcm, offset} = message;
        assert.equal(offset, transfer.received);
        for (let index = 0; index < pcm.length; index++) {
          assert.equal(pcm[index], inputAt(transfer.effect.raw.first + offset + index));
        }
        transfer.received += pcm.length;
        largestPacket = Math.max(largestPacket, pcm.byteLength);
      }
      core.receive({type: 'pcm-accepted', id: message.id});
    }
    if (message.type === 'effect-end' && transfer) {
      const {effect, received} = transfer;
      assert.equal(effect.rate, rate);
      assert.equal(effect.raw.first, durableEnd);
      assert.equal(effect.raw.end, effect.raw.first + received);
      assert.deepEqual(effect.safe, {first: 0, end: effect.raw.end});
      largestWrite = Math.max(largestWrite, 2 * received);
      ack = {type: 'checkpoint-ack', id: effect.id, checkpointRevision: effect.revision, committed: true};
      committed.push(effect.raw.end);
      pending.delete(message.id);
    }
  }});

  core.receive({type: 'enable-checkpoints'});
  core.receive({type: 'attach', source: 1, epoch: 'E', atUs: startUs - 1, port,
    timeKind: 'render', frameEpoch: 'C', sourceEpoch: 'S', rate, tailUs: 100_000});
  core.receive({type: 'arm', id: 'A', owner: 'O', session: 's', mode: 'hold', pressUs: startUs, deliveredUs: startUs,
    frameMapping: {epoch: 'C', sourceEpoch: 'S', frameLow: 0, frameHigh: 0, lowerKnown: true, mappingValid: true}});
  core.receive({type: 'promote', id: 'A'});
  core.receive({type: 'policy', id: 'A', granted: true});

  const liveEnd = Math.floor(20 * rate / quantum) * quantum;
  for (let frame = 0; frame < liveEnd; frame += quantum) {
    const nextMs = (frame + quantum) * 1000 / rate;
    const stepMs = nextMs - elapsedMs;
    port.onmessage({data: {type: 'render-batch', frameEpoch: 'C', sourceEpoch: 'S', samples: quantum, filled: 1,
      pcm: Int16Array.from({length: quantum}, (_, i) => inputAt(frame + i)),
      frames: Float64Array.of(frame), rawFrames: Float64Array.of(frame),
      lengths: Uint16Array.of(quantum), present: Uint8Array.of(1)}});
    elapsedMs = nextMs;
    t.mock.timers.tick(stepMs);
    if (ack) {
      core.receive(ack);
      durableEnd = committed.at(-1);
      ack = undefined;
    }
    worstLag = Math.max(worstLag, frame + quantum - durableEnd);
  }
  core.receive({type: 'cancel', id: 'A', atUs: startUs + elapsedMs * 1000});

  const evidence = {rate, liveEnd, committed, worstLag, largestWrite, largestPacket};
  console.log('DEVICE_RATE_CHECKPOINTS', JSON.stringify(evidence));
  assert.ok(committed.length >= 10, 'periodic checkpoint writes did not run throughout the hold');
  assert.ok(worstLag <= period + quantum, 'the durable prefix fell more than one period behind');
  assert.ok(liveEnd - durableEnd <= period, 'a crash would recover less than the last period allows');
  assert.ok(largestWrite <= 2 * Math.ceil(rate * 2.048), 'ordinary checkpoint PCM exceeded its byte budget');
  assert.ok(largestPacket <= 64 * 1024, 'one packet exceeded the transport limit');
});
