import assert from 'node:assert/strict';
import test from 'node:test';

function block(c, frame, arrivedMs) { c.observeBlock({epoch:c.epoch,sourceEpoch:'source-1',endFrame:frame+128,length:128,arrivedMs}); }

const module = await import('../../../src/therapy/server/static/capture-v62/frame-clock.js').catch(() => ({}));
function clock() {
  assert.equal(typeof module.FrameClock, 'function', 'the single bracket mapper must exist');
  return new module.FrameClock({epoch: 'context-1', rate: 16000, blockFrames: 128, periodMs: 8});
}

function received(c, at, frame, markId = 'moment') {
  const pending = c.map(at, {markId, sourceEpoch: 'source-1', postedMs: at + 1});
  if (typeof c.receipt !== 'function') return pending;
  return c.receipt({markId, epoch: c.epoch, sourceEpoch: 'source-1', frame, arrivedMs: at + 2}) ?? pending;
}

test('frame mapper uses corrected blocks below and a physical receipt above', () => {
  const c = clock();
  block(c,1600,101);
  block(c,1728,109);
  const m = received(c, 105, 1728);
  assert.equal(m.mappingValid, true); assert.equal(m.frameLow, 1600); assert.equal(m.frameHigh, 1728);
  assert.equal(m.widthFrames, 128); assert.equal(m.epoch, 'context-1');
});
test('an earlier block arrival is a lower bound, never a future arrival', () => {
  const c = clock();
  c.observe({beforeMs:100,afterMs:101,frame:1600});
  c.observeBlock({epoch: 'context-1', sourceEpoch:'source-1', endFrame: 1664, arrivedMs: 104, length: 128});
  c.observeBlock({epoch: 'context-1', sourceEpoch:'source-1', endFrame: 1792, arrivedMs: 107, length: 128});
  c.observe({beforeMs:108,afterMs:109,frame:1792});
  assert.equal(received(c, 105, 1792).frameLow, 1536);
});
test('a delayed event uses its own timestamp, not its handler time', () => {
  const c = clock();
  for (let i=0;i<=8;i++) block(c,i*128,i*8+0.1);
  const m = received(c, 20, 384);
  assert.equal(m.frameLow, 256); assert.equal(m.frameHigh, 384);
});
test('neither the wall clock nor an output timestamp participates in the mapper', () => {
  const c = clock(), dateNow = Date.now;
  block(c,1600,101);
  block(c,1728,109);
  const before = received(c, 105, 1728);
  try {Date.now = () => -9e12; assert.deepEqual(received(c, 105, 1728), before);} finally {Date.now = dateNow;}
});
test('missing bounds remain unknown rather than a midpoint guess', () => {
  const c = clock();
  block(c,1600,101);
  assert.equal(c.map(99).mappingValid, false);
  assert.equal(c.map(105).mappingValid, false);
});
test('a source/context epoch cannot borrow observations across a pause', () => {
  const c = clock();
  block(c,1600,101);
  c.reset('context-2');
  block(c,0,109);
  assert.equal(c.map(105).mappingValid, false);
  assert.equal(c.observeBlock({epoch: 'context-1', sourceEpoch:'source-1', endFrame: 99999, arrivedMs: 104, length: 128}), false);
});
test('backward page reads cannot invalidate a block-only pairing', () => {
  const c=clock(); block(c,1536,99);
  c.observe({beforeMs:100,afterMs:101,frame:1600});
  c.observe({beforeMs:108,afterMs:109,frame:1472});
  assert.equal(received(c,105,1664).mappingValid,true);
});
test('a wide known interval retains its measured width', () => {
  const c = clock();
  block(c,1600,101);
  block(c,4800,301);
  const m = received(c, 200, 4800);
  assert.equal(m.mappingValid, true); assert.equal(m.widthFrames, 3200);
  assert.ok(m.widthFrames * 1000 / 16000 > 110);
});

test('the receipt is an upper bound despite epoch round-trip precision', () => {
  const c = clock();
  block(c,1472,92);
  const afterEvent = c.sample({state: 'running', currentTime: 0.1}, () => 100);
  const m = received(c, 100.000146484375, 1600);
  assert.equal(m.mappingValid, true);
  assert.ok(m.frameLow <= 1600 && m.frameHigh >= 1600);
});

test('an earlier rendered-block proof cannot be contradicted by a lagging main-thread audio read', () => {
  const c = clock();
  block(c,4096,100);
  c.observeBlock({epoch: 'context-1', sourceEpoch:'source-1', endFrame: 4480, arrivedMs: 101, length: 128});
  const afterEvent = c.sample({state: 'running', currentTime: 4096 / 16000}, () => 102);
  const m = received(c, 101.5, 4480);
  assert.equal(m.mappingValid, true);
  assert.equal(m.frameLow, 4352);
  assert.ok(m.frameHigh >= 4480, 'the causal upper bound includes the earlier delivered frame proof');
});


test('a page read never completes a mapping without a worklet receipt', () => {
  const c = clock();
  block(c,4096,100);
  c.observe({beforeMs: 102, afterMs: 102, frame: 4224});
  const pending = c.map(101, {markId: 'lost', sourceEpoch: 'source-1', postedMs: 102});
  assert.equal(pending.mappingPending, true);
  assert.equal(pending.mappingValid, false);
  assert.equal(pending.frameLow, 4096);
  assert.equal(pending.frameHigh, undefined);
});

test('the measured one-quantum main-thread lag does not contradict a causal receipt', () => {
  const c = clock();
  c.observeBlock({epoch: 'context-1', sourceEpoch:'source-1', endFrame: 4224, arrivedMs: 101, length: 128});
  c.observe({beforeMs: 102, afterMs: 102, frame: 4096});
  const m = received(c, 101.5, 4352);
  assert.deepEqual([m.mappingValid, m.frameLow, m.frameHigh], [true, 4096, 4352]);
});

test('an old-epoch receipt cannot resolve a mark in a new epoch', () => {
  const c = clock();
  block(c,4096,100);
  const pending = c.map(101, {markId: 'epoch-mark', sourceEpoch: 'source-1', postedMs: 102});
  assert.equal(pending.mappingPending, true);
  assert.equal(c.receipt({markId: 'epoch-mark', epoch: 'older', sourceEpoch: 'source-1', frame: 4352, arrivedMs: 103}), null);
  assert.equal(c.map(101, {markId: 'epoch-mark', sourceEpoch: 'source-1'}).mappingPending, true);
});

test('a duplicate receipt cannot move a completed mapping', () => {
  const c = clock();
  block(c,4096,100);
  const mapping = received(c, 101, 4352, 'duplicate');
  assert.equal(mapping.mappingValid, true);
  assert.equal(typeof c.receipt, 'function');
  assert.equal(c.receipt({markId: 'duplicate', epoch: c.epoch, sourceEpoch: 'source-1', frame: 4608, arrivedMs: 105}), null);
  assert.deepEqual(c.map(101, {markId: 'duplicate', sourceEpoch: 'source-1'}), mapping);
});

test('a cancelled mark ignores its reply without reopening a mapping', () => {
  const c = clock();
  block(c,4096,100);
  c.map(101, {markId: 'cancelled', sourceEpoch: 'source-1', postedMs: 102});
  assert.equal(typeof c.forget, 'function');
  c.forget('cancelled');
  assert.equal(c.receipt({markId: 'cancelled', epoch: c.epoch, sourceEpoch: 'source-1', frame: 4352, arrivedMs: 103}), null);
});

test('a mark discarded at its deadline ignores a later reply', () => {
  const c = clock();
  block(c,4096,100);
  c.map(101, {markId: 'deadline', sourceEpoch: 'source-1', postedMs: 102});
  assert.equal(typeof c.forget, 'function');
  c.forget('deadline');
  assert.equal(c.receipt({markId: 'deadline', epoch: c.epoch, sourceEpoch: 'source-1', frame: 4352, arrivedMs: 11102}), null);
});

test('page reads never alter the block lower bound through epoch-roundtrip rounding', () => {
  const c = clock();
  block(c,1472,92);
  const afterEvent = c.sample({state:'running',currentTime:0.1},()=>100);
  c.map(100.000146484375,{markId:'causal-lower',sourceEpoch:'source-1'});
  const m=c.receipt({markId:'causal-lower',epoch:c.epoch,sourceEpoch:'source-1',frame:1728,arrivedMs:108});
  assert.equal(m.frameLow,1472);
});
