import assert from 'node:assert/strict';
import test from 'node:test';
import {PhysicalInput} from './capture_frame_clock_input.mjs';

function opened({press = 1000, start = 1080} = {}) {
  const s = new PhysicalInput({kind: 'worklet', start});
  s.arm('A', press);
  return s;
}
function finish(s, release) {
  s.end('A', release);
  s.feed(release + 128, {zero: true});
  s.barrier(release + 200);
}
function absent(s) {
  const firstFrame = s.at * 16;
  s.read(new Int16Array(128), Array.from({length: 128}, (_, j) => firstFrame + j), {
    frameBlocks: [{firstFrame, length: 128, present: false}],
  });
  s.at += 8;
}

test('the original cold input keeps its present-zero start eighty milliseconds after the press', () => {
  const s = opened();
  s.feed(3320, {zero: true});
  s.feed(3328);
  s.feed(3480, {zero: true});
  s.end('A', 3350);
  s.barrier(3500);
  s.complete('A');
  const sent = s.proposals.get('A');
  assert.deepEqual([sent.first, sent.end, sent.pcm.length], [0, 38016, 38016]);
  assert.equal(sent.pcm.findIndex(v => v !== 0), 35840);
  assert.deepEqual(Array.from(sent.pcm), s.audio.slice(0, 38016));
});

test('the unchanged eight-hundred-sample window admits a first sounded block at forty-nine milliseconds', () => {
  const s = opened({press: 1007, start: 1056});
  s.feed(1200);
  finish(s, 1200);
  s.complete('A');
});

test('a first sounded block at fifty-one milliseconds is late source', () => {
  const s = opened({press: 1005, start: 1056});
  s.feed(1200);
  finish(s, 1200);
  assert.equal(s.draft('A')?.reason, 'late_source');
  assert.equal(s.sealed('A'), undefined);
});

test('the retained zero-start limit sends the delivered input even after five hundred milliseconds', () => {
  // Retained limit: the undelivered prefix is not captured, but a present-zero start still sends.
  const s = opened({press: 1004, start: 1504});
  s.feed(1512, {zero: true});
  s.feed(1704);
  finish(s, 1704);
  s.complete('A');
  assert.equal(s.proposals.get('A').first, 0);
});

test('an absent first bus cannot use the present-zero startup exception', () => {
  const s = opened();
  absent(s);
  s.feed(1096, {zero: true});
  s.feed(1200);
  finish(s, 1200);
  assert.equal(s.draft('A')?.reason, 'late_source');
  assert.equal(s.sealed('A'), undefined);
});

test('an absent bus after present blocks is required-input loss', () => {
  const s = opened({press: 1000, start: 1000});
  s.feed(1080);
  absent(s);
  s.feed(1200);
  finish(s, 1200);
  assert.equal(s.draft('A')?.reason, 'producer_drop');
  assert.equal(s.sealed('A'), undefined);
});

test('a source that never delivers a present block reports capture failure', () => {
  const s = opened({press: 1000, start: 1000});
  while (s.at < 1328) absent(s);
  s.end('A', 1200);
  s.barrier(1400);
  assert.deepEqual(s.outcome('A').map(e => [e.type, e.reason]), [['not-recorded', 'unproved_capture']]);
});
