import assert from 'node:assert/strict';
import {test} from 'node:test';
import {PhysicalInput, valueAt} from './capture_frame_clock_input.mjs';

function own(input, id, type, first, end) {
  const rows = input.outcome(id);
  assert.equal(rows.length, 1, `${id}: one outcome`);
  assert.equal(rows[0].type, type, `${id}: ${type}`);
  const part = type === 'sealed' ? input.proposals.get(id) : rows[0];
  assert.deepEqual([part.first, part.end], [first, end], `${id}: assigned span`);
  assert.deepEqual(Array.from(part.pcm), input.audio.slice(first, end), `${id}: own input`);
}

test('worklet: A settles while B stays held', () => {
  const kind = 'worklet';
  const input = new PhysicalInput({kind});
  input.feed(800); input.arm('A', 800);
  input.feed(1000); input.end('A', 1000); input.arm('B', 1005);
  input.feed(1200); input.barrier(1200);
  assert.ok(input.sealed('A'), 'A own proof never waits for B end');
  assert.deepEqual(input.outcome('B'), []);
});

test('sent A keeps its whole tail and B owns from that end', () => {
  const input = new PhysicalInput({kind:'worklet'});
  input.feed(800); input.arm('A',800);
  input.feed(1000); input.end('A',1000); input.arm('B',1005);
  input.feed(1240); input.end('B',1240); input.feed(1504); input.barrier();
  own(input,'A','sealed',12800,17792);
  own(input,'B','sealed',17792,21632);
});

test('composer A stops at B earliest press without a click clamp', () => {
  const input = new PhysicalInput({kind:'worklet'});
  input.feed(800); input.arm('A',800);
  input.feed(1000); input.end('A',1000,'draft'); input.arm('B',990);
  input.feed(1240); input.end('B',1240); input.feed(1504); input.barrier();
  own(input,'A','draft',12800,15840);
  own(input,'B','sealed',15840,21632);
});

test('cancelled A contests no part of B', () => {
  const input = new PhysicalInput({kind:'worklet'});
  input.feed(800); input.arm('A',800);
  input.feed(1000); input.end('A',1000,'cancel'); input.arm('B',1005);
  input.feed(1240); input.end('B',1240); input.feed(1504); input.barrier();
  own(input,'B','sealed',16080,21632);
  assert.deepEqual(input.outcome('A').map(e=>e.type),['discarded']);
});

test('only contested sound is sent once by A and B has no sound', () => {
  const input = new PhysicalInput({kind:'worklet'});
  const signal = i => i >= 16080 && i < 16336 ? valueAt(i) : 0;
  input.feed(800,{signal}); input.arm('A',800);
  input.feed(1000,{signal}); input.end('A',1000); input.arm('B',1005);
  input.feed(1240,{signal}); input.end('B',1240); input.feed(1504,{signal}); input.barrier();
  own(input,'A','sealed',12800,17792);
  assert.deepEqual(input.outcome('B').map(e=>[e.type,e.reason]),[['not-recorded','no_sound']]);
  assert.equal(input.effects.some(e=>e.type==='overlap'),false);
});

test('three adjacent holds settle in gesture order', () => {
  const input = new PhysicalInput({kind:'worklet'});
  input.feed(800); input.arm('A',800);
  input.feed(1000); input.end('A',1000); input.arm('B',1005);
  input.feed(1080); input.end('B',1080); input.arm('C',1085);
  input.feed(1400); input.end('C',1400); input.feed(1600); input.barrier();
  own(input,'A','sealed',12800,17792);
  own(input,'B','sealed',17792,19072);
  own(input,'C','sealed',19072,24192);
  assert.deepEqual(input.effects.filter(e=>e.type==='sealed').map(e=>e.id),['A','B','C']);
});

test('a successor beyond A tail never inherits an earlier hand-off', () => {
  const input = new PhysicalInput({kind:'worklet'});
  input.feed(800); input.arm('A',800);
  input.feed(1008); input.end('A',1007); input.arm('B',1115);
  input.feed(1320); input.end('B',1320); input.feed(1600); input.barrier();
  own(input,'A','sealed',12800,17792);
  own(input,'B','sealed',17840,22912);
});


test('native keeps its version-3 wait and split until B is proved', () => {
  const input = new PhysicalInput({kind:'processor'});
  input.feed(800); input.arm('A',800);
  input.feed(1000); input.end('A',1000); input.arm('B',1005);
  input.feed(1200); input.barrier(1200);
  assert.deepEqual(input.outcome('A'),[]);
  input.feed(1240); input.end('B',1240); input.feed(1500); input.barrier();
  own(input,'A','sealed',12800,16080);
  own(input,'B','sealed',16080,20160);
});

test('native judges each version-3 span instead of making a shared card', () => {
  const input = new PhysicalInput({kind:'processor'});
  const signal = i => i >= 16080 && i < 16336 ? valueAt(i) : 0;
  input.feed(800,{signal}); input.arm('A',800);
  input.feed(1000,{signal}); input.end('A',1000); input.arm('B',1005);
  input.feed(1240,{signal}); input.end('B',1240); input.feed(1500,{signal}); input.barrier();
  assert.deepEqual(input.outcome('A').map(e=>[e.type,e.reason]),[['not-recorded','no_sound']]);
  own(input,'B','sealed',16080,20160);
});
