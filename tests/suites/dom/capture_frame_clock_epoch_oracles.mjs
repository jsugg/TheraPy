import assert from 'node:assert/strict';
import test from 'node:test';
import {FrameClock} from '../../../src/therapy/server/static/capture-v62/frame-clock.js';
import {PhysicalInput} from './capture_frame_clock_input.mjs';

test('a press before a new epoch observation keeps every delivered frame as a late-source draft', () => {
  const clock = new FrameClock({epoch: 'previous-source', rate: 16000});
  clock.observe({beforeMs: -8, afterMs: -8, frame: 9856});
  clock.reset('physical-input');
  const opening = clock.map(0, {markId: 'opening'});
  const press = clock.receipt({markId:'opening',epoch:'physical-input',frame:0,arrivedMs:0}) ?? opening;
  assert.equal(press.mappingValid, false);
  const s = new PhysicalInput({kind: 'worklet', start: 8});
  s.arm('A', 0, {frameMapping: press});
  clock.observeBlock({epoch:'physical-input',endFrame:128,length:128,arrivedMs:8});
  s.feed(24);
  const afterEvent = clock.sample({state: 'running', currentTime: 0.024}, () => 24);
  const pendingEnd = clock.map(24, {markId:'end'});
  const interrupt = clock.receipt({markId:'end',epoch:'physical-input',frame:384,arrivedMs:24}) ?? pendingEnd;
  assert.deepEqual([interrupt.frameLow, interrupt.frameHigh], [0, 384]);
  s.send('interrupt', {atUs: 24000, frameMapping: interrupt});
  s.eof();
  const draft = s.draft('A');
  assert.ok(draft);
  assert.equal(s.outcome('A').length, 1);
  assert.equal(s.effects.some(e => e.type === 'publication'), false);
  assert.equal(s.outcome('A').some(e => e.reason === 'no_sound'), false);
  assert.equal(s.physical[draft.first], 128, 'nothing before this epoch delivered frame128 is claimed');
  assert.equal(s.physical[draft.end - 1], 383);
  assert.deepEqual(Array.from(draft.pcm), s.audio, 'the draft keeps every delivered sounded sample');
  assert.equal(draft.reason, 'late_source');
});

test('a captured opening with a missing later pair keeps the mapping-unknown reason', () => {
  const clock = new FrameClock({epoch: 'physical-input', rate: 16000});
  clock.observeBlock({epoch:'physical-input',endFrame:128,length:128,arrivedMs:0});
  const press = clock.map(16);
  assert.equal(press.mappingValid, false);
  const s = new PhysicalInput({kind: 'worklet'});
  s.feed(64);
  s.arm('A', 16, {frameMapping: press});
  s.end('A', 64);
  s.feed(176);
  s.eof();
  s.deadline('A', 11064);
  assert.equal(s.draft('A')?.reason, 'frame_mapping_unknown');
  assert.equal(s.effects.some(e => e.type === 'publication'), false);
});

test('an arm before its source reaches one late-source outcome once its inclusive end is delivered', () => {
  const s = new PhysicalInput({kind: 'worklet', attach: null, start: 1080});
  s.arm('A', 1000, {frameMapping: {mappingValid: false, epoch: 'physical-input', reason: 'frame-opening-unobserved'}});
  s.attach(1000);
  s.feed(3480);
  s.end('A', 3350);
  s.barrier(3500);
  const draft = s.draft('A');
  assert.equal(draft?.reason, 'late_source');
  assert.equal(s.outcome('A').length, 1);
  assert.deepEqual([draft.first, draft.end], [0, 38016]);
  assert.deepEqual(Array.from(draft.pcm), s.audio.slice(0, 38016));
  assert.equal(s.sealed('A'), undefined);
});
