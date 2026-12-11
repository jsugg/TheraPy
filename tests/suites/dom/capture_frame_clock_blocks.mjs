import assert from 'node:assert/strict';
import test from 'node:test';
import {RenderBatcher} from '../../../src/therapy/server/static/capture-v62/render-batcher.js';
import {PhysicalInput, realWorklet} from './capture_frame_clock_input.mjs';

test('a batch preserves the actual length and presence of each input block', () => {
  const sent = [];
  const batcher = new RenderBatcher({post: batch => sent.push(batch)});
  batcher.push(new Float32Array(256).fill(0.25), 4096, 256);
  batcher.push(null, 4352, 64);
  batcher.end();
  assert.equal(sent.length, 1);
  const batch = sent[0];
  assert.equal(batch.samples, 320);
  assert.deepEqual(Array.from(batch.lengths.slice(0, batch.filled)), [256, 64]);
  assert.deepEqual(Array.from(batch.frames.slice(0, batch.filled)), [4096, 4352]);
  assert.deepEqual(Array.from(batch.present.slice(0, batch.filled)), [1, 0]);
  assert.ok(batch.pcm.slice(0, 256).every(n => n === 8191));
  assert.ok(batch.pcm.slice(256, 320).every(n => n === 0));
  batcher.giveBack(batch);
  for (const field of ['pcm', 'lengths', 'frames', 'present']) assert.ok(batch[field].every(n => n === 0));
});

test('a stale source end command cannot stop the replacement source', () => {
  const input = new PhysicalInput({kind: 'worklet'});
  const worklet = realWorklet(input);
  worklet.command({source: 1, sourceEpoch: 'previous-source', end: true});
  assert.ok(worklet.processor.batcher);
});

test('a press wider than 400ms stays a draft with its mapping reason', () => {
  const s = new PhysicalInput({kind: 'worklet'});
  s.feed(800);
  s.arm('A', 800, {frameMapping: {...s.mapping(800), frameLow: 5600, frameHigh: 12800, widthFrames: 7200}});
  s.feed(1200); s.end('A', 1200); s.feed(1504); s.barrier(); s.eof();
  assert.equal(s.sealed('A'), undefined);
  assert.equal(s.draft('A')?.reason, 'frame_mapping_wide');
});

test('a released end inside a missing block has a bounded draft, not all later input', () => {
  const s = new PhysicalInput({kind: 'worklet'});
  s.feed(800); s.arm('A', 800); s.feed(1000); s.end('A', 1004);
  s.send('frame-gap', {source: 1, frameEpoch: 'physical-input', firstFrame: 16000, length: 128});
  s.at = 1008; s.feed(1504); s.eof(); s.barrier();
  assert.equal(s.sealed('A'), undefined);
  assert.equal(s.draft('A')?.end, 17664);
  assert.deepEqual(Array.from(s.draft('A').pcm), s.audio.slice(s.draft('A').first, 17664));
});

test('a missing block at the tail cannot extend the cut to a later delivered block', () => {
  const s = new PhysicalInput({kind: 'worklet'});
  s.feed(800); s.arm('A', 800); s.feed(1000); s.end('A', 1000); s.feed(1104);
  for (const firstFrame of [17664, 17792]) s.send('frame-gap', {
    source: 1, frameEpoch: 'physical-input', firstFrame, length: 128});
  s.at = 1120; s.feed(1504); s.eof(); s.barrier();
  assert.equal(s.sealed('A'), undefined);
  assert.equal(s.draft('A')?.end, 17664);
  assert.ok(s.draft('A').overrunBoundUs <= 112000);
});

test('loss at the original press forbids a safe checkpoint after the hole', () => {
  const s = new PhysicalInput({kind: 'worklet'});
  s.feed(800); s.arm('A', 800);
  s.send('frame-gap', {source:1,frameEpoch:'physical-input',firstFrame:12800,length:128});
  s.at=808; s.feed(1000);
  s.send('checkpoint',{id:'A',atUs:1000000});
  const checkpoint=s.effects.findLast(e=>e.type==='checkpoint');
  assert.ok(checkpoint);
  assert.equal(checkpoint.safe,null);
});

test('a microphone end cannot prove a released tail with later rendered zeros', () => {
  const s = new PhysicalInput({kind:'worklet'});
  s.feed(400); s.arm('A',400); s.feed(1000); s.end('A',1000);
  s.feed(1200,{zero:true});
  s.send('source-cutoff',{source:1,frameMapping:s.mapping(1001)});
  s.eof();s.barrier();
  assert.equal(s.sealed('A'),undefined);
  assert.ok(s.draft('A'));
});

test('a source that only starts after the release fails the empty capture promptly', () => {
  const s=new PhysicalInput({kind:'worklet',attach:null,start:1020});
  s.arm('A',800);s.end('A',1000);s.attach(1020);s.feed(1040);s.barrier();
  assert.deepEqual(s.outcome('A').map(e=>[e.type,e.reason]),[['not-recorded','unproved_capture']]);
});

test('a declared browser microphone arrival keeps its frame startup window', () => {
  const s=new PhysicalInput({kind:'worklet',attach:null,start:1201});
  s.send('attach',{source:1,timeKind:'render',epoch:'physical-input',frameEpoch:'physical-input',
    sourceEpoch:'source-1',tailUs:100000,atUs:0,microphoneDeliveredUs:1200000,microphoneDeliveredFrames:s.mapping(1200)});
  s.arm('A',1000);s.feed(1600);s.end('A',1600);s.feed(1800);s.barrier();
  assert.ok(s.sealed('A'));
});

test('a timed source stops at the first block covering the inclusive target', () => {
  const input=new PhysicalInput({kind:'worklet'}), worklet=realWorklet(input);
  worklet.command({source:1,end:true,endFrames:input.mapping(0)});
  for(let q=1;q<=30 && worklet.processor.batcher;q++) worklet.process(q*8,new Float32Array(128).fill(0.25));
  const ack=worklet.acknowledgements.find(e=>e.type==='render-source-ended');
  assert.ok(ack);
  assert.equal(worklet.processed.length,14,'the end block and exactly thirteen following blocks');
  assert.equal(worklet.processed.at(-1).end,1792);
  assert.equal(ack.processedThrough,worklet.processed.at(-1).end);
});
