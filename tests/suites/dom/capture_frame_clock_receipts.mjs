import assert from 'node:assert/strict';
import test from 'node:test';
import {PhysicalInput, realWorklet} from './capture_frame_clock_input.mjs';

const opening = {
  epoch: 'physical-input', sourceEpoch: 'source-1', markId: 'opening',
  rate: 16000, blockFrames: 128, mappingValid: false, mappingPending: true, frameLow: 12800,
};
function reply(s, receiptFrame = 16000) {
  s.send('frame-mapping', {markId: 'opening', frameMapping: {
    ...opening, mappingPending: false, mappingValid: true, frameHigh: receiptFrame,
    widthFrames: receiptFrame - opening.frameLow,
  }});
}

for (const delay of [2, 200, null]) test(`the press opens at its lower frame with reply delay ${delay ?? 'never'}ms`, () => {
  const s = new PhysicalInput({kind: 'worklet'});
  s.feed(800);
  s.arm('A', 800, {frameMapping: opening});
  if (delay === 2) reply(s, 12928); // Modelled receipt is the next worklet quantum after the 2ms message delay.
  s.feed(816);
  assert.equal(s.effects.some(e => e.type === 'sound' && e.id === 'A'), true, 'the opening does not wait for its receipt');
  s.send('checkpoint', {id: 'A', atUs: 816000});
  const checkpoint = s.effects.find(e => e.type === 'checkpoint' && e.id === 'A');
  assert.equal(checkpoint?.raw.first, 12800);
  assert.deepEqual(Array.from(checkpoint.raw.pcm), s.audio.slice(12800, checkpoint.raw.end));
  s.feed(1000);
  if (delay === 200) reply(s);
  s.feed(1200);
  s.end('A', 1200);
  s.feed(1328);
  s.barrier(1400);
  if (delay === null) {
    assert.equal(s.sealed('A'), undefined);
    assert.equal(s.outcome('A').length, 0, 'a pending proof waits within the existing deadline');
    s.deadline('A', 12200);
    assert.equal(s.outcome('A').length, 1);
    assert.equal(s.draft('A')?.first, 12800);
  } else {
    s.complete('A');
    assert.equal(s.proposals.get('A').first, 12800);
  }
});

test('a reply for a cancelled hold changes neither its outcome nor the successor opening', () => {
  const s = new PhysicalInput({kind: 'worklet'});
  s.feed(800);
  s.arm('A', 800, {frameMapping: opening});
  s.feed(900);
  s.end('A', 900, 'cancel');
  const before = s.effects.length;
  reply(s);
  assert.equal(s.effects.length, before);
  assert.deepEqual(s.outcome('A').map(e => e.type), ['discarded']);
  s.arm('B', 920);
  s.feed(1200);
  s.end('B', 1200);
  s.feed(1328);
  s.barrier(1400);
  s.complete('B');
  assert.equal(s.proposals.get('B').first, 14720);
});

test('a reply after a terminal deadline cannot revive a resolved hold', () => {
  const s = new PhysicalInput({kind: 'worklet'});
  s.feed(800);
  s.arm('A', 800, {frameMapping: opening});
  s.feed(1200);
  s.end('A', 1200);
  s.feed(1328);
  s.barrier(1400);
  s.deadline('A', 12200);
  assert.equal(s.outcome('A').length, 1);
  const before = s.effects.length;
  reply(s);
  assert.equal(s.effects.length, before);
  assert.equal(s.outcome('A').length, 1);
  assert.equal(s.sealed('A'), undefined);
});


test('an end with delivered audio stays pending until its own worklet receipt arrives', () => {
  const s = new PhysicalInput({kind:'worklet'});
  s.feed(800);s.arm('A',800);s.feed(1200);
  const end={...opening,markId:'ending',frameLow:19200};
  s.send('release',{id:'A',atUs:1200000,frameMapping:end});
  s.holds.get('A').r=19200;
  s.feed(1400);s.barrier(1500);
  assert.equal(s.outcome('A').length,0);
  s.send('frame-mapping',{markId:'ending',frameMapping:{...end,mappingPending:false,mappingValid:true,frameHigh:19328,widthFrames:128}});
  s.complete('A');
  assert.equal(s.outcome('A').length,1);
});


test('a worklet mark replies at the next process entry without worker progress', () => {
  const s=new PhysicalInput({kind:'worklet'}), worklet=realWorklet(s);
  worklet.scope.currentFrame=4352;
  const frameMark={markId:'direct',epoch:'physical-input',sourceEpoch:'source-1'};
  worklet.command({flush:true,frameMark});
  assert.equal(worklet.acknowledgements.some(e=>e.type==='frame-mark'),false);
  worklet.process(280,new Float32Array(128));
  const reply=worklet.acknowledgements.find(e=>e.type==='frame-mark');
  assert.deepEqual([reply?.markId,reply?.sourceEpoch,reply?.epoch,reply?.frame],['direct','source-1','physical-input',4352]);
  worklet.scope.currentFrame=4480;
  worklet.command({flush:true,frameMark});
  worklet.process(288,new Float32Array(128));
  assert.deepEqual(worklet.acknowledgements.filter(e=>e.type==='frame-mark').map(e=>e.frame),[4352,4352]);
});

test('a hands-free composer cut also waits for its page mark and keeps its reason', () => {
  const s=new PhysicalInput({kind:'worklet'});
  s.feed(800);s.arm('A',800,{mode:'auto',pressSample:12800});s.feed(1200);
  const end={...opening,markId:'composer',frameLow:19200};
  s.send('draft',{id:'A',atUs:1200000,frameMapping:end});
  s.feed(1400);s.barrier(1500);
  assert.equal(s.outcome('A').length,0);
  s.send('frame-mapping',{markId:'composer',frameMapping:{...end,mappingPending:false,mappingValid:true,frameHigh:19328,widthFrames:128}});
  const draft=s.draft('A');
  assert.equal(draft?.reason,null);
  assert.deepEqual([draft.first,draft.end],[6400,21120]);
  assert.deepEqual(Array.from(draft.pcm),s.audio.slice(6400,21120));
});

test('the first block opens an unobserved press even when its upper reply never comes',()=>{
  const s=new PhysicalInput({kind:'worklet',start:1080});
  const pending={...opening,frameLow:0,lowerKnown:false};
  s.arm('A',1000,{frameMapping:pending});s.feed(1096);
  s.send('frame-mapping',{markId:'opening',frameMapping:{...pending,frameLow:17280,lowerKnown:true}});
  s.send('checkpoint',{id:'A',atUs:1096000});
  const checkpoint=s.effects.find(e=>e.type==='checkpoint'&&e.id==='A');
  assert.equal(checkpoint?.raw.first,0);
  assert.deepEqual(Array.from(checkpoint.raw.pcm),s.audio);
  assert.equal(s.outcome('A').length,0);
});
