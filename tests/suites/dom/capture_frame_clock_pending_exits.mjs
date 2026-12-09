import assert from 'node:assert/strict';
import test from 'node:test';
import {PhysicalInput} from './capture_frame_clock_input.mjs';

const pending={epoch:'physical-input',sourceEpoch:'source-1',rate:16000,blockFrames:128,
  markId:'opening',mappingValid:false,mappingPending:true,lowerKnown:true,frameLow:12800};

test('a real pre-attachment reply resolves its own mark after the source attaches',()=>{
  const input=new PhysicalInput({kind:'worklet',attach:null,start:8});
  const opening={...pending,sourceEpoch:null,frameLow:0};
  input.arm('A',0,{frameMapping:opening});input.attach(1);input.feed(24);
  input.send('frame-mapping',{markId:'opening',frameMapping:{...opening,mappingPending:false,
    mappingValid:true,frameHigh:128,widthFrames:128}});
  input.end('A',24);input.feed(136);input.barrier(144);
  const draft=input.draft('A');
  assert.equal(draft?.reason,'late_source');
  assert.deepEqual(Array.from(draft.pcm),input.audio);
  assert.equal(input.outcome('A').length,1);
});

test('a dead worklet ends a nonempty pending proof without a deadline',()=>{
  const input=new PhysicalInput({kind:'worklet'});
  input.feed(800);input.arm('A',800,{frameMapping:pending});input.feed(1000);
  input.end('A',1000);input.feed(1112);
  input.send('fault',{source:1,atUs:1112000,reason:'processor_error'});
  assert.equal(input.outcome('A').length,0,'a fault name alone does not prove the mark port closed');
  input.send('frame-mapping',{markId:'opening',frameMapping:{...pending,mappingPending:false,
    mappingValid:false,mappingUnavailable:true,reason:'frame-port-closed'}});
  const draft=input.draft('A');
  assert.equal(draft?.reason,'processor_error');
  assert.deepEqual([draft.first,draft.end],[12800,17792]);
  assert.deepEqual(Array.from(draft.pcm),input.audio.slice(12800,17792));
  assert.equal(input.outcome('A').length,1);
});

for(const end of ['release','composer','cutoff'])test(`an unavailable ${end} reply resolves when the source ends`,()=>{
  const input=new PhysicalInput({kind:'worklet'});
  input.feed(800);input.arm('A',800);input.feed(1000);
  const ending={...pending,markId:'ending',frameLow:16000};
  if(end==='cutoff'){
    input.end('A',1000);
    input.send('source-cutoff',{source:1,frameMapping:ending});
  }else input.send(end==='composer'?'draft':'release',{id:'A',atUs:1000000,frameMapping:ending});
  input.feed(1112);input.eof();
  assert.equal(input.outcome('A').length,0,'EOF can precede a reply still in flight');
  input.send('frame-mapping',{markId:'ending',frameMapping:{...ending,mappingPending:false,
    mappingValid:false,mappingUnavailable:true,reason:'frame-reply-unavailable'}});
  const draft=input.draft('A');
  assert.ok(draft);
  assert.deepEqual(Array.from(draft.pcm),input.audio.slice(draft.first,draft.end));
  assert.equal(input.outcome('A').length,1);
  assert.equal(input.effects.some(e=>e.type==='publication'||e.type==='sealed'),false);
});

for(const kind of ['release','composer','interrupt'])for(const zero of [false,true])test(`EOF short of every possible ${kind} tail resolves ${zero?'silent':'sounded'} input at once`,()=>{
  const s=new PhysicalInput({kind:'worklet'});s.feed(800,{zero});s.arm('A',800);s.feed(1000,{zero});
  const end={...pending,markId:'unproved-end',frameLow:16000};
  s.send(kind==='composer'?'draft':kind,{...(kind==='interrupt'?{}:{id:'A'}),atUs:1000000,frameMapping:end});
  s.feed(1048,{zero});const delivered=Int16Array.from(s.audio);
  assert.equal(s.outcome('A').length,0);s.eof();
  assert.equal(s.outcome('A').length,1,'no future receipt can place its inclusive tail inside the ended input');
  assert.equal(s.effects.some(e=>e.type==='publication'||e.type==='sealed'),false);
  assert.equal(s.outcome('A').some(e=>e.reason==='no_sound'),false);
  if(!zero){const draft=s.draft('A');assert.equal(draft?.reason,'source_ended');assert.deepEqual(draft.pcm,delivered.slice(draft.first,draft.end));}
  const before=s.effects.length;
  s.send('frame-mapping',{markId:end.markId,frameMapping:{...end,mappingPending:false,mappingValid:true,frameHigh:16128,widthFrames:128}});
  assert.equal(s.effects.length,before,'a later receipt cannot reopen the terminal outcome');
});

test('EOF with a possible covered tail still accepts the later ordered reply',()=>{
  const s=new PhysicalInput({kind:'worklet'});s.feed(800);s.arm('A',800);s.feed(1000);
  const end={...pending,markId:'covered-end',frameLow:16000};
  s.send('release',{id:'A',atUs:1000000,frameMapping:end});s.holds.get('A').r=16000;
  s.feed(1136);s.eof();assert.equal(s.outcome('A').length,0);
  s.send('frame-mapping',{markId:end.markId,frameMapping:{...end,mappingPending:false,mappingValid:true,frameHigh:16000,widthFrames:0}});
  s.barrier();s.complete('A');assert.equal(s.outcome('A').length,1);
});
