import assert from 'node:assert/strict';
import test from 'node:test';
import {FrameClock} from '../../../src/therapy/server/static/capture-v62/frame-clock.js';
import {PhysicalInput} from './capture_frame_clock_input.mjs';
function afterStall(at, stall) {
  const clock=new FrameClock({epoch:'physical-input',rate:16000});
  clock.observeBlock({epoch:'physical-input',endFrame:(at-stall)*16+128,length:128,arrivedMs:at-stall});
  const afterEvent=clock.sample({state:'running',currentTime:at/1000},()=>at);
  const pending=clock.map(at,{markId:'stall',postedMs:at});
  return clock.receipt({markId:'stall',epoch:'physical-input',frame:at*16,arrivedMs:at}) ?? pending;
}
for(const key of ['press','release'])test(`a 300ms page stall at ${key} keeps the complete physical hold`,()=>{
  const s=new PhysicalInput({kind:'worklet'}), press=800, release=1200;
  s.feed(press);
  s.arm('A',press,key==='press'?{frameMapping:afterStall(press,300)}:{});
  s.feed(release);
  s.send('release',{id:'A',atUs:release*1000,frameMapping:key==='release'?afterStall(release,300):s.mapping(release)});
  s.holds.get('A').r=release*16;
  s.feed(1504);s.barrier();s.eof();s.complete('A');
  const cut=s.proposals.get('A');
  assert.ok(press*16-s.physical[cut.first]<=300*16+128,'extra opening is bounded by stall plus one block');
  assert.ok(s.physical[cut.end-1]+1>=release*16+1600,'the whole inclusive release allowance is present');
});
for(const key of ['press','release'])test(`a 450ms page stall at ${key} stays a draft with its reason`,()=>{
  const s=new PhysicalInput({kind:'worklet'}),press=800,release=1200;
  s.feed(press);s.arm('A',press,key==='press'?{frameMapping:afterStall(press,450)}:{});
  s.feed(release);s.send('release',{id:'A',atUs:release*1000,
    frameMapping:key==='release'?afterStall(release,450):s.mapping(release)});
  s.feed(1504);s.barrier();s.eof();
  assert.equal(s.sealed('A'),undefined);
  assert.equal(s.draft('A')?.reason,'frame_mapping_wide');
});
