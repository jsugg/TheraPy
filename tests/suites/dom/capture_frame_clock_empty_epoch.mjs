import assert from 'node:assert/strict';
import test from 'node:test';
import {PhysicalInput} from './capture_frame_clock_input.mjs';

test('an empty ended epoch resolves a replayed composer even when its marks cannot reply',()=>{
  const input=new PhysicalInput({kind:'worklet',attach:null});
  const pending={epoch:'physical-input',sourceEpoch:'source-1',rate:16000,blockFrames:128,
    markId:'opening',mappingValid:false,mappingPending:true,lowerKnown:false,frameLow:0};
  input.arm('A',1000,{frameMapping:pending});
  input.attach(1018);
  input.eof();
  input.send('draft',{id:'A',atUs:1005500,frameMapping:{...pending,markId:'composer',lowerKnown:true}});
  assert.deepEqual(input.outcome('A').map(e=>[e.type,e.reason]),[['not-recorded','unproved_capture']]);
  assert.equal(input.effects.some(e=>e.type==='publication'||e.type==='sealed'||e.type==='draft'),false);
  input.send('attach',{source:2,atUs:1043000,epoch:'replacement',timeKind:'render',
    frameEpoch:'physical-input',sourceEpoch:'source-2',tailUs:100000});
  input.send('frame-mapping',{markId:'composer',frameMapping:{...pending,markId:'composer',
    mappingPending:false,mappingValid:true,frameHigh:256,widthFrames:256}});
  assert.equal(input.outcome('A').length,1,'neither replacement nor a late reply revives the empty epoch');
});
