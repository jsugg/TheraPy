import assert from 'node:assert/strict';
import test from 'node:test';
import {frameFixtureLedger} from './capture_frame_fixture_input.js';
class Sink { constructor() {this.events=[];} accept(event) {this.events.push(event);return [];} }

test('unit driver labels cannot move any physical sample or page moment', () => {
  const Driver=frameFixtureLedger(Sink), results=[];
  for(const label of [-1e12,1e12]) {
    const d=new Driver();
    d.accept({type:'attach',source:1,timeKind:'render',atUs:0});
    d.accept({type:'read',source:1,rate:16000,pcm:new Int16Array(256),renderUs:[label,label]});
    d.accept({type:'arm',id:'A',pressUs:1000001});
    results.push(d.fixtureInputs);
  }
  assert.deepEqual(results[0],results[1]);
  assert.deepEqual(results[0][1].frameBlocks,[{firstFrame:0,length:128,present:true},{firstFrame:128,length:128,present:true}]);
  assert.deepEqual([results[0][2].frameMapping.frameLow,results[0][2].frameMapping.frameHigh],[16000,16001]);
  assert.equal('renderUs' in results[0][1],false);
});

test('an explicit dropped block leaves an actual frame hole in the unit input', () => {
  const d=new (frameFixtureLedger(Sink))();
  d.accept({type:'attach',source:1,timeKind:'render',atUs:0});
  d.accept({type:'read',source:1,rate:16000,pcm:new Int16Array(128)});
  d.accept({type:'read',source:1,rate:16000,pcm:new Int16Array(128),dropped:1});
  assert.equal(d.fixtureInputs.at(-1).frameBlocks[0].firstFrame,256);
});

test('a native fixture is passed through unchanged', () => {
  const d=new (frameFixtureLedger(Sink))();
  const events=[{type:'attach',source:1,timeKind:'native',atUs:0},
    {type:'read',source:1,rate:48000,pcm:new Int16Array(480),timestampUs:0},
    {type:'arm',id:'A',pressUs:10000}];
  for(const e of events)d.accept(e);
  assert.deepEqual(d.events,events);
  assert.equal(d.events[2],events[2]);
});

test('a press before its source has no observed opening in that epoch', () => {
  const d=new (frameFixtureLedger(Sink))();
  d.accept({type:'arm',id:'A',pressUs:1000000});
  assert.equal(d.fixtureInputs[0].frameMapping.mappingValid,false);
  assert.equal(d.fixtureInputs[0].frameMapping.reason,'frame-opening-unobserved');
});

test('a generator physical moment wins over its old wall-clock field', () => {
  const d=new (frameFixtureLedger(Sink))();
  d.accept({type:'attach',source:1,timeKind:'render',atUs:0});
  d.accept({type:'interrupt',atUs:940800,physicalFrame:14464});
  assert.equal(d.fixtureInputs.at(-1).frameMapping.frameHigh,14464);
});

test('every real missing block is delivered before the next read, including its effects', () => {
  class Gaps extends Sink {accept(e) {super.accept(e);return e.type==='frame-gap'?[{type:'gap-observed',frame:e.firstFrame}]:[];}}
  const d=new (frameFixtureLedger(Gaps))();
  d.accept({type:'attach',source:1,timeKind:'render',atUs:0});
  d.accept({type:'read',source:1,rate:16000,pcm:new Int16Array(128)});
  const effects=d.accept({type:'read',source:1,rate:16000,pcm:new Int16Array(128),dropped:2});
  assert.deepEqual(effects,[{type:'gap-observed',frame:128},{type:'gap-observed',frame:256}]);
  assert.equal(d.fixtureInputs.at(-1).frameBlocks[0].firstFrame,384);
});

test('a page moment emits a pending opening and its generator-owned physical receipt', () => {
  const d=new (frameFixtureLedger(Sink))();
  d.accept({type:'attach',source:1,timeKind:'render',atUs:0});
  d.accept({type:'arm',id:'A',pressUs:800000});
  const request=d.events.find(e=>e.type==='arm');
  const receipt=d.events.find(e=>e.type==='frame-mapping');
  assert.equal(request.frameMapping.mappingPending,true);
  assert.equal(request.frameMapping.frameLow,12800);
  assert.equal(request.frameMapping.frameHigh,undefined);
  assert.equal(receipt.markId,request.frameMapping.markId);
  assert.equal(receipt.frameMapping.mappingValid,true);
  assert.equal(receipt.frameMapping.frameHigh,12800);
});
