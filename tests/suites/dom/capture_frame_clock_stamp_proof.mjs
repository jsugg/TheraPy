import assert from 'node:assert/strict';
import test from 'node:test';
import fs from 'node:fs';
import vm from 'node:vm';
import {RenderBatcher} from '../../../src/therapy/server/static/capture-v62/render-batcher.js';
import {TurnLedger} from '../../../src/therapy/server/static/capture-v62/turn-ledger.js';
import {createCaptureCore} from '../../../src/therapy/server/static/capture-v62/capture-core.js';

const mapping=frame=>({epoch:'E',sourceEpoch:'S',mappingValid:true,frameLow:frame,frameHigh:frame,rate:16000,blockFrames:128});
function hold({zero=false,core=false}={}) {
  const effects=[],returned=[];
  const ledger=core?null:new TurnLedger();
  const port={postMessage:b=>returned.push(b),close(){}};
  const transfers=new Map();
  const host=core?createCaptureCore({host:'test',post:m=>{
    if(m.type==='effect')effects.push(m.effect);
    if(m.type==='effect-start') {
      const effect={...m.effect,pcm:new Int16Array(m.effect.pcm.length)};
      transfers.set(m.id,effect);effects.push(effect);
    }
    if(m.type==='pcm') {
      transfers.get(m.id).pcm.set(m.pcm,m.offset);
      host.receive({type:'pcm-accepted',id:m.id});
    }
    if(m.type==='effect-end')transfers.delete(m.id);
  }}):null;
  const put=e=>{if(host)host.receive(e);else effects.push(...ledger.accept(e));};
  put({type:'attach',source:1,timeKind:'render',tailUs:100000,frameEpoch:'E',sourceEpoch:'S',epoch:'owner',atUs:0,...(core?{port,rate:16000}:{})});
  let sequence=1;
  if(core)port.onmessage({data:{type:'render-open',protocolVersion:4,sequence:sequence++,frameEpoch:'E',sourceEpoch:'S',firstContextFrame:0,rate:16000,channelCount:1}});
  put({type:'arm',id:'A',owner:'owner',session:'session',mode:'manual',pressUs:0,deliveredUs:0,frameMapping:mapping(0)});
  put({type:'promote',id:'A'});put({type:'policy',id:'A',granted:true});
  put({type:'release',id:'A',atUs:8000,frameMapping:mapping(128)});
  put({type:'input-barrier',atUs:200000});
  const audio=[],rawBuffers=[];
  const block=(first,raw=first)=>{
    const pcm=Int16Array.from({length:128},(_,i)=>zero?0:audio.length+i+1);audio.push(...pcm);
    if(core){const rawBuffer=Float64Array.of(raw??NaN);rawBuffers.push(rawBuffer);port.onmessage({data:{type:'render-batch',protocolVersion:4,sequence:sequence++,frameEpoch:'E',sourceEpoch:'S',source:1,
      pcm,frames:Float64Array.of(first),rawFrames:rawBuffer,lengths:Uint32Array.of(128),present:Uint8Array.of(1),filled:1,samples:128,dropped:0}});}
    else put({type:'read',source:1,rate:16000,pcm,frameEpoch:'E',sourceEpoch:'S',frameBlocks:[{firstFrame:first,rawFirstFrame:raw,length:128,present:true}]});
  };
  const prefix=()=>{for(let i=0;i<14;i++)block(i*128);block(1792,1664);};
  const end=()=>core?port.onmessage({data:{type:'render-end',protocolVersion:4,sequence:sequence++,source:1,frameEpoch:'E',sourceEpoch:'S',processedThrough:1920,dropped:0}}):put({type:'eof',source:1});
  const terminal=()=>effects.filter(e=>['publication','draft','not-recorded'].includes(e.type));
  return {effects,returned,put,block,prefix,end,terminal,audio,rawBuffers};
}

test('the batch keeps raw stamps beside corrected positions and wipes both on return',()=>{
  const batches=[];const b=new RenderBatcher({post:x=>batches.push(x)});
  b.push(new Float32Array(128),1024,128,1024);b.push(new Float32Array(128),1152,128,1024);b.end();
  const out=batches[0];assert.ok(out.rawFrames,'raw frame buffer is retained');
  assert.deepEqual(Array.from(out.rawFrames.slice(0,2)),[1024,1024]);
  assert.deepEqual(Array.from(out.frames.slice(0,2)),[1024,1152]);
  b.giveBack(out);assert.ok(out.rawFrames.every(x=>x===0));assert.ok(out.frames.every(x=>x===0));
});

test('an injected batch without a raw observation states unknown rather than inventing it',()=>{
  let out;const b=new RenderBatcher({post:x=>out=x});b.push(new Float32Array(128),1024);b.end();
  assert.ok(out.rawFrames,'raw frame buffer is retained');assert.ok(Number.isNaN(out.rawFrames[0]));
});

test('the process observation keeps the raw stamp and its catch-up result',()=>{
  const root=new URL('../../../src/therapy/server/static/capture-v62/',import.meta.url);
  const code=fs.readFileSync(new URL('render-batcher.js',root),'utf8').replace(/^export /gm,'')+'\n'+fs.readFileSync(new URL('render-worklet.js',root),'utf8').replace(/^import .*$/m,'');
  const messages=[];let Type;
  const scope={currentFrame:0,sampleRate:16000,AudioWorkletProcessor:class{constructor(){this.port={postMessage:m=>messages.push(m)};}},registerProcessor:(_,C)=>Type=C};
  vm.runInNewContext(code,scope);const w=new Type();
  w.port.onmessage({data:{source:1,sourceEpoch:'S',frameEpoch:'E',tailMs:100,port:{postMessage(){}}}});
  for(const stamp of [1024,1024,1280]){scope.currentFrame=stamp;w.process([[new Float32Array(128)]]);}
  const rows=messages.filter(m=>m.type==='render-frame');
  assert.deepEqual(rows.map(m=>[m.rawFirstFrame,m.endFrame-m.length,m.staleStamps,m.stampCatchUp]),
    [[1024,1024,0,'none'],[1024,1152,1,'pending'],[1280,1280,1,'exact']]);
  w.port.onmessage({data:{source:2,sourceEpoch:'next',frameEpoch:'E',tailMs:100,port:{postMessage(){}}}});
  scope.currentFrame=128;w.process([[new Float32Array(128)]]);
  assert.equal(messages.findLast(m=>m.type==='render-frame').rawFirstFrame,128);assert.equal(messages.findLast(m=>m.type==='render-frame').staleStamps,0);
});

for(const core of [false,true])test(`an open stale run waits, exact catch-up proves the held span${core?' through the core':''}`,()=>{
  const h=hold({core});h.prefix();assert.equal(h.terminal().length,0,'a last stale stamp cannot certify the hold');
  h.block(1920,1920);
  const [sent]=h.terminal();assert.equal(sent?.type,'publication');assert.deepEqual(Array.from(sent.pcm),h.audio.slice(0,1920));
  const diag=sent.frameClock;assert.ok(diag,'the hold retains its frame-clock evidence');
  assert.equal(diag.staleStamps,1);assert.equal(diag.catchUp[0].result,'exact');
  assert.deepEqual(diag.catchUp[0].following,{rawFirstFrame:1920,firstFrame:1920,length:128,present:true});
  assert.ok(diag.blocks.some(b=>b.rawFirstFrame===1664&&b.firstFrame===1792&&b.length===128));
  if(core)assert.ok(h.returned.every((b,i)=>b.rawFrames===h.rawBuffers[i]),'core returns the real raw buffer');
});

test('a lower raw base advancing without catch-up drafts the sounded hold',()=>{
  const h=hold();h.prefix();h.block(1920,1792);
  const [draft]=h.terminal();assert.equal(draft?.type,'draft');assert.equal(draft.reason,'frame_stamp_no_catchup');
  assert.deepEqual(Array.from(draft.pcm),h.audio.slice(0,1920));assert.equal(draft.frameClock.catchUp[0].result,'failed');
  h.block(2048,2048);assert.equal(h.terminal().length,1,'a later stamp does not revise a terminal draft');
});

for(const zero of [false,true])test(`source end cannot certify an unresolved stale run${zero?' of zeros':''}`,()=>{
  const h=hold({zero});h.prefix();assert.equal(h.terminal().length,0);h.end();
  const [e]=h.terminal();assert.equal(e?.type,zero?'not-recorded':'draft');
  assert.notEqual(e.reason,'no_sound');assert.notEqual(e.type,'publication');
  if(!zero){assert.equal(e.reason,'frame_stamp_unresolved');assert.deepEqual(Array.from(e.pcm),h.audio);}
});

test('a raw jump beyond catch-up retains the excess as a real gap',()=>{
  const h=hold();h.block(0,0);h.block(128,0);
  for(let first=384;first<1920;first+=128)h.block(first,first);
  const [e]=h.terminal();assert.equal(e?.type,'draft');assert.equal(e.reason,'producer_drop');
  assert.ok(e.frameClock,'the gap retains its clock evidence');
  const [run]=e.frameClock.catchUp;assert.equal(run.result,'gap');
  assert.deepEqual(run.following,{rawFirstFrame:384,firstFrame:384,length:128,present:true});
  assert.equal(run.excessFrames,128);
});

test('a dropped pool block retains the raw observation that resolves a stale run',()=>{
  const root=new URL('../../../src/therapy/server/static/capture-v62/',import.meta.url);
  const code=fs.readFileSync(new URL('render-batcher.js',root),'utf8').replace(/^export /gm,'')+'\n'+fs.readFileSync(new URL('render-worklet.js',root),'utf8').replace(/^import .*$/m,'');
  let Type;const packets=[];
  const scope={currentFrame:0,sampleRate:16000,AudioWorkletProcessor:class{constructor(){this.port={postMessage(){}};}},registerProcessor:(_,C)=>Type=C};
  vm.runInNewContext(code,scope);const w=new Type();
  w.port.onmessage({data:{source:1,sourceEpoch:'S',frameEpoch:'E',tailMs:100,port:{postMessage:b=>packets.push(b)}}});
  w.batcher.poolMax=0;
  for(const stamp of [0,0,256]){scope.currentFrame=stamp;w.process([[new Float32Array(128)]]);}
  const gaps=packets.filter(p=>p.type==='render-gap');
  assert.deepEqual(gaps.map(b=>[b.rawFirstFrame,b.firstFrame,b.length,b.present]),
    [[0,0,128,true],[0,128,128,true],[256,256,128,true]]);
});
