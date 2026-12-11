import assert from 'node:assert/strict';
import {test} from 'node:test';
import {createCaptureCore} from '../../../src/therapy/server/static/capture-v62/capture-core.js';
import {NativeFrameAssembler} from '../../../src/therapy/server/static/capture-v62/native-frame-marker.js';

const tags=(first,length)=>Float32Array.from({length},(_,i)=>(first+i+1)/2**24);
const block=first=>({epoch:'f',sourceEpoch:'s',firstFrame:first,rawFirstFrame:first,length:128,present:true});
const mark=(id,frame,extra={})=>({epoch:'f',sourceEpoch:'s',markId:id,frameLow:frame,frameHigh:frame,
  lowerKnown:true,mappingValid:true,...extra});
const settle=()=>new Promise(setImmediate);
function capture(t) {
  t.mock.timers.enable({apis:['setTimeout']});
  let input,core;
  const effects=[],payload=[];
  core=createCaptureCore({host:'test',post(message) {
    if (message.type==='effect'||message.type==='effect-start') effects.push(message.effect);
    if (message.type==='pcm') {payload.push(...message.pcm);core.receive({type:'pcm-accepted',id:message.id});}
  }});
  const send=e=>core.receive(e);
  send({type:'enable-checkpoints'});
  send({type:'attach',source:1,epoch:'e',timeKind:'render',nativeFrames:true,frameEpoch:'f',sourceEpoch:'s',
    frameAnchor:0,rate:16000,tailUs:100000,atUs:0,readable:new ReadableStream({start(c){input=c;}})});
  const feed=async(first,pcm)=>{
    input.enqueue({sampleRate:16000,numberOfChannels:2,numberOfFrames:pcm.length,timestamp:9e9-first*1000,
      copyTo(channel,{planeIndex}) {channel.set(planeIndex===1?tags(first,pcm.length):pcm);},close(){}});
    await settle();
  };
  const arm=mapping=>{
    send({type:'arm',id:'A',mode:'hold',owner:'o',session:'s',pressUs:100000,deliveredUs:100000,frameMapping:mapping});
    send({type:'promote',id:'A'});send({type:'policy',id:'A',granted:true});
  };
  return {send,feed,arm,effects,payload,input};
}

for (const size of [80,160,320]) for (const metadata of ['before','after']) {
  test(`native ${size}-sample packets with metadata ${metadata} retain full quanta, raw stamps and tail`,async t=>{
    const c=capture(t),pcm=Float32Array.from({length:2560},(_,i)=>i<128?0:i/10000);
    c.arm(mark('arm',0));
    c.send({type:'release',id:'A',atUs:108000,frameMapping:mark('release',128)});
    c.send({type:'input-barrier',atUs:500000});
    const blocks=()=>{for(let first=0;first<2560;first+=128)c.send({type:'native-block',source:1,
      block:{...block(first),rawFirstFrame:first===128?0:first}});};
    if(metadata==='before')blocks();
    for(let first=0;first<pcm.length;first+=size)await c.feed(first,pcm.slice(first,first+size));
    if(metadata==='after')blocks();
    const publication=c.effects.find(e=>e.type==='publication');
    assert.ok(publication,'exact producer catch-up must survive native repacketization');
    assert.equal(publication.first,0);
    assert.equal(publication.end,1920,'the release quantum and its whole tail must be present');
    assert.deepEqual(c.payload,Array.from(pcm.slice(0,1920),v=>Math.trunc(v*32767)));
    c.send({type:'cancel',id:'A',atUs:600000});c.input.close();await settle();
  });
}

for(const terminal of ['eof','fault','deadline','draft','abandoned','idle-deadline']) {
  test(`native ${terminal} cannot retain PCM without a producer press receipt`,async t=>{
    const c=capture(t);
    c.send({type:'native-block',source:1,block:block(0)});
    await c.feed(0,new Float32Array(128).fill(.5));
    c.arm(mark('arm',0,{lowerKnown:false,mappingValid:false,mappingPending:true}));
    c.send({type:'release',id:'A',atUs:105000,frameMapping:mark('release',128)});
    if(terminal==='abandoned')c.send({type:'frame-mapping',id:'A',markId:'arm',
      frameMapping:mark('arm',0,{mappingValid:false,mappingPending:false,mappingUnavailable:true})});
    else if(terminal!=='eof')c.send({type:terminal,id:'A',source:1,atUs:200000,frameEpoch:'f'});
    c.input.close();await settle();t.mock.timers.tick(11000);
    assert.equal(c.payload.length,0);
    assert.ok(!c.effects.some(e=>e.type==='sound'||e.type==='checkpoint'||e.type==='publication'
      ||e.type==='draft'&&e.pcm?.length),'unproved native press has no owned speech');
    assert.ok(c.effects.some(e=>e.id==='A'&&['not-recorded','discarded'].includes(e.type)),
      'unreceipted turn must settle within its existing bound');
  });
}

test('native first-sound cue waits through prepress quanta and fires on the owned quantum',async t=>{
  const c=capture(t);
  c.arm(mark('arm',256));
  for(let first=0;first<384;first+=128)c.send({type:'native-block',source:1,block:block(first)});
  await c.feed(0,new Float32Array(160).fill(.75));
  assert.equal(c.effects.filter(e=>e.type==='sound').length,0);
  await c.feed(160,new Float32Array(160).fill(.25));
  assert.equal(c.effects.filter(e=>e.type==='sound').length,0,'a partial owned quantum waits for its remaining PCM');
  await c.feed(320,new Float32Array(64).fill(.25));
  assert.equal(c.effects.filter(e=>e.type==='sound').length,1);
  assert.equal(c.effects.find(e=>e.type==='sound').sample,256);
  c.send({type:'cancel',id:'A',atUs:200000});c.input.close();await settle();
});

test('native quantum assembly preserves real PCM and original geometry around aligned and partial holes',()=>{
  const reads=[],gaps=[];
  const a=new NativeFrameAssembler({frameEpoch:'f',sourceEpoch:'s',anchor:0,
    onRead:(pcm,blocks)=>reads.push({pcm,blocks}),onGap:b=>gaps.push(b)});
  for(let first=0;first<512;first+=128)a.block(block(first));
  a.push(new Float32Array(128).fill(.25),tags(0,128));
  a.push(new Float32Array(128).fill(.5),tags(256,128));
  assert.deepEqual(reads.flatMap(r=>r.blocks.map(b=>[b.firstFrame,b.length,b.rawFirstFrame])),[[0,128,0],[256,128,256]]);
  assert.deepEqual(gaps.map(b=>[b.firstFrame,b.length]),[[128,128]]);
  assert.deepEqual(reads.flatMap(r=>Array.from(r.pcm)),[...new Float32Array(128).fill(.25),...new Float32Array(128).fill(.5)]);
  const partial=[],holes=[];
  const b=new NativeFrameAssembler({frameEpoch:'f',sourceEpoch:'s',anchor:0,
    onRead:(pcm,blocks)=>partial.push({pcm,blocks}),onGap:gap=>holes.push(gap)});
  b.block(block(0));b.push(new Float32Array(80).fill(.25),tags(0,80));
  b.push(new Float32Array(48).fill(.5),tags(96,48));
  assert.deepEqual(partial.flatMap(r=>Array.from(r.pcm)),[...new Float32Array(80).fill(.25),...new Float32Array(32).fill(.5)]);
  assert.deepEqual(partial.flatMap(r=>r.blocks.map(b=>[b.firstFrame,b.length])),[[0,80],[96,32]]);
  assert.deepEqual(holes.map(b=>[b.firstFrame,b.length]),[[80,16]]);
  for(const fragment of partial.flatMap(r=>r.blocks))assert.deepEqual(fragment.producerBlock,block(0));
});

test('a lost native packet retains actual surrounding PCM as a draft with original stamp proof',async t=>{
  const c=capture(t),pcm=Float32Array.from({length:2560},(_,i)=>i<128?0:i/10000);
  c.arm(mark('arm',0));
  c.send({type:'release',id:'A',atUs:108000,frameMapping:mark('release',128)});
  c.send({type:'input-barrier',atUs:500000});
  for(let first=0;first<2560;first+=128)c.send({type:'native-block',source:1,
    block:{...block(first),rawFirstFrame:first===128?0:first}});
  for(let first=0;first<2560;first+=160)if(first!==160)await c.feed(first,pcm.slice(first,first+160));
  const draft=c.effects.find(e=>e.type==='draft');
  assert.ok(draft,'real FIFO loss must settle as a draft');
  assert.equal(draft.first,0);assert.equal(draft.end,1760);
  assert.equal(draft.continuity,'unconfirmed');
  assert.ok(!c.effects.some(e=>e.type==='publication'));
  assert.ok(!/frame_stamp/.test(draft.reason??''),'repacketization must not turn exact producer catch-up into a stamp failure');
  assert.deepEqual(c.payload,Array.from([...pcm.slice(0,160),...pcm.slice(320,1920)],v=>Math.trunc(v*32767)));
  assert.equal(draft.frameClock.catchUp[0].result,'exact');
  c.input.close();await settle();
});

test('native EOF preserves received partial-quantum PCM without claiming the missing remainder',async t=>{
  const c=capture(t),pcm=Float32Array.from({length:160},(_,i)=>(i+1)/1000);
  c.arm(mark('arm',0));
  c.send({type:'native-block',source:1,block:block(0)});
  c.send({type:'native-block',source:1,block:block(128)});
  await c.feed(0,pcm);
  c.send({type:'release',id:'A',atUs:108000,frameMapping:mark('release',128)});
  c.input.close();await settle();t.mock.timers.tick(11000);
  const draft=c.effects.find(e=>e.type==='draft');
  assert.ok(draft);assert.equal(draft.first,0);assert.equal(draft.end,160);
  assert.deepEqual(c.payload,Array.from(pcm,v=>Math.trunc(v*32767)));
  assert.ok(!c.effects.some(e=>e.type==='publication'));
});

test('a hole in the final tail quantum cannot settle before that quantum real PCM arrives',async t=>{
  const c=capture(t),pcm=Float32Array.from({length:2560},(_,i)=>i<128?0:i/10000);
  c.arm(mark('arm',0));
  c.send({type:'release',id:'A',atUs:105000,frameMapping:mark('release',0)});
  c.send({type:'input-barrier',atUs:500000});
  for(let first=0;first<2560;first+=128)c.send({type:'native-block',source:1,block:block(first)});
  for(let first=0;first<2560;first+=160)if(first!==1600)await c.feed(first,pcm.slice(first,first+160));
  const draft=c.effects.find(e=>e.type==='draft');
  assert.ok(draft);assert.equal(draft.first,0);assert.equal(draft.end,1632);
  assert.deepEqual(c.payload,Array.from([...pcm.slice(0,1600),...pcm.slice(1760,1792)],v=>Math.trunc(v*32767)));
  assert.ok(!c.effects.some(e=>e.type==='publication'));
  c.input.close();await settle();
});
