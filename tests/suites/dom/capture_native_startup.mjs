import assert from 'node:assert/strict';
import {test} from 'node:test';
import {TurnLedger} from '../../../src/therapy/server/static/capture-v62/turn-ledger.js';
import {createCaptureCore} from '../../../src/therapy/server/static/capture-v62/capture-core.js';

const block=first=>({epoch:'f',sourceEpoch:'s',firstFrame:first,rawFirstFrame:first,length:128,present:true});
const pending=(sourceEpoch=null)=>({epoch:'f',sourceEpoch,markId:'arm',frameLow:0,lowerKnown:false,mappingPending:true,mappingValid:false});
const mark=(frame,sourceEpoch='s')=>({epoch:'f',sourceEpoch,markId:'release',frameLow:frame,frameHigh:frame,
  lowerKnown:true,mappingPending:false,mappingValid:true});
const settle=()=>new Promise(setImmediate);

for(const receipt of ['unobserved','pending'])test(`a native pre-attach press keeps its late source as an exact draft with ${receipt} receipt`,()=>{
  const ledger=new TurnLedger(),effects=[];
  const send=e=>effects.push(...ledger.accept(e));
  const arm=pending();
  send({type:'arm',id:'A',mode:'hold',owner:'o',session:'s',pressUs:0,deliveredUs:0,frameMapping:arm});
  send({type:'promote',id:'A'});send({type:'policy',id:'A',granted:true});
  send({type:'attach',source:1,epoch:'e',timeKind:'render',nativeFrames:true,frameEpoch:'f',sourceEpoch:'s',rate:16000,tailUs:100000,atUs:1000});
  const read=first=>send({type:'read',source:1,rate:16000,frameEpoch:'f',sourceEpoch:'s',
    frameBlocks:[block(first)],pcm:new Int16Array(128).fill(1000)});
  for(let first=0;first<4096;first+=128)read(first);
  if(receipt==='unobserved')send({type:'frame-mapping',id:'A',markId:'arm',
    frameMapping:{...arm,mappingPending:false,reason:'frame-opening-unobserved'}});
  send({type:'release',id:'A',atUs:300000,frameMapping:mark(3968)});
  for(let first=4096;first<8192;first+=128)read(first);
  send({type:'eof',source:1,frameEpoch:'f'});send({type:'deadline',id:'A',atUs:12000000});
  const terminal=effects.filter(e=>['draft','not-recorded','sealed'].includes(e.type));
  assert.equal(terminal.length,1);assert.equal(terminal[0].type,'draft');
  assert.equal(terminal[0].reason,'late_source');assert.equal(terminal[0].first,0);assert.equal(terminal[0].end,5760);
  assert.deepEqual(terminal[0].pcm,new Int16Array(5760).fill(1000));
  assert.ok(!effects.some(e=>e.type==='publication'),'source startup audio cannot be certified complete');
});

function capture(t) {
  t.mock.timers.enable({apis:['setTimeout']});
  let core,input;
  const effects=[],pcm=[];
  core=createCaptureCore({host:'test',post(m){
    if(m.type==='effect'||m.type==='effect-start')effects.push(m.effect);
    if(m.type==='pcm'){pcm.push(...m.pcm);core.receive({type:'pcm-accepted',id:m.id});}
  }});
  const send=e=>core.receive(e);
  const arm=(mapping=pending())=>{
    send({type:'arm',id:'A',mode:'hold',owner:'o',session:'s',pressUs:100000,deliveredUs:100000,frameMapping:mapping});
    send({type:'promote',id:'A'});send({type:'policy',id:'A',granted:true});
  };
  const attach=(atUs=101000)=>send({type:'attach',source:1,epoch:'e',timeKind:'render',nativeFrames:true,
    frameEpoch:'f',sourceEpoch:'s',frameAnchor:4096,rate:16000,tailUs:100000,atUs,
    readable:new ReadableStream({start(c){input=c;}})});
  const feed=async(offset,length)=>{
    input.enqueue({sampleRate:16000,numberOfChannels:2,numberOfFrames:length,timestamp:9e9-offset*1000,
      copyTo(channel,{planeIndex}) {channel.set(Float32Array.from({length},(_,i)=>planeIndex===1
        ?(4096+offset+i+1)/2**24:-(offset+i+1)/32768));},close(){}});
    await settle();
  };
  return {send,arm,attach,feed,effects,pcm,close:async()=>{input.close();await settle();t.mock.timers.tick(11000);}};
}

test('native packets attached under an existing held press retain the first post-press speech',async t=>{
  const c=capture(t);c.arm();c.attach();
  for(let first=4096;first<12288;first+=128)c.send({type:'native-block',source:1,block:block(first)});
  c.send({type:'frame-mapping',id:'A',markId:'arm',frameMapping:{...pending(),mappingPending:false,mappingUnavailable:true}});
  c.send({type:'release',id:'A',atUs:400000,frameMapping:mark(8064)});
  for(let offset=0;offset<8192;offset+=160)await c.feed(offset,Math.min(160,8192-offset));
  await c.close();
  const draft=c.effects.find(e=>e.id==='A'&&e.type==='draft');
  assert.ok(draft,'post-press source audio must survive missing null-source receipt');
  assert.equal(draft.reason,'late_source');assert.equal(draft.first,0);assert.equal(draft.end,5760);
  assert.deepEqual(c.pcm,Array.from({length:5760},(_,i)=>-i-1));
  assert.ok(!c.effects.some(e=>e.type==='publication'||e.type==='not-recorded'));
});

for(const release of ['pending','resolved','abandoned'])test(`a ${release} null-source release cannot claim a later native microphone`,async t=>{
  const c=capture(t);c.arm();
  const end=release==='pending'?{...pending(),markId:'release'}:release==='resolved'?mark(4096,null)
    :{...pending(),markId:'release',mappingPending:false,mappingUnavailable:true};
  c.send({type:'release',id:'A',atUs:100500,frameMapping:end});c.attach();
  c.send({type:'native-block',source:1,block:block(4096)});await c.feed(0,128);await c.close();
  assert.equal(c.pcm.length,0);assert.ok(c.effects.some(e=>e.id==='A'&&e.type==='not-recorded'));
  assert.ok(!c.effects.some(e=>e.id==='A'&&['sound','draft','publication','sealed'].includes(e.type)));
});

for(const unsafe of ['existing-source','attach-before-press','known-source-epoch'])test(`native startup proof cannot bypass the receipt for ${unsafe}`,async t=>{
  const c=capture(t);
  if(unsafe==='existing-source')c.attach(90000);
  c.arm(pending(unsafe==='known-source-epoch'?'s':null));
  if(unsafe!=='existing-source')c.attach(unsafe==='attach-before-press'?90000:101000);
  c.send({type:'native-block',source:1,block:block(4096)});await c.feed(0,128);await c.close();
  assert.equal(c.pcm.length,0);assert.ok(c.effects.some(e=>e.id==='A'&&e.type==='not-recorded'));
});

for(const abandonment of [true,false])test(`a held native press settles immediately on a final ${abandonment?'abandoned':'invalid'} opening`,async t=>{
  const c=capture(t);c.attach(90000);
  c.send({type:'native-block',source:1,block:block(4096)});await c.feed(0,128);
  c.arm(pending('s'));
  assert.ok(!c.effects.some(e=>e.id==='A'&&e.type==='not-recorded'));
  c.send({type:'frame-mapping',id:'A',markId:'arm',frameMapping:{...pending('s'),mappingPending:false,
    ...(abandonment?{mappingUnavailable:true}:{reason:'frame-pair-inconsistent'})}});
  assert.ok(c.effects.some(e=>e.id==='A'&&e.type==='not-recorded'),'a final unusable opening must settle without waiting for EOF or deadline');
  assert.equal(c.pcm.length,0);await c.close();
});

test('a null-epoch startup bound remains draft-only when page timestamps tie',()=>{
  const ledger=new TurnLedger(),effects=[];
  const send=e=>effects.push(...ledger.accept(e));
  send({type:'arm',id:'A',mode:'hold',owner:'o',session:'s',pressUs:0,deliveredUs:0,
    frameMapping:{...mark(0,null),markId:'arm'}});
  send({type:'promote',id:'A'});send({type:'policy',id:'A',granted:true});
  send({type:'attach',source:1,epoch:'e',timeKind:'render',nativeFrames:true,frameEpoch:'f',sourceEpoch:'s',rate:16000,tailUs:100000,atUs:0});
  send({type:'release',id:'A',atUs:5000,frameMapping:mark(0)});send({type:'input-barrier',atUs:500000});
  for(let first=0;first<4096;first+=128)send({type:'read',source:1,rate:16000,frameEpoch:'f',sourceEpoch:'s',
    frameBlocks:[block(first)],pcm:new Int16Array(128).fill(1000)});
  send({type:'eof',source:1,frameEpoch:'f'});
  const terminal=effects.find(e=>['draft','not-recorded','sealed'].includes(e.type));
  assert.equal(terminal?.type,'draft');assert.equal(terminal.reason,'late_source');
  assert.ok(!effects.some(e=>e.type==='publication'),'source start evidence is not a producer press receipt');
});
