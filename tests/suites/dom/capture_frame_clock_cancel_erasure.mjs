import assert from 'node:assert/strict';
import test from 'node:test';
import {createCaptureCore} from '../../../src/therapy/server/static/capture-v62/capture-core.js';
import {TurnLedger} from '../../../src/therapy/server/static/capture-v62/turn-ledger.js';

const mapping=(low,high=low,markId='M')=>({epoch:'E',sourceEpoch:'S',rate:16000,
  blockFrames:128,markId,mappingValid:true,frameLow:low,frameHigh:high,widthFrames:high-low});
const pending=(low,markId='C')=>({...mapping(low,low,markId),mappingValid:false,
  mappingPending:true,lowerKnown:true,frameHigh:undefined});
function fixture(){
  const ledger=new TurnLedger(),effects=[],buffers=[];let at=0;
  const send=e=>{const out=ledger.accept(e);effects.push(...out);return out;};
  const arm=(id,first,extra={})=>{
    send({type:'arm',id,owner:'O',session:'session',mode:'hold',pressUs:first*62.5,
      frameMapping:mapping(first,first,`P:${id}`),...extra});
    send({type:'promote',id});send({type:'policy',id,granted:true});
  };
  const feed=end=>{while(at<end){
    const first=at,pcm=Int16Array.from({length:128},(_,i)=>first+i+1);buffers.push({first,pcm});
    send({type:'read',source:1,rate:16000,pcm,frameEpoch:'E',sourceEpoch:'S',
      frameBlocks:[{firstFrame:first,rawFirstFrame:first,length:128,present:true}]});at+=128;
  }};
  const release=(id,f)=>send({type:'release',id,atUs:f*62.5,frameMapping:mapping(f)});
  const reply=(low=1536,high=1792)=>send({type:'frame-mapping',markId:'C',frameMapping:mapping(low,high,'C')});
  const cancel=(low=1536)=>send({type:'cancel',id:'A',atUs:low*62.5,frameMapping:pending(low)});
  const original=(first,end)=>Int16Array.from({length:end-first},(_,i)=>first+i+1);
  const retained=(first,end)=>Int16Array.from(buffers.flatMap(b=>Array.from(b.pcm)).slice(first,end));
  const payload=(id,type='publication')=>effects.find(e=>e.type===type&&e.id===id);
  send({type:'attach',source:1,timeKind:'render',frameEpoch:'E',sourceEpoch:'S',tailUs:100000,atUs:0});
  return {ledger,effects,buffers,send,arm,feed,release,reply,cancel,original,retained,payload};
}
function cancelled(){const s=fixture();s.arm('A',128);s.feed(2048);s.cancel();return s;}
function finish(s,id='B'){s.release(id,2304);s.send({type:'input-barrier',atUs:900000});s.feed(4352);}

for(const opening of [1536,1664])test(`successor at ${opening} keeps its delivered opening block`,()=>{
  const s=cancelled();s.arm('B',opening);s.reply();finish(s);
  const b=s.payload('B');assert.ok(b);assert.equal(b.first,opening);
  assert.deepEqual(b.pcm,s.original(b.first,b.end));
  assert.deepEqual(s.retained(128,opening),new Int16Array(opening-128),'cancelled prefix is erased');
});

test('a pending cancel erases only its certain prefix before its receipt',()=>{
  const s=cancelled();
  assert.deepEqual(s.retained(128,1536),new Int16Array(1408));
  assert.deepEqual(s.retained(1536,2048),s.original(1536,2048));
});

test('without a successor the receipt erases through C.high and no further',()=>{
  const s=cancelled();s.reply();
  assert.deepEqual(s.retained(128,1792),new Int16Array(1664));
  assert.deepEqual(s.retained(1792,2048),s.original(1792,2048));
});

test('a receipt before its worker batch keeps the erase pending for that batch',()=>{
  const s=fixture();s.arm('A',128);s.feed(1536);s.cancel();s.reply();s.feed(2048);
  assert.deepEqual(s.retained(128,1792),new Int16Array(1664));
  assert.deepEqual(s.retained(1792,2048),s.original(1792,2048));
});

for(const successor of [null,1664])test(`missing receipt deadline protects successor ${successor}`,()=>{
  const s=cancelled();if(successor!==null)s.arm('B',successor);
  s.send({type:'erasure-deadline',source:1,markId:'C',atUs:11000000});
  const end=successor??2048;
  assert.deepEqual(s.retained(128,end),new Int16Array(end-128));
  assert.deepEqual(s.retained(end,2048),s.original(end,2048));
  assert.ok(s.effects.some(e=>e.type==='diagnostic'&&e.name==='capture.cancel_erasure_timeout'));
  const before=s.retained(0,2048);s.reply();s.reply();
  assert.deepEqual(s.retained(0,2048),before,'late and duplicate receipts cannot extend a fault erasure');
});

test('EOF finality closes privacy wait without waiting for a missing receipt',()=>{
  const s=cancelled();s.send({type:'eof',source:1,frameEpoch:'E'});
  assert.deepEqual(s.retained(128,2048),new Int16Array(1920));
});

test('an unrelated source epoch receipt cannot extend an erasure',()=>{
  const s=cancelled();s.send({type:'frame-mapping',markId:'C',frameMapping:{...mapping(1536,2048,'C'),sourceEpoch:'other'}});
  assert.deepEqual(s.retained(1536,2048),s.original(1536,2048));s.reply();
  assert.deepEqual(s.retained(1792,2048),s.original(1792,2048));
});

test('release committing the last row cannot extend an older queued cancel',()=>{
  const s=fixture();s.arm('R',0);s.release('R',128);s.feed(1536);
  s.arm('A',1024);s.send({type:'cancel',id:'A',atUs:80000,frameMapping:mapping(1280,1408,'C')});
  s.send({type:'input-barrier',atUs:200000});s.feed(2688);
  const r=s.payload('R');assert.ok(r);s.send({type:'published',id:'R',revision:r.revision});
  assert.deepEqual(r.pcm,s.original(r.first,r.end));
  s.arm('B',2560);s.release('B',2816);s.send({type:'input-barrier',atUs:500000});s.feed(4864);
  const b=s.payload('B');assert.ok(b);assert.deepEqual(b.pcm,s.original(b.first,b.end));
  assert.ok(s.effects.filter(e=>e.type==='erase').every(e=>e.end<=1408));
});

for(const resolved of [false,true])test(`hands-free look-back respects ${resolved?'C.high':'unresolved cancel'}`,()=>{
  const s=cancelled();if(resolved)s.reply();
  s.arm('B',1920,{mode:'auto',pressSample:1920});
  s.send({type:'release',id:'B',releaseSample:2304,atUs:144000});
  s.feed(2432);s.send({type:'input-barrier',atUs:900000});
  const b=s.payload('B');assert.ok(b);assert.equal(b.first,resolved?1792:1920);
  assert.deepEqual(b.pcm,s.original(b.first,b.end));
});

test('a later cancel does not shorten an earlier hands-free hold look-back',()=>{
  const s=fixture();s.feed(2048);s.arm('R',1920,{mode:'auto',pressSample:1920});
  s.send({type:'release',id:'R',releaseSample:2304,atUs:144000});
  s.arm('A',2176);s.send({type:'cancel',id:'A',atUs:144000,frameMapping:mapping(2304,2432,'C')});
  s.feed(4352);s.send({type:'input-barrier',atUs:900000});
  const r=s.payload('R');assert.ok(r);assert.equal(r.first,0);
  assert.deepEqual(r.pcm,s.original(r.first,r.end));
});

test('a successor composer draft has no manufactured zero prefix',()=>{
  const s=cancelled();s.arm('B',1536);s.reply();
  s.send({type:'draft',id:'B',atUs:144000,frameMapping:mapping(2304)});
  s.feed(4352);s.send({type:'input-barrier',atUs:900000});
  const b=s.payload('B','draft');assert.ok(b);assert.equal(b.first,1536);
  assert.deepEqual(b.pcm,s.original(b.first,b.end));
});

for(const receipt of [false,true])test(`core retains the cancel privacy timer after discard, receipt ${receipt}`,t=>{
  t.mock.timers.enable({apis:['setTimeout']});
  const effects=[],core=createCaptureCore({host:'test',post:m=>{if(m.type==='effect')effects.push(m.effect);}});
  const port={postMessage(){},start(){},close(){}};
  core.receive({type:'attach',source:1,timeKind:'render',tailUs:100000,frameEpoch:'E',sourceEpoch:'S',atUs:0,port,rate:16000});
  let seq=0;
  port.onmessage({data:{type:'render-open',protocolVersion:4,sequence:++seq,frameEpoch:'E',sourceEpoch:'S',firstContextFrame:0,rate:16000,channelCount:1}});
  core.receive({type:'arm',id:'A',owner:'O',mode:'hold',pressUs:0,frameMapping:mapping(0)});
  port.onmessage({data:{type:'render-batch',protocolVersion:4,sequence:++seq,frameEpoch:'E',sourceEpoch:'S',
    pcm:Int16Array.from({length:2048},(_,i)=>i+1),frames:Float64Array.from({length:16},(_,i)=>i*128),
    rawFrames:Float64Array.from({length:16},(_,i)=>i*128),lengths:new Uint32Array(16).fill(128),
    present:new Uint8Array(16).fill(1),filled:16,samples:2048,dropped:0}});
  core.receive({type:'cancel',id:'A',atUs:96000,frameMapping:pending(1536)});
  assert.ok(effects.some(e=>e.type==='discarded'&&e.id==='A'));
  if(receipt)core.receive({type:'frame-mapping',markId:'C',frameMapping:mapping(1536,1792,'C')});
  t.mock.timers.tick(10999);
  assert.equal(effects.some(e=>e.name==='capture.cancel_erasure_timeout'),false);
  t.mock.timers.tick(1);
  assert.equal(effects.filter(e=>e.name==='capture.cancel_erasure_timeout').length,receipt?0:1);
  assert.deepEqual(effects.filter(e=>e.type==='erase').map(e=>[e.first,e.end]),receipt?[[0,1536],[1536,1792]]:[[0,1536],[1536,2048]]);
});

test('graph forwards a cancelled hold receipt even after its discarded effect',async()=>{
  const {CaptureGraph}=await import('../../../src/therapy/server/static/capture-v62/capture-graph.js');
  const saved={document:globalThis.document,window:globalThis.window,AudioWorkletNode:globalThis.AudioWorkletNode,MediaStream:globalThis.MediaStream};
  class Port extends EventTarget{
    messages=[];postMessage(m){m.port?.unref();this.messages.push(m);}start(){}close(){}terminate(){}
    emit(data){this.dispatchEvent(new MessageEvent('message',{data}));}
  }
  class Track extends EventTarget{readyState='live';clone(){return new Track();}stop(){this.readyState='ended';}getSettings(){return {latency:0.01};}}
  globalThis.document=new EventTarget();globalThis.window=new EventTarget();
  globalThis.MediaStream=class{constructor(tracks){this.tracks=tracks;}getAudioTracks(){return this.tracks;}};
  globalThis.AudioWorkletNode=class extends EventTarget{port=new Port();connect(){}disconnect(){}};
  const worker=new Port(),context=Object.assign(new EventTarget(),{state:'running',sampleRate:16000,currentTime:1,baseLatency:0.01,
    audioWorklet:{addModule:async()=>{}},createMediaStreamSource(){return {connect(){},disconnect(){}};},close:async()=>{}});
  const graph=new CaptureGraph({producer:'render',tailMs:100,worker,createContext:()=>context,
    workletSource:async()=>'',requestFrame:()=>{},route:()=>({owner:'O',session:'session'}),
    admit:()=>true,publish:()=>true,onEffect:()=>{},timers:{start:()=>0,clear:()=>{}}});
  try{
    await graph.renderReady;graph.attach(new MediaStream([new Track()]));
    const attached=worker.messages.find(e=>e.type==='attach');
    graph.renderNode.port.emit({type:'render-frame',epoch:attached.frameEpoch,sourceEpoch:attached.sourceEpoch,endFrame:1664,length:128});
    const now=()=>(performance.timeOrigin+performance.now())*1000;
    graph.input({type:'arm',id:'A',mode:'manual',pressUs:now(),deliveredUs:now()});
    graph.input({type:'cancel',id:'A',atUs:now()});
    const cancel=worker.messages.find(e=>e.type==='cancel');
    worker.emit({type:'effect',effect:{type:'discarded',id:'A'}});
    graph.renderNode.port.emit({type:'frame-mark',markId:cancel.frameMapping.markId,epoch:attached.frameEpoch,sourceEpoch:attached.sourceEpoch,frame:1792});
    const result=worker.messages.find(e=>e.type==='frame-mapping'&&e.markId===cancel.frameMapping.markId);
    assert.equal(result?.frameMapping.mappingValid,true);
    assert.equal(result.frameMapping.frameHigh,1792);
  }finally{graph.close();Object.assign(globalThis,saved);}
});

test('a cancel before the first page block erases the epoch opening once its receipt arrives',()=>{
  const s=fixture(),opening={...pending(0,'P:A'),lowerKnown:false};
  s.arm('A',0,{frameMapping:opening});s.feed(2048);
  s.send({type:'cancel',id:'A',atUs:96000,frameMapping:pending(1536)});s.reply();
  assert.deepEqual(s.retained(0,1792),new Int16Array(1792));
  assert.deepEqual(s.retained(1792,2048),s.original(1792,2048));
});

test('a policy refusal cannot mistake its old opening receipt for a cancel receipt',()=>{
  const s=fixture();s.send({type:'arm',id:'A',owner:'O',mode:'hold',pressUs:8000,frameMapping:pending(128,'P:A')});
  s.feed(2048);s.send({type:'policy',id:'A',granted:false,atUs:96000});
  s.send({type:'frame-mapping',markId:'P:A',frameMapping:mapping(128,256,'P:A')});
  s.send({type:'erasure-deadline',source:1,key:1,atUs:11000000});
  assert.deepEqual(s.retained(128,2048),new Int16Array(1920));
});

test('a duplicate cancel reply cannot enlarge a bound queued behind an earlier hold',()=>{
  const s=fixture();s.arm('R',0);s.release('R',128);s.feed(1536);s.arm('A',1024);s.cancel(1280);
  s.reply(1280,1408);s.reply(1280,2560);
  s.send({type:'input-barrier',atUs:200000});s.feed(2688);
  const r=s.payload('R');assert.ok(r);s.send({type:'published',id:'R',revision:r.revision});
  assert.deepEqual(s.retained(1920,2688),s.original(1920,2688));
});

test('a known cancel bound still erases a delayed batch after its deadline',()=>{
  const s=fixture();s.arm('A',128);s.feed(1536);s.cancel();s.reply();
  s.send({type:'erasure-deadline',source:1,markId:'C',atUs:11000000});s.feed(2048);
  assert.deepEqual(s.retained(128,1792),new Int16Array(1664));
  assert.deepEqual(s.retained(1792,2048),s.original(1792,2048));
});
