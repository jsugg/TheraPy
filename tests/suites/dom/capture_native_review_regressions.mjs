import assert from 'node:assert/strict';
import {test} from 'node:test';
import {pathToFileURL} from 'node:url';
const src = pathToFileURL(process.cwd() + '/src/therapy/server/static/capture-v62/');
const {createCaptureCore} = await import(new URL('capture-core.js',src));
const {CaptureGraph} = await import(new URL('capture-graph.js',src));
const {NativeFrameAssembler} = await import(new URL('native-frame-marker.js',src));
const {FrameStampProof} = await import(new URL('render-batcher.js',src));
const {TurnLedger} = await import(new URL('turn-ledger.js',src));
const block = (firstFrame, rawFirstFrame=firstFrame) => ({epoch:'f',sourceEpoch:'s',firstFrame,rawFirstFrame,length:128,present:true});
const tags = (start,n) => Float32Array.from({length:n},(_,i)=>(start+i+1)/2**24);

test('short released hold must exclude old FIFO PCM when the producer never receipts the arm', async t => {
  t.mock.timers.enable({apis:['setTimeout']});
  let input,core;
  const effects=[],pcm=[];
  core=createCaptureCore({host:'worker',post(m) {
    if (m.type==='effect-start') effects.push(m.effect);
    if (m.type==='pcm') {pcm.push(...m.pcm);core.receive({type:'pcm-accepted',id:m.id});}
  }});
  const send=e=>core.receive(e);
  send({type:'attach',source:1,nativeFrames:true,timeKind:'render',epoch:'e',frameEpoch:'f',sourceEpoch:'s',
    frameAnchor:0,rate:16000,atUs:0,tailUs:100000,readable:new ReadableStream({start(c){input=c;}})});
  send({type:'native-block',source:1,block:block(0)});
  input.enqueue({sampleRate:16000,numberOfChannels:2,numberOfFrames:128,timestamp:0,
    copyTo(dst,{planeIndex}){dst.set(planeIndex===1?tags(0,128):new Float32Array(128).fill(.5));},close(){}});
  await new Promise(setImmediate);
  const mark=(id,lowerKnown)=>({epoch:'f',sourceEpoch:'s',markId:id,frameLow:0,lowerKnown,mappingPending:true,mappingValid:false});
  send({type:'arm',id:'A',mode:'hold',owner:'o',session:'s',pressUs:100000,deliveredUs:100000,frameMapping:mark('arm',false)});
  send({type:'promote',id:'A'});send({type:'policy',id:'A',granted:true});
  send({type:'release',id:'A',atUs:105000,frameMapping:mark('release',true)});
  input.close();
  await new Promise(setImmediate);
  console.log('PCM samples already returned at EOF, before deadline',pcm.length);
  t.mock.timers.tick(11000);
  console.log('unreceipted five-ms press',effects.map(e=>({type:e.type,first:e.first,end:e.end,reason:e.reason})),pcm.length,pcm[0]);
  assert.equal(pcm.length,0,'every sample was delivered BEFORE arm');
});

test('the most recent live clone survives two attaches before worklet readiness',async () => {
  globalThis.document=new EventTarget();globalThis.window=new EventTarget();
  class Port extends EventTarget {events=[];postMessage(m){m.port?.unref();this.events.push(m);} start(){} close(){} terminate(){}}
  class Track extends EventTarget {readyState='live';enabled=true;clone(){return this.copy=new Track();}stop(){this.readyState='ended';}getSettings(){return {};}}
  globalThis.MediaStream=class {constructor(tracks){this.tracks=tracks;}getAudioTracks(){return this.tracks;}};
  globalThis.AudioWorkletNode=class extends EventTarget {port=new Port();connect(){} disconnect(){}};
  const privateTracks=[];
  globalThis.MediaStreamAudioDestinationNode=class {constructor(){const t=new Track();privateTracks.push(t);this.stream=new MediaStream([t]);}};
  const context=Object.assign(new EventTarget(),{state:'running',sampleRate:16000,currentTime:0,destination:{},
    audioWorklet:{async addModule(){}},createMediaStreamSource(){return {connect(){},disconnect(){}};},async close(){}});
  const worker=new Port();
  const graph=new CaptureGraph({worker,producer:'native-marked',tailMs:100,createContext:()=>context,
    workletSource:async()=>'',createProcessor:()=>({readable:{}}),requestFrame(){},route:()=>({}),onEffect(){},
    timers:{start(){return 0;},clear(){}}});
  const a=new Track(), b=new Track();
  graph.attach(new MediaStream([a]));graph.attach(new MediaStream([b]));
  await graph.renderReady;
  await new Promise(setImmediate);
  const state=b.copy.readyState;
  console.log('pre-ready replacement',worker.events.map(e=>[e.type,e.source]),'A',a.copy.readyState,'B',state);
  graph.close();
  console.log('private tracks after close',privateTracks.map(t=>t.readyState));
  assert.equal(state,'live','replacement clone must still capture');
});

test('a FIFO packet split must preserve the producer stamp proof',()=>{
  const producer=new FrameStampProof(), reader=new FrameStampProof();
  const adapter=new NativeFrameAssembler({frameEpoch:'f',sourceEpoch:'s',anchor:0,onRead:(_,blocks)=>blocks.forEach(b=>reader.observe(b))});
  for (const [first,raw] of [[0,0],[128,0],[256,256],[384,384]]) {
    const b=block(first,raw);producer.observe(b);adapter.block(b);
  }
  for (let i=0;i<480;i+=160) adapter.push(new Float32Array(160),tags(i,160));
  console.log('producer vs MSTP proof',producer.runs,reader.runs);
  assert.equal(reader.state(0,384),producer.state(0,384));
});

test('a native release at a producer quantum opening must receive the full producer tail',()=>{
  const run=useFIFO=>{
    const ledger=new TurnLedger();
    const results=[];
    const send=e=>results.push(...ledger.accept(e));
    const read=(pcm,frameBlocks)=>send({type:'read',source:1,rate:16000,frameEpoch:'f',sourceEpoch:'s',
      frameBlocks,pcm:new Int16Array(pcm.length).fill(1000)});
    send({type:'attach',source:1,epoch:'e',timeKind:'render',nativeFrames:true,frameEpoch:'f',sourceEpoch:'s',rate:16000,tailUs:100000,atUs:0});
    const mark=frame=>({epoch:'f',sourceEpoch:'s',frameLow:frame,frameHigh:frame,mappingValid:true,lowerKnown:true});
    send({type:'arm',id:'A',mode:'hold',owner:'o',session:'s',pressUs:0,deliveredUs:0,frameMapping:mark(0)});
    send({type:'promote',id:'A'});send({type:'policy',id:'A',granted:true});
    send({type:'release',id:'A',atUs:8000,frameMapping:mark(128)});
    send({type:'input-barrier',atUs:500000});
    const adapter=new NativeFrameAssembler({frameEpoch:'f',sourceEpoch:'s',anchor:0,onRead:read});
    for(let i=0;i<2560;i+=128) {
      if(useFIFO)adapter.block(block(i));else read(new Float32Array(128),[block(i)]);
    }
    if(useFIFO)for(let i=0;i<2560;i+=160)adapter.push(new Float32Array(160),tags(i,160));
    return results.find(e=>e.type==='publication')?.end;
  };
  const full=run(false),fifo=run(true);
  console.log('8-ms press publication end (producer quanta, FIFO-fragment reads)',full,fifo);
  assert.ok(full && fifo);assert.equal(fifo,full);
});

test('only owned PCM can signal first sound when the receipt overtakes the FIFO',async()=>{
  let input;
  const effects=[];
  const core=createCaptureCore({host:'worker',post(m){if(m.type==='effect')effects.push(m.effect);}});
  const send=e=>core.receive(e);
  send({type:'attach',source:1,nativeFrames:true,timeKind:'render',epoch:'e',frameEpoch:'f',sourceEpoch:'s',
    frameAnchor:0,rate:16000,atUs:0,tailUs:100000,readable:new ReadableStream({start(c){input=c;}})});
  const map={epoch:'f',sourceEpoch:'s',markId:'arm',frameLow:0,lowerKnown:false,mappingPending:true,mappingValid:false};
  send({type:'arm',id:'A',mode:'manual',owner:'o',session:'s',pressUs:100000,deliveredUs:100000,frameMapping:map});
  for(let first=0;first<=256;first+=128) send({type:'native-block',source:1,block:block(first)});
  send({type:'frame-mapping',id:'A',markId:'arm',frameMapping:{...map,lowerKnown:true,mappingPending:false,mappingValid:true,frameLow:256,frameHigh:256}});
  input.enqueue({sampleRate:16000,numberOfFrames:160,numberOfChannels:2,timestamp:0,
    copyTo(dst,{planeIndex}){dst.set(planeIndex===1?tags(0,160):new Float32Array(160).fill(.25));},close(){}});
  await new Promise(setImmediate);
  send({type:'cancel',id:'A',atUs:110000});input.close();await new Promise(setImmediate);
  const sound=effects.find(e=>e.type==='sound');
  console.log('receipt frame 256, delivered only [0,160), sound sample',sound?.sample);
  assert.equal(sound,undefined);
});
