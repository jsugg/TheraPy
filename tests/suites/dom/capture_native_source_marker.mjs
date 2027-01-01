import assert from 'node:assert/strict';
import {readFile} from 'node:fs/promises';
import vm from 'node:vm';
import {test} from 'node:test';
import {createCaptureCore} from '../../../src/therapy/server/static/capture-v62/capture-core.js';
import {CaptureGraph} from '../../../src/therapy/server/static/capture-v62/capture-graph.js';
import {TurnLedger} from '../../../src/therapy/server/static/capture-v62/turn-ledger.js';
import {NativeFrameAssembler} from '../../../src/therapy/server/static/capture-v62/native-frame-marker.js';
import {FrameStampProof, RenderBatcher} from '../../../src/therapy/server/static/capture-v62/render-batcher.js';
import {PcmResampler, floatToPcm16} from '../../../src/therapy/server/static/capture-v61/mic-capture-pcm.js';

const root=new URL('../../../src/therapy/server/static/capture-v62/',import.meta.url);
const MOD=2**24;
const tags=(first,length)=>Float32Array.from({length},(_,i)=>((first+i)%MOD+1)/MOD);
const block=first=>({epoch:'f',sourceEpoch:'s',firstFrame:first,rawFirstFrame:first,length:128,present:true});
const mark=(id,frame)=>({epoch:'f',sourceEpoch:'s',markId:id,frameLow:frame,frameHigh:frame,lowerKnown:true,mappingValid:true});
const settle=()=>new Promise(setImmediate);
const int16=pcm=>Array.from(floatToPcm16(pcm));

// The render stream the native destination carries: each frame's PCM and the source sample it
// rendered, or none where WebAudio filled a delivery stall.
function stream(segments) {
  const pcm=[],source=[];
  let next=0;
  for (const segment of segments) {
    if (segment.stall) {
      for (let i=0;i<segment.stall;i++) { pcm.push(0); source.push(null); }
    } else for (const value of segment) { pcm.push(value); source.push(next++); }
  }
  const markers=Float32Array.from(source,index=>index===null ? 0 : (index%MOD+1)/MOD);
  const real=Float32Array.from(pcm.filter((_,i)=>source[i]!==null));
  return {pcm:Float32Array.from(pcm),markers,source,real,frames:pcm.length};
}
const ramp=(length,start=0)=>Float32Array.from({length},(_,i)=>-(1+start+i)/32768);
const zeros=length=>new Float32Array(length);

function capture(t,timers=true) {
  if (timers) t.mock.timers.enable({apis:['setTimeout']});
  let input,core;
  const effects=[],payload=[];
  core=createCaptureCore({host:'test',post(message) {
    if (message.type==='effect'||message.type==='effect-start') effects.push(message.effect);
    if (message.type==='pcm') { payload.push(...message.pcm); core.receive({type:'pcm-accepted',id:message.id}); }
  }});
  const send=e=>core.receive(e);
  send({type:'attach',source:1,epoch:'e',timeKind:'render',nativeFrames:true,sourceMarkers:true,frameEpoch:'f',
    sourceEpoch:'s',frameAnchor:0,rate:16000,tailUs:100000,atUs:0,readable:new ReadableStream({start(c){input=c;}})});
  const play=async(rendered,size=160)=>{
    for (let first=0;first<rendered.frames;first+=128) send({type:'native-block',source:1,block:block(first)});
    for (let first=0;first<rendered.frames;first+=size) {
      const end=Math.min(first+size,rendered.frames);
      const planes=[rendered.pcm.slice(first,end),tags(first,end-first),rendered.markers.slice(first,end)];
      input.enqueue({sampleRate:16000,numberOfChannels:3,numberOfFrames:end-first,timestamp:first*62.5,
        copyTo(channel,{planeIndex}) { channel.set(planes[planeIndex]); },close(){}});
      await settle();
    }
  };
  const hold=(press,release)=>{
    send({type:'arm',id:'A',mode:'hold',owner:'o',session:'s',pressUs:100000,deliveredUs:100000,frameMapping:mark('arm',press)});
    send({type:'promote',id:'A'}); send({type:'policy',id:'A',granted:true});
    send({type:'release',id:'A',atUs:200000,frameMapping:mark('release',release)});
    send({type:'input-barrier',atUs:500000});
  };
  return {send,play,hold,effects,payload,close:async()=>{ input.close(); await settle(); }};
}

// Frames the published turn ends on: the release quantum, the 100 ms tail, rounded up to a quantum.
const tailEnd=release=>Math.ceil((Math.floor(release/128)*128+128+1600)/128)*128;
const realBefore=(rendered,frame)=>rendered.source.slice(0,frame).filter(index=>index!==null).length;

test('a 200 ms delivery stall delivers no fabricated zero to the server and the turn still publishes',async t=>{
  const c=capture(t);
  const rendered=stream([zeros(256),ramp(11136),{stall:3200},ramp(20864,11136),zeros(2048)]);
  const release=256+11136+3200+20864;
  c.hold(0,release);
  await c.play(rendered);
  const publication=c.effects.find(e=>e.type==='publication');
  assert.ok(publication,`a stall WebAudio filled is not lost capture: ${JSON.stringify(c.effects.filter(e=>e.type==='draft'))}`);
  const end=realBefore(rendered,tailEnd(release));
  assert.equal(publication.first,0);
  assert.equal(publication.end,end);
  assert.deepEqual(c.payload,int16(rendered.real.slice(0,end)));
  const sent=c.payload.slice(256,256+32000);
  assert.deepEqual(sent,Array.from({length:32000},(_,i)=>-(1+i)),'the ramp arrives whole, with no inserted zeros');
  await c.close();
});

for (const seconds of [1,3,8]) {
  test(`${seconds} s of delivered digital silence reaches the server verbatim`,async t=>{
    const c=capture(t);
    const silence=seconds*16000;
    const rendered=stream([ramp(1600),zeros(silence),ramp(1600,1600),zeros(2048)]);
    const release=3200+silence;
    c.hold(0,release);
    await c.play(rendered,480);
    const publication=c.effects.find(e=>e.type==='publication');
    assert.ok(publication,'delivered silence is audio');
    assert.equal(publication.end,tailEnd(release));
    assert.deepEqual(c.payload,int16(rendered.pcm.slice(0,tailEnd(release))));
    assert.ok(c.payload.slice(1600,1600+silence).every(v=>v===0));
    await c.close();
  });
}

test('press and release stay exact render frames when a stall precedes the press',async t=>{
  const c=capture(t);
  const speech=Float32Array.from({length:3840},(_,i)=>(i+1)/32768);
  const rendered=stream([speech.slice(0,256),{stall:256},speech.slice(256)]);
  c.hold(1000,2000);
  await c.play(rendered);
  const publication=c.effects.find(e=>e.type==='publication');
  assert.ok(publication);
  assert.equal(publication.first,1000-256,'the press frame maps to its own sample');
  assert.equal(publication.end,tailEnd(2000)-256);
  assert.deepEqual(c.payload,int16(rendered.pcm.slice(1000,tailEnd(2000))));
  await c.close();
});

test('a press inside a stall opens on the first delivered sample after it',async t=>{
  const c=capture(t);
  const speech=Float32Array.from({length:3840},(_,i)=>(i+1)/32768);
  const rendered=stream([speech.slice(0,256),{stall:256},speech.slice(256)]);
  c.hold(300,2000);
  await c.play(rendered);
  const publication=c.effects.find(e=>e.type==='publication');
  assert.ok(publication);
  assert.equal(publication.first,256);
  assert.deepEqual(c.payload,int16(rendered.pcm.slice(512,tailEnd(2000))));
  await c.close();
});

test('a jump in the source index is lost capture, never silently joined',async t=>{
  const c=capture(t);
  const rendered=stream([ramp(4096)]);
  for (let i=2048;i<4096;i++) rendered.markers[i]=((i+160)%MOD+1)/MOD;
  c.hold(0,2048);
  await c.play(rendered);
  assert.ok(!c.effects.some(e=>e.type==='publication'),'missing source samples cannot publish');
  assert.ok(c.effects.some(e=>e.type==='draft'));
  await c.close();
});

test('the assembler drops stall frames, reports them as padding and keeps real PCM in order',()=>{
  const reads=[],padding=[],gaps=[];
  const a=new NativeFrameAssembler({frameEpoch:'f',sourceEpoch:'s',anchor:0,
    onRead:(pcm,blocks)=>reads.push({pcm,blocks}),onPadding:blocks=>padding.push(...blocks),onGap:g=>gaps.push(g)});
  const rendered=stream([Float32Array.from({length:192},(_,i)=>(i+1)/1024),{stall:192},
    Float32Array.from({length:256},(_,i)=>-(i+1)/1024)]);
  for (let first=0;first<640;first+=128) a.block(block(first));
  for (let first=0;first<640;first+=160) a.push(rendered.pcm.slice(first,first+160),tags(first,160),rendered.markers.slice(first,first+160));
  assert.deepEqual(reads.flatMap(r=>Array.from(r.pcm)),Array.from(rendered.real));
  assert.deepEqual(padding.map(p=>[p.firstFrame,p.length]),[[192,64],[256,128]]);
  assert.deepEqual(reads.flatMap(r=>r.blocks.map(b=>[b.firstFrame,b.length])),[[0,128],[128,64],[384,128],[512,128]]);
  assert.equal(gaps.length,0);
  assert.equal(a.pendingSamples,0);
});

function producer(code) {
  let Processor;
  const messages=[];
  const env={AudioWorkletProcessor:class { constructor() { this.port={postMessage:m=>messages.push(m)}; } },
    registerProcessor:(_name,value)=>{ Processor=value; },FrameStampProof,RenderBatcher,currentFrame:0};
  vm.runInNewContext(code.replace(/^import .*$/m,''),env);
  return {node:new Processor({processorOptions:{sampleRate:16000,frameEpoch:'f',nativeFrames:true}}),env};
}

test('the native worklet forwards the source marker beside its own frame marker',async()=>{
  const {node,env}=producer(await readFile(new URL('render-worklet.js',root),'utf8'));
  const pcm=Float32Array.from({length:128},(_,i)=>i/256),source=tags(4000,128);
  const outputs=[[new Float32Array(128)],[new Float32Array(128),new Float32Array(128),new Float32Array(128)]];
  node.process([[pcm,source]],outputs);
  assert.deepEqual(outputs[1][0],pcm);
  assert.deepEqual(outputs[1][1],tags(0,128));
  assert.deepEqual(outputs[1][2],source);
  env.currentFrame=128;
  const silent=[[new Float32Array(128)],[new Float32Array(128).fill(1),new Float32Array(128),new Float32Array(128).fill(1)]];
  node.process([[]],silent);
  assert.ok(silent[1][2].every(v=>v===0),'no input is no source sample');
});

class Port extends EventTarget {
  messages=[];
  transfers=[];
  postMessage(data,transfer=[]) { data.port?.unref?.(); this.messages.push(data); this.transfers.push(transfer); }
  start() {}
  close() {}
  emit(data) { this.dispatchEvent(new MessageEvent('message',{data})); }
}
class Track extends EventTarget {
  readyState='live'; enabled=true;
  clone() { return new Track(); }
  stop() { this.stops=(this.stops??0)+1; this.readyState='ended'; }
  getSettings() { return {}; }
}

test('the native graph renders the relayed microphone, not the raw clone',async t=>{
  const saved={document:globalThis.document,window:globalThis.window,AudioWorkletNode:globalThis.AudioWorkletNode,
    MediaStream:globalThis.MediaStream,MediaStreamAudioDestinationNode:globalThis.MediaStreamAudioDestinationNode};
  globalThis.document=new EventTarget(); globalThis.window=new EventTarget();
  globalThis.MediaStream=class { constructor(tracks) { this.tracks=tracks; } getAudioTracks() { return this.tracks; } };
  const nodes=[],destinations=[];
  globalThis.AudioWorkletNode=class extends EventTarget {
    port=new Port();
    constructor(_context,_name,options) { super(); this.options=options; nodes.push(this); }
    connect() {}
    disconnect() {}
  };
  globalThis.MediaStreamAudioDestinationNode=class {
    constructor(_context,options) { this.options=options; this.stream=new MediaStream([new Track()]); destinations.push(this); }
  };
  t.mock.method(performance,'now',()=>50);
  const worker=new Port(); worker.terminate=()=>{};
  const inputs=[],processed=[],generators=[];
  const context=Object.assign(new EventTarget(),{state:'running',sampleRate:16000,currentTime:1,baseLatency:.01,
    audioWorklet:{addModule:async()=>{}},destination:{},
    createMediaStreamSource(stream) { const input={track:stream.getAudioTracks()[0],connect(){},disconnect(){}}; inputs.push(input); return input; },
    close:async()=>{}});
  const graph=new CaptureGraph({producer:'native-marked',tailMs:100,worker,createContext:()=>context,
    createProcessor:track=>{ const processor={track,readable:{track}}; processed.push(processor); return processor; },
    createGenerator:()=>{ const generator=Object.assign(new Track(),{writable:{}}); generators.push(generator); return generator; },
    workletSource:async()=>'',requestFrame:()=>{},route:()=>({owner:'o',session:'s'}),admit:()=>true,publish:()=>true,
    onEffect:()=>{},timers:{start:()=>0,clear:()=>{}}});
  try {
    await graph.renderReady;
    const microphone=new Track();
    graph.attach(new MediaStream([microphone]));
    const [generator]=generators;
    assert.ok(generator,'the native graph creates a track generator');
    assert.equal(inputs[0].track,generator,'WebAudio renders the relayed track');
    const raw=processed.find(p=>p.track!==destinations[0].stream.getAudioTracks()[0]);
    assert.notEqual(raw.track,microphone,'the relay reads a clone');
    assert.deepEqual({channelCount:nodes[0].options.channelCount,channelCountMode:nodes[0].options.channelCountMode,
      channelInterpretation:nodes[0].options.channelInterpretation,outputChannelCount:nodes[0].options.outputChannelCount},
      {channelCount:2,channelCountMode:'explicit',channelInterpretation:'discrete',outputChannelCount:[1,3]});
    assert.equal(destinations[0].options.channelCount,3);
    const index=worker.messages.findIndex(e=>e.type==='attach');
    const attached=worker.messages[index];
    assert.equal(attached.sourceMarkers,true);
    assert.equal(attached.relayReadable,raw.readable);
    assert.equal(attached.relayWritable,generator.writable);
    worker.emit({type:'native-eof', source:attached.source});
    assert.deepEqual(worker.messages.at(-1), {type:'native-eof-ack', source:attached.source});
    assert.ok(worker.transfers[index].includes(raw.readable)&&worker.transfers[index].includes(generator.writable));
    const onset = {mode: 'auto', nativeUs: 200_000, source: attached.source,
      nativeOnsetBounds: {sourceEpoch: attached.sourceEpoch, frameEpoch: attached.frameEpoch,
        lowerUs: 1_100_000, upperUs: 1_125_000}};
    assert.equal(graph.onsetEpochUs(onset), 1_100_000);
    assert.equal(graph.onsetEpochUs({...onset, nativeOnsetBounds: {...onset.nativeOnsetBounds, frameEpoch: 'old'}}),
      undefined);
    graph.detach();
    assert.equal(graph.onsetEpochUs(onset), undefined);
    assert.equal(generator.readyState,'ended','the relayed track stops with its source');
    assert.equal(raw.track.readyState,'ended');
  } finally {
    graph.close();
    Object.assign(globalThis,saved);
  }
});

function relay(t,sink=null) {
  t.mock.timers.enable({apis:['setTimeout']});
  let elapsed=0;
  t.mock.method(performance,'now',()=>elapsed);
  const saved=globalThis.AudioData;
  const closed=[];
  globalThis.AudioData=class { constructor(init) { Object.assign(this,init); } close() { closed.push(this); } };
  t.after(()=>{ globalThis.AudioData=saved; });
  const written=[];
  let raw;
  const core=createCaptureCore({host:'test',post(){}});
  core.receive({type:'attach',source:1,epoch:'e',timeKind:'render',nativeFrames:true,sourceMarkers:true,frameEpoch:'f',
    sourceEpoch:'s',frameAnchor:0,rate:16000,tailUs:100000,atUs:0,readable:new ReadableStream(),
    relayReadable:new ReadableStream({start(c){raw=c;}}),
    relayWritable:new WritableStream(sink ?? {write(chunk) { written.push(chunk); }})});
  const send=async(rate,pcm)=>{
    raw.enqueue({sampleRate:rate,numberOfChannels:1,numberOfFrames:pcm.length,timestamp:0,
      copyTo(channel) { channel.set(pcm); },close(){}});
    await settle(); await settle();
  };
  return {send,written,closed,get elapsed() { return elapsed; },advance:async ms=>{ elapsed+=ms; t.mock.timers.tick(ms); await settle(); await settle(); },
    close:async()=>{ raw.close(); await settle(); }};
}
const plane=(chunk,index)=>Array.from(chunk.data.subarray(index*chunk.numberOfFrames,(index+1)*chunk.numberOfFrames));

test('the relay writes 10 ms two-channel blocks: PCM verbatim and a nonzero source index',async t=>{
  const r=relay(t);
  const pcm=Float32Array.from({length:400},(_,i)=>(i%7-3)/8);
  await r.send(16000,pcm.slice(0,128)); await r.send(16000,pcm.slice(128,400));
  assert.deepEqual(r.written.map(c=>[c.format,c.sampleRate,c.numberOfChannels,c.numberOfFrames]),
    [['f32-planar',16000,2,160],['f32-planar',16000,2,160]]);
  assert.deepEqual(r.written.flatMap(c=>plane(c,0)),Array.from(pcm.slice(0,320)));
  assert.deepEqual(r.written.flatMap(c=>plane(c,1)),Array.from(tags(0,320)));
  await r.close();
});

test('the relay resamples other rates to 16 kHz with the capture quantizer exact',async t=>{
  const r=relay(t);
  const pcm=Float32Array.from({length:4800},(_,i)=>Math.sin(i/9)*.6);
  for (let first=0;first<4800;first+=480) { await r.send(48000,pcm.slice(first,first+480)); await r.advance(10); }
  const expected=Array.from(new PcmResampler(48000,16000).push(floatToPcm16(pcm)));
  const sent=r.written.flatMap(c=>plane(c,0));
  assert.deepEqual(int16(Float32Array.from(sent)),expected.slice(0,sent.length));
  assert.ok(sent.length>=expected.length-160);
  await r.close();
});

test('a relay backlog is paced so the WebAudio FIFO cannot overflow',async t=>{
  const r=relay(t);
  await r.send(16000,new Float32Array(160*30).fill(.25));
  assert.ok(r.written.length<=4,`a backlog is not written at once: ${r.written.length}`);
  for (let ms=0;ms<400;ms+=10) await r.advance(10);
  assert.equal(r.written.length,30,'the backlog is delivered, not dropped');
  await r.close();
});

test('a 44.1 kHz microphone relays exactly 16 kHz with contiguous source indices and publishes clean',async t=>{
  const r=relay(t);
  const second=44100,pcm=Float32Array.from({length:3*second},(_,i)=>Math.sin(i/7)*.5);
  const delivered=[];
  for (let first=0;first<pcm.length;first+=441) {
    await r.send(44100,pcm.slice(first,first+441)); await r.advance(10);
    if ((first+441)%second===0) delivered.push(r.written.length*160);
  }
  assert.deepEqual(delivered.slice(1).map((n,i)=>n-delivered[i]),[16000,16000],'each further second relays exactly 16,000 samples');
  const relayed=Float32Array.from(r.written.flatMap(c=>plane(c,0)));
  assert.deepEqual(r.written.flatMap(c=>plane(c,1)),Array.from(tags(0,relayed.length)),'source indices are contiguous');
  assert.deepEqual(int16(relayed),Array.from(new PcmResampler(44100,16000).push(floatToPcm16(pcm)).subarray(0,relayed.length)));
  const c=capture(t,false);
  const rendered=stream([relayed]);
  const release=rendered.frames-2048;
  c.hold(0,release);
  await c.play(rendered);
  const publication=c.effects.find(e=>e.type==='publication');
  assert.ok(publication,`relayed 44.1 kHz capture publishes: ${JSON.stringify(c.effects.filter(e=>e.type==='draft'))}`);
  assert.equal(publication.end,tailEnd(release));
  assert.deepEqual(c.payload,int16(relayed.slice(0,tailEnd(release))));
  await c.close(); await r.close();
});

test('a relay backlog never puts more than 40 ms ahead of real time into the WebAudio FIFO',async t=>{
  const r=relay(t);
  await r.send(16000,new Float32Array(160*30).fill(.25));
  for (let step=0;step<400;step++) {
    assert.ok(r.written.length*10-r.elapsed<=40,
      `${r.written.length} blocks written by ${r.elapsed} ms is ${r.written.length*10-r.elapsed} ms ahead`);
    await r.advance(1);
  }
  assert.equal(r.written.length,30);
  await r.close();
});

test('a relay bounds in-flight samples against rendered progress and paces stale expiry one block at a time', async t => {
  const c = nativeRelay(t);
  const r = c.attach(1);
  const pcm = Float32Array.from({length: 160 * 30}, (_, i) => ((i % 29) - 14) / 32);
  let rendered = 0;
  const renderThrough = async target => {
    const count = target - rendered;
    if (count <= 0) return;
    await r.render(pcm.subarray(rendered, target), tags(rendered, count));
    rendered = target;
  };
  await r.push(16000, pcm, 0);
  assert.equal(r.written.length, 4, 'initial startup respects the 40 ms burst envelope');
  for (let ms = 10; ms <= 60; ms += 10) {
    await c.advance(10);
    await renderThrough(Math.floor(ms / 8) * 128);
  }
  assert.equal(r.written.length, 9, 'steady-state render feedback caps in-flight blocks');
  for (let ms = 61; ms <= 84; ms++) {
    await c.advance(1);
    assert.equal(r.written.length, 9, `fresh backpressure holds at ${ms} ms`);
  }
  await c.advance(1);
  assert.equal(r.written.length, 10, 'stale expiry releases exactly one block instead of bursting');
  await c.advance(1);
  await renderThrough(Math.floor(70 / 8) * 128);
  assert.equal(r.written.length, 10, 'delayed receipt re-arms backpressure while still >= 3 blocks in flight');
  for (let ms = 87; ms <= 95; ms++) {
    await c.advance(1);
    assert.equal(r.written.length, 10, `paced single-block cadence holds at ${ms} ms`);
  }
  await c.advance(1);
  await renderThrough(Math.floor(80 / 8) * 128);
  assert.equal(r.written.length, 11, 'catching up below 3 in-flight blocks wakes the writer immediately');
  for (let step = 0; step < 30; step++) {
    await c.advance(10);
    await renderThrough(Math.min(pcm.length, Math.floor((r.written.length * 160) / 128) * 128));
  }
  assert.equal(r.written.length, 30, 'every queued block is delivered');
  assert.deepEqual(r.written.flatMap(chunk => plane(chunk, 0)), Array.from(pcm));
  assert.deepEqual(r.written.flatMap(chunk => plane(chunk, 1)), Array.from(tags(0, pcm.length)));
  await r.close();
});

test('stopping a backpressured relay cancels its wait slot cleanly', async t => {
  const c = nativeRelay(t);
  const r = c.attach(1);
  const pcm = new Float32Array(160 * 30).fill(0.25);
  let rendered = 0;
  await r.push(16000, pcm, 0);
  for (let ms = 10; ms <= 60; ms += 10) {
    await c.advance(10);
    const target = Math.floor(ms / 8) * 128;
    await r.render(pcm.subarray(rendered, target), tags(rendered, target - rendered));
    rendered = target;
  }
  await c.advance(18);
  assert.equal(r.written.length, 9);
  assert.equal(r.aborted, 0);
  c.send({type: 'detach', source: r.source});
  await settle();
  await settle();
  assert.equal(r.aborted, 1, 'detach wakes the backpressure wait and aborts the relay writer immediately');
  await c.advance(200);
  assert.equal(r.written.length, 9, 'no block is written after detach cancels the backpressure wait');
});

test('a relay block the generator refuses is closed, not leaked',async t=>{
  const r=relay(t,{write() { throw new Error('generator stopped'); }});
  await r.send(16000,new Float32Array(160).fill(.25));
  assert.equal(r.closed.length,1);
  assert.equal(r.closed[0].numberOfFrames,160);
});

test('a release during the first stall waits for its tail instead of settling unrecorded',async t=>{
  const c=capture(t);
  const speech=Float32Array.from({length:3840},(_,i)=>(i+1)/32768);
  const rendered=stream([{stall:256},speech]);
  c.hold(0,100);
  await c.play(rendered);
  assert.ok(!c.effects.some(e=>e.type==='not-recorded'),'stall fill before the first sample is not the end of the source');
  const publication=c.effects.find(e=>e.type==='publication');
  assert.ok(publication,`the turn keeps the audio its tail covers: ${JSON.stringify(c.effects.filter(e=>e.id==='A').map(e=>e.type))}`);
  assert.equal(publication.first,0);
  assert.equal(publication.end,tailEnd(100)-256);
  assert.deepEqual(c.payload,int16(rendered.pcm.slice(256,tailEnd(100))));
  await c.close();
});

function nativeRelay(t, {rejectWrite, gateWrite, counters = false, workerOffsetUs = 0, attachedOffsetUs = 0, clockTimeoutMs, routeCount} = {}) {
  t.mock.timers.enable({apis:['setTimeout']});
  let elapsed = 0;
  t.mock.method(performance, 'now', () => elapsed + Math.max(0, -workerOffsetUs) / 1000);
  const savedAudioData = globalThis.AudioData;
  globalThis.AudioData = class {
    constructor(init) { Object.assign(this, init); }
    close() {}
  };
  t.after(() => { globalThis.AudioData = savedAudioData; });
  const timeOriginUs = performance.timeOrigin * 1000 - workerOffsetUs;
  const effects = [], payload = [], eofRequests = [];
  const core = createCaptureCore({host:workerOffsetUs ? 'worker' : 'test', post(message) {
    if (message.type === 'native-eof') eofRequests.push(message.source);
    if (message.type === 'effect' || message.type === 'effect-start') effects.push(message.effect);
    if (message.type === 'pcm') {
      payload.push(...message.pcm);
      core.receive({type:'pcm-accepted', id:message.id});
    }
  }});
  const send = event => core.receive(event);
  const advance = async ms => {
    elapsed += ms;
    t.mock.timers.tick(ms);
    await settle();
    await settle();
  };

  const attach = source => {
    const frameEpoch = 'f', sourceEpoch = 'source-' + source;
    let raw, input, rendered = 0, discardedFrames = 0, rawFrames = 0, queuedFrames = 0;
    const written = [];
    let aborted = 0;
    const counter = counters ? new MessageChannel() : null;
    if (counter) {
      counter.port1.onmessage = ({data}) => {
        const sample = () => data === "snapshot"
          ? {count:discardedFrames, total:rawFrames + queuedFrames + discardedFrames, live:true}
          : discardedFrames;
        const receipt = sample();
        const reply = () => counter.port1.postMessage(receipt);
        if (routeCount) routeCount(reply, () => counter.port1.postMessage(sample()));
        else reply();
      };
      t.after(() => { counter.port1.close(); counter.port2.close(); });
    }
    send({type:'attach', source, epoch:sourceEpoch, timeKind:'render', nativeFrames:true, sourceMarkers:true,
      frameEpoch, sourceEpoch, frameAnchor:0, rate:16000, tailUs:100000, atUs:timeOriginUs + Math.max(0, workerOffsetUs) + attachedOffsetUs,
      relayTimeOriginUs:timeOriginUs, relayClockTimeoutMs:clockTimeoutMs, relayCounterPort:counter?.port2,
      readable:new ReadableStream({start(controller) { input = controller; }}),
      relayReadable:new ReadableStream({start(controller) { raw = controller; }}),
      relayWritable:new WritableStream({
        write(frame) {
          if (rejectWrite?.(written.length)) throw new Error('generator write rejected');
          written.push(frame);
          return gateWrite?.(written.length, frame);
        },
        abort() {
          aborted++;
        },
      })});
    t.after(() => send({type:'detach', source}));
    const push = async (sampleRate, pcm, timestamp, discards = discardedFrames) => {
      discardedFrames = discards;
      rawFrames++;
      queuedFrames = Math.max(0, queuedFrames - 1);
      raw.enqueue({sampleRate, numberOfChannels:1, numberOfFrames:pcm.length, timestamp,
        copyTo(channel) { channel.set(pcm); }, close() {}});
      await settle();
      await settle();
    };
    const render = async (pcm, markers, withMetadata = true) => {
      const end = rendered + pcm.length;
      for (let first = Math.ceil(rendered / 128) * 128; withMetadata && first < end; first += 128) {
        send({type:'native-block', source, block:{...block(first), sourceEpoch}});
      }
      const planes = [pcm, tags(rendered, pcm.length), markers];
      input.enqueue({sampleRate:16000, numberOfChannels:3, numberOfFrames:pcm.length, timestamp:rendered * 62.5,
        copyTo(channel, {planeIndex}) { channel.set(planes[planeIndex]); }, close() {}});
      rendered = end;
      await settle();
      await settle();
    };
    let played = 0;
    const play = async () => {
      while (played < written.length) {
        const chunk = written[played++];
        await render(plane(chunk, 0), plane(chunk, 1));
      }
    };
    return {source, frameEpoch, sourceEpoch, written, get aborted() { return aborted; }, push, render, play,
      discard(count, queued) { discardedFrames = count; queuedFrames = queued; },
      eof:async (discards = discardedFrames) => { discardedFrames = discards; raw.close(); await settle(); await settle(); },
      close:async () => { input.close(); await settle(); await settle(); }};
  };
  return {send, attach, advance, effects, payload, eofRequests, timeOriginUs};
}

test('native_first_pcm_is_reported_once_per_source_epoch_after_padding', async t => {
  const c = nativeRelay(t);
  const firstPcm = () => c.effects.filter(effect => effect.type === 'native-first-pcm');
  for (const [id, rate] of [[1, 44100], [2, 48000]]) {
    const relay = c.attach(id);
    await relay.render(zeros(256), zeros(256));
    assert.equal(firstPcm().length, id - 1, 'zero markers are padding');
    for (let packet = 0; packet < 4; packet++) {
      await relay.push(rate, zeros(rate / 100), packet * 10000);
      await c.advance(10);
      await relay.play();
    }
    assert.deepEqual(firstPcm().map(({source, sourceEpoch, frameEpoch, producer, inputRate, rate}) =>
      ({source, sourceEpoch, frameEpoch, producer, inputRate, rate})).at(-1), {
      source:id, sourceEpoch:relay.sourceEpoch, frameEpoch:relay.frameEpoch,
      producer:'native-marked', inputRate:rate, rate:16000,
    });
    assert.equal(firstPcm().length, id, 'real marked silence counts once');
    await relay.close();
  }
});

function nativeHold(c, relay, releaseUs, releaseFrame) {
  const atUs = c.timeOriginUs + releaseUs;
  const bracket = (id, frame) => ({...mark(id, frame), sourceEpoch:relay.sourceEpoch});
  c.send({type:'arm', id:'R', mode:'hold', owner:'o', session:'s', pressUs:c.timeOriginUs,
    deliveredUs:c.timeOriginUs, frameMapping:bracket('arm', 0)});
  c.send({type:'promote', id:'R'});
  c.send({type:'policy', id:'R', granted:true});
  c.send({type:'release', id:'R', atUs, frameMapping:bracket('release', releaseFrame)});
  c.send({type:'input-barrier', atUs:atUs + 200000});
}

const rawSignal = length => Float32Array.from({length}, (_, i) =>
  0.4 * Math.sin(i * 0.121) + 0.18 * Math.cos(i * 0.077) + 0.07 * Math.sin(i * 1.29));
const quantize = sample => Math.trunc(Math.max(-1, Math.min(1, sample)) * (sample < 0 ? 32768 : 32767));

// Direct convolution of the entire clip including both edges. This uses no streaming converter,
// phase tables, shared capture quantizer or relay chunk boundaries.
function offlinePcm(input, rate) {
  if (rate === 16000) return Array.from(input, quantize);
  const samples = Array.from(input, quantize);
  const cutoff = 0.9 * 16000 / rate;
  const radius = Math.ceil(16 * rate / 14400);
  return Array.from({length:Math.round(samples.length * 16000 / rate)}, (_, n) => {
    const position = n * rate;
    const center = Math.floor(position / 16000);
    const fraction = (position % 16000) / 16000;
    const taps = [];
    for (let index = center - radius + 1; index <= center + radius; index++) {
      const distance = index - center - fraction;
      const angle = Math.PI * (cutoff * distance);
      const phase = ((distance / radius + 1) / 2) * 2 * Math.PI;
      const window = 0.42 - 0.5 * Math.cos(phase) + 0.08 * Math.cos(2 * phase);
      const weight = cutoff * (angle === 0 ? 1 : Math.sin(angle) / angle) * window;
      taps.push({sample:samples[index] ?? 0, weight});
    }
    const total = taps.reduce((sum, {weight}) => sum + weight, 0);
    const value = taps.reduce((sum, {sample, weight}) => sum + sample * (weight / total), 0);
    return Math.max(-32768, Math.min(32767, Math.round(value)));
  });
}

async function feedPacket(c, relay, rate, pcm, timeUs, discards) {
  await relay.push(rate, pcm, timeUs, discards);
  await c.advance(10);
  await relay.play();
}

const rawOutput = relay => relay.written.flatMap(frame => plane(frame, 0).map(quantize));
const outcome = (c, type) => c.effects.find(effect => effect.type === type && effect.id === 'R');

for (const rate of [44100, 48000]) {
  const packetSize = rate / 100;
  for (const located of [true, false]) {
    test(`raw_queue_drop_drafts_instead_of_splicing ${rate} Hz ${located ? 'located' : 'paced labels'}`, async t => {
      const c = nativeRelay(t, {counters:true});
      const relay = c.attach(1);
      const raw = rawSignal(18 * packetSize);
      nativeHold(c, relay, 80000, 1280);
      for (let packet = 0; packet < 18; packet++) {
        if (packet === 5) continue;
        const timeUs = (packet - Number(!located && packet > 5)) * 10000;
        await feedPacket(c, relay, rate, raw.subarray(packet * packetSize, (packet + 1) * packetSize), timeUs, Number(packet > 5));
      }
      await relay.eof();
      await relay.play();
      await relay.render(zeros(768), zeros(768));
      await relay.close();
      assert.equal(outcome(c, 'publication'), undefined, 'the lost raw packet cannot go out as a complete turn');
      const draft = outcome(c, 'draft');
      assert.equal(draft?.reason, 'producer_drop');
      assert.equal(draft.continuity, 'unconfirmed');
      assert.equal(c.payload.length, 17 * 160, 'the draft retains all delivered PCM through the release tail');
      const before = raw.subarray(0, 5 * packetSize), after = raw.subarray(6 * packetSize);
      const expected = located ? [...offlinePcm(before, rate), ...offlinePcm(after, rate)]
        : offlinePcm(Float32Array.from([...before, ...after]), rate);
      assert.deepEqual(c.payload, expected, located ? 'the two sinc histories end at the physical gap'
        : 'the draft retains all audio in delivery order when the loss location is unknown');
    });
  }

  test(`raw_clock_jitter_preserves_exact_pcm ${rate} Hz`, async t => {
    const c = nativeRelay(t, {counters:true});
    const relay = c.attach(1);
    const raw = rawSignal(25 * packetSize);
    nativeHold(c, relay, 60000, 960);
    // A forward label excursion is followed by the correct cumulative sample time.
    const jitter = new Map([[4, 13000], [5, 5000], [8, -1400], [9, 500], [11, 38000], [12, 15000]]);
    for (let packet = 0; packet < 25; packet++) {
      await feedPacket(c, relay, rate, raw.subarray(packet * packetSize, (packet + 1) * packetSize),
        packet * 10000 + (jitter.get(packet) ?? 0), 0);
    }
    await relay.eof();
    await relay.play();
    await relay.render(zeros(128), zeros(128));
    await relay.close();
    const send = outcome(c, 'publication');
    assert.ok(send, 'jitter with a clean counter still publishes');
    const expected = offlinePcm(raw, rate);
    assert.deepEqual(c.payload, expected.slice(0, tailEnd(960)));
    assert.equal(send.rawCapture?.discardedFrames, 0, 'the clean raw count is recorded');
    assert.equal(rawOutput(relay).length, expected.length);
    assert.deepEqual(rawOutput(relay), expected);
  });

  for (const extra of [0, 37]) {
    test(`relay_eof_flushes_partial_packet ${rate} Hz + ${extra} samples`, async t => {
      const c = nativeRelay(t);
      const relay = c.attach(1);
      const raw = rawSignal(3 * packetSize + extra);
      for (let offset = 0; offset < raw.length; offset += packetSize) {
        await feedPacket(c, relay, rate, raw.subarray(offset, offset + packetSize), offset / packetSize * 10000);
      }
      await relay.eof();
      await c.advance(10);
      const expected = offlinePcm(raw, rate);
      assert.equal(rawOutput(relay).length, expected.length, 'EOF writes every output sample');
      assert.deepEqual(rawOutput(relay), expected);
      assert.deepEqual(relay.written.flatMap(frame => plane(frame, 1)), Array.from(tags(0, expected.length)));
      assert.equal(relay.written.at(-1).numberOfFrames, expected.length % 160 || 160);
    });
  }

  for (const drains of [true, false]) {
    test(`release_waits_for_raw_tail_or_keeps_draft ${rate} Hz ${drains ? 'recovers' : 'ends'}`, async t => {
      const c = nativeRelay(t);
      const relay = c.attach(1);
      const raw = rawSignal(28 * packetSize);
      nativeHold(c, relay, 170000, 256);
      for (let packet = 0; packet < 3; packet++) {
        await feedPacket(c, relay, rate, raw.subarray(packet * packetSize, (packet + 1) * packetSize), packet * 10000);
      }
      await relay.render(zeros(2048), zeros(2048));
      assert.equal(outcome(c, 'publication'), undefined, 'more than 100 ms of padding proves no raw audio');
      if (drains) {
        for (let packet = 3; packet < 28; packet++) {
          await feedPacket(c, relay, rate, raw.subarray(packet * packetSize, (packet + 1) * packetSize), packet * 10000);
        }
      }
      await relay.eof();
      await relay.play();
      await relay.render(zeros(128), zeros(128));
      await relay.close();
      if (drains) {
        const send = outcome(c, 'publication');
        assert.ok(send, 'the caught-up raw tail proves release');
        assert.ok(send.end >= 17 * 160, 'no pre-release PCM is cut short');
        assert.deepEqual(c.payload, offlinePcm(raw, rate).slice(0, send.end));
      } else {
        assert.equal(outcome(c, 'publication'), undefined);
        assert.equal(outcome(c, 'draft')?.disposition, 'unsent-incomplete');
        assert.deepEqual(c.payload, offlinePcm(raw.subarray(0, 3 * packetSize), rate));
      }
    });
  }
}

test('relay_reports_writer_rejection_and_retains_accepted_pcm', async t => {
  const c = nativeRelay(t, {rejectWrite:index => index === 3});
  const relay = c.attach(1);
  const raw = rawSignal(800);
  nativeHold(c, relay, 40000, 512);
  for (let packet = 0; packet < 5; packet++) {
    await feedPacket(c, relay, 16000, raw.subarray(packet * 160, (packet + 1) * 160), packet * 10000);
  }
  await relay.render(zeros(128), zeros(128));
  assert.equal(c.effects.find(effect => effect.type === 'fault')?.reason, 'relay_write_error');
  assert.equal(outcome(c, 'draft')?.reason, 'relay_write_error');
  assert.deepEqual(c.payload, offlinePcm(raw.subarray(0, 640), 16000));
});

for (const [rate, nextRate] of [[16000, 48000], [48000, 44100]]) {
  test(`relay_reports_format_change ${rate} Hz to ${nextRate} Hz`, async t => {
    const c = nativeRelay(t);
    const relay = c.attach(1);
    await feedPacket(c, relay, rate, rawSignal(rate / 100), 0);
    await feedPacket(c, relay, nextRate, rawSignal(nextRate / 100), 10000);
    await relay.close();
    assert.equal(c.effects.find(effect => effect.type === 'fault')?.reason, 'relay_format_changed');
  });
}

for (const knownEof of [true, false]) {
  test(`native_relay_cutoff_accounts_for_the_tail ${knownEof ? 'after raw EOF' : 'before raw EOF'}`, async t => {
    const c = nativeRelay(t);
    const relay = c.attach(1);
    const rate = 48000, raw = rawSignal(3 * 480 + 51);
    nativeHold(c, relay, 170000, 256);
    for (let offset = 0; offset < raw.length; offset += 480) {
      await feedPacket(c, relay, rate, raw.subarray(offset, offset + 480), offset / 480 * 10000);
    }
    const played = relay.written.reduce((total, chunk) => total + chunk.numberOfFrames, 0);
    if (knownEof) await relay.eof();
    // The graph's final render fence arrives without the last accepted relay PCM.
    c.send({type:'native-end', source:relay.source, sourceEpoch:relay.sourceEpoch, frameEpoch:relay.frameEpoch,
      processedThrough:tailEnd(256)});
    await relay.render(zeros(tailEnd(256) - played), zeros(tailEnd(256) - played));
    const tail = c.effects.find(effect => effect.name === 'capture.native_relay_tail');
    assert.equal(tail?.undeliveredSamples, 497 - played);
    assert.equal(tail.unknownRawRemainder, !knownEof);
    assert.equal(outcome(c, 'publication'), undefined);
    assert.equal(outcome(c, 'draft')?.disposition, 'unsent-incomplete');
    assert.deepEqual(c.payload, offlinePcm(raw, rate).slice(0, played));
  });
}

test('native_track_end_drains_the_flushed_pcm_before_finishing_the_render_reader', async t => {
  const c = nativeRelay(t);
  const relay = c.attach(1);
  const raw = rawSignal(3 * 480 + 51);
  nativeHold(c, relay, 170000, 256);
  for (let offset = 0; offset < raw.length; offset += 480) {
    await feedPacket(c, relay, 48000, raw.subarray(offset, offset + 480), offset / 480 * 10000);
  }
  c.send({type:'relay-track-ended', source:relay.source, atUs:c.timeOriginUs + 40000});
  await relay.eof();
  await relay.play();
  await relay.render(zeros(128), zeros(128));
  assert.equal(c.effects.filter(effect => effect.type === 'source-ended').length, 1);
  assert.equal(outcome(c, 'publication'), undefined);
  assert.deepEqual(c.payload, offlinePcm(raw, 48000));
});

for (const rawEof of [true, false]) {
  test(`native_track_end_bounds_a_stalled_drain ${rawEof ? 'at known EOF' : 'with an unread queue'}`, async t => {
    const c = nativeRelay(t);
    const relay = c.attach(1);
    const raw = rawSignal(3 * 480 + 51);
    for (let offset = 0; offset < raw.length; offset += 480) {
      await feedPacket(c, relay, 48000, raw.subarray(offset, offset + 480), offset / 480 * 10000);
    }
    // Two 10 ms relay packets reached the assembler before output stalled.
    c.send({type:'relay-track-ended', source:relay.source, atUs:c.timeOriginUs + 40000});
    nativeHold(c, relay, 40000, 256);
    if (rawEof) await relay.eof();
    await c.advance(1999);
    assert.equal(c.effects.filter(effect => effect.type === 'source-ended').length, 0);
    await c.advance(1);
    assert.equal(c.effects.filter(effect => effect.type === 'source-ended').length, 1);
    const retained = 320;
    const tail = c.effects.find(effect => effect.name === 'capture.native_relay_tail');
    assert.equal(tail?.undeliveredSamples, 497 - retained);
    assert.equal(tail.unknownRawRemainder, !rawEof);
    assert.equal(outcome(c, 'publication'), undefined);
    assert.equal(outcome(c, 'draft')?.disposition, 'unsent-incomplete');
    assert.deepEqual(c.payload, offlinePcm(raw, 48000));
  });
}

test('the native graph asks the relay to drain on a physical track end', async t => {
  const replacements = {
    document:new EventTarget(), window:new EventTarget(),
    MediaStream:class { constructor(tracks) { this.tracks = tracks; } getAudioTracks() { return this.tracks; } },
    AudioWorkletNode:class extends EventTarget { port = new Port(); connect() {} disconnect() {} },
    MediaStreamAudioDestinationNode:class { stream = new MediaStream([new Track()]); },
  };
  const saved = Object.fromEntries(Object.keys(replacements).map(name => [name, globalThis[name]]));
  Object.assign(globalThis, replacements);
  t.after(() => Object.assign(globalThis, saved));
  const worker = Object.assign(new Port(), {terminate() {}});
  const context = Object.assign(new EventTarget(), {state:'running', sampleRate:16000, currentTime:1,
    audioWorklet:{addModule:async () => {}}, destination:{}, close:async () => {},
    createMediaStreamSource:() => ({connect() {}, disconnect() {}})});
  const processors = [];
  const graph = new CaptureGraph({producer:'native-marked', tailMs:100, worker, createContext:() => context,
    createProcessor(track) {
      const processor = {track, readable:{}, discardedFrames:0};
      processors.push(processor);
      return processor;
    },
    createGenerator:() => Object.assign(new Track(), {writable:{}}),
    workletSource:async () => '', requestFrame:() => {}, route:() => ({owner:'o',session:'s'}), admit:() => true,
    publish:() => true, onEffect:() => {}, timers:{start:() => 0, clear() {}}});
  try {
    await graph.renderReady;
    graph.attach(new MediaStream([new Track()]));
    const attached = worker.messages.find(event => event.type === 'attach');
    const raw = processors[0];
    assert.equal(attached.relayTimeOriginUs, performance.timeOrigin * 1000);
    assert.ok(attached.relayCounterPort instanceof MessagePort);
    t.after(() => attached.relayCounterPort.close());
    raw.discardedFrames = 1;
    const count = new Promise(resolve => { attached.relayCounterPort.onmessage = ({data}) => resolve(data); });
    attached.relayCounterPort.postMessage(null);
    assert.equal(await count, 1);
    raw.track.stop();
    raw.track.dispatchEvent(new Event('ended'));
    const drain = worker.messages.find(event => event.type === 'relay-track-ended');
    assert.equal(drain?.source, attached.source);
    assert.ok(!graph.renderNode.port.messages.some(event => event.end === true), 'the renderer stays open for the raw tail');
  } finally {
    graph.close();
  }
});

test('the page reads the discard count, then total frames, then clone liveness', async t => {
  const replacements = {
    document:new EventTarget(), window:new EventTarget(),
    MediaStream:class { constructor(tracks) { this.tracks = tracks; } getAudioTracks() { return this.tracks; } },
    AudioWorkletNode:class extends EventTarget { port = new Port(); connect() {} disconnect() {} },
    MediaStreamAudioDestinationNode:class { stream = new MediaStream([new Track()]); },
  };
  const saved = Object.fromEntries(Object.keys(replacements).map(name => [name, globalThis[name]]));
  Object.assign(globalThis, replacements);
  t.after(() => Object.assign(globalThis, saved));
  const worker = Object.assign(new Port(), {terminate() {}});
  const context = Object.assign(new EventTarget(), {state:'running', sampleRate:16000, currentTime:1,
    audioWorklet:{addModule:async () => {}}, destination:{}, close:async () => {},
    createMediaStreamSource:() => ({connect() {}, disconnect() {}})});
  let raw;
  const graph = new CaptureGraph({producer:'native-marked', tailMs:100, worker, createContext:() => context,
    createProcessor(track) {
      const processor = {track, readable:{}, discardedFrames:0};
      raw ??= processor;
      return processor;
    },
    createGenerator:() => Object.assign(new Track(), {writable:{}}),
    workletSource:async () => '', requestFrame:() => {}, route:() => ({owner:'o',session:'s'}), admit:() => true,
    publish:() => true, onEffect:() => {}, timers:{start:() => 0, clear() {}}});
  try {
    await graph.renderReady;
    graph.attach(new MediaStream([new Track()]));
    const {relayCounterPort} = worker.messages.find(event => event.type === 'attach');
    t.after(() => relayCounterPort.close());
    let total = 6, discarded = 1, readyState = 'live';
    Object.defineProperties(raw, {
      discardedFrames:{get() {
        const count = discarded;
        // The audio thread enqueues a packet and evicts the oldest after this getter samples.
        total++;
        discarded++;
        return count;
      }},
      totalFrames:{get() {
        readyState = 'ended';
        return total;
      }},
    });
    Object.defineProperty(raw.track, 'readyState', {
      get() { return readyState; },
      set(value) { readyState = value; },
    });
    const reply = new Promise(resolve => { relayCounterPort.onmessage = ({data}) => resolve(data); });
    relayCounterPort.postMessage('snapshot');
    assert.deepEqual(await reply, {count:1, total:7, live:false});
  } finally {
    graph.close();
  }
});

test('a located raw discard after proved release trims only the optional tail', async t => {
  const c = nativeRelay(t, {counters:true});
  const relay = c.attach(1);
  const raw = rawSignal(24 * 480);
  nativeHold(c, relay, 80000, 1280);
  for (let packet = 0; packet < 24; packet++) {
    if (packet === 10) continue;
    await feedPacket(c, relay, 48000, raw.subarray(packet * 480, (packet + 1) * 480), packet * 10000, Number(packet > 10));
  }
  await relay.eof();
  await relay.play();
  await relay.render(zeros(128), zeros(128));
  await relay.close();
  const send = outcome(c, 'publication');
  assert.equal(send?.end, 1600, 'the located gap drops only the best-effort tail');
  assert.equal(outcome(c, 'draft'), undefined);
  assert.deepEqual(c.payload, offlinePcm(raw.subarray(0, 10 * 480), 48000));
});

test('a persistent raw timestamp hole beyond one burst is loss without a counter', async t => {
  const c = nativeRelay(t);
  const relay = c.attach(1);
  const raw = rawSignal(20 * 480);
  nativeHold(c, relay, 100000, 1280);
  for (let packet = 0; packet < 20; packet++) {
    if (packet >= 5 && packet < 9) continue;
    await feedPacket(c, relay, 48000, raw.subarray(packet * 480, (packet + 1) * 480), packet * 10000);
  }
  await relay.eof();
  await relay.play();
  await relay.render(zeros(768), zeros(768));
  await relay.close();
  assert.equal(outcome(c, 'publication'), undefined);
  assert.equal(outcome(c, 'draft')?.reason, 'producer_drop');
  assert.deepEqual(c.payload, [...offlinePcm(raw.subarray(0, 5 * 480), 48000),
    ...offlinePcm(raw.subarray(9 * 480), 48000)]);
});

for (const delta of [400000, -400000, 3800, -3800]) {
  test(`raw_clock_reorigin_keeps_queued_page_pcm delta ${delta} us`, async t => {
    const c = nativeRelay(t, {workerOffsetUs:delta});
    const relay = c.attach(1);
    const startUs = Math.max(0, delta);
    const raw = rawSignal(25 * 480);
    nativeHold({...c, timeOriginUs:c.timeOriginUs + startUs}, relay, 80000, 1280);
    await c.advance(60);
    for (let packet = 0; packet < 25; packet++) {
      const stamp = startUs + packet * 10000 - (packet >= 4 ? delta : 0);
      await feedPacket(c, relay, 48000, raw.subarray(packet * 480, (packet + 1) * 480), stamp);
    }
    await relay.eof();
    await relay.play();
    await relay.render(zeros(128), zeros(128));
    await relay.close();
    const send = outcome(c, 'publication');
    assert.ok(send, 'a realm change retains release proof');
    assert.equal(send.rawCapture?.firstTimestampUs, startUs);
    assert.equal(send.rawCapture?.timestampRealm, 'worker');
    assert.equal(send.rawCapture?.realmTransitions, 1);
    assert.equal(send.rawCapture?.lastTimestampUs, startUs + Math.ceil(tailEnd(1280) / 160) * 10000);
    assert.deepEqual(c.payload, offlinePcm(raw, 48000).slice(0, tailEnd(1280)));
  });
}

for (const timestampRealm of ['worker', 'page']) {
  test(`raw_clock_without_reorigin_keeps_its_initial ${timestampRealm} realm`, async t => {
    const delta = 400000;
    const c = nativeRelay(t, {workerOffsetUs:delta});
    const relay = c.attach(1);
    const raw = rawSignal(25 * 480);
    nativeHold({...c, timeOriginUs:c.timeOriginUs + delta}, relay, 80000, 1280);
    for (let packet = 0; packet < 25; packet++) {
      const stamp = packet * 10000 + (timestampRealm === 'page' ? delta : 0);
      await feedPacket(c, relay, 48000, raw.subarray(packet * 480, (packet + 1) * 480), stamp);
    }
    await relay.eof();
    await relay.play();
    await relay.render(zeros(128), zeros(128));
    await relay.close();
    const send = outcome(c, 'publication');
    assert.ok(send, 'the unshifted raw timeline covers release');
    assert.equal(send.rawCapture?.firstTimestampUs, delta);
    assert.equal(send.rawCapture?.timestampRealm, timestampRealm);
    assert.equal(send.rawCapture?.realmTransitions, 0);
    assert.equal(send.rawCapture?.lastTimestampUs, delta + Math.ceil(tailEnd(1280) / 160) * 10000);
    assert.deepEqual(c.payload, offlinePcm(raw, 48000).slice(0, tailEnd(1280)));
  });
}

test('raw_clock_reorigin_still_locates_a_counted_discard_at_the_boundary', async t => {
  const delta = 400000;
  const c = nativeRelay(t, {counters:true, workerOffsetUs:delta});
  const relay = c.attach(1);
  const raw = rawSignal(18 * 480);
  nativeHold({...c, timeOriginUs:c.timeOriginUs + delta}, relay, 80000, 1280);
  await c.advance(60);
  for (let packet = 0; packet < 18; packet++) {
    if (packet === 5) continue;
    const stamp = packet * 10000 + (packet < 5 ? delta : 0);
    await feedPacket(c, relay, 48000, raw.subarray(packet * 480, (packet + 1) * 480), stamp, Number(packet > 5));
  }
  await relay.eof();
  await relay.play();
  await relay.render(zeros(768), zeros(768));
  await relay.close();
  assert.equal(outcome(c, 'publication'), undefined);
  assert.equal(outcome(c, 'draft')?.reason, 'producer_drop');
  assert.deepEqual(c.payload, [...offlinePcm(raw.subarray(0, 5 * 480), 48000),
    ...offlinePcm(raw.subarray(6 * 480), 48000)]);
});

test('raw_clock_unclassified_step_keeps_the_span_unproved', async t => {
  const delta = 400000;
  const c = nativeRelay(t, {workerOffsetUs:delta});
  const relay = c.attach(1);
  const raw = rawSignal(40 * 480);
  nativeHold({...c, timeOriginUs:c.timeOriginUs + delta}, relay, 170000, 2720);
  for (let packet = 0; packet < 40; packet++) {
    const stamp = delta + packet * 10000 - (packet < 5 ? 0 : 70000);
    await feedPacket(c, relay, 48000, raw.subarray(packet * 480, (packet + 1) * 480), stamp);
  }
  await relay.eof();
  await relay.play();
  await relay.render(zeros(128), zeros(128));
  await relay.close();
  assert.equal(outcome(c, 'publication'), undefined);
  assert.equal(outcome(c, 'draft')?.disposition, 'unsent-incomplete');
  assert.deepEqual(c.payload, offlinePcm(raw, 48000));
});

for (const speech of [true, false]) {
  test(`hide_fences_a_track_end_drain_with_an_unknown_raw_remainder ${speech ? 'speech' : 'digital silence'}`, async t => {
    const c = nativeRelay(t);
    const relay = c.attach(1);
    const raw = speech ? rawSignal(4 * 480) : zeros(4 * 480);
    nativeHold(c, relay, 20000, 256);
    for (let packet = 0; packet < 4; packet++) {
      await feedPacket(c, relay, 48000, raw.subarray(packet * 480, (packet + 1) * 480), packet * 10000);
    }
    c.send({type:'relay-track-ended', source:relay.source, atUs:c.timeOriginUs + 40000});
    const played = relay.written.reduce((total, chunk) => total + chunk.numberOfFrames, 0);
    const fence = tailEnd(256);
    c.send({type:'native-end', source:relay.source, sourceEpoch:relay.sourceEpoch,
      frameEpoch:relay.frameEpoch, processedThrough:fence});
    await relay.render(zeros(fence - played), zeros(fence - played));
    assert.equal(outcome(c, 'publication'), undefined);
    assert.equal(c.effects.find(effect => effect.name === 'capture.native_relay_tail')?.unknownRawRemainder, true);
    if (speech) {
      assert.equal(outcome(c, 'draft')?.disposition, 'unsent-incomplete');
      assert.deepEqual(c.payload, offlinePcm(raw, 48000).slice(0, played));
    } else assert.equal(outcome(c, 'not-recorded')?.reason, 'unproved_capture');
  });
}

test('raw_counter_replies_do_not_block_pcm_but_are_required_for_publication', async t => {
  const Channel = globalThis.MessageChannel;
  const held = [];
  globalThis.MessageChannel = class {
    constructor() {
      const channel = new Channel();
      const post = channel.port1.postMessage.bind(channel.port1);
      t.mock.method(channel.port1, 'postMessage', data => held.push(() => post(data)));
      return channel;
    }
  };
  t.after(() => { globalThis.MessageChannel = Channel; });
  const c = nativeRelay(t, {counters:true});
  const relay = c.attach(1);
  const raw = rawSignal(25 * 480);
  nativeHold(c, relay, 80000, 1280);
  for (let packet = 0; packet < 25; packet++) {
    await feedPacket(c, relay, 48000, raw.subarray(packet * 480, (packet + 1) * 480), packet * 10000);
  }
  assert.ok(rawOutput(relay).length >= tailEnd(1280), 'raw PCM advances while the page is stalled');
  assert.equal(outcome(c, 'publication'), undefined, 'an unanswered counter is not a clean receipt');
  c.send({type:'deadline', id:'R', atUs:c.timeOriginUs + 11000000});
  assert.equal(outcome(c, 'draft')?.reason, 'native_counter_pending');
  const retained = c.payload.length;
  assert.ok(retained >= tailEnd(1280), 'the draft retains the PCM already delivered');
  assert.deepEqual(c.payload, offlinePcm(raw, 48000).slice(0, retained));
});

test('raw_eof_queries_final_discards_without_delaying_the_known_pcm', async t => {
  const c = nativeRelay(t, {counters:true});
  const relay = c.attach(1);
  const raw = rawSignal(4 * 480 + 51);
  nativeHold(c, relay, 30000, 512);
  for (let offset = 0; offset < raw.length; offset += 480) {
    await feedPacket(c, relay, 48000, raw.subarray(offset, offset + 480), offset / 480 * 10000);
  }
  await relay.eof(1);
  await relay.play();
  await relay.render(zeros(tailEnd(512) - rawOutput(relay).length), zeros(tailEnd(512) - rawOutput(relay).length));
  await relay.close();
  assert.equal(outcome(c, 'publication'), undefined);
  assert.equal(outcome(c, 'draft')?.disposition, 'unsent-incomplete');
  assert.deepEqual(c.payload, offlinePcm(raw, 48000));
  const tail = c.effects.find(effect => effect.name === 'capture.native_relay_tail');
  assert.equal(tail?.undeliveredSamples, 0);
  assert.equal(tail?.unknownRawRemainder, true);
  assert.equal(tail?.rawDiscardedFrames, 1);
});

function automaticRawTurn() {
  const ledger = new TurnLedger();
  const accept = event => ledger.accept({source:1, ...event});
  const pcm = Int16Array.from({length:1600}, (_, index) => index + 1);
  accept({type:'attach', epoch:'e', frameEpoch:'f', sourceEpoch:'s', nativeFrames:true,
    timeKind:'render', rate:16000, atUs:0, tailUs:100000, relayTimeOriginUs:0, rawCounterRequired:true});
  accept({type:'arm', id:'auto', mode:'auto', owner:'o', session:'s', pressUs:20000, deliveredUs:20000, pressSample:320});
  accept({type:'promote', id:'auto'});
  accept({type:'policy', id:'auto', granted:true});
  accept({type:'native-raw-span', first:0, end:1600, timestampUs:0, clockEndUs:100000, rate:16000, losses:[]});
  accept({type:'read', rate:16000, pcm, frameEpoch:'f', sourceEpoch:'s',
    frameBlocks:[{firstFrame:0, length:pcm.length, present:true, relayFirst:0, rawFirstFrame:0}]});
  return {accept, pcm};
}

test('a native detector cut waits for the raw count without moving its sample end', () => {
  const {accept, pcm} = automaticRawTurn();
  const release = accept({type:'release', id:'auto', releaseSample:1280, atUs:80000});
  assert.equal(release.find(effect => effect.type === 'publication'), undefined);
  const clean = accept({type:'native-raw-counter', through:1280, discardedFrames:0, losses:[]});
  const publication = clean.find(effect => effect.type === 'publication');
  assert.deepEqual(publication?.pcm, pcm.slice(0, 1280));
});

test('a native checkpoint without the raw count cannot be marked safe', () => {
  const {accept} = automaticRawTurn();
  const effects = accept({type:'checkpoint', id:'auto', atUs:100000});
  assert.equal(effects.find(effect => effect.type === 'checkpoint')?.retryProved, false);
});

test('a late clean counter receipt clears a caught-up timestamp excursion', async t => {
  const Channel = globalThis.MessageChannel;
  const held = [];
  let paused = true;
  globalThis.MessageChannel = class {
    constructor() {
      const channel = new Channel();
      const post = channel.port1.postMessage.bind(channel.port1);
      t.mock.method(channel.port1, 'postMessage', data => {
        if (paused) held.push(() => post(data));
        else post(data);
      });
      return channel;
    }
  };
  t.after(() => { globalThis.MessageChannel = Channel; });
  const c = nativeRelay(t, {counters:true});
  const relay = c.attach(1);
  const raw = rawSignal(25 * 480);
  nativeHold(c, relay, 80000, 1280);
  for (let packet = 0; packet < 25; packet++) {
    if (packet === 8) {
      paused = false;
      for (const flush of held.splice(0)) flush();
      await settle();
    }
    const timeUs = packet * 10000 + (packet === 4 ? 10000 : 0);
    await feedPacket(c, relay, 48000, raw.subarray(packet * 480, (packet + 1) * 480), timeUs);
  }
  await relay.eof();
  await relay.play();
  await relay.render(zeros(128), zeros(128));
  await relay.close();
  const send = outcome(c, 'publication');
  assert.ok(send, 'the counter eventually confirms that the transient jump was harmless');
  assert.deepEqual(c.payload, offlinePcm(raw, 48000).slice(0, tailEnd(1280)));
});

test('an ended native relay does not wait for a missing final counter reply', async t => {
  const Channel = globalThis.MessageChannel;
  let paused = false;
  globalThis.MessageChannel = class {
    constructor() {
      const channel = new Channel();
      const post = channel.port1.postMessage.bind(channel.port1);
      t.mock.method(channel.port1, 'postMessage', data => { if (!paused) post(data); });
      return channel;
    }
  };
  t.after(() => { globalThis.MessageChannel = Channel; });
  const c = nativeRelay(t, {counters:true});
  const relay = c.attach(1);
  const raw = rawSignal(4 * 480);
  nativeHold(c, relay, 170000, 256);
  for (let packet = 0; packet < 4; packet++) {
    await feedPacket(c, relay, 48000, raw.subarray(packet * 480, (packet + 1) * 480), packet * 10000);
  }
  paused = true;
  c.send({type:'relay-track-ended', source:relay.source, atUs:c.timeOriginUs + 40000});
  await relay.eof();
  await relay.play();
  await relay.render(zeros(128), zeros(128));
  await c.advance(1999);
  assert.equal(c.effects.filter(effect => effect.type === 'source-ended').length, 0);
  await c.advance(1);
  assert.equal(c.effects.filter(effect => effect.type === 'source-ended').length, 1);
  assert.equal(outcome(c, 'draft')?.disposition, 'unsent-incomplete');
  assert.deepEqual(c.payload, offlinePcm(raw, 48000));
  const tail = c.effects.find(effect => effect.name === 'capture.native_relay_tail');
  assert.equal(tail?.undeliveredSamples, 0);
  assert.equal(tail?.unknownRawRemainder, true);
});

for (const progress of ['padding', 'marked silence', 'raw silence']) {
  test(`live manual release counts ${progress} correctly during the idle drain`, async t => {
    const c = nativeRelay(t);
    const relay = c.attach(1);
    const raw = rawSignal(16 * 160);
    for (let offset = 0; offset < raw.length; offset += 160) {
      await feedPacket(c, relay, 16000, raw.subarray(offset, offset + 160), offset * 62.5);
    }
    nativeHold(c, relay, 160000, raw.length);
    if (progress === 'marked silence') await relay.push(16000, zeros(160), 160000);
    await c.advance(1000);
    if (progress === 'marked silence') await relay.play();
    if (progress === 'raw silence') await relay.push(16000, zeros(160), 160000);
    await relay.render(zeros(128), zeros(128));
    await c.advance(999);
    await relay.render(zeros(128), zeros(128));
    assert.equal(outcome(c, 'draft'), undefined);
    await c.advance(1);
    if (progress !== 'padding') {
      assert.equal(outcome(c, 'draft'), undefined, 'real microphone silence extends the drain');
      await c.advance(1000);
    }
    assert.equal(outcome(c, 'draft')?.disposition, 'unsent-incomplete', 'padding alone cannot defer the retained upload');
    assert.equal(outcome(c, 'publication'), undefined);
    assert.deepEqual(c.payload.slice(0, raw.length), offlinePcm(raw, 16000));
    assert.ok(c.payload.slice(raw.length).every(sample => sample === 0));
    assert.equal(c.payload.length, raw.length + (progress === 'padding' ? 0 : 160));
    await relay.close();
  });
}

for (const progresses of [true, false]) {
  test(`ended_native_relay_idle_is_based_on_raw_or_marked_pcm ${progresses ? 'progresses to the hard cap' : 'padding only'}`, async t => {
    const c = nativeRelay(t);
    const relay = c.attach(1);
    const raw = rawSignal(16 * 480);
    const relayEnded = () => c.effects.filter(effect => effect.type === 'source-ended').length;
    for (let packet = 0; packet < 4; packet++) {
      await feedPacket(c, relay, 48000, raw.subarray(packet * 480, (packet + 1) * 480), packet * 10000);
    }
    await relay.render(zeros(128), zeros(128));
    c.send({type:'relay-track-ended', source:relay.source, atUs:c.timeOriginUs + 40000});
    if (progresses) {
      for (let packet = 4; packet < 15; packet++) {
        await c.advance(packet === 14 ? 899 : 990);
        assert.equal(relayEnded(), 0, 'the preceding PCM keeps the drain live between packets');
        await feedPacket(c, relay, 48000, raw.subarray(packet * 480, (packet + 1) * 480), packet * 10000);
        assert.equal(relayEnded(), 0, 'PCM progress keeps the drain live before the hard cap');
      }
      await c.advance(90);
    } else {
      await c.advance(1000);
      await relay.render(zeros(128), zeros(128));
      await c.advance(999);
      await relay.render(zeros(128), zeros(128));
      assert.equal(relayEnded(), 0);
    }
    await c.advance(1);
    assert.equal(relayEnded(), 1, progresses ? 'the hard cap ends a progressing relay' : 'padding cannot extend an idle drain');
  });
}

for (const [name, delta, residual, discard, expectWorker, expectDraft] of [
  ['causal re-origin tolerates 15 ms cadence jitter', 280000, 15000, false, true, false],
  ['causal re-origin still drafts a counted loss', 280000, 15000, true, true, true],
  ['causal re-origin rejects a 23 ms residual', 280000, 23000, false, false, true],
  ['plausible page and worker labels still require an exact re-origin', 3800, 2500, false, false, false],
]) {
  test(name, async t => {
    const c = nativeRelay(t, {workerOffsetUs:delta, counters:discard});
    const relay = c.attach(1);
    const raw = rawSignal(27 * 160);
    nativeHold({...c, timeOriginUs:c.timeOriginUs + delta}, relay, 100000, 1600);
    for (let packet = 0; packet < 27; packet++) {
      if (packet === 7 && discard) continue;
      const workerTime = packet >= (discard ? 8 : 7);
      if (packet === (discard ? 8 : 7)) await c.advance(35);
      const stamp = delta + packet * 10000 - (workerTime ? delta : 0)
        + (packet === (discard ? 8 : 7) ? residual : 0);
      await feedPacket(c, relay, 16000, raw.subarray(packet * 160, (packet + 1) * 160), stamp,
        Number(discard && workerTime));
    }
    await relay.eof();
    await relay.play();
    await relay.render(zeros(128), zeros(128));
    await relay.close();
    const send = outcome(c, 'publication');
    if (expectDraft) {
      assert.equal(send, undefined);
      const draft = outcome(c, 'draft');
      assert.equal(draft?.disposition, 'unsent-incomplete');
      if (discard) assert.equal(draft.reason, 'producer_drop', 'clock normalization cannot conceal a counted drop');
      return;
    }
    assert.ok(send, 'the raw source still proves the release');
    assert.equal(send.rawCapture?.timestampRealm, expectWorker ? 'worker' : 'page');
    assert.equal(send.rawCapture?.realmTransitions, Number(expectWorker));
    assert.deepEqual(c.payload, offlinePcm(raw, 16000).slice(0, tailEnd(1600)));
  });
}


function relayWithParkedCounts(t, route) {
  const Channel = globalThis.MessageChannel;
  globalThis.MessageChannel = class {
    constructor() {
      const channel = new Channel();
      const post = channel.port1.postMessage.bind(channel.port1);
      t.mock.method(channel.port1, 'postMessage', data => route(() => post(data)));
      return channel;
    }
  };
  t.after(() => { globalThis.MessageChannel = Channel; });
  return nativeRelay(t, {counters:true});
}

async function finishReviewedRelay(relay) {
  await relay.eof();
  await relay.play();
  await relay.render(zeros(768), zeros(768));
  await relay.close();
}

test('an ambiguous count cannot be explained away by a different post-release label hole', async t => {
  let pause = false;
  const parked = [];
  const c = relayWithParkedCounts(t, reply => { if (pause) parked.push(reply); else reply(); });
  const relay = c.attach(1);
  const raw = rawSignal(26 * 160);
  nativeHold(c, relay, 80000, 1280);
  for (let i = 0; i < 26; i++) {
    if (i === 4) pause = true;
    if (i === 5) continue;
    const timestamp = (i - Number(i > 5 && i < 13)) * 10000;
    await feedPacket(c, relay, 16000, raw.subarray(i*160,(i+1)*160), timestamp, Number(i > 5));
    if (i === 13) {
      pause = false;
      for (const reply of parked.splice(0)) reply();
      for (let n = 0; n < 6; n++) await settle();
    }
  }
  await finishReviewedRelay(relay);
  assert.equal(outcome(c, 'publication'), undefined);
  assert.ok(outcome(c, 'draft'));
});

test('EOF discard reply fences publication when it precedes first proof', async t => {
  let pause = false;
  const parked = [];
  const c = relayWithParkedCounts(t, reply => { if (pause) parked.push(reply); else reply(); });
  const relay = c.attach(1);
  const raw = rawSignal(24*160);
  nativeHold(c, relay, 60000, 960);
  for (let i = 0; i < 24; i++) {
    await relay.push(16000, raw.subarray(i*160,(i+1)*160), i*10000);
    await c.advance(10);
  }
  pause = true;
  await relay.eof(1);
  for (let n = 0; n < 6; n++) await settle();
  await relay.play();
  const before = outcome(c, 'publication');
  const proposal = outcome(c, 'publication');
  if (proposal) c.send({type:'published', id:'R', revision:proposal.revision});
  pause = false;
  for (const reply of parked.splice(0)) reply();
  for (let n = 0; n < 6; n++) await settle();
  await relay.render(zeros(768), zeros(768));
  await relay.close();
  assert.equal(before, undefined);
  assert.equal(outcome(c, 'publication'), undefined);
  assert.equal(outcome(c, 'draft')?.disposition, 'unsent-incomplete');
  assert.deepEqual(c.payload, offlinePcm(raw, 16000));
  const tail = c.effects.find(effect => effect.name === 'capture.native_relay_tail');
  assert.equal(tail?.unknownRawRemainder, true);
  assert.equal(tail?.rawDiscardedFrames, 1);
});

test('a native detector waits for the final count after raw EOF', () => {
  const {accept, pcm} = automaticRawTurn();
  accept({type:'native-raw-counter', through:1600, discardedFrames:0, losses:[]});
  accept({type:'native-raw-eof'});
  const release = accept({type:'release', id:'auto', releaseSample:1280, atUs:80000});
  assert.equal(release.find(effect => effect.type === 'publication'), undefined);
  const final = accept({type:'native-raw-counter', through:1600, discardedFrames:0, losses:[], final:true});
  assert.deepEqual(final.find(effect => effect.type === 'publication')?.pcm, pcm.slice(0, 1280));
});

test('a native checkpoint after raw EOF cannot claim safe retry before the final count', () => {
  const {accept} = automaticRawTurn();
  accept({type:'native-raw-counter', through:1600, discardedFrames:0, losses:[]});
  accept({type:'native-raw-eof'});
  const effects = accept({type:'checkpoint', id:'auto', atUs:100000});
  assert.equal(effects.find(effect => effect.type === 'checkpoint')?.retryProved, false);
});

for (const rate of [16000, 44100, 48000]) {
  for (const delay of [350, 2000]) {
    for (const offset of [10, 15]) {
      test('intact ' + rate + ' Hz PCM with ' + offset + ' ms sustained label drift and ' + delay + ' ms page stall', async t => {
        let pause = delay > 0;
        const parked = [];
        const c = relayWithParkedCounts(t, reply => { if (pause) parked.push(reply); else reply(); });
        const relay = c.attach(1);
        const packetSamples = rate / 100;
        const raw = rawSignal(30 * packetSamples);
        nativeHold(c, relay, 100000, 1600);
        for (let i = 0; i < 30; i++) {
          const stamp = i*10000 + (i>=7 ? offset*1000 : 0);
          await feedPacket(c, relay, rate, raw.subarray(i * packetSamples, (i + 1) * packetSamples), stamp);
        }
        if (pause) {
          await c.advance(delay - 300);
          pause = false;
          for (const reply of parked.splice(0)) reply();
          for (let n = 0; n < 6; n++) await settle();
        }
        await finishReviewedRelay(relay);
        const expected = offlinePcm(raw,rate).slice(0,tailEnd(1600));
        assert.deepEqual(c.payload, expected);
        assert.ok(outcome(c,'publication'));
      });
    }
  }
}

test('a page candidate in the future does not qualify for the relaxed handoff', async t => {
  const delta = -280000;
  const c = nativeRelay(t, {workerOffsetUs:delta});
  const relay = c.attach(1);
  const raw = rawSignal(27*160);
  nativeHold(c, relay, 100000, 1600);
  for (let i = 0; i < 27; i++) {
    if (i === 7) await c.advance(35);
    const stamp = i*10000 + (i>=7 ? -delta : 0) + (i===7 ? 15000 : 0);
    await feedPacket(c, relay, 16000, raw.subarray(i*160,(i+1)*160), stamp);
  }
  await finishReviewedRelay(relay);
  assert.equal(outcome(c, 'publication')?.rawCapture?.realmTransitions ?? 0, 0);
});

test('a clean reply for the last staged packet must wake the drain without another raw packet', async t => {
  const c = nativeRelay(t, {counters:true});
  const relay = c.attach(1);
  const raw = rawSignal(5*160);
  nativeHold(c,relay,45000,640);
  for (let i = 0; i < 5; i++) {
    await feedPacket(c, relay,16000,raw.subarray(i*160,(i+1)*160),i*10000 + (i===4 ? 10000 : 0));
  }
  for (let n = 0; n < 6; n++) await settle();
  const afterCounter = rawOutput(relay).length;
  await relay.render(zeros(2560),zeros(2560));
  const before = {publication:outcome(c,'publication')?.end, draft:outcome(c,'draft')?.reason};
  await relay.close();
  assert.equal(afterCounter, 800);
  assert.ok(before.publication);
});


test('a later clean receipt drains every staged packet it covers in order', async t => {
  const parked = [];
  let pause = false;
  const c = relayWithParkedCounts(t, reply => { if (pause) parked.push(reply); else reply(); });
  const relay = c.attach(1);
  const raw = rawSignal(6 * 160);
  for (let i = 0; i < 6; i++) {
    if (i === 3) pause = true;
    const timestamp = i * 10000 + (i >= 4 ? 10000 : 0);
    await feedPacket(c, relay, 16000, raw.subarray(i * 160, (i + 1) * 160), timestamp);
  }
  pause = false;
  for (const reply of parked.splice(0)) reply();
  for (let n = 0; n < 6; n++) await settle();
  assert.deepEqual(rawOutput(relay), offlinePcm(raw, 16000));
  await relay.close();
});

for (const {hold, first, at, end} of [
  {hold:3, first:14368, at:453120, end:561696},
  {hold:4, first:13760, at:73440, end:559680},
]) {
  test(`starved native hold ${hold} reports a missing relay packet at its packed splice`, () => {
    const ledger = new TurnLedger();
    const accept = event => ledger.accept({source:1, id:'R', ...event});
    const duration = frame => frame * 62.5;
    const release = end - 1600;
    accept({type:'attach', epoch:'e', frameEpoch:'f', sourceEpoch:'s', nativeFrames:true,
      timeKind:'render', rate:16000, atUs:0, tailUs:100000});
    accept({type:'arm', mode:'hold', owner:'o', session:'s', pressUs:duration(first),
      deliveredUs:duration(first), frameMapping:mark('arm', first)});
    accept({type:'promote'});
    accept({type:'policy', granted:true});
    accept({type:'release', atUs:duration(release-1), frameMapping:mark('release', release-1)});
    accept({type:'input-barrier', atUs:duration(end) + 200000});
    const pcm = Int16Array.from({length:end}, (_, index) =>
      -5000 - 22000 * ((index + (index >= at ? 160 : 0)) % 16000) / 16000);
    const run = (from, until, sourceGap = 0) => ({...block(from), length:until-from,
      relayFirst:from + (from >= at ? 160 : 0), ...(sourceGap ? {sourceGap} : {})});
    const effects = accept({type:'read', rate:16000, pcm, frameEpoch:'f', sourceEpoch:'s',
      frameBlocks:[run(0, at), run(at, release-128, 160), run(release-128, release), run(release, end)]});
    assert.equal(effects.some(effect => effect.type === 'publication'), false);
    const draft = effects.find(effect => effect.type === 'draft');
    assert.equal(draft?.reason, 'producer_drop');
    assert.deepEqual(draft.pcm, pcm.slice(first));
    assert.deepEqual(draft.missingPcm, [{first:at-first, end:at-first, undeliveredSamples:160}]);
  });
}

const packedRetryPcm = Int16Array.of(-51, -42, 0, 0, 31, 24);
const relayOmission = {first:2, end:2, undeliveredSamples:160};
const fill = {first:2, end:4};
for (const {name, gaps, expected} of [
  {name:'packed omission', gaps:[relayOmission], expected:packedRetryPcm},
  {name:'placeholder range', gaps:[fill], expected:Int16Array.of(-51, -42, 31, 24)},
  {name:'packed omission and placeholder range', gaps:[relayOmission, fill], expected:Int16Array.of(-51, -42, 31, 24)},
  {name:'negative omission', gaps:[{...relayOmission, undeliveredSamples:-1}], expected:null},
  {name:'fractional omission', gaps:[{...relayOmission, undeliveredSamples:1.5}], expected:null},
  {name:'nonempty omission', gaps:[{...relayOmission, end:4}], expected:null},
]) {
  test(`native draft retry handles a ${name}`, async t => {
    const {RecoveryStore} = await import(new URL('recovery-store.js', root));
    const store = new RecoveryStore({open() { throw new Error('storage unavailable'); }, newId:()=>'retry'});
    t.after(() => store.close());
    await store.ready;
    store.retain({type:'draft', id:'R', owner:'o', session:'s', granted:true, memoryOnly:true,
      disposition:'unsent-incomplete', continuity:'unconfirmed', missingPcm:gaps, pcm:packedRetryPcm, rate:16000});
    const intent = await store.prepareRetry('R');
    if (expected === null) assert.equal(intent, null);
    else assert.deepEqual(intent?.pcm, expected);
  });
}

for (const observed of [true, false]) {
  test('a count sampled after a staged candidate cannot be assigned to that earlier step (' +
      (observed ? 'later packet observed' : 'later packet unread') + ')', async t => {
    let pausePage = false;
    const queued = [];
    const c = nativeRelay(t, {counters:true, routeCount(reply, sampleOnPage) {
      if (pausePage) queued.push(sampleOnPage); else reply();
    }});
    const relay = c.attach(1);
    const raw = rawSignal(34 * 160);
    for (let i = 0; i < 4; i++) {
      await feedPacket(c, relay, 16000, raw.subarray(i * 160, (i + 1) * 160), i * 10000);
    }
    // A temporary 10 ms advance is staged at sample 640 while the page cannot sample the count.
    pausePage = true;
    await feedPacket(c, relay, 16000, raw.subarray(4 * 160, 5 * 160), 50000);
    assert.equal(queued.length, 1);

    const pressFrame = 768, pressUs = 62000, releaseFrame = 2560, releaseUs = 160000;
    const mapping = (name, frame) => ({epoch:relay.frameEpoch, sourceEpoch:relay.sourceEpoch,
      markId:name, frameLow:frame, frameHigh:frame, lowerKnown:true, mappingValid:true});
    c.send({type:'arm', id:'R', mode:'hold', owner:'o', session:'s', pressUs:c.timeOriginUs + pressUs,
      deliveredUs:c.timeOriginUs + pressUs, frameMapping:mapping('arm', pressFrame)});
    c.send({type:'promote', id:'R'});
    c.send({type:'policy', id:'R', granted:true});
    c.send({type:'release', id:'R', atUs:c.timeOriginUs + releaseUs, frameMapping:mapping('release', releaseFrame)});
    c.send({type:'input-barrier', atUs:c.timeOriginUs + releaseUs + 200000});

    // Packet 5 is lost after that candidate. Packet 6's paced label hides the hole.
    relay.discard(1, 1);
    if (observed) await feedPacket(c, relay, 16000, raw.subarray(6 * 160, 7 * 160), 60000, 1);
    pausePage = false;
    queued.shift()();
    for (let tick = 0; tick < 8; tick++) await settle();
    if (!observed) await feedPacket(c, relay, 16000, raw.subarray(6 * 160, 7 * 160), 60000, 1);
    for (let i = 7; i < 34; i++) {
      await feedPacket(c, relay, 16000, raw.subarray(i * 160, (i + 1) * 160), i * 10000, 1);
    }
    const proposed = outcome(c, 'publication');
    if (proposed) c.send({type:'published', id:'R', revision:proposed.revision});
    await relay.eof();
    await relay.play();
    await relay.render(zeros(768), zeros(768));
    await relay.close();
    const publication = outcome(c, 'publication');
    const draft = outcome(c, 'draft');
    const kept = publication ?? draft;
    const splice = 800 - kept?.first;
    const intact = offlinePcm(raw, 16000);
    assert.equal(c.payload[splice - 1], intact[799]);
    assert.equal(c.payload[splice], intact[960]);
    assert.ok(kept, 'terminal evidence');
    assert.equal(!!publication, false, 'the turn contains part of the interval with a counted loss');
    assert.equal(draft?.reason, 'producer_drop');
  });
}

test('a count sampled ahead of the worker frontier fences a later paced splice', async t => {
  let pausePage = false;
  const queued = [];
  const c = nativeRelay(t, {counters:true, routeCount(reply, sampleOnPage) {
    if (pausePage) queued.push(sampleOnPage); else reply();
  }});
  const relay = c.attach(1);
  const raw = rawSignal(36 * 160);
  for (let i = 0; i < 5; i++) {
    if (i === 4) pausePage = true;
    await feedPacket(c, relay, 16000, raw.subarray(i * 160, (i + 1) * 160), i * 10000);
  }
  assert.equal(queued.length, 1);
  const mapping = (name, frame) => ({epoch:relay.frameEpoch, sourceEpoch:relay.sourceEpoch,
    markId:name, frameLow:frame, frameHigh:frame, lowerKnown:true, mappingValid:true});
  const pressUs = 56000;
  c.send({type:'arm', id:'R', mode:'hold', owner:'o', session:'s', pressUs:c.timeOriginUs + pressUs,
    deliveredUs:c.timeOriginUs + pressUs, frameMapping:mapping('arm', 896)});
  c.send({type:'promote', id:'R'});
  c.send({type:'policy', id:'R', granted:true});

  // The page sees the loss of packet 6 while the worker has only read packets 0 through 4.
  relay.discard(1, 2);
  pausePage = false;
  queued.shift()();
  for (let tick = 0; tick < 8; tick++) await settle();
  for (let i = 5; i < 36; i++) {
    if (i === 6) continue;
    await feedPacket(c, relay, 16000, raw.subarray(i * 160, (i + 1) * 160),
      (i - Number(i > 6)) * 10000, 1);
    if (i === 16) {
      const releaseUs = 160000;
      c.send({type:'release', id:'R', atUs:c.timeOriginUs + releaseUs, frameMapping:mapping('release', 2560)});
      c.send({type:'input-barrier', atUs:c.timeOriginUs + releaseUs + 200000});
    }
  }
  const proposed = outcome(c, 'publication');
  if (proposed) c.send({type:'published', id:'R', revision:proposed.revision});
  await relay.eof();
  await relay.play();
  await relay.render(zeros(768), zeros(768));
  await relay.close();
  const publication = outcome(c, 'publication');
  const draft = outcome(c, 'draft');
  const kept = publication ?? draft;
  const splice = 960 - kept?.first;
  const intact = offlinePcm(raw, 16000);
  assert.ok(kept, 'terminal evidence');
  assert.equal(c.payload[splice - 1], intact[959]);
  assert.equal(c.payload[splice], intact[1120]);
  assert.equal(!!publication, false, 'the announced count can belong to the paced splice after the worker frontier');
  assert.equal(draft?.reason, 'producer_drop');
});

for (const mode of ['absent total', 'regressing total', 'ended clone']) {
  test(`a rise with ${mode} cannot locate a discard after release`, async t => {
    const Channel = globalThis.MessageChannel;
    globalThis.MessageChannel = class {
      constructor() {
        const channel = new Channel();
        const post = channel.port1.postMessage.bind(channel.port1);
        t.mock.method(channel.port1, 'postMessage', data => {
          if (data && typeof data === 'object') {
            if (mode === 'absent total') data = {...data, total:undefined};
            if (mode === 'ended clone' && data.count > 0) data = {...data, live:false};
            if (mode === 'regressing total' && data.count === 0) data = {...data, total:data.total + 100};
          }
          post(data);
        });
        return channel;
      }
    };
    t.after(() => { globalThis.MessageChannel = Channel; });
    const c = nativeRelay(t, {counters:true});
    const relay = c.attach(1);
    const raw = rawSignal(24 * 480);
    nativeHold(c, relay, 80000, 1280);
    for (let packet = 0; packet < 24; packet++) {
      if (packet === 10) continue;
      await feedPacket(c, relay, 48000, raw.subarray(packet * 480, (packet + 1) * 480), packet * 10000, Number(packet > 10));
    }
    await finishReviewedRelay(relay);
    const delivered = Float32Array.from([...raw.subarray(0, 10 * 480), ...raw.subarray(11 * 480)]);
    assert.equal(outcome(c, 'publication'), undefined);
    assert.equal(outcome(c, 'draft')?.reason, 'producer_drop');
    assert.deepEqual(rawOutput(relay), offlinePcm(delivered, 48000));
  });
}

test('an unchanged receipt past the discard bound lets a later clean turn publish', async t => {
  let pausePage = false;
  const queued = [];
  const c = nativeRelay(t, {counters:true, routeCount(reply, sampleOnPage) {
    if (pausePage) queued.push(sampleOnPage); else reply();
  }});
  const relay = c.attach(1);
  const raw = rawSignal(34 * 160);
  for (let i = 0; i < 5; i++) {
    if (i === 4) pausePage = true;
    await feedPacket(c, relay, 16000, raw.subarray(i * 160, (i + 1) * 160), i * 10000);
  }
  relay.discard(1, 2);
  pausePage = false;
  queued.shift()();
  for (let i = 5; i < 34; i++) {
    if (i === 6) continue;
    await feedPacket(c, relay, 16000, raw.subarray(i * 160, (i + 1) * 160), (i - Number(i > 6)) * 10000, 1);
    if (i !== 13) continue;
    const pressFrame = 1920, releaseFrame = 3200;
    const pressUs = c.timeOriginUs + 120000, releaseUs = c.timeOriginUs + 200000;
    const mapping = (id, frame) => ({...mark(id, frame), sourceEpoch:relay.sourceEpoch});
    c.send({type:'arm', id:'R', mode:'hold', owner:'o', session:'s', pressUs, deliveredUs:pressUs,
      frameMapping:mapping('arm', pressFrame)});
    c.send({type:'promote', id:'R'});
    c.send({type:'policy', id:'R', granted:true});
    c.send({type:'release', id:'R', atUs:releaseUs, frameMapping:mapping('release', releaseFrame)});
    c.send({type:'input-barrier', atUs:releaseUs + 200000});
  }
  const send = outcome(c, 'publication');
  assert.equal(send?.first, 1920, 'closure allows a later turn before EOF');
  assert.equal(outcome(c, 'draft'), undefined);
  assert.deepEqual(c.payload, offlinePcm(raw, 16000).slice(1920 + 160, send.end + 160));
  await relay.close();
});

for (const basis of ['TimeTicks', 'page-relative', 'worker-relative', 'unknown', 'contradictory']) {
  test(`native raw ${basis} labels require a proved release clock`, async t => {
    const delta = basis === 'worker-relative' ? 280000 : 0;
    const c = nativeRelay(t, {workerOffsetUs:delta});
    const relay = c.attach(1);
    const raw = rawSignal(34 * 160);
    const tickLabels = ['TimeTicks', 'unknown', 'contradictory'].includes(basis);
    const origin = tickLabels ? 383000000000 : 0;
    const attachUs = c.timeOriginUs + delta;
    nativeHold({...c, timeOriginUs:attachUs}, relay, 100000, 1600);
    for (let packet = 0; packet < 34; packet++) {
      await feedPacket(c, relay, 16000, raw.subarray(packet * 160, (packet + 1) * 160), origin + packet * 10000);
    }
    const request = c.effects.find(effect => effect.type === 'native-relay-clock-needed');
    if (request && basis !== 'unknown') {
      assert.equal(request.source, relay.source);
      const lowerUs = basis === 'TimeTicks' ? attachUs - origin - 2500 : attachUs;
      c.send({type:'native-relay-clock', source:relay.source, lowerUs, upperUs:lowerUs + 5000});
    }
    const send = outcome(c, 'publication');
    if (basis === 'unknown' || basis === 'contradictory') {
      assert.equal(send, undefined);
      await finishReviewedRelay(relay);
      assert.equal(outcome(c, 'draft')?.disposition, 'unsent-incomplete');
    } else {
      assert.ok(send, 'the proved release publishes without waiting for EOF');
      assert.deepEqual(c.payload, offlinePcm(raw, 16000).slice(0, tailEnd(1600)));
      await relay.close();
    }
  });
}

for (const order of ['cutoff first', 'EOF first', 'A sealed before EOF', 'unexpected EOF', 'unresponsive page']) {
  test(`two released native turns at page cutoff: ${order}`, async t => {
    const c = nativeRelay(t);
    const relay = c.attach(1);
    const mapping = (id, frame) => ({...mark(id, frame), sourceEpoch:relay.sourceEpoch});
    const press = (id, packet) => {
      const atUs = c.timeOriginUs + packet * 10000;
      c.send({type:'arm', id, mode:'hold', owner:'o', session:'s', pressUs:atUs, deliveredUs:atUs,
        frameMapping:mapping('arm'+id, packet * 160)});
      c.send({type:'promote', id});
      c.send({type:'policy', id, granted:true});
    };
    const release = (id, packet) => c.send({type:'release', id, atUs:c.timeOriginUs + packet * 10000,
      frameMapping:mapping('release'+id, packet * 160)});
    const publish = id => {
      const proposal = c.effects.findLast(e => e.type === 'publication' && e.id === id);
      assert.ok(proposal);
      c.send({type:'published', id, revision:proposal.revision});
    };
    const pcm = rawSignal(80 * 160);
    press('A', 0);
    for (let i = 0; i < 80; i++) {
      if (i === 20) release('A', i);
      if (i === 40) press('B', i);
      if (i === 60) release('B', i);
      await feedPacket(c, relay, 16000, pcm.subarray(i * 160, (i + 1) * 160), i * 10000);
    }
    c.send({type:'input-barrier', atUs:c.timeOriginUs + 900000});
    if (order === 'A sealed before EOF') publish('A');
    await relay.render(zeros(128), zeros(128), false);
    const cutoff = () => c.send({type:'source-cutoff', source:1, hardRelayCutoff:true,
      frameMapping:mapping('cutoff', pcm.length)});
    if (order === 'cutoff first') cutoff();
    await relay.close();
    assert.deepEqual(c.eofRequests, order === 'cutoff first' ? [] : [relay.source]);
    if (order === 'unexpected EOF' || order === 'unresponsive page') {
      if (order === 'unexpected EOF') c.send({type:'native-eof-ack', source:1});
      else await c.advance(2000);
      await settle();
      assert.equal(c.effects.find(e => e.type === 'fault')?.reason, 'native_frame_marker');
      assert.deepEqual(c.effects.filter(e => e.type === 'draft').map(e => e.id), ['A','B']);
      assert.ok(!c.effects.some(e => e.type === 'sealed'));
      return;
    }
    if (order !== 'cutoff first') cutoff();
    await settle();
    if (order !== 'A sealed before EOF') publish('A');
    publish('B');
    assert.deepEqual(c.effects.filter(e => e.type === 'sealed').map(e => e.id), ['A','B']);
    assert.ok(!c.effects.some(e => e.type === 'draft' || e.type === 'fault'));
    const expected = [...int16(pcm.slice(0, 4992)), ...int16(pcm.slice(6400, 11392))];
    assert.deepEqual(c.payload, expected);
  });
}

for (const failure of ['write rejection', 'unmatched marker suffix']) {
  test(`a hard native cutoff retains the proved prefix before ${failure}`, async t => {
    const c = nativeRelay(t, {rejectWrite:n => failure === 'write rejection' && n === 22});
    const relay = c.attach(1);
    nativeHold(c, relay, 80000, 1280);
    const pcm = rawSignal(22 * 160);
    for (let packet = 0; packet < 22; packet++) {
      await feedPacket(c, relay, 16000, pcm.subarray(packet * 160, (packet + 1) * 160), packet * 10000);
    }
    const beforeHide = outcome(c, 'publication');
    assert.ok(beforeHide, 'the complete prefix is proposed before the page leaves');
    const suffix = rawSignal(160);
    let pendingWrite;
    if (failure === 'unmatched marker suffix') {
      await relay.push(16000, suffix, 220000);
      await c.advance(10);
      await relay.render(suffix, tags(pcm.length, 160), false);
    } else {
      pendingWrite = relay.push(16000, suffix, 220000);
    }
    c.send({type:'source-cutoff', source:relay.source, hardRelayCutoff:true, revision:1,
      frameMapping:{...mark('pagehide', 3456), sourceEpoch:relay.sourceEpoch}});
    await pendingWrite;
    await relay.close();
    c.send({type:'published', id:beforeHide.id, revision:1});
    assert.equal(outcome(c, 'draft'), undefined);
    assert.equal(c.effects.find(effect => effect.type === 'fault'), undefined);
    assert.equal(outcome(c, 'sealed')?.end, beforeHide.end);
    const proved = int16(pcm.slice(0, beforeHide.end));
    assert.deepEqual(c.payload, [...proved, ...proved]);
  });
}

for (const suffix of [false, true]) {
  test(`a hard native cutoff drafts an unproved prefix${suffix ? ' with overlapping unmatched markers' : ''}`, async t => {
    const c = nativeRelay(t);
    const relay = c.attach(1);
    nativeHold(c, relay, 80000, 1280);
    const pcm = rawSignal(160);
    for (let packet = 0; packet < 16; packet++) {
      await feedPacket(c, relay, 16000, pcm, packet * 10000);
    }
    if (suffix) {
      for (let packet = 16; packet < 20; packet++) {
        await relay.push(16000, rawSignal(160), packet * 10000);
        await c.advance(10);
      }
      await relay.render(rawSignal(640), tags(2560, 640), false);
    }
    c.send({type:'source-cutoff', source:relay.source, hardRelayCutoff:true,
      frameMapping:{...mark('pagehide', 3328), sourceEpoch:relay.sourceEpoch}});
    await relay.close();
    assert.equal(outcome(c, 'publication'), undefined);
    assert.equal(outcome(c, 'draft')?.end, suffix ? 3072 : 2560);
    assert.deepEqual(c.payload, Array.from({length:suffix ? 20 : 16}, () => int16(pcm)).flat().slice(0,suffix ? 3072 : 2560));
    if (suffix) {
      const tail = c.effects.find(effect => effect.name === 'capture.native_relay_tail');
      assert.equal(tail?.undeliveredSamples, 640);
    }
  });
}

test('a genuine native writer fault before hard cutoff is still a fault', async t => {
  const c = nativeRelay(t, {rejectWrite:n => n === 16});
  const relay = c.attach(1);
  nativeHold(c, relay, 80000, 1280);
  for (let packet = 0; packet < 17; packet++) {
    await feedPacket(c, relay, 16000, rawSignal(160), packet * 10000);
  }
  c.send({type:'source-cutoff', source:relay.source, hardRelayCutoff:true,
    frameMapping:{...mark('pagehide', 3328), sourceEpoch:relay.sourceEpoch}});
  assert.equal(outcome(c, 'publication'), undefined);
  assert.equal(c.effects.find(effect => effect.type === 'fault')?.reason, 'relay_write_error');
  assert.equal(outcome(c, 'draft')?.reason, 'relay_write_error');
});

test('a calibrated queued page label followed by recorded worker labels publishes intact PCM', async t => {
  const c = nativeRelay(t, {workerOffsetUs:419300});
  const relay = c.attach(1);
  await c.advance(49.2);
  nativeHold({...c, timeOriginUs:c.timeOriginUs + 419300}, relay, 100000, 1600);
  const labels = [179500, 48199, 60799, 72199, 76199, 88299, 100399, 113399,
    116099, 128199, 140699, 152199, 157099, 168199, 180199, 192199, 196399,
    208299, 220399, 232399, 236499, 248599];
  const pcm = rawSignal(40 * 160);
  for (let packet = 0; packet < 40; packet++) {
    const timestamp = labels[packet] ?? labels.at(-1) + (packet - labels.length + 1) * 10000;
    await feedPacket(c, relay, 16000, pcm.subarray(packet * 160, (packet + 1) * 160), timestamp);
    if (packet === 13) c.send({type:'native-relay-clock', source:1,
      lowerUs:c.timeOriginUs + 275500, upperUs:c.timeOriginUs + 276801});
  }
  const sent = outcome(c, 'publication');
  assert.ok(sent, 'the independently anchored realm handoff must finish with PCM before the deadline');
  assert.equal(outcome(c, 'draft'), undefined);
  assert.deepEqual(c.payload, offlinePcm(pcm, 16000).slice(0, sent.end));
  await relay.close();
});

for (const calibration of ['late clean', 'contradictory', 'missing']) {
  test(`a tick-to-worker handoff keeps the prefix fenced on ${calibration} calibration`, async t => {
    const c = nativeRelay(t, {workerOffsetUs:419300});
    const relay = c.attach(1);
    await c.advance(49.2);
    nativeHold({...c, timeOriginUs:c.timeOriginUs + 419300}, relay, 100000, 1600);
    const pcm = rawSignal(40 * 160);
    for (let packet = 0; packet < 40; packet++) {
      await feedPacket(c, relay, 16000, pcm.subarray(packet * 160, (packet + 1) * 160),
        packet === 0 ? 179500 : 48199 + (packet - 1) * 10000);
    }
    assert.equal(outcome(c, 'publication'), undefined, 'modern suffix labels cannot prove an uncalibrated prefix');
    if (calibration !== 'missing') c.send({type:'native-relay-clock', source:1,
      lowerUs:c.timeOriginUs + (calibration === 'contradictory' ? 900000 : 275500),
      upperUs:c.timeOriginUs + (calibration === 'contradictory' ? 901301 : 276801)});
    if (calibration === 'late clean') {
      const sent = outcome(c, 'publication');
      assert.ok(sent, 'late independent evidence wakes the intact recording');
      assert.deepEqual(c.payload, offlinePcm(pcm, 16000).slice(0, sent.end));
      assert.equal(outcome(c, 'draft'), undefined);
      await relay.close();
    } else {
      assert.equal(outcome(c, 'publication'), undefined);
      await finishReviewedRelay(relay);
      assert.equal(outcome(c, 'draft')?.disposition, 'unsent-incomplete');
    }
  });
}

test('a counted raw loss during a calibrated clock handoff remains a draft', async t => {
  const c = nativeRelay(t, {workerOffsetUs:419300, counters:true});
  const relay = c.attach(1);
  await c.advance(49.2);
  nativeHold({...c, timeOriginUs:c.timeOriginUs + 419300}, relay, 100000, 1600);
  const pcm = rawSignal(40 * 160);
  for (let packet = 0; packet < 40; packet++) {
    await feedPacket(c, relay, 16000, pcm.subarray(packet * 160, (packet + 1) * 160),
      packet === 0 ? 179500 : 58199 + (packet - 1) * 10000, Number(packet > 0));
    if (packet === 13) c.send({type:'native-relay-clock', source:1,
      lowerUs:c.timeOriginUs + 275500, upperUs:c.timeOriginUs + 276801});
  }
  await finishReviewedRelay(relay);
  assert.equal(outcome(c, 'publication'), undefined);
  assert.equal(outcome(c, 'draft')?.reason, 'producer_drop');
});

test('an unexplained backwards raw clock shift emits a visible fault', async t => {
  const c = nativeRelay(t, {workerOffsetUs:419300});
  const relay = c.attach(1);
  await c.advance(49.2);
  nativeHold({...c, timeOriginUs:c.timeOriginUs + 419300}, relay, 100000, 1600);
  for (let packet = 0; packet < 8; packet++) {
    await feedPacket(c, relay, 16000, rawSignal(160),
      383000000000 + (packet === 0 ? 0 : -140000 + packet * 10000));
  }
  await relay.render(zeros(128), zeros(128));
  assert.ok(c.effects.some(effect => effect.type === 'fault' && effect.reason === 'relay_clock_changed'),
    'an unusable clock change must not leave release proof silently disabled');
  assert.equal(outcome(c, 'publication'), undefined);
  await assert.rejects(relay.close(), {code:'ERR_INVALID_STATE'});
});

test('old tick spans cannot prove worker-basis coverage across zero-marker padding', async t => {
  const c = nativeRelay(t, {workerOffsetUs:419300});
  const relay = c.attach(1);
  await c.advance(49.2);
  nativeHold({...c, timeOriginUs:c.timeOriginUs + 419300}, relay, 200000, 3200);
  const pcm = rawSignal(40 * 160), ticks = 383000000000;
  await feedPacket(c, relay, 16000, pcm.subarray(0, 160), ticks);
  await relay.render(zeros(8192), zeros(8192));
  await feedPacket(c, relay, 16000, pcm.subarray(160, 320), 48199);
  c.send({type:'native-relay-clock', source:1,
    lowerUs:c.timeOriginUs + 455000 - ticks, upperUs:c.timeOriginUs + 456301 - ticks});
  assert.equal(outcome(c, 'publication'), undefined, 'a large tick label is not a current worker release clock');
  for (let packet = 2; packet < 40; packet++) {
    await feedPacket(c, relay, 16000, pcm.subarray(packet * 160, (packet + 1) * 160),
      48199 + (packet - 1) * 10000);
  }
  const sent = outcome(c, 'publication');
  assert.ok(sent, 'real raw coverage eventually proves release after the padding');
  assert.deepEqual(c.payload, offlinePcm(pcm, 16000).slice(0, sent.end));
  await relay.close();
});

test('an unprovable clock shift promptly keeps delivered PCM with a fault reason', async t => {
  const c = nativeRelay(t, {workerOffsetUs:419300});
  const relay = c.attach(1);
  await c.advance(49.2);
  nativeHold({...c, timeOriginUs:c.timeOriginUs + 419300}, relay, 100000, 1600);
  const pcm = rawSignal(8 * 160);
  for (let packet = 0; packet < 8; packet++) {
    await feedPacket(c, relay, 16000, pcm.subarray(packet * 160, (packet + 1) * 160),
      383000000000 + (packet === 0 ? 0 : -140000 + packet * 10000));
  }
  await relay.render(zeros(128), zeros(128));
  const draft = outcome(c, 'draft');
  assert.ok(draft, 'a clock fault keeps the recording without advancing to the deadline');
  assert.ok(draft.reason && draft.reason !== 'deadline');
  assert.deepEqual(c.payload, rawOutput(relay));
  assert.ok(c.payload.length >= 160, 'the accepted prefix is retained');
  assert.equal(c.payload.length, 800, 'zero-marker padding contributes no stored samples');
  assert.equal(outcome(c, 'publication'), undefined);
  await assert.rejects(relay.close(), {code:'ERR_INVALID_STATE'});
});

for (const rate of [44100, 48000]) {
  test(`a calibrated clock handoff preserves independent reference PCM at ${rate} Hz`, async t => {
    const c = nativeRelay(t, {workerOffsetUs:419300, counters:true});
    const relay = c.attach(1);
    await c.advance(49.2);
    nativeHold({...c, timeOriginUs:c.timeOriginUs + 419300}, relay, 100000, 1600);
    const size = rate / 100, pcm = rawSignal(40 * size);
    for (let packet = 0; packet < 40; packet++) {
      await feedPacket(c, relay, rate, pcm.subarray(packet * size, (packet + 1) * size),
        packet === 0 ? 179500 : 48199 + (packet - 1) * 10000);
      if (packet === 13) c.send({type:'native-relay-clock', source:1,
        lowerUs:c.timeOriginUs + 275500, upperUs:c.timeOriginUs + 276801});
    }
    const sent = outcome(c, 'publication');
    assert.ok(sent, 'a clock epoch must preserve the running sinc history');
    assert.equal(outcome(c, 'draft'), undefined);
    assert.deepEqual(c.payload, offlinePcm(pcm, rate).slice(0, sent.end));
    await relay.close();
  });
}

test('a worker candidate inconsistent with the calibrated prefix cannot prove release', async t => {
  const c = nativeRelay(t, {workerOffsetUs:419300});
  const relay = c.attach(1);
  await c.advance(139.2);
  nativeHold({...c, timeOriginUs:c.timeOriginUs + 419300}, relay, 100000, 1600);
  const pcm = rawSignal(40 * 160);
  for (let packet = 0; packet < 40; packet++) {
    await feedPacket(c, relay, 16000, pcm.subarray(packet * 160, (packet + 1) * 160),
      packet === 0 ? 179500 : 138199 + (packet - 1) * 10000);
    if (packet === 13) c.send({type:'native-relay-clock', source:1,
      lowerUs:c.timeOriginUs + 275500, upperUs:c.timeOriginUs + 276801});
  }
  assert.equal(outcome(c, 'publication'), undefined, 'plausible arrival time alone cannot establish the new basis');
  await finishReviewedRelay(relay);
  assert.equal(outcome(c, 'draft')?.disposition, 'unsent-incomplete');
  assert.deepEqual(c.payload, offlinePcm(pcm, 16000));
});

test('a handoff span without preceding tick bounds stays unproved instead of throwing', () => {
  const {accept} = automaticRawTurn();
  accept({type:'native-raw-span', first:1600, end:1760, timestampUs:100000, clockEndUs:110000,
    rate:16000, losses:[], timestampRealm:'worker', clockEpoch:1,
    clockHandoff:{fromUs:90000, untilUs:100000}});
  const effects = [];
  assert.doesNotThrow(() => effects.push(...accept({type:'release', id:'auto', releaseSample:1280, atUs:80000})),
    'missing independent bounds must not throw inside the ledger');
  assert.equal(effects.find(effect => effect.type === 'publication'), undefined);
  assert.equal(accept({type:'checkpoint', id:'auto', atUs:100000})
    .find(effect => effect.type === 'checkpoint')?.retryProved, false);
});

test('the recorded unproved PAGE shift faults visibly and keeps PCM without a deadline', async t => {
  const c = nativeRelay(t, {workerOffsetUs:320900, attachedOffsetUs:160100});
  const relay = c.attach(1);
  await c.advance(197.2);
  nativeHold({...c, timeOriginUs:c.timeOriginUs + 481000}, relay, 100000, 1600);
  const pcm = rawSignal(8 * 160);
  for (let packet = 0; packet < 8; packet++) {
    const timestamp = packet === 0 ? 462800 : packet === 1 ? 472899 : 185900 + (packet - 2) * 10000;
    await feedPacket(c, relay, 16000, pcm.subarray(packet * 160, (packet + 1) * 160), timestamp);
  }
  assert.ok(c.effects.some(effect => effect.type === 'fault' && effect.reason === 'relay_clock_changed'),
    'the PAGE clock failure must be visible before teardown or the 11-second deadline');
  assert.equal(outcome(c, 'publication'), undefined);
  await relay.eof();
  await relay.play();
  await relay.render(zeros(128), zeros(128));
  await relay.close();
  const draft = outcome(c, 'draft');
  assert.ok(draft, 'source teardown keeps the known audio immediately');
  assert.ok(draft.reason && draft.reason !== 'deadline');
  assert.deepEqual(c.payload, offlinePcm(pcm, 16000));
});

test('repeated unproved PAGE shifts report one fault while retaining the relay PCM', async t => {
  const c = nativeRelay(t, {workerOffsetUs:320900, attachedOffsetUs:160100});
  const relay = c.attach(1);
  await c.advance(197.2);
  nativeHold({...c, timeOriginUs:c.timeOriginUs + 481000}, relay, 100000, 1600);
  const pcm = rawSignal(16 * 160);
  for (let packet = 0; packet < 16; packet++) {
    const timestamp = packet === 0 ? 462800 : packet === 1 ? 472899
      : 185900 + (packet - 2) * 10000 - (packet >= 8 ? 80000 : 0);
    await feedPacket(c, relay, 16000, pcm.subarray(packet * 160, (packet + 1) * 160), timestamp);
  }
  assert.equal(c.effects.filter(effect => effect.type === 'fault' && effect.reason === 'relay_clock_changed').length, 1,
    'one broken clock has one graph teardown request');
  await relay.eof();
  await relay.play();
  await relay.render(zeros(128), zeros(128));
  await relay.close();
  assert.equal(outcome(c, 'publication'), undefined);
  assert.ok(outcome(c, 'draft'));
  assert.deepEqual(c.payload, offlinePcm(pcm, 16000));
});

async function boundedPageClock(t, {lostPacket = false, packets = 8} = {}) {
  await import('../../../src/therapy/server/static/capture-v62/mic-capture-clock.js');
  const budget = new NativeCaptureClock.Provider().timeoutMs;
  const c = nativeRelay(t, {workerOffsetUs:320900, attachedOffsetUs:160100, clockTimeoutMs:budget, counters:true});
  const relay = c.attach(1);
  await c.advance(197.2);
  nativeHold({...c, timeOriginUs:c.timeOriginUs + 481000}, relay, 100000, 1600);
  const pcm = rawSignal(40 * 160);
  let next = 0;
  const pushUntil = async end => {
    while (next < end) {
      const packet = next++;
      if (lostPacket && packet === 2) continue;
      await feedPacket(c, relay, 16000, pcm.subarray(packet * 160, (packet + 1) * 160),
        packet === 0 ? 462800 : packet === 1 ? 472899 : 185900 + (packet - 2) * 10000,
        Number(lostPacket && packet > 2));
    }
  };
  await pushUntil(packets);
  const faults = () => c.effects.filter(effect => effect.type === 'fault' && effect.reason === 'relay_clock_changed');
  const reply = (lower = 23500, upper = 24500, extra = {}) => c.send({type:'native-relay-clock', source:1,
    lowerUs:c.timeOriginUs + lower, upperUs:c.timeOriginUs + upper, ...extra});
  return {c, relay, pcm, budget, pushUntil, faults, reply};
}

for (const timing of ['within budget', 'narrow uncertain interval']) {
  test(`bounded_page_clock accepts sound bounds ${timing}`, async t => {
    const {c, relay, pcm, pushUntil, faults, reply} = await boundedPageClock(t);
    assert.ok(c.effects.some(effect => effect.type === 'native-relay-clock-needed'));
    assert.equal(faults().length, 0, 'the independent measurement owns its bounded wait');
    assert.equal(outcome(c, 'publication'), undefined);
    reply();
    await pushUntil(40);
    const sent = outcome(c, 'publication');
    assert.ok(sent, 'the independently bounded page prefix proves the worker handoff');
    assert.equal(outcome(c, 'draft'), undefined);
    assert.equal(faults().length, 0);
    assert.deepEqual(c.payload, offlinePcm(pcm, 16000).slice(0, sent.end));
    await relay.close();
  });
}

for (const [name, lower, upper] of [
  ['contradictory bounds', 900000, 901000],
  ['out-of-bracket bounds', 0, 1000],
  ['wide sound uncertain interval', -40000, 80000],
]) {
  test(`bounded_page_clock rejects ${name} immediately and keeps PCM`, async t => {
    const {c, relay, pcm, pushUntil, faults, reply} = await boundedPageClock(t);
    assert.equal(faults().length, 0);
    reply(lower, upper);
    assert.equal(faults().length, 1, 'a rejected interval does not spend the remaining budget');
    await pushUntil(40);
    await finishReviewedRelay(relay);
    assert.equal(outcome(c, 'publication'), undefined);
    assert.ok(outcome(c, 'draft'));
    assert.deepEqual(c.payload, offlinePcm(pcm, 16000));
    reply();
    assert.equal(outcome(c, 'publication'), undefined, 'later bounds cannot revive the failed clock');
    assert.equal(faults().length, 1);
  });
}

test('bounded_page_clock with no reply faults once at the Provider cap', async t => {
  const {c, relay, pcm, budget, faults} = await boundedPageClock(t);
  assert.equal(faults().length, 0);
  await c.advance(budget - (8 - 2) * 10 - 1);
  assert.equal(faults().length, 0, 'the measurement has its full existing budget');
  await c.advance(1);
  assert.equal(faults().length, 1, 'a missing reply does not wait for the turn deadline');
  await relay.eof();
  await relay.play();
  await relay.render(zeros(128), zeros(128));
  await relay.close();
  assert.ok(outcome(c, 'draft'));
  assert.notEqual(outcome(c, 'draft').reason, 'deadline');
  assert.deepEqual(c.payload, offlinePcm(pcm.subarray(0, 8 * 160), 16000));
  await c.advance(100);
  assert.equal(faults().length, 1);
});

test('bounded_page_clock EOF ends the wait and late bounds cannot publish', async t => {
  const {c, relay, pcm, faults, reply} = await boundedPageClock(t, {packets:40});
  assert.equal(faults().length, 0);
  await relay.eof();
  assert.equal(faults().length, 1);
  reply();
  assert.equal(outcome(c, 'publication'), undefined, 'EOF ended the unproved measurement');
  await relay.play();
  await relay.render(zeros(128), zeros(128));
  await relay.close();
  assert.ok(outcome(c, 'draft'));
  assert.notEqual(outcome(c, 'draft').reason, 'deadline');
  assert.deepEqual(c.payload, offlinePcm(pcm, 16000));
});

test('bounded_page_clock hide ends the wait before the native cutoff drains', async t => {
  const {c, relay, pcm, budget, faults} = await boundedPageClock(t);
  assert.equal(faults().length, 0);
  c.send({type:'source-cutoff', source:1, hardRelayCutoff:true, revision:1,
    frameMapping:{...mark('hide', 1280), sourceEpoch:relay.sourceEpoch}});
  assert.equal(faults().length, 1, 'hide does not wait for a clock reply');
  c.send({type:'native-end', source:1, sourceEpoch:relay.sourceEpoch, frameEpoch:'f', processedThrough:1280});
  await settle();
  await settle();
  assert.ok(outcome(c, 'draft'));
  assert.equal(outcome(c, 'publication'), undefined);
  assert.deepEqual(c.payload, offlinePcm(pcm.subarray(0, 8 * 160), 16000));
  await c.advance(budget);
  assert.equal(faults().length, 1);
});

for (const rejection of ['explicit rejection', 'clock_unavailable']) {
  test(`bounded_page_clock ${rejection} ends the wait immediately`, async t => {
    const {c, relay, faults, reply, budget} = await boundedPageClock(t);
    assert.equal(faults().length, 0);
    if (rejection === 'explicit rejection') reply(23500, 24500, {rejected:true});
    else c.send({type:'fault', source:1, reason:'clock_unavailable'});
    assert.equal(faults().length, 1);
    await relay.eof();
    await relay.play();
    await relay.render(zeros(128), zeros(128));
    await relay.close();
    assert.ok(outcome(c, 'draft'));
    assert.equal(outcome(c, 'publication'), undefined);
    await c.advance(budget);
    assert.equal(faults().length, 1);
  });
}

test('bounded_page_clock valid bounds never clear a counted raw loss', async t => {
  const {c, relay, pcm, faults, reply, pushUntil} = await boundedPageClock(t, {lostPacket:true});
  assert.equal(faults().length, 0);
  reply();
  await pushUntil(40);
  await finishReviewedRelay(relay);
  assert.equal(outcome(c, 'publication'), undefined);
  assert.equal(outcome(c, 'draft')?.reason, 'producer_drop');
  const delivered = Float32Array.from([...pcm.subarray(0, 2 * 160), ...pcm.subarray(3 * 160)]);
  assert.deepEqual(c.payload, offlinePcm(delivered, 16000).slice(0, outcome(c, 'draft').end));
});

test('the native graph carries its actual Provider timeout to the relay', async t => {
  await import('../../../src/therapy/server/static/capture-v62/mic-capture-clock.js');
  const Clock = NativeCaptureClock;
  const provider = new Clock.Provider({timeoutMs:new Clock.Provider().timeoutMs + 37});
  const replacements = {
    document:new EventTarget(), window:new EventTarget(), NativeCaptureClock:{forPage:() => provider},
    MediaStream:class { constructor(tracks) { this.tracks=tracks; } getAudioTracks() { return this.tracks; } },
    AudioWorkletNode:class extends EventTarget { port=new Port(); connect() {} disconnect() {} },
    MediaStreamAudioDestinationNode:class { stream=new MediaStream([new Track()]); },
  };
  const saved=Object.fromEntries(Object.keys(replacements).map(name => [name,globalThis[name]]));
  Object.assign(globalThis,replacements);
  t.after(() => Object.assign(globalThis,saved));
  const worker=Object.assign(new Port(),{terminate() {}});
  const context=Object.assign(new EventTarget(),{state:'running',sampleRate:16000,currentTime:1,
    audioWorklet:{addModule:async () => {}},destination:{},close:async () => {},
    createMediaStreamSource:() => ({connect() {},disconnect() {}})});
  const graph=new CaptureGraph({producer:'native-marked',tailMs:100,worker,createContext:() => context,
    createProcessor:() => ({readable:{}}), createGenerator:() => Object.assign(new Track(),{writable:{}}),
    workletSource:async () => '',requestFrame:() => {},route:() => ({owner:'o',session:'s'}),admit:() => true,
    publish:() => true,onEffect:() => {},timers:{start:() => 0,clear() {}}});
  try {
    await graph.renderReady;
    graph.attach(new MediaStream([new Track()]));
    assert.equal(worker.messages.find(event => event.type === 'attach')?.relayClockTimeoutMs, provider.timeoutMs);
  } finally { graph.close(); }
});

for (const rate of [44100, 48000]) {
  test(`bounded_page_clock preserves the independent ${rate} Hz resampling reference`, async t => {
    await import('../../../src/therapy/server/static/capture-v62/mic-capture-clock.js');
    const c=nativeRelay(t,{workerOffsetUs:320900,attachedOffsetUs:160100,
      clockTimeoutMs:new NativeCaptureClock.Provider().timeoutMs,counters:true});
    const relay=c.attach(1);
    await c.advance(197.2);
    nativeHold({...c,timeOriginUs:c.timeOriginUs+481000},relay,100000,1600);
    const size=rate/100,pcm=rawSignal(40*size);
    for(let packet=0;packet<40;packet++) {
      await feedPacket(c,relay,rate,pcm.subarray(packet*size,(packet+1)*size),
        packet===0 ? 462800 : packet===1 ? 472899 : 185900+(packet-2)*10000);
      if(packet===7)c.send({type:'native-relay-clock',source:1,
        lowerUs:c.timeOriginUs+23500,upperUs:c.timeOriginUs+24500});
    }
    const sent=outcome(c,'publication');
    assert.ok(sent,'clock calibration preserves the source cadence and sinc history');
    assert.equal(outcome(c,'draft'),undefined);
    assert.deepEqual(c.payload,offlinePcm(pcm,rate).slice(0,sent.end));
    await relay.close();
  });
}

for (const arrival of ['before', 'after']) {
  test(`bounded_ticks_clock rejects the recorded contradiction with bounds ${arrival} the handoff`, async t => {
    await import('../../../src/therapy/server/static/capture-v62/mic-capture-clock.js');
    const c=nativeRelay(t,{workerOffsetUs:2303000,attachedOffsetUs:127000,
      clockTimeoutMs:new NativeCaptureClock.Provider().timeoutMs,counters:true});
    const relay=c.attach(1);
    await c.advance(281);
    nativeHold({...c,timeOriginUs:c.timeOriginUs+2430000},relay,200000,3200);
    const labels=[814900,825500,836400,841300,853000,864300,878500,880199,892300,904400,916900];
    const pcm=rawSignal(40*160);
    for(let packet=0;packet<40;packet++) {
      await feedPacket(c,relay,16000,pcm.subarray(packet*160,(packet+1)*160),
        labels[packet] ?? 279900+(packet-labels.length)*10000);
      if(packet===(arrival==='before' ? 5 : 13))c.send({type:'native-relay-clock',source:1,
        lowerUs:c.timeOriginUs+1615000,upperUs:c.timeOriginUs+1617000});
      if(arrival==='before' && packet===11)assert.equal(c.effects.filter(e=>e.type==='fault'&&e.reason==='relay_clock_changed').length,1,
        'cached contradictory bounds fail at the new span, without another reply');
    }
    assert.equal(c.effects.filter(e=>e.type==='fault'&&e.reason==='relay_clock_changed').length,1);
    assert.equal(outcome(c,'publication'),undefined);
    await finishReviewedRelay(relay);
    assert.ok(outcome(c,'draft'));
    assert.notEqual(outcome(c,'draft').reason,'deadline');
    assert.deepEqual(c.payload,offlinePcm(pcm,16000));
  });
}

test('bounded_ticks_clock validates cached sound bounds at zero wait', async t => {
  await import('../../../src/therapy/server/static/capture-v62/mic-capture-clock.js');
  const budget=new NativeCaptureClock.Provider().timeoutMs;
  const c=nativeRelay(t,{workerOffsetUs:2303000,attachedOffsetUs:127000,clockTimeoutMs:budget,counters:true});
  const relay=c.attach(1);
  await c.advance(281);
  nativeHold({...c,timeOriginUs:c.timeOriginUs+2430000},relay,200000,3200);
  const labels=[814900,825500,836400,841300,853000,864300,878500,880199,892300,904400,916900];
  const pcm=rawSignal(40*160);
  let requests;
  for(let packet=0;packet<40;packet++) {
    await feedPacket(c,relay,16000,pcm.subarray(packet*160,(packet+1)*160),
      labels[packet] ?? 239000+(packet-labels.length)*10000);
    if(packet===5) {
      c.send({type:'native-relay-clock',source:1,lowerUs:c.timeOriginUs+1615000,upperUs:c.timeOriginUs+1617000});
      requests=c.effects.filter(e=>e.type==='native-relay-clock-needed').length;
    }
    if(packet===11) {
      const waits=c.effects.filter(e=>e.name==='capture.native_clock_wait');
      assert.equal(waits.length,2,'initial TICKS calibration and cached handoff each report their wait');
      assert.equal(waits[0].outcome,'accepted');
      const wait=c.effects.findLast(e=>e.name==='capture.native_clock_wait');
      assert.equal(wait?.outcome,'accepted');
      assert.equal(wait.durationMs,0,'cached evidence owns no measurement wait');
      assert.equal(c.effects.filter(e=>e.type==='native-relay-clock-needed').length,requests);
    }
  }
  const sent=outcome(c,'publication');
  assert.ok(sent);
  assert.deepEqual(c.payload,offlinePcm(pcm,16000).slice(0,sent.end));
  await c.advance(budget);
  assert.equal(c.effects.some(e=>e.type==='fault'),false);
  await relay.close();
});

function stableQuantumTurn(rawProof) {
  const ledger=new TurnLedger(), effects=[];
  const accept=event=>{
    const next=ledger.accept({source:1,id:'A',...event});
    effects.push(...next);
    return next;
  };
  accept({type:'attach',epoch:'e',frameEpoch:'f',sourceEpoch:'s',nativeFrames:true,timeKind:'render',rate:16000,
    atUs:0,tailUs:100000,...(rawProof ? {relayTimeOriginUs:0} : {})});
  accept({type:'arm',mode:'hold',owner:'o',session:'s',pressUs:0,deliveredUs:0,frameMapping:mark('arm',0)});
  accept({type:'promote'});
  accept({type:'policy',granted:true});
  accept({type:'release',atUs:8000,frameMapping:mark('release',128)});
  accept({type:'input-barrier',atUs:500000});
  if(rawProof)accept({type:'native-raw-span',first:0,end:3200,timestampUs:0,clockEndUs:200000,rate:16000,
    losses:[],timestampRealm:'page',clockEpoch:0});
  const pcm=Int16Array.from({length:1920},(_,i)=>-i-1);
  const read=(first,length,relayFirst=first,producerBlock)=>accept({type:'read',rate:16000,
    pcm:pcm.slice(relayFirst,relayFirst+length),frameEpoch:'f',sourceEpoch:'s',
    frameBlocks:[{...block(first),length,relayFirst,...(producerBlock ? {producerBlock} : {})}]});
  for(let first=0;first<1792;first+=128)read(first,128);
  const pad=(first,length)=>accept({type:'frame-padding',frameEpoch:'f',sourceEpoch:'s',
    blocks:[{...block(first),length,producerBlock:block(1792)}]});
  return {accept,effects,pcm,read,pad};
}

for(const rawProof of [false,true]) {
  for(const order of ['prefix','suffix']) {
    test(`native_stable_cut waits for ${order} padding's PCM ${rawProof ? 'with' : 'without'} raw proof`,()=>{
      const c=stableQuantumTurn(rawProof);
      assert.equal(c.effects.some(e=>e.type==='publication'),false);
      c.pad(order==='prefix' ? 1792 : 1824,96);
      assert.equal(c.effects.some(e=>e.type==='publication'),false,
        '96 padding samples do not prove the remaining 32 PCM samples');
      const complete=c.read(order==='prefix' ? 1888 : 1792,32,1792,block(1792));
      const sent=complete.find(e=>e.type==='publication');
      assert.deepEqual(sent?.pcm,c.pcm.slice(0,1824));
      c.pad(1920,128);
      assert.equal(c.effects.filter(e=>e.type==='publication').length,1,'one immutable proposal at this revision');
      const sealed=c.accept({type:'published',revision:sent.revision});
      assert.equal(sealed.find(e=>e.type==='sealed')?.end,1824);
    });
  }
}

test('native_stable_cut permits a completed padding-only quantum',()=>{
  const c=stableQuantumTurn(true);
  const effects=c.pad(1792,128);
  const sent=effects.find(e=>e.type==='publication');
  assert.deepEqual(sent?.pcm,c.pcm.slice(0,1792));
  c.pad(1920,128);
  assert.equal(c.effects.filter(e=>e.type==='publication').length,1);
});

test('native_stable_cut an unfinished quantum ends synchronously at EOF with its fixed prefix',()=>{
  const c=stableQuantumTurn(true);
  c.read(1792,96,1792,block(1792));
  assert.equal(c.effects.some(e=>e.type==='publication'),false,'a live partial quantum is not a stable cut');
  const ended=c.accept({type:'eof',atUs:118000,frameEpoch:'f'});
  const sent=ended.find(e=>e.type==='publication');
  assert.deepEqual(sent?.pcm,c.pcm.slice(0,1888),'EOF keeps every delivered sample through the proved release');
  assert.equal(sent.tail,'stopped');
  assert.equal(c.effects.some(e=>e.type==='draft'),false,'no deadline or new clock wait is required');
});

test('native_stable_cut known missing PCM still drafts without waiting for the hard deadline',()=>{
  const c=stableQuantumTurn(true);
  c.pad(1824,96);
  const lost=c.accept({type:'frame-gap',frameEpoch:'f',...block(1792),length:32,producerBlock:block(1792)});
  const draft=lost.find(e=>e.type==='draft');
  assert.equal(draft?.reason,'producer_drop');
  assert.deepEqual(draft.pcm,c.pcm.slice(0,1792));
  assert.equal(c.effects.some(e=>e.type==='publication'),false);
});

test('review_final staged TICKS PCM is checked in its own epoch before handoff',async t=>{
  await import('../../../src/therapy/server/static/capture-v62/mic-capture-clock.js');
  const c=nativeRelay(t,{workerOffsetUs:419300,clockTimeoutMs:new NativeCaptureClock.Provider().timeoutMs,counters:true});
  const relay=c.attach(1),ticks=383000000000,pcm=rawSignal(40*160);
  await c.advance(49.2);
  nativeHold({...c,timeOriginUs:c.timeOriginUs+419300},relay,100000,1600);
  await feedPacket(c,relay,16000,pcm.subarray(0,160),ticks);
  c.send({type:'native-relay-clock',source:1,lowerUs:c.timeOriginUs+455000-ticks,upperUs:c.timeOriginUs+456301-ticks});
  await feedPacket(c,relay,16000,pcm.subarray(160,320),ticks+100000);
  assert.equal(relay.written.length,1,'the second tick packet is still staged');
  for(let packet=0;packet<38;packet++)await feedPacket(c,relay,16000,
    pcm.subarray((packet+2)*160,(packet+3)*160),48199+packet*10000);
  assert.equal(outcome(c,'publication'),undefined,'a contradicted staged packet cannot become worker coverage');
  assert.equal(c.effects.filter(e=>e.type==='fault'&&e.reason==='relay_clock_changed').length,1);
  assert.equal(c.effects.filter(e=>e.name==='capture.native_clock_wait').at(-1)?.outcome,'rejected');
  await finishReviewedRelay(relay);
  assert.ok(outcome(c,'draft'));
  assert.notEqual(outcome(c,'draft').reason,'deadline');
  assert.deepEqual(c.payload,offlinePcm(pcm,16000));
});

test('review_final raw EOF fences the clock before a pending sinc write finishes',async t=>{
  await import('../../../src/therapy/server/static/capture-v62/mic-capture-clock.js');
  let blockFinal=false,unblock;
  const c=nativeRelay(t,{workerOffsetUs:320900,attachedOffsetUs:160100,
    clockTimeoutMs:new NativeCaptureClock.Provider().timeoutMs,counters:true,
    gateWrite:()=>blockFinal ? new Promise(resolve=>{unblock=resolve}) : undefined});
  const relay=c.attach(1),pcm=rawSignal(40*480);
  await c.advance(197.2);
  nativeHold({...c,timeOriginUs:c.timeOriginUs+481000},relay,100000,1600);
  for(let packet=0;packet<40;packet++)await feedPacket(c,relay,48000,pcm.subarray(packet*480,(packet+1)*480),
    packet===0 ? 462800 : packet===1 ? 472899 : 185900+(packet-2)*10000);
  assert.equal(outcome(c,'publication'),undefined);
  blockFinal=true;
  await relay.eof();
  assert.equal(typeof unblock,'function','the final sinc write is pending');
  assert.equal(c.effects.filter(e=>e.type==='fault'&&e.reason==='relay_clock_changed').length,1,
    'raw EOF ends the clock wait before awaiting the output drain');
  c.send({type:'native-relay-clock',source:1,lowerUs:c.timeOriginUs+23500,upperUs:c.timeOriginUs+24500});
  assert.equal(c.effects.filter(e=>e.name==='capture.native_clock_wait').at(-1)?.outcome,'eof');
  blockFinal=false;
  unblock();
  await settle();await relay.play();
  await relay.render(zeros(128),zeros(128));
  await relay.close();
  assert.equal(outcome(c,'publication'),undefined);
  assert.ok(outcome(c,'draft'));
  assert.notEqual(outcome(c,'draft').reason,'deadline');
  assert.deepEqual(c.payload,offlinePcm(pcm,48000));
});

test('review_final the upper end of a sound clock interval must also fit the allowance',async t=>{
  const {c,relay,pcm,reply,faults}=await boundedPageClock(t,{packets:40});
  reply(23000,44500);
  assert.equal(faults().length,1,'the +901 us lower residual cannot hide the -20599 us upper residual');
  assert.equal(outcome(c,'publication'),undefined);
  await finishReviewedRelay(relay);
  assert.ok(outcome(c,'draft'));
  assert.deepEqual(c.payload,offlinePcm(pcm,16000));
});

test('review_final an EOF-staged handoff cannot start a new clock wait',async t=>{
  await import('../../../src/therapy/server/static/capture-v62/mic-capture-clock.js');
  let paused=false;
  const held=[];
  const c=nativeRelay(t,{workerOffsetUs:320900,attachedOffsetUs:160100,
    clockTimeoutMs:new NativeCaptureClock.Provider().timeoutMs,counters:true,
    routeCount:reply=>{if(paused)held.push(reply);else reply();}});
  const relay=c.attach(1),pcm=rawSignal(3*480);
  await c.advance(197.2);
  nativeHold({...c,timeOriginUs:c.timeOriginUs+481000},relay,100000,1600);
  for(let packet=0;packet<2;packet++)await feedPacket(c,relay,48000,pcm.subarray(packet*480,(packet+1)*480),
    packet===0 ? 462800 : 472899);
  paused=true;
  await relay.push(48000,pcm.subarray(960),185900);
  await c.advance(10);
  assert.equal(c.effects.some(e=>e.name==='capture.native_clock_wait'),false,'the re-origin packet is staged');
  await relay.eof();
  assert.equal(c.effects.filter(e=>e.type==='fault'&&e.reason==='relay_clock_changed').length,1,
    'a handoff first seen during EOF drain fails at EOF');
  assert.equal(c.effects.find(e=>e.name==='capture.native_clock_wait')?.outcome,'eof');
  c.send({type:'native-relay-clock',source:1,lowerUs:c.timeOriginUs+23500,upperUs:c.timeOriginUs+24500});
  paused=false;
  for(const reply of held.splice(0))reply();
  for(let n=0;n<6;n++)await settle();
  await relay.play();
  await relay.render(zeros(128),zeros(128));
  await relay.close();
  assert.equal(outcome(c,'publication'),undefined);
  assert.ok(outcome(c,'draft'));
  assert.deepEqual(c.payload,offlinePcm(pcm,48000));
});

test('review_final a counted PAGE rollback faults while preserving its delivered PCM',async t=>{
  await import('../../../src/therapy/server/static/capture-v62/mic-capture-clock.js');
  const c=nativeRelay(t,{workerOffsetUs:320900,attachedOffsetUs:160100,
    clockTimeoutMs:new NativeCaptureClock.Provider().timeoutMs,counters:true});
  const relay=c.attach(1),pcm=rawSignal(8*160);
  await c.advance(197.2);
  nativeHold({...c,timeOriginUs:c.timeOriginUs+481000},relay,100000,1600);
  for(let packet=0;packet<8;packet++)await feedPacket(c,relay,16000,pcm.subarray(packet*160,(packet+1)*160),
    packet===0 ? 462800 : -1000000+(packet-1)*10000,Number(packet>0));
  assert.equal(c.effects.filter(e=>e.type==='fault'&&e.reason==='relay_clock_changed').length,1);
  assert.equal(outcome(c,'publication'),undefined);
  await finishReviewedRelay(relay);
  assert.equal(outcome(c,'draft')?.reason,'relay_clock_changed','the explicit clock fault outranks the counted discard');
  assert.equal(outcome(c,'draft').continuity,'unconfirmed');
  assert.equal(outcome(c,'draft').rawCapture?.discardedFrames,1);
  assert.notEqual(outcome(c,'draft').reason,'deadline');
  assert.deepEqual(c.payload,offlinePcm(pcm,16000));
});

test('review_final a sustained WORKER rollback faults without waiting for the hard deadline',async t=>{
  const c=nativeRelay(t,{workerOffsetUs:419300}),relay=c.attach(1),pcm=rawSignal(12*160);
  await c.advance(49.2);
  nativeHold({...c,timeOriginUs:c.timeOriginUs+419300},relay,100000,1600);
  for(let packet=0;packet<12;packet++)await feedPacket(c,relay,16000,pcm.subarray(packet*160,(packet+1)*160),
    packet<4 ? 49200+packet*10000 : -1000000+(packet-4)*10000);
  assert.equal(c.effects.filter(e=>e.type==='fault'&&e.reason==='relay_clock_changed').length,1);
  assert.equal(outcome(c,'publication'),undefined);
  await finishReviewedRelay(relay);
  assert.ok(outcome(c,'draft'));
  assert.notEqual(outcome(c,'draft').reason,'deadline');
  assert.deepEqual(c.payload,offlinePcm(pcm,16000));
});

test('review_final a WORKER rollback that catches up within one burst preserves exact PCM',async t=>{
  const c=nativeRelay(t,{workerOffsetUs:419300}),relay=c.attach(1),pcm=rawSignal(30*160);
  await c.advance(49.2);
  nativeHold({...c,timeOriginUs:c.timeOriginUs+419300},relay,100000,1600);
  for(let packet=0;packet<30;packet++)await feedPacket(c,relay,16000,pcm.subarray(packet*160,(packet+1)*160),
    49200+packet*10000-(packet===4 ? 40000 : 0));
  assert.equal(c.effects.some(e=>e.type==='fault'),false);
  const sent=outcome(c,'publication');
  assert.ok(sent);
  assert.deepEqual(c.payload,offlinePcm(pcm,16000).slice(0,sent.end));
  await relay.close();
});

test('review_final initial TICKS evidence has the Provider budget while PCM keeps arriving',async t=>{
  await import('../../../src/therapy/server/static/capture-v62/mic-capture-clock.js');
  const budget=new NativeCaptureClock.Provider().timeoutMs;
  const c=nativeRelay(t,{workerOffsetUs:419300,clockTimeoutMs:budget,counters:true});
  const relay=c.attach(1);
  await c.advance(49.2);
  nativeHold({...c,timeOriginUs:c.timeOriginUs+419300},relay,100000,1600);
  const packets=Math.ceil(budget/10);
  for(let packet=0;packet<packets-1;packet++)await feedPacket(c,relay,16000,rawSignal(160),383000000000+packet*10000);
  assert.equal(c.effects.some(e=>e.type==='fault'),false);
  await feedPacket(c,relay,16000,rawSignal(160),383000000000+(packets-1)*10000);
  assert.equal(c.effects.filter(e=>e.type==='fault'&&e.reason==='relay_clock_changed').length,1,
    'continued raw reads cannot extend an unproved initial clock');
  const wait=c.effects.find(e=>e.name==='capture.native_clock_wait');
  assert.equal(wait?.outcome,'timeout');
  assert.equal(wait.durationMs,budget);
  assert.equal(outcome(c,'publication'),undefined);
  await finishReviewedRelay(relay);
  assert.ok(outcome(c,'draft'));
  assert.notEqual(outcome(c,'draft').reason,'deadline');
  assert.ok(c.payload.length>0);
});

async function closingClockGraph(t,acquireClock) {
  await import('../../../src/therapy/server/static/capture-v62/mic-capture-clock.js');
  const replacements={document:new EventTarget(),window:new EventTarget(),
    MediaStream:class {constructor(tracks){this.tracks=tracks;}getAudioTracks(){return this.tracks;}},
    AudioWorkletNode:class extends EventTarget {port=new Port();connect(){}disconnect(){}},
    MediaStreamAudioDestinationNode:class {stream=new MediaStream([new Track()]);}};
  const saved=Object.fromEntries(Object.keys(replacements).map(name=>[name,globalThis[name]]));
  Object.assign(globalThis,replacements);
  const worker=Object.assign(new Port(),{terminate(){}}),effects=[];
  const context=Object.assign(new EventTarget(),{state:'running',sampleRate:16000,currentTime:1,
    audioWorklet:{addModule:async()=>{}},destination:{},close:async()=>{},
    createMediaStreamSource:()=>({connect(){},disconnect(){}})});
  const graph=new CaptureGraph({producer:'native-marked',tailMs:100,worker,createContext:()=>context,acquireClock,
    createProcessor:()=>({readable:{}}),createGenerator:()=>Object.assign(new Track(),{writable:{}}),
    workletSource:async()=>'',requestFrame:()=>{},route:()=>({owner:'o',session:'s'}),admit:()=>true,
    publish:()=>true,onEffect:e=>effects.push(e),timers:{start:()=>0,clear(){}}});
  await graph.renderReady;
  t.after(()=>{try{graph.close();}finally{Object.assign(globalThis,saved);}});
  return {graph,effects,worker,attach:()=>graph.attach(new MediaStream([new Track()])),
    emit:effect=>worker.emit({type:'effect',effect})};
}

for(const failure of ['rejection','synchronous refusal']) {
  test(`review_final actual graph routes Provider ${failure} to its source`,async t=>{
    const error=new Error('capture_clock_format');
    const c=await closingClockGraph(t,()=>{
      if(failure==='synchronous refusal')throw error;
      return {promise:Promise.reject(error),release:async()=>{}};
    });
    const source=c.attach();
    c.emit({type:'native-relay-clock-needed',source});
    await settle();
    const refusal=c.worker.messages.find(e=>e.type==='native-relay-clock'&&e.source===source&&e.rejected);
    assert.ok(refusal,'the real Provider failure must reach the core clock fence');
  });
}

test('review_final graph still forwards a narrow uncertain interval as sound bounds',async t=>{
  const error=Object.assign(new Error('capture_clock_uncertain'),{lowerUs:100,upperUs:300});
  const c=await closingClockGraph(t,()=>({promise:Promise.reject(error),release:async()=>{}}));
  const source=c.attach();c.emit({type:'native-relay-clock-needed',source});await settle();
  assert.deepEqual(c.worker.messages.filter(e=>e.type==='native-relay-clock').map(({lowerUs,upperUs,rejected})=>
    ({lowerUs,upperUs,rejected})),[{lowerUs:100,upperUs:300,rejected:undefined}]);
});

test('review_final a queued retired clock fault cannot fail the replacement graph',async t=>{
  let resolve;
  const promise=new Promise(r=>{resolve=r;});
  const c=await closingClockGraph(t,()=>({promise,release:async()=>{}}));
  const old=c.attach();c.emit({type:'native-relay-clock-needed',source:old});
  const current=c.attach();c.emit({type:'native-relay-clock-needed',source:current});
  resolve({lowerUs:100,upperUs:300});await settle();
  assert.deepEqual(c.worker.messages.filter(e=>e.type==='native-relay-clock').map(e=>e.source),[current]);
  c.emit({type:'fault',reason:'relay_clock_changed',source:old});
  assert.equal(c.effects.some(e=>e.type==='fault'),false,'an already queued old clock fault is source-local');
  c.emit({type:'fault',reason:'relay_clock_changed',source:current});
  assert.deepEqual(c.effects.filter(e=>e.type==='fault').map(e=>e.source),[current],'a current source fault remains visible');
});

test('review_final a leading relay omission after press drafts at packed position zero',async t=>{
  const c=nativeRelay(t,{counters:true}),relay=c.attach(1),pcm=rawSignal(40*160);
  nativeHold(c,relay,100000,1600);
  await relay.render(zeros(128),zeros(128));
  let rendered=1;
  for(let packet=0;packet<40;packet++) {
    await relay.push(16000,pcm.subarray(packet*160,(packet+1)*160),packet*10000);
    await c.advance(10);
    while(rendered<relay.written.length) {
      const chunk=relay.written[rendered++];
      await relay.render(plane(chunk,0),plane(chunk,1));
    }
  }
  assert.equal(plane(relay.written[1],1)[0]*MOD-1,160);
  assert.equal(outcome(c,'publication'),undefined,'an omitted first source block is not startup padding');
  const draft=outcome(c,'draft');
  assert.equal(draft?.reason,'producer_drop');
  assert.deepEqual(draft.missingPcm,[{first:0,end:0,undeliveredSamples:160}]);
  assert.deepEqual(c.payload,offlinePcm(pcm,16000).slice(160+draft.first,160+draft.end));
  await relay.close();
});

test('review_final a leading omission before a later turn does not contaminate that turn',async t=>{
  const c=nativeRelay(t,{counters:true}),relay=c.attach(1),pcm=rawSignal(60*160);
  await relay.render(zeros(128),zeros(128));
  let rendered=1;
  for(let packet=0;packet<60;packet++) {
    if(packet===10) {
      c.send({type:'arm',id:'R',mode:'hold',owner:'o',session:'s',pressUs:c.timeOriginUs+100000,
        deliveredUs:c.timeOriginUs+100000,frameMapping:{...mark('arm',1536),sourceEpoch:relay.sourceEpoch}});
      c.send({type:'promote',id:'R'});c.send({type:'policy',id:'R',granted:true});
      c.send({type:'release',id:'R',atUs:c.timeOriginUs+250000,
        frameMapping:{...mark('release',4096),sourceEpoch:relay.sourceEpoch}});
      c.send({type:'input-barrier',atUs:c.timeOriginUs+500000});
    }
    await relay.push(16000,pcm.subarray(packet*160,(packet+1)*160),packet*10000);
    await c.advance(10);
    while(rendered<relay.written.length) {
      const chunk=relay.written[rendered++];
      await relay.render(plane(chunk,0),plane(chunk,1));
    }
  }
  const sent=outcome(c,'publication');
  assert.ok(sent,'a proved later opening excludes the old leading omission');
  assert.equal(outcome(c,'draft'),undefined);
  assert.deepEqual(c.payload,offlinePcm(pcm,16000).slice(160+sent.first,160+sent.end));
  await relay.close();
});

test('review_final a pending initial calibration keeps one budget across its handoff',async t=>{
  await import('../../../src/therapy/server/static/capture-v62/mic-capture-clock.js');
  const budget=new NativeCaptureClock.Provider().timeoutMs;
  const c=nativeRelay(t,{workerOffsetUs:419300,clockTimeoutMs:budget,counters:true}),relay=c.attach(1);
  await c.advance(49.2);
  await feedPacket(c,relay,16000,rawSignal(160),383000000000);
  await c.advance(90);
  await feedPacket(c,relay,16000,rawSignal(160),48199);
  assert.equal(c.effects.filter(e=>e.type==='native-relay-clock-needed').length,1,'one in-flight calibration owns the source');
  await c.advance(budget-111);
  assert.equal(c.effects.some(e=>e.type==='fault'),false);
  await c.advance(1);
  const wait=c.effects.find(e=>e.name==='capture.native_clock_wait');
  assert.equal(wait?.outcome,'timeout');
  assert.equal(wait.durationMs,budget,'a handoff cannot replace or extend the first wait');
  await finishReviewedRelay(relay);
});

test('review_final initial TICKS requests calibration only after its span is journaled',async t=>{
  await import('../../../src/therapy/server/static/capture-v62/mic-capture-clock.js');
  t.mock.timers.enable({apis:['setTimeout']});
  t.mock.method(performance,'now',()=>0);
  const saved=globalThis.AudioData;
  globalThis.AudioData=class {constructor(init){Object.assign(this,init);}close(){}};
  t.after(()=>{globalThis.AudioData=saved;});
  const origin=performance.timeOrigin*1000,ticks=383000000000,effects=[];
  let raw,core;
  core=createCaptureCore({host:'test',post(message){
    if(message.type==='effect') {
      effects.push(message.effect);
      if(message.effect.type==='native-relay-clock-needed')core.receive({type:'native-relay-clock',source:1,
        lowerUs:origin-ticks,upperUs:origin-ticks+1000});
    }
  }});
  core.receive({type:'attach',source:1,epoch:'e',timeKind:'render',nativeFrames:true,sourceMarkers:true,
    frameEpoch:'f',sourceEpoch:'s',frameAnchor:0,rate:16000,tailUs:100000,atUs:origin,
    relayTimeOriginUs:origin,relayClockTimeoutMs:new NativeCaptureClock.Provider().timeoutMs,
    readable:new ReadableStream(),relayReadable:new ReadableStream({start(c){raw=c;}}),
    relayWritable:new WritableStream({write(){}})});
  t.after(()=>core.receive({type:'detach',source:1}));
  raw.enqueue({sampleRate:16000,numberOfChannels:1,numberOfFrames:160,timestamp:ticks,
    copyTo(channel){channel.fill(.25);},close(){}});
  await settle();await settle();
  assert.equal(effects.filter(e=>e.type==='native-relay-clock-needed').length,1);
  assert.equal(effects.filter(e=>e.type==='fault').length,0);
  assert.equal(effects.find(e=>e.name==='capture.native_clock_wait')?.outcome,'accepted');
});

test('review_final a leading omission at render frame zero is inside an opening at zero',async t=>{
  const c=nativeRelay(t,{counters:true}),relay=c.attach(1),pcm=rawSignal(40*160);
  nativeHold(c,relay,100000,1600);
  let rendered=1;
  for(let packet=0;packet<40;packet++) {
    await relay.push(16000,pcm.subarray(packet*160,(packet+1)*160),packet*10000);
    await c.advance(10);
    while(rendered<relay.written.length) {
      const chunk=relay.written[rendered++];
      await relay.render(plane(chunk,0),plane(chunk,1));
    }
  }
  assert.equal(outcome(c,'publication'),undefined);
  const draft=outcome(c,'draft');
  assert.equal(draft?.reason,'producer_drop');
  assert.deepEqual(draft.missingPcm,[{first:0,end:0,undeliveredSamples:160}]);
  assert.deepEqual(c.payload,offlinePcm(pcm,16000).slice(160+draft.first,160+draft.end));
  await relay.close();
});

test('review_final an EOF-staged clock is fenced while its writer is pending',async t=>{
  await import('../../../src/therapy/server/static/capture-v62/mic-capture-clock.js');
  let paused=false,gated=false,unblock;
  const held=[];
  const c=nativeRelay(t,{workerOffsetUs:320900,attachedOffsetUs:160100,
    clockTimeoutMs:new NativeCaptureClock.Provider().timeoutMs,counters:true,
    routeCount:reply=>{if(paused)held.push(reply);else reply();},
    gateWrite:()=>gated ? new Promise(resolve=>{unblock=resolve}) : undefined});
  const relay=c.attach(1),pcm=rawSignal(3*480);
  await c.advance(197.2);
  nativeHold({...c,timeOriginUs:c.timeOriginUs+481000},relay,100000,1600);
  for(let packet=0;packet<2;packet++)await feedPacket(c,relay,48000,pcm.subarray(packet*480,(packet+1)*480),
    packet===0 ? 462800 : 472899);
  paused=true;gated=true;
  await relay.push(48000,pcm.subarray(960),185900);
  await c.advance(10);
  await relay.eof();
  assert.equal(typeof unblock,'function','the EOF-staged packet is held in writer.write');
  assert.equal(c.effects.filter(e=>e.type==='fault'&&e.reason==='relay_clock_changed').length,1);
  assert.equal(c.effects.find(e=>e.name==='capture.native_clock_wait')?.outcome,'eof');
  c.send({type:'native-relay-clock',source:1,lowerUs:c.timeOriginUs+23500,upperUs:c.timeOriginUs+24500});
  paused=false;gated=false;unblock();
  for(const reply of held.splice(0))reply();
  for(let n=0;n<6;n++)await settle();
  await relay.play();await relay.render(zeros(128),zeros(128));await relay.close();
  assert.equal(outcome(c,'publication'),undefined);
  assert.ok(outcome(c,'draft'));
  assert.deepEqual(c.payload,offlinePcm(pcm,48000));
});

test('review_final a live rejected source cannot be revived by sound bounds',async t=>{
  const {c,relay,pcm,reply,faults}=await boundedPageClock(t,{packets:40});
  reply(0,1000);
  assert.equal(faults().length,1);
  assert.equal(outcome(c,'publication'),undefined);
  reply();
  assert.equal(outcome(c,'publication'),undefined,'new bounds cannot revoke a source clock failure');
  await finishReviewedRelay(relay);
  assert.ok(outcome(c,'draft'));
  assert.deepEqual(c.payload,offlinePcm(pcm,16000));
});

test('review_final a TICKS rollback reports one clock fault through marked drain teardown',async t=>{
  await import('../../../src/therapy/server/static/capture-v62/mic-capture-clock.js');
  const c=nativeRelay(t,{workerOffsetUs:419300,clockTimeoutMs:new NativeCaptureClock.Provider().timeoutMs,counters:true});
  const relay=c.attach(1),pcm=rawSignal(5*160),ticks=383000000000;
  await c.advance(49.2);
  nativeHold({...c,timeOriginUs:c.timeOriginUs+419300},relay,100000,1600);
  for(let packet=0;packet<5;packet++)await feedPacket(c,relay,16000,pcm.subarray(packet*160,(packet+1)*160),
    ticks+(packet===0 ? 0 : -140000+packet*10000));
  const faults=()=>c.effects.filter(e=>e.type==='fault'&&e.reason==='relay_clock_changed');
  assert.equal(faults().length,1,'the rollback emits one prompt clock fault');
  await relay.render(zeros(128),zeros(128));
  for(let n=0;n<6;n++)await settle();
  assert.equal(c.effects.filter(e=>e.type==='source-ended').length,1,'the marked drain has finished');
  assert.equal(faults().length,1,'drain teardown cannot emit the same clock fault again');
  assert.equal(outcome(c,'publication'),undefined);
  assert.ok(outcome(c,'draft'));
  assert.notEqual(outcome(c,'draft').reason,'deadline');
  assert.deepEqual(c.payload,offlinePcm(pcm,16000));
  await assert.rejects(relay.close(),{code:'ERR_INVALID_STATE'});
});

for (const omitted of [false, true]) {
  test(`final2: first marked render frame is a clean opening with ${omitted ? 'a prior omission' : 'no omission'}`, async t => {
    const c = nativeRelay(t, {counters:true}), relay = c.attach(1), pcm = rawSignal(40 * 160);
    await relay.render(zeros(128), zeros(128));
    await relay.push(16000, pcm.subarray(0, 160), 0);
    await c.advance(10);
    if (!omitted) await relay.play();
    const pressFrame = omitted ? 128 : 288;
    const openingUs = c.timeOriginUs + 10000;
    c.send({type:'arm', id:'R', mode:'hold', owner:'o', session:'s', pressUs:openingUs,
      deliveredUs:c.timeOriginUs, frameMapping:{...mark('arm', pressFrame), sourceEpoch:relay.sourceEpoch}});
    c.send({type:'promote', id:'R'}); c.send({type:'policy', id:'R', granted:true});
    c.send({type:'release', id:'R', atUs:c.timeOriginUs+100000,
      frameMapping:{...mark('release', 1600), sourceEpoch:relay.sourceEpoch}});
    c.send({type:'input-barrier', atUs:c.timeOriginUs+400000});
    let rendered = 1;
    for (let packet = 1; packet < 40; packet++) {
      await relay.push(16000, pcm.subarray(packet*160, (packet+1)*160), packet*10000);
      await c.advance(10);
      while (rendered < relay.written.length) {
        const chunk = relay.written[rendered++];
        await relay.render(plane(chunk,0), plane(chunk,1));
      }
    }
    await relay.close();
    const draft = outcome(c,'draft');
    assert.equal(draft?.reason, undefined, JSON.stringify(draft?.missingPcm));
    const sent = outcome(c,'publication');
    assert.ok(sent);
    assert.deepEqual(c.payload, offlinePcm(pcm,16000).slice(sent.first+(omitted ? 160 : 0), sent.end+(omitted ? 160 : 0)));
  });
}

for (const stagedStep of [100000, -30000]) {
  test(`final2: a witnessed handoff cannot erase a staged ${stagedStep > 0 ? 'forward hole' : 'rollback'}`, async t => {
    await import('../../../src/therapy/server/static/capture-v62/mic-capture-clock.js');
    const offset = 419300, ticks = 383000000000, mappedFirst = 455000;
    const c = nativeRelay(t, {workerOffsetUs:offset, clockTimeoutMs:new NativeCaptureClock.Provider().timeoutMs,counters:true});
    const relay = c.attach(1), pcm = rawSignal(40*160);
    await c.advance(49.2);
    nativeHold({...c,timeOriginUs:c.timeOriginUs+offset}, relay, 220000, 3200);
    await feedPacket(c,relay,16000,pcm.subarray(0,160),ticks);
    c.send({type:'native-relay-clock',source:1,lowerUs:c.timeOriginUs+mappedFirst-ticks,
      upperUs:c.timeOriginUs+mappedFirst+1000-ticks});
    await feedPacket(c,relay,16000,pcm.subarray(160,320),ticks+stagedStep);
    assert.equal(relay.written.length,1,'the second TICKS packet remains staged');
    if (stagedStep > 0) await c.advance(100);
    const worker = mappedFirst + stagedStep + 10000 - offset;
    for (let packet=0;packet<38;packet++) await feedPacket(c,relay,16000,
      pcm.subarray((packet+2)*160,(packet+3)*160),worker+packet*10000);
    const beforeEof = c.effects.map(e=>e.name==='capture.native_clock_wait' ? e.outcome : e.type==='fault' ? e.reason : e.type);
    await finishReviewedRelay(relay);
    if (stagedStep < 0) {
      assert.ok(beforeEof.includes('relay_clock_changed'), 'missing prompt rollback fault: ' + JSON.stringify(beforeEof));
    } else {
      assert.equal(outcome(c,'publication'),undefined,'a 90 ms gap inside the turn must never publish');
      assert.equal(outcome(c,'draft')?.reason,'producer_drop');
    }
  });
}

test('final2: a distinct writer fault survives previously reported clock failure', async t => {
  await import('../../../src/therapy/server/static/capture-v62/mic-capture-clock.js');
  const budget = new NativeCaptureClock.Provider().timeoutMs;
  const c = nativeRelay(t,{workerOffsetUs:419300,clockTimeoutMs:budget,counters:true,rejectWrite:index=>index===1});
  const relay = c.attach(1), ticks = 383000000000;
  await feedPacket(c, relay, 16000, rawSignal(160), ticks);
  c.send({type:'native-relay-clock', source:1, rejected:true});
  await feedPacket(c, relay, 16000, rawSignal(160), ticks+10000);
  await relay.render(zeros(128), zeros(128));
  for(let n=0;n<6;n++) await settle();
  assert.deepEqual(c.effects.filter(e=>e.type==='fault').map(e=>e.reason),['relay_clock_changed','relay_write_error']);
});

test('final2: an EOF-staged handoff accepts sound bounds already cached before EOF', async t => {
  await import('../../../src/therapy/server/static/capture-v62/mic-capture-clock.js');
  const held = [];
  let paused = false;
  const offset = 419300, ticks = 383000000000, firstPage = 455000;
  const c = nativeRelay(t,{workerOffsetUs:offset, counters:true,
    clockTimeoutMs:new NativeCaptureClock.Provider().timeoutMs,
    routeCount:reply=>{if(paused)held.push(reply);else reply();}});
  const relay = c.attach(1), pcm = rawSignal(480);
  await c.advance(49.2);
  nativeHold({...c,timeOriginUs:c.timeOriginUs+offset},relay,50000,800);
  await feedPacket(c,relay,16000,pcm.subarray(0,160),ticks);
  c.send({type:'native-relay-clock',source:1,lowerUs:c.timeOriginUs+firstPage-ticks,
    upperUs:c.timeOriginUs+firstPage+1000-ticks});
  await feedPacket(c,relay,16000,pcm.subarray(160,320),ticks+10000);
  paused = true;
  await relay.push(16000,pcm.subarray(320),firstPage+20000-offset);
  await c.advance(10);
  assert.equal(relay.written.length,2,'the matching WORKER packet is waiting on its count');
  await relay.eof();
  paused = false;
  for (const reply of held.splice(0)) reply();
  for (let n=0;n<6;n++) await settle();
  await relay.play();
  await relay.render(zeros(2560),zeros(2560));
  await relay.close();
  const waits = c.effects.filter(e=>e.name==='capture.native_clock_wait').map(e=>e.outcome);
  assert.equal(waits.at(-1),'accepted',JSON.stringify(waits));
  assert.equal(c.effects.some(e=>e.type==='fault'),false);
  const sent=outcome(c,'publication');
  assert.ok(sent);
  assert.deepEqual(c.payload,offlinePcm(pcm,16000).slice(sent.first,sent.end));
});

for (const loss of [{first:100,end:400,count:1}, {first:5000,end:5200,count:1}]) {
  test(`final2: producer loss at relay ${loss.first} outside the assigned turn preserves publication`, () => {
    const ledger = new TurnLedger(), effects=[];
    const accept = event => effects.push(...ledger.accept({source:1,id:'R',...event}));
    accept({type:'attach',epoch:'e',frameEpoch:'f',sourceEpoch:'s',nativeFrames:true,timeKind:'render',
      rate:16000,atUs:0,tailUs:100000,relayTimeOriginUs:0,rawCounterRequired:true});
    accept({type:'arm',mode:'hold',owner:'o',session:'s',pressUs:32000,deliveredUs:0,frameMapping:mark('arm',512)});
    accept({type:'promote'}); accept({type:'policy',granted:true});
    accept({type:'release',atUs:96000,frameMapping:mark('release',1536)});
    accept({type:'input-barrier',atUs:500000});
    accept({type:'native-raw-span',first:0,end:6400,timestampUs:0,clockEndUs:400000,rate:16000,
      losses:[loss],timestampRealm:'page',clockEpoch:0});
    accept({type:'native-raw-counter',through:6400,discardedFrames:1,losses:[],final:true});
    const pcm = Int16Array.from({length:6400},(_,i)=>-1-i);
    for(let first=0;first<pcm.length;first+=128) accept({type:'read',rate:16000,
      pcm:pcm.slice(first,first+128),frameEpoch:'f',sourceEpoch:'s',frameBlocks:[{...block(first),relayFirst:first}]});
    const sent=effects.find(e=>e.type==='publication');
    assert.ok(sent);
    assert.equal(effects.some(e=>e.type==='draft'),false);
    assert.equal(sent.first,512);
    assert.deepEqual(sent.pcm,pcm.slice(512,tailEnd(1536)));
  });
}

test('final2: Provider refusal follows the surviving source on a shared lease', async t => {
  let fail, releases=0, acquires=0;
  const promise = new Promise((_,reject)=>{fail=reject;});
  const c = await closingClockGraph(t,()=>{acquires++;return {promise,release:async()=>{releases++;}};});
  const old = c.attach();
  c.emit({type:'native-relay-clock-needed',source:old});
  const current = c.attach();
  c.emit({type:'native-relay-clock-needed',source:current});
  fail(new Error('capture_clock_format'));
  await settle();
  assert.equal(acquires,1);
  assert.deepEqual(c.worker.messages.filter(e=>e.type==='native-relay-clock')
    .map(({source,rejected})=>({source,rejected})),[{source:current,rejected:true}]);
  assert.equal(releases,0);
  c.graph.close();
  assert.equal(releases,1);
});

test('a stalled native reader cannot hand a released phrase to the next hold', () => {
  const ledger = new TurnLedger(), effects = [];
  const accept = event => effects.push(...ledger.accept({source:1, id:'A', ...event}));
  accept({type:'attach', epoch:'e', frameEpoch:'f', sourceEpoch:'s', nativeFrames:true, timeKind:'render',
    rate:16000, atUs:0, tailUs:100000, relayTimeOriginUs:0, rawCounterRequired:true});
  const press = (id, pressUs, frame) => {
    accept({type:'arm', id, mode:'hold', owner:'o', session:'s', pressUs, deliveredUs:pressUs,
      frameMapping:mark('arm'+id, frame)});
    accept({type:'promote', id});
    accept({type:'policy', id, granted:true});
  };
  const pcm = Int16Array.from({length:20480}, (_, i) => -1-i);
  const feed = (from, to, afterStall) => {
    for (let first=from; first<to; first+=160) {
      const clockEndUs = (first+160)*62.5;
      accept({type:'native-raw-span', first, end:first+160, timestampUs:first*62.5, clockEndUs,
        readAtUs:afterStall ? Math.max(clockEndUs,900000) : clockEndUs, ordinal:first/160+1,
        rate:16000, losses:[], timestampRealm:'page', clockEpoch:0});
    }
    accept({type:'native-raw-counter', through:to, discardedFrames:0, losses:[]});
    for (let first=from; first<to; first+=128) accept({type:'read', rate:16000,
      pcm:pcm.slice(first,first+128), frameEpoch:'f', sourceEpoch:'s', frameBlocks:[{...block(first),relayFirst:first}]});
  };
  press('A',0,0);
  feed(0,3200,false);
  accept({type:'release', atUs:600000, frameMapping:mark('endA',3200)});
  press('B',850000,3200);
  accept({type:'release', id:'B', atUs:1100000, frameMapping:mark('endB',17600)});
  accept({type:'input-barrier', atUs:1300000});
  feed(3200,pcm.length,true);
  const first = effects.findLast(e => e.type === 'publication' && e.id === 'A');
  assert.equal(first?.end,9600);
  assert.deepEqual(first.pcm,pcm.slice(0,9600));
  accept({type:'published', revision:first.revision});
  const second = effects.findLast(e => e.type === 'publication' && e.id === 'B');
  // 850 ms press less the 20 ms processor allowance at 16 kHz.
  assert.equal(second?.first,13280);
  assert.deepEqual(second.pcm,pcm.slice(13280,second.end));
});

test('final2: producer loss waits for the input barrier before claiming a later turn opening', () => {
  const ledger = new TurnLedger(), effects=[];
  const accept = event => effects.push(...ledger.accept({source:1,id:'R',...event}));
  accept({type:'attach',epoch:'e',frameEpoch:'f',sourceEpoch:'s',nativeFrames:true,timeKind:'render',
    rate:16000,atUs:0,tailUs:100000,relayTimeOriginUs:0,rawCounterRequired:true});
  const arm = (id,frame) => {
    accept({type:'arm',id,mode:'hold',owner:'o',session:'s',pressUs:frame*62.5,
      deliveredUs:0,frameMapping:mark('arm'+id,frame)});
    accept({type:'promote',id}); accept({type:'policy',id,granted:true});
  };
  const release = (id,frame) => accept({type:'release',id,atUs:frame*62.5,frameMapping:mark('release'+id,frame)});
  arm('R',0); release('R',1536);
  const pcm=Int16Array.from({length:7168},(_,i)=>-1-i);
  accept({type:'native-raw-span',first:0,end:pcm.length,timestampUs:0,clockEndUs:pcm.length*62.5,
    rate:16000,losses:[{first:1700,end:1800,count:1}],timestampRealm:'page',clockEpoch:0});
  accept({type:'native-raw-counter',through:pcm.length,discardedFrames:1,losses:[],final:true});
  for(let first=0;first<pcm.length;first+=128) accept({type:'read',rate:16000,
    pcm:pcm.slice(first,first+128),frameEpoch:'f',sourceEpoch:'s',frameBlocks:[{...block(first),relayFirst:first}]});
  const early = effects.find(e=>e.type==='draft' && e.id==='R');
  arm('S',2048); release('S',4800);
  accept({type:'input-barrier',atUs:600000});
  const first = effects.find(e=>e.type==='draft' && e.id==='R');
  const second = effects.find(e=>e.type==='publication' && e.id==='S');
  assert.deepEqual({early:early?.end,firstEnd:first?.end,secondStart:second?.first},{early:undefined,firstEnd:2048,secondStart:2048});
  assert.equal(first.reason,'producer_drop');
  assert.deepEqual(first.pcm,pcm.slice(0,2048));
  assert.deepEqual(second.pcm,pcm.slice(2048,tailEnd(4800)));
});

test('final2: a staged prefix journals each old span once before its handoff and keeps PCM order', async t => {
  await import('../../../src/therapy/server/static/capture-v62/mic-capture-clock.js');
  const original = TurnLedger.prototype.accept, events = [];
  t.mock.method(TurnLedger.prototype, 'accept', function(event) {
    if (event.type==='native-raw-span' || event.type==='native-raw-counter') events.push(event);
    return original.call(this,event);
  });
  const offset=419300, ticks=383000000000, firstPage=455000;
  const c=nativeRelay(t,{workerOffsetUs:offset,counters:true,clockTimeoutMs:new NativeCaptureClock.Provider().timeoutMs});
  const relay=c.attach(1), pcm=rawSignal(640);
  await c.advance(49.2);
  await feedPacket(c,relay,16000,pcm.subarray(0,160),ticks);
  c.send({type:'native-relay-clock',source:1,lowerUs:c.timeOriginUs+firstPage-ticks,
    upperUs:c.timeOriginUs+firstPage+1000-ticks});
  await feedPacket(c,relay,16000,pcm.subarray(160,320),ticks+35000);
  assert.equal(relay.written.length,1);
  await c.advance(40);
  await feedPacket(c,relay,16000,pcm.subarray(320,480),firstPage+45000-offset);
  await feedPacket(c,relay,16000,pcm.subarray(480),firstPage+55000-offset);
  await finishReviewedRelay(relay);
  assert.deepEqual(events.filter(e=>e.type==='native-raw-span').map(e=>[e.first,e.end,e.clockEpoch,e.timestampRealm]),
    [[0,160,0,'ticks'],[160,320,0,'ticks'],[320,480,1,'worker'],[480,640,1,'worker']]);
  assert.ok(events.every(e=>e.type!=='native-raw-counter'||e.discardedFrames===0));
  assert.equal(events.filter(e=>e.final).length,1);
  assert.deepEqual(rawOutput(relay),offlinePcm(pcm,16000));
});

test('final2: producer loss in an earlier draft does not poison an automatic turn lookback', () => {
  const ledger = new TurnLedger(), effects=[];
  const accept = event => effects.push(...ledger.accept({source:1,id:'R',...event}));
  accept({type:'attach',epoch:'e',frameEpoch:'f',sourceEpoch:'s',nativeFrames:true,timeKind:'render',
    rate:16000,atUs:0,tailUs:100000,relayTimeOriginUs:0,rawCounterRequired:true});
  accept({type:'arm',mode:'hold',owner:'o',session:'s',pressUs:0,deliveredUs:0,frameMapping:mark('arm',0)});
  accept({type:'promote'}); accept({type:'policy',granted:true});
  accept({type:'release',atUs:96000,frameMapping:mark('release',1536)});
  accept({type:'arm',id:'S',mode:'auto',owner:'o',session:'s',pressUs:128000,deliveredUs:0,pressSample:2048});
  accept({type:'promote',id:'S'}); accept({type:'policy',id:'S',granted:true});
  accept({type:'release',id:'S',atUs:300000,releaseSample:4800});
  accept({type:'input-barrier',atUs:600000});
  const pcm=Int16Array.from({length:7168},(_,i)=>-1-i);
  accept({type:'native-raw-span',first:0,end:pcm.length,timestampUs:0,clockEndUs:pcm.length*62.5,
    rate:16000,losses:[{first:1700,end:1800,count:1}],timestampRealm:'page',clockEpoch:0});
  accept({type:'native-raw-counter',through:pcm.length,discardedFrames:1,losses:[],final:true});
  for(let first=0;first<pcm.length;first+=128) accept({type:'read',rate:16000,
    pcm:pcm.slice(first,first+128),frameEpoch:'f',sourceEpoch:'s',frameBlocks:[{...block(first),relayFirst:first}]});
  const draft = effects.find(e=>e.type==='draft' && e.id==='R');
  assert.equal(draft?.reason,'producer_drop');
  assert.deepEqual(draft.pcm,pcm.slice(0,2048));
  assert.equal(effects.find(e=>e.type==='draft' && e.id==='S')?.reason,undefined);
  const sent = effects.find(e=>e.type==='publication' && e.id==='S');
  assert.equal(sent?.first,2048);
  assert.deepEqual(sent.pcm,pcm.slice(2048,4800));
});

for (const stagedStep of [35000]) {
  test('final2: an old TICKS span keeps its clock when testing a release-edge gap', async t => {
    await import('../../../src/therapy/server/static/capture-v62/mic-capture-clock.js');
    const offset = 419300, ticks = 383000000000, mappedFirst = 455000;
    const c = nativeRelay(t, {workerOffsetUs:offset, clockTimeoutMs:new NativeCaptureClock.Provider().timeoutMs,counters:true});
    const relay = c.attach(1), pcm = rawSignal(40*160);
    await c.advance(49.2);
    nativeHold({...c,timeOriginUs:c.timeOriginUs+offset}, relay, 100000, 1600);
    await feedPacket(c,relay,16000,pcm.subarray(0,160),ticks);
    c.send({type:'native-relay-clock',source:1,lowerUs:c.timeOriginUs+mappedFirst-ticks,
      upperUs:c.timeOriginUs+mappedFirst+1000-ticks});
    await feedPacket(c,relay,16000,pcm.subarray(160,320),ticks+stagedStep);
    assert.equal(relay.written.length,1,'the second TICKS packet remains staged');
    if (stagedStep > 0) await c.advance(100);
    const worker = mappedFirst + stagedStep + 10000 - offset;
    for (let packet=0;packet<38;packet++) await feedPacket(c,relay,16000,
      pcm.subarray((packet+2)*160,(packet+3)*160),worker+packet*10000);
    const beforeEof = c.effects.map(e=>e.name==='capture.native_clock_wait' ? e.outcome : e.type==='fault' ? e.reason : e.type);
    await finishReviewedRelay(relay);
    if (stagedStep < 0) {
      assert.ok(beforeEof.includes('relay_clock_changed'), 'missing prompt rollback fault: ' + JSON.stringify(beforeEof));
    } else {
      assert.equal(outcome(c,'publication'),undefined,'the old-epoch release-edge gap must not be interpreted using worker bounds');
      assert.equal(outcome(c,'draft')?.reason,'producer_drop');
    }
  });
}


test('final2: a staged TICKS hole resets the 48 kHz sinc before the handoff',async t=>{
  await import('../../../src/therapy/server/static/capture-v62/mic-capture-clock.js');
  const offset=419300,ticks=383000000000,mappedFirst=455000;
  const c=nativeRelay(t,{workerOffsetUs:offset,clockTimeoutMs:new NativeCaptureClock.Provider().timeoutMs,counters:true});
  const relay=c.attach(1),pcm=rawSignal(40*480);
  await c.advance(49.2);
  nativeHold({...c,timeOriginUs:c.timeOriginUs+offset},relay,220000,3200);
  await feedPacket(c,relay,48000,pcm.subarray(0,480),ticks);
  c.send({type:'native-relay-clock',source:1,lowerUs:c.timeOriginUs+mappedFirst-ticks,
    upperUs:c.timeOriginUs+mappedFirst+1000-ticks});
  await feedPacket(c,relay,48000,pcm.subarray(480,960),ticks+100000);
  await c.advance(100);
  const worker=mappedFirst+110000-offset;
  for(let packet=0;packet<38;packet++)await feedPacket(c,relay,48000,
    pcm.subarray((packet+2)*480,(packet+3)*480),worker+packet*10000);
  await finishReviewedRelay(relay);
  assert.equal(outcome(c,'publication'),undefined);
  assert.equal(outcome(c,'draft')?.reason,'producer_drop');
  assert.deepEqual(rawOutput(relay),offlinePcm(pcm.subarray(0,480),48000).concat(offlinePcm(pcm.subarray(480),48000)));
});


test('final2: an unproved successor excludes prior loss from its owned draft reason', () => {
  const ledger = new TurnLedger(), effects=[];
  const accept = event => effects.push(...ledger.accept({source:1,id:'R',...event}));
  accept({type:'attach',epoch:'e',frameEpoch:'f',sourceEpoch:'s',nativeFrames:true,timeKind:'render',
    rate:16000,atUs:0,tailUs:100000,relayTimeOriginUs:0,rawCounterRequired:true});
  accept({type:'arm',mode:'hold',owner:'o',session:'s',pressUs:0,deliveredUs:0,frameMapping:mark('arm',0)});
  accept({type:'promote'}); accept({type:'policy',granted:true});
  accept({type:'release',atUs:96000,frameMapping:mark('release',1536)});
  accept({type:'arm',id:'S',mode:'auto',owner:'o',session:'s',pressUs:128000,deliveredUs:0,pressSample:2048});
  accept({type:'promote',id:'S'}); accept({type:'policy',id:'S',granted:true});
  accept({type:'release',id:'S',atUs:300000,releaseSample:4800});
  accept({type:'input-barrier',atUs:600000});
  const pcm=Int16Array.from({length:7168},(_,i)=>-1-i);
  accept({type:'native-raw-span',first:0,end:pcm.length,timestampUs:0,clockEndUs:pcm.length*62.5,
    rate:16000,losses:[{first:1700,end:1800,count:1}],timestampRealm:'page',clockEpoch:0});
  accept({type:'native-raw-counter',through:pcm.length,discardedFrames:1,losses:[],final:true});
  accept({type:'native-relay-clock-failed'});
  for(let first=0;first<pcm.length;first+=128) accept({type:'read',rate:16000,
    pcm:pcm.slice(first,first+128),frameEpoch:'f',sourceEpoch:'s',frameBlocks:[{...block(first),relayFirst:first}]});
  accept({type:'eof'});
  const draft = effects.find(e=>e.type==='draft' && e.id==='R');
  assert.equal(draft?.reason,'producer_drop');
  assert.deepEqual(draft.pcm,pcm.slice(0,2048));
  const second=effects.find(e=>e.type==='draft' && e.id==='S');
  assert.equal(second?.reason,'source_ended');
  assert.equal(second.first,2048);
  assert.deepEqual(second.pcm,pcm.slice(2048,4800));
});

for (const omitted of [true]) {
  test('final2: a retained fault draft excludes the omission before its opening', async t => {
    const c = nativeRelay(t, {counters:true}), relay = c.attach(1), pcm = rawSignal(40 * 160);
    await relay.render(zeros(128), zeros(128));
    await relay.push(16000, pcm.subarray(0, 160), 0);
    await c.advance(10);
    if (!omitted) await relay.play();
    const pressFrame = omitted ? 128 : 288;
    const openingUs = c.timeOriginUs + 10000;
    c.send({type:'arm', id:'R', mode:'hold', owner:'o', session:'s', pressUs:openingUs,
      deliveredUs:c.timeOriginUs, frameMapping:{...mark('arm', pressFrame), sourceEpoch:relay.sourceEpoch}});
    c.send({type:'promote', id:'R'}); c.send({type:'policy', id:'R', granted:true});
    c.send({type:'release', id:'R', atUs:c.timeOriginUs+100000,
      frameMapping:{...mark('release', 1600), sourceEpoch:relay.sourceEpoch}});
    c.send({type:'input-barrier', atUs:c.timeOriginUs+400000});
    let rendered = 1;
    for (let packet = 1; packet < 40; packet++) {
      await relay.push(16000, pcm.subarray(packet*160, (packet+1)*160), packet*10000);
      await c.advance(10);
      while (rendered < relay.written.length) {
        const chunk = relay.written[rendered++];
        await relay.render(plane(chunk,0), plane(chunk,1));
      }
      if (packet===1) c.send({type:'fault',source:1,reason:'readable_error',atUs:c.timeOriginUs+20000,
        frameMapping:{...mark('fault',256),sourceEpoch:relay.sourceEpoch}});
    }
    await relay.close();
    const draft=outcome(c,'draft');
    assert.ok(draft);
    assert.deepEqual(draft.missingPcm,[]);
    assert.equal(outcome(c,'publication'),undefined);
    assert.deepEqual(c.payload,offlinePcm(pcm,16000).slice(160+draft.first,160+draft.end));
  });
}

for (const calibration of [null,{lowerUs:5000,upperUs:15000}]) {
  test(`final2: leading loss stays in a draft with ${calibration ? 'an uncertain opening' : 'no clock bounds'}`,()=>{
    const ledger=new TurnLedger(),effects=[],ticks=383000000000;
    const accept=event=>effects.push(...ledger.accept({source:1,id:'R',...event}));
    accept({type:'attach',epoch:'e',frameEpoch:'f',sourceEpoch:'s',nativeFrames:true,timeKind:'render',
      rate:16000,atUs:0,tailUs:100000,relayTimeOriginUs:0,rawCounterRequired:true});
    accept({type:'arm',mode:'hold',owner:'o',session:'s',pressUs:20000,deliveredUs:0,frameMapping:mark('arm',128)});
    accept({type:'promote'});accept({type:'policy',granted:true});
    accept({type:'release',atUs:96000,frameMapping:mark('release',1536)});
    accept({type:'input-barrier',atUs:500000});
    accept({type:'native-raw-span',first:0,end:6560,timestampUs:ticks,clockEndUs:ticks+410000,
      rate:16000,losses:[],timestampRealm:'ticks',clockEpoch:0,observedUs:30000});
    if(calibration)accept({type:'native-relay-clock',lowerUs:calibration.lowerUs-ticks,upperUs:calibration.upperUs-ticks});
    accept({type:'native-raw-counter',through:6560,discardedFrames:0,losses:[],final:true});
    const pcm=Int16Array.from({length:6400},(_,i)=>-1-i);
    for(let first=0;first<pcm.length;first+=128)accept({type:'read',rate:16000,
      pcm:pcm.slice(first,first+128),frameEpoch:'f',sourceEpoch:'s',
      frameBlocks:[{...block(first+128),relayFirst:first+160,...(first===0 ? {sourceGap:160} : {})}]});
    accept({type:'eof'});
    assert.equal(effects.some(e=>e.type==='publication'),false);
    const draft=effects.find(e=>e.type==='draft');
    assert.ok(draft);
    assert.deepEqual(draft.missingPcm,[{first:0,end:0,undeliveredSamples:160}]);
    assert.deepEqual(draft.pcm,pcm.slice(draft.first,draft.end));
    assert.notEqual(draft.reason,'deadline');
  });
}

for (const omitted of [true]) {
  test('final2: a frame opening before the omission cannot be excluded by its raw label', async t => {
    const c = nativeRelay(t, {counters:true}), relay = c.attach(1), pcm = rawSignal(40 * 160);
    await relay.render(zeros(128), zeros(128));
    await relay.push(16000, pcm.subarray(0, 160), 0);
    await c.advance(10);
    if (!omitted) await relay.play();
    const pressFrame = 0;
    const openingUs = c.timeOriginUs + 10000;
    c.send({type:'arm', id:'R', mode:'hold', owner:'o', session:'s', pressUs:openingUs,
      deliveredUs:c.timeOriginUs, frameMapping:{...mark('arm', pressFrame), sourceEpoch:relay.sourceEpoch}});
    c.send({type:'promote', id:'R'}); c.send({type:'policy', id:'R', granted:true});
    c.send({type:'release', id:'R', atUs:c.timeOriginUs+100000,
      frameMapping:{...mark('release', 1600), sourceEpoch:relay.sourceEpoch}});
    c.send({type:'input-barrier', atUs:c.timeOriginUs+400000});
    let rendered = 1;
    for (let packet = 1; packet < 40; packet++) {
      await relay.push(16000, pcm.subarray(packet*160, (packet+1)*160), packet*10000);
      await c.advance(10);
      while (rendered < relay.written.length) {
        const chunk = relay.written[rendered++];
        await relay.render(plane(chunk,0), plane(chunk,1));
      }
    }
    await relay.close();
    const draft=outcome(c,'draft');
    assert.equal(draft?.reason,'producer_drop');
    assert.deepEqual(draft.missingPcm,[{first:0,end:0,undeliveredSamples:160}]);
    assert.equal(outcome(c,'publication'),undefined);
    assert.deepEqual(c.payload,offlinePcm(pcm,16000).slice(160+draft.first,160+draft.end));
  });
}


test('final3: a rollback between two staged TICKS packets reports exactly one clock fault', async t => {
  await import('../../../src/therapy/server/static/capture-v62/mic-capture-clock.js');
  const offset = 419300, ticks = 383000000000, mappedFirst = 455000;
  const c = nativeRelay(t, {workerOffsetUs:offset, clockTimeoutMs:new NativeCaptureClock.Provider().timeoutMs,counters:true});
  const relay = c.attach(1), pcm = rawSignal(40*160);
  await c.advance(49.2);
  nativeHold({...c,timeOriginUs:c.timeOriginUs+offset}, relay, 220000, 3200);
  await feedPacket(c,relay,16000,pcm.subarray(0,160),ticks);
  c.send({type:'native-relay-clock',source:1,lowerUs:c.timeOriginUs+mappedFirst-ticks,
    upperUs:c.timeOriginUs+mappedFirst+1000-ticks});
  await feedPacket(c,relay,16000,pcm.subarray(160,320),ticks+35000);
  await feedPacket(c,relay,16000,pcm.subarray(320,480),ticks-30000);
  assert.equal(relay.written.length,1,'both TICKS packets remain staged');
  const worker = mappedFirst - 20000 - offset;
  for (let packet=0; packet<37; packet++) await feedPacket(c,relay,16000,
    pcm.subarray((packet+3)*160,(packet+4)*160),worker+packet*10000);
  await finishReviewedRelay(relay);
  assert.deepEqual({
    clockFaults:c.effects.filter(e=>e.type==='fault' && e.reason==='relay_clock_changed').length,
    published:!!outcome(c,'publication'),
  },{clockFaults:1,published:false});
});

test('final3: an interrupted hold retains its explicit reader fault with an owned raw drop', () => {
  const ledger = new TurnLedger(), effects = [];
  const accept = event => effects.push(...ledger.accept({source:1,id:'R',...event}));
  accept({type:'attach',epoch:'e',frameEpoch:'f',sourceEpoch:'s',nativeFrames:true,timeKind:'render',
    rate:16000,atUs:0,tailUs:100000,relayTimeOriginUs:0,rawCounterRequired:true});
  accept({type:'arm',mode:'hold',owner:'o',session:'s',pressUs:0,deliveredUs:0,frameMapping:mark('arm',0)});
  accept({type:'promote'}); accept({type:'policy',granted:true});
  const pcm = Int16Array.from({length:2048},(_,i)=>-1-i);
  accept({type:'native-raw-span',first:0,end:pcm.length,timestampUs:0,clockEndUs:128000,
    rate:16000,losses:[{first:511,end:512,count:1}],timestampRealm:'page',clockEpoch:0});
  accept({type:'native-raw-counter',through:pcm.length,discardedFrames:1,losses:[],final:true});
  for(let first=0;first<pcm.length;first+=128) accept({type:'read',rate:16000,
    pcm:pcm.slice(first,first+128),frameEpoch:'f',sourceEpoch:'s',frameBlocks:[{...block(first),relayFirst:first}]});
  accept({type:'fault',reason:'readable_error',atUs:112000,frameMapping:mark('fault',1792)});
  accept({type:'eof'});
  assert.deepEqual(effects.filter(e=>e.type==='draft').map(e=>e.reason), ['readable_error']);
});


test('final3: a forward hole between staged TICKS packets stays a loss', async t => {
  await import('../../../src/therapy/server/static/capture-v62/mic-capture-clock.js');
  const offset = 419300, ticks = 383000000000, mappedFirst = 455000;
  const c = nativeRelay(t, {workerOffsetUs:offset, clockTimeoutMs:new NativeCaptureClock.Provider().timeoutMs,counters:true});
  const relay = c.attach(1), pcm = rawSignal(40*160);
  await c.advance(49.2);
  nativeHold({...c,timeOriginUs:c.timeOriginUs+offset}, relay, 220000, 3200);
  await feedPacket(c,relay,16000,pcm.subarray(0,160),ticks);
  c.send({type:'native-relay-clock',source:1,lowerUs:c.timeOriginUs+mappedFirst-ticks,
    upperUs:c.timeOriginUs+mappedFirst+1000-ticks});
  await feedPacket(c,relay,16000,pcm.subarray(160,320),ticks+35000);
  await feedPacket(c,relay,16000,pcm.subarray(320,480),ticks+145000);
  assert.equal(relay.written.length,1,'both TICKS packets remain staged');
  await c.advance(130);
  const worker = mappedFirst + 155000 - offset;
  for (let packet=0; packet<37; packet++) await feedPacket(c,relay,16000,
    pcm.subarray((packet+3)*160,(packet+4)*160),worker+packet*10000);
  await finishReviewedRelay(relay);
  assert.deepEqual({
    clockFaults:c.effects.filter(e=>e.type==='fault' && e.reason==='relay_clock_changed').length,
    published:!!outcome(c,'publication'),
  },{clockFaults:0,published:false});
  assert.deepEqual(rawOutput(relay),offlinePcm(pcm,16000));
});

test('final3: a staged TICKS burst that catches up before handoff stays clean', async t => {
  await import('../../../src/therapy/server/static/capture-v62/mic-capture-clock.js');
  const offset = 419300, ticks = 383000000000, mappedFirst = 455000;
  const c = nativeRelay(t, {workerOffsetUs:offset, clockTimeoutMs:new NativeCaptureClock.Provider().timeoutMs,counters:true});
  const relay = c.attach(1), pcm = rawSignal(40*160);
  await c.advance(49.2);
  nativeHold({...c,timeOriginUs:c.timeOriginUs+offset}, relay, 220000, 3200);
  await feedPacket(c,relay,16000,pcm.subarray(0,160),ticks);
  c.send({type:'native-relay-clock',source:1,lowerUs:c.timeOriginUs+mappedFirst-ticks,
    upperUs:c.timeOriginUs+mappedFirst+1000-ticks});
  await feedPacket(c,relay,16000,pcm.subarray(160,320),ticks+35000);
  await feedPacket(c,relay,16000,pcm.subarray(320,480),ticks+20000);

  const worker = mappedFirst + 30000 - offset;
  for (let packet=0; packet<37; packet++) await feedPacket(c,relay,16000,
    pcm.subarray((packet+3)*160,(packet+4)*160),worker+packet*10000);
  await finishReviewedRelay(relay);
  assert.deepEqual({
    clockFaults:c.effects.filter(e=>e.type==='fault' && e.reason==='relay_clock_changed').length,
    published:!!outcome(c,'publication'),
  },{clockFaults:0,published:true});
  assert.deepEqual(rawOutput(relay),offlinePcm(pcm,16000));
});


test('final3: a released hold retains its explicit reader fault with an owned raw drop', () => {
  const ledger = new TurnLedger(), effects = [];
  const accept = event => effects.push(...ledger.accept({source:1,id:'R',...event}));
  accept({type:'attach',epoch:'e',frameEpoch:'f',sourceEpoch:'s',nativeFrames:true,timeKind:'render',
    rate:16000,atUs:0,tailUs:100000,relayTimeOriginUs:0,rawCounterRequired:true});
  accept({type:'arm',mode:'hold',owner:'o',session:'s',pressUs:0,deliveredUs:0,frameMapping:mark('arm',0)});
  accept({type:'promote'}); accept({type:'policy',granted:true});
  const pcm = Int16Array.from({length:2048},(_,i)=>-1-i);
  accept({type:'native-raw-span',first:0,end:pcm.length,timestampUs:0,clockEndUs:128000,
    rate:16000,losses:[{first:511,end:512,count:1}],timestampRealm:'page',clockEpoch:0});
  accept({type:'native-raw-counter',through:pcm.length,discardedFrames:1,losses:[],final:true});
  for(let first=0;first<pcm.length;first+=128) accept({type:'read',rate:16000,
    pcm:pcm.slice(first,first+128),frameEpoch:'f',sourceEpoch:'s',frameBlocks:[{...block(first),relayFirst:first}]});
  accept({type:'release',atUs:96000,frameMapping:mark('release',1536)});
  accept({type:'fault',reason:'readable_error',atUs:112000,frameMapping:mark('fault',1792)});
  accept({type:'eof'});
  assert.deepEqual(effects.filter(e=>e.type==='draft').map(e=>e.reason), ['readable_error']);
});


test('final3: an explicit reader fault keeps the owned-loss continuity metadata', () => {
  const ledger = new TurnLedger(), effects = [];
  const accept = event => effects.push(...ledger.accept({source:1,id:'R',...event}));
  accept({type:'attach',epoch:'e',frameEpoch:'f',sourceEpoch:'s',nativeFrames:true,timeKind:'render',
    rate:16000,atUs:0,tailUs:100000,relayTimeOriginUs:0,rawCounterRequired:true});
  accept({type:'arm',mode:'hold',owner:'o',session:'s',pressUs:0,deliveredUs:0,frameMapping:mark('arm',0)});
  accept({type:'promote'}); accept({type:'policy',granted:true});
  const pcm = Int16Array.from({length:2048},(_,i)=>-1-i);
  accept({type:'native-raw-span',first:0,end:pcm.length,timestampUs:0,clockEndUs:128000,
    rate:16000,losses:[{first:511,end:512,count:1}],timestampRealm:'page',clockEpoch:0});
  accept({type:'native-raw-counter',through:pcm.length,discardedFrames:1,losses:[],final:true});
  for(let first=0;first<pcm.length;first+=128) accept({type:'read',rate:16000,
    pcm:pcm.slice(first,first+128),frameEpoch:'f',sourceEpoch:'s',frameBlocks:[{...block(first),relayFirst:first}]});
  accept({type:'fault',reason:'readable_error',atUs:112000,frameMapping:mark('fault',1792)});
  accept({type:'eof'});
  const draft=effects.find(e=>e.type==='draft');
  assert.equal(draft?.reason,'readable_error');
  assert.equal(draft.continuity,'unconfirmed');
  assert.deepEqual(draft.pcm,pcm.slice(draft.first,draft.end));
});


function ledgerHold(mode, pendingCutoff) {
  const ledger=new TurnLedger(), effects=[];
  const accept=event=>effects.push(...ledger.accept({source:1,id:'R',...event}));
  accept({type:'attach',epoch:'e',frameEpoch:'f',sourceEpoch:'s',nativeFrames:true,timeKind:'render',
    rate:16000,atUs:0,tailUs:100000,relayTimeOriginUs:0,rawCounterRequired:true});
  accept({type:'arm',mode:'hold',owner:'o',session:'s',pressUs:0,deliveredUs:0,frameMapping:mark('arm',0)});
  accept({type:'promote'});
  accept({type:'policy',granted:true});
  const pcm=Int16Array.from({length:2048},(_,i)=>-1-i);
  accept({type:'native-raw-span',first:0,end:pcm.length,timestampUs:0,clockEndUs:128000,
    rate:16000,losses:[],timestampRealm:'page',clockEpoch:0});
  for (let first=0;first<pcm.length;first+=128) accept({type:'read',rate:16000,
    pcm:pcm.slice(first,first+128),frameEpoch:'f',sourceEpoch:'s',frameBlocks:[{...block(first),relayFirst:first}]});
  if (mode==='released') accept({type:'release',atUs:96000,frameMapping:mark('release',1536)});
  if (mode==='interrupted') accept({type:'interrupt',atUs:112000,frameMapping:mark('interrupt',1792)});
  const cutoff=mark('cutoff',1792);
  if (pendingCutoff) accept({type:'source-cutoff',frameMapping:{...cutoff,mappingPending:true}});
  return {accept,effects,pcm,cutoff};
}

const terminalEvents={
  drop:{type:'native-raw-counter',through:2048,discardedFrames:1,
    losses:[{first:511,end:512,count:1}],final:true},
  fault:{type:'fault',reason:'readable_error',atUs:112000,frameMapping:mark('fault',1792)},
  eof:{type:'eof'},
};

for (const termination of ['EOF','a sustained TICKS burst']) {
  test(`final4: an internal staged rollback reports once when settled by ${termination}`, async t => {
    await import('../../../src/therapy/server/static/capture-v62/mic-capture-clock.js');
    const offset=419300,ticks=383000000000,mappedFirst=455000;
    const c=nativeRelay(t,{workerOffsetUs:offset,clockTimeoutMs:new NativeCaptureClock.Provider().timeoutMs,counters:true});
    const relay=c.attach(1),pcm=rawSignal(800);
    await c.advance(49.2);
    nativeHold({...c,timeOriginUs:c.timeOriginUs+offset},relay,220000,3200);
    await feedPacket(c,relay,16000,pcm.subarray(0,160),ticks);
    c.send({type:'native-relay-clock',source:1,lowerUs:c.timeOriginUs+mappedFirst-ticks,
      upperUs:c.timeOriginUs+mappedFirst+1000-ticks});
    await feedPacket(c,relay,16000,pcm.subarray(160,320),ticks+35000);
    await feedPacket(c,relay,16000,pcm.subarray(320,480),ticks-30000);
    assert.equal(relay.written.length,1,'both TICKS packets are staged');
    if (termination!=='EOF') {
      for (let packet=3;packet<5;packet++) await feedPacket(c,relay,16000,
        pcm.subarray(packet*160,(packet+1)*160),ticks+(packet-5)*10000);
    }
    await finishReviewedRelay(relay);
    assert.deepEqual({
      faults:c.effects.filter(e=>e.type==='fault').map(e=>e.reason),
      published:!!outcome(c,'publication'),
    },{faults:['relay_clock_changed'],published:false});
  });
}

test('final4: a released hold retains a reader fault with a pending release mark beyond delivered PCM', () => {
  const {accept,effects,pcm}=ledgerHold('held',false);
  accept(terminalEvents.drop);
  accept({type:'release',atUs:160000,frameMapping:{...mark('release',2560),mappingPending:true}});
  accept(terminalEvents.fault);
  accept(terminalEvents.eof);
  const drafts=effects.filter(e=>e.type==='draft');
  assert.equal(drafts.length,1);
  assert.equal(drafts[0].continuity,'unconfirmed');
  assert.deepEqual(drafts[0].pcm,pcm.slice(drafts[0].first,drafts[0].end));
  assert.equal(drafts[0].reason,'readable_error');
});

test('final4: an unproved release at the hard deadline retains known processor loss', () => {
  const {accept,effects}=ledgerHold('held',false);
  accept(terminalEvents.drop);
  accept({type:'release',atUs:160000,frameMapping:mark('release',2560)});
  accept({type:'deadline',atUs:11_000_000});
  const drafts=effects.filter(e=>e.type==='draft');
  assert.equal(drafts.length,1);
  assert.equal(drafts[0].continuity,'unconfirmed');
  assert.equal(drafts[0].reason,'producer_drop');
});

const rule4ReasonSources=[
  {name:'none',drop:false,fault:null},
  {name:'producer_drop',drop:true,fault:null},
  ...['readable_error','relay_clock_changed'].flatMap(fault=>[
    {name:fault,drop:false,fault},{name:fault+'+producer_drop',drop:true,fault},
  ]),
];
for(const path of ['release','eof','burst','deadline','interrupt','cancel'])
for(const evidence of rule4ReasonSources)for(const pending of [false,true]) {
  test(`matrix4 R2 ${path} ${evidence.name} pending-end=${pending}`,()=>{
    const ledger=new TurnLedger(),effects=[];
    const accept=event=>effects.push(...ledger.accept({source:1,id:'R',...event}));
    const pcm=Int16Array.from({length:4096},(_,i)=>-1-i);
    accept({type:'attach',epoch:'e',frameEpoch:'f',sourceEpoch:'s',nativeFrames:true,timeKind:'render',
      rate:16000,atUs:0,tailUs:100000,relayTimeOriginUs:0,rawCounterRequired:true});
    accept({type:'arm',mode:'hold',owner:'o',session:'s',pressUs:0,deliveredUs:0,frameMapping:mark('arm',0)});
    accept({type:'promote'});accept({type:'policy',granted:true});
    accept({type:'native-raw-span',first:0,end:pcm.length,timestampUs:0,clockEndUs:256000,
      rate:16000,losses:[],timestampRealm:'page',clockEpoch:0});
    const read=(first,end)=>{
      for(let at=first;at<end;at+=128)accept({type:'read',rate:16000,pcm:pcm.slice(at,at+128),
        frameEpoch:'f',sourceEpoch:'s',frameBlocks:[{...block(at),relayFirst:at}]});
    };
    read(0,path==='burst' ? 2048 : pcm.length);
    const unproved=pending||path==='deadline';
    const ending={...mark('end',unproved ? 7680 : path==='interrupt' ? 1792 : 1536),
      ...(pending ? {mappingPending:true} : {})};
    if(path==='interrupt')accept({type:'interrupt',atUs:unproved ? 480000 : 112000,frameMapping:ending});
    else accept({type:'release',atUs:unproved ? 480000 : 96000,frameMapping:ending});
    if(path==='cancel')accept({type:'cancel',atUs:112000,frameMapping:mark('cancel',1792)});
    accept({type:'native-raw-counter',through:pcm.length,discardedFrames:Number(evidence.drop),
      losses:evidence.drop ? [{first:511,end:512,count:1}] : [],final:true});
    if(evidence.fault)accept({type:'fault',reason:evidence.fault,atUs:112000,
      frameMapping:path==='interrupt' ? ending : mark('fault',1792)});
    if(path==='deadline')accept({type:'deadline',atUs:11_000_000});
    else if(path==='burst'){
      accept({type:'input-barrier',atUs:1_000_000});read(2048,pcm.length);
      if(pending)accept({type:'eof'});
    }else if(path==='release'){
      accept({type:'input-barrier',atUs:1_000_000});
      if(pending)accept({type:'eof'});
    }else accept({type:'eof'});
    const terminal=effects.filter(e=>['draft','publication','discarded'].includes(e.type));
    assert.equal(terminal.length,1,JSON.stringify(terminal.map(e=>[e.type,e.reason])));
    const [cut]=terminal;
    if(path==='cancel'){
      assert.equal(cut.type,'discarded');
      return;
    }
    if(!unproved&&!evidence.drop&&!evidence.fault&&['release','eof','burst'].includes(path)){
      assert.equal(cut.type,'publication');
    }else{
      assert.equal(cut.type,'draft');
      const endReason=path==='deadline' ? pending ? 'frame_mapping_unknown' : 'deadline'
        : unproved ? 'source_ended' : null;
      assert.equal(cut.reason,evidence.fault ?? (evidence.drop ? 'producer_drop' : endReason ?? 'source_ended'));
      assert.equal(cut.continuity,evidence.drop ? 'unconfirmed' : 'unverified');
    }
    assert.deepEqual(cut.pcm,pcm.slice(cut.first,cut.end));
  });
}

for(const path of ['release','eof','burst'])for(const pending of [false,true]) {
  test(`matrix4 clean ${path} ${pending ? 'resolved' : 'valid'} release proof publishes exact PCM`,()=>{
    const ledger=new TurnLedger(),effects=[],pcm=Int16Array.from({length:16384},(_,i)=>-1-i);
    const accept=event=>effects.push(...ledger.accept({source:1,id:'R',...event}));
    accept({type:'attach',epoch:'e',frameEpoch:'f',sourceEpoch:'s',nativeFrames:true,timeKind:'render',
      rate:16000,atUs:0,tailUs:100000,relayTimeOriginUs:0,rawCounterRequired:true});
    accept({type:'arm',mode:'hold',owner:'o',session:'s',pressUs:0,deliveredUs:0,frameMapping:mark('arm',0)});
    accept({type:'promote'});accept({type:'policy',granted:true});
    const release=mark('release',pending ? 7680 : 1536);
    accept({type:'release',atUs:pending ? 480000 : 96000,
      frameMapping:{...release,...(pending ? {mappingPending:true} : {})}});
    accept({type:'native-raw-span',first:0,end:pcm.length,timestampUs:0,clockEndUs:1024000,
      rate:16000,losses:[],timestampRealm:'page',clockEpoch:0});
    accept({type:'native-raw-counter',through:pcm.length,discardedFrames:0,losses:[],final:true});
    if(path==='burst'){
      if(pending)accept({type:'frame-mapping',markId:release.markId,frameMapping:release});
      accept({type:'input-barrier',atUs:2_000_000});
    }
    for(let first=0;first<pcm.length;first+=128)accept({type:'read',rate:16000,pcm:pcm.slice(first,first+128),
      frameEpoch:'f',sourceEpoch:'s',frameBlocks:[{...block(first),relayFirst:first}]});
    if(path==='eof')accept({type:'eof'});
    if(pending&&path!=='burst')accept({type:'frame-mapping',markId:release.markId,frameMapping:release});
    if(path!=='eof')accept({type:'input-barrier',atUs:2_000_000});
    assert.equal(effects.some(e=>e.type==='draft'),false);
    const sent=effects.find(e=>e.type==='publication');
    assert.ok(sent);
    assert.deepEqual(sent.pcm,pcm.slice(sent.first,sent.end));
  });
}

for(const path of ['release','eof','burst','deadline','interrupt','cancel'])
for(const caughtUp of [false,true]) {
  test(`matrix4 R1 ${path} ${caughtUp ? 'catch-up' : 'rollback'}`,async t=>{
    await import('../../../src/therapy/server/static/capture-v62/mic-capture-clock.js');
    const offset=419300,ticks=383000000000,mappedFirst=455000;
    const events=[],original=TurnLedger.prototype.accept;
    t.mock.method(TurnLedger.prototype,'accept',function(event){events.push(event);return original.call(this,event);});
    const c=nativeRelay(t,{workerOffsetUs:offset,counters:true,clockTimeoutMs:new NativeCaptureClock.Provider().timeoutMs});
    const relay=c.attach(1),pcm=rawSignal(40*160),pressUs=c.timeOriginUs+offset;
    const mapping=(name,frame)=>({...mark(name,frame),sourceEpoch:relay.sourceEpoch});
    c.send({type:'arm',id:'R',mode:'hold',owner:'o',session:'s',pressUs,deliveredUs:pressUs,
      frameMapping:mapping('arm',0)});c.send({type:'promote',id:'R'});c.send({type:'policy',id:'R',granted:true});
    const release={type:'release',id:'R',atUs:pressUs+220000,frameMapping:mapping('release',3200)};
    if(path==='eof'||path==='burst')c.send(release);
    await c.advance(49.2);
    await feedPacket(c,relay,16000,pcm.subarray(0,160),ticks);
    c.send({type:'native-relay-clock',source:1,lowerUs:c.timeOriginUs+mappedFirst-ticks,
      upperUs:c.timeOriginUs+mappedFirst+1000-ticks});
    await feedPacket(c,relay,16000,pcm.subarray(160,320),ticks+35000);
    await feedPacket(c,relay,16000,pcm.subarray(320,480),ticks+(caughtUp ? 20000 : -30000));
    const faults=()=>c.effects.filter(e=>e.type==='fault'&&e.reason==='relay_clock_changed');
    if(path==='release'){
      const written=relay.written.length,from=events.length;
      c.send(release);c.send(release);
      assert.equal(relay.written.length,written,'preflight never writes staged PCM');
      assert.deepEqual(events.slice(from).map(e=>e.type),['release','release'],'preflight never journals or reorders input');
      assert.equal(faults().length,Number(!caughtUp),'repeated preflight reports only once');
      c.send({type:'input-barrier',atUs:pressUs+1_000_000});
    }else if(path==='deadline'){
      c.send({...release});
      c.send({type:'deadline',id:'R',atUs:pressUs+11_000_000});
      assert.equal(faults().length,Number(!caughtUp));
    }else if(path==='interrupt'){
      c.send({type:'interrupt',atUs:pressUs+220000,frameMapping:mapping('interrupt',3200)});
      assert.equal(faults().length,Number(!caughtUp));
    }else if(path==='cancel'){
      c.send({type:'cancel',id:'R',atUs:pressUs+220000,frameMapping:mapping('cancel',3200)});
      assert.equal(faults().length,Number(!caughtUp));
    }
    let packets=3;
    if(['release','burst'].includes(path)||caughtUp&&path==='eof'){
      if(path==='burst')c.send({type:'input-barrier',atUs:pressUs+1_000_000});
      for(let packet=3;packet<40;packet++){
        await feedPacket(c,relay,16000,pcm.subarray(packet*160,(packet+1)*160),
          ticks+(caughtUp ? packet : packet-5)*10000);
      }
      packets=40;
    }
    await finishReviewedRelay(relay);
    assert.equal(faults().length,Number(!caughtUp),'later draining uses the same latch');
    assert.deepEqual(rawOutput(relay),offlinePcm(pcm.subarray(0,packets*160),16000),'all staged PCM stays ordered');
    if(!caughtUp||['deadline','interrupt','cancel'].includes(path))assert.equal(outcome(c,'publication'),undefined);
    else{
      const sent=outcome(c,'publication');assert.ok(sent);
      assert.deepEqual(c.payload,offlinePcm(pcm,16000).slice(sent.first,sent.end));
    }
    if(path==='cancel'){
      assert.equal(c.effects.filter(e=>e.type==='discarded'&&e.id==='R').length,1);
      assert.equal(outcome(c,'draft'),undefined);
    }
  });
}

test('matrix4 R1 id-scoped preflight leaves another source staged and its query is read-only',async t=>{
  await import('../../../src/therapy/server/static/capture-v62/mic-capture-clock.js');
  const original=TurnLedger.prototype.accept,events=[];let ledger;
  t.mock.method(TurnLedger.prototype,'accept',function(event){ledger=this;events.push(event);return original.call(this,event);});
  const offset=419300,ticks=383000000000;
  const c=nativeRelay(t,{workerOffsetUs:offset,counters:true,clockTimeoutMs:new NativeCaptureClock.Provider().timeoutMs});
  const pcm=rawSignal(480),pressUs=c.timeOriginUs+offset;
  const arm=(id,relay)=>{
    c.send({type:'arm',id,mode:'hold',owner:'o',session:'s',pressUs,deliveredUs:pressUs,
      frameMapping:{...mark('arm'+id,0),sourceEpoch:relay.sourceEpoch}});
    c.send({type:'promote',id});c.send({type:'policy',id,granted:true});
  };
  const stage=async relay=>{
    await feedPacket(c,relay,16000,pcm.subarray(0,160),ticks);
    c.send({type:'native-relay-clock',source:relay.source,lowerUs:c.timeOriginUs+455000-ticks,
      upperUs:c.timeOriginUs+456000-ticks});
    await feedPacket(c,relay,16000,pcm.subarray(160,320),ticks+35000);
    await feedPacket(c,relay,16000,pcm.subarray(320),ticks-30000);
  };
  const first=c.attach(1);arm('A',first);
  c.send({type:'release',id:'A',atUs:pressUs+220000,
    frameMapping:{...mark('releaseA',3200),sourceEpoch:first.sourceEpoch}});
  await c.advance(49.2);await stage(first);
  const second=c.attach(2);arm('B',second);await stage(second);
  const faults=source=>c.effects.filter(e=>e.type==='fault'&&e.reason==='relay_clock_changed'&&e.source===source);
  c.send({type:'deadline',id:'A',atUs:pressUs+11_000_000});
  assert.equal(faults(1).length,1);
  assert.equal(faults(2).length,0,'A must not inspect or fault B');
  assert.equal(second.written.length,1);
  const count=events.length;
  assert.equal(ledger.sourceForTurn('A'),null);
  assert.equal(ledger.sourceForTurn('B'),2);
  assert.equal(ledger.sourceForTurn('B'),2);
  assert.equal(events.length,count,'sourceForTurn has no ledger side effects');
  await finishReviewedRelay(first);
  assert.equal(faults(1).length,1,'A drain reuses the same fault latch');
  assert.equal(faults(2).length,0);
  c.send({type:'cancel',id:'B',atUs:pressUs+220000,
    frameMapping:{...mark('cancelB',3200),sourceEpoch:second.sourceEpoch}});
  assert.equal(faults(2).length,1);
  c.send({type:'detach',source:2});await settle();await settle();
  assert.equal(faults(2).length,1,'retirement after preflight still reports once');
  assert.equal(c.effects.filter(e=>e.type==='discarded'&&e.id==='B').length,1);
  assert.equal(c.effects.some(e=>(e.type==='draft'||e.type==='publication')&&e.id==='B'),false);
  assert.deepEqual(rawOutput(second),offlinePcm(pcm.subarray(0,160),16000),'preflight never consumes or writes B');
});

test('matrix4 R1 retirement detects a staged rollback without a turn or earlier preflight',async t=>{
  await import('../../../src/therapy/server/static/capture-v62/mic-capture-clock.js');
  const ticks=383000000000,c=nativeRelay(t,{workerOffsetUs:419300,counters:true,
    clockTimeoutMs:new NativeCaptureClock.Provider().timeoutMs});
  const relay=c.attach(1),pcm=rawSignal(480);
  await c.advance(49.2);
  await feedPacket(c,relay,16000,pcm.subarray(0,160),ticks);
  c.send({type:'native-relay-clock',source:1,lowerUs:c.timeOriginUs+455000-ticks,upperUs:c.timeOriginUs+456000-ticks});
  await feedPacket(c,relay,16000,pcm.subarray(160,320),ticks+35000);
  await feedPacket(c,relay,16000,pcm.subarray(320),ticks-30000);
  c.send({type:'detach',source:1});c.send({type:'detach',source:1});
  await settle();await settle();
  assert.equal(c.effects.filter(e=>e.type==='fault'&&e.reason==='relay_clock_changed').length,1);
  assert.deepEqual(rawOutput(relay),offlinePcm(pcm.subarray(0,160),16000));
  assert.equal(c.effects.some(e=>e.type==='publication'||e.type==='draft'),false);
});

test('matrix4 R2 source cutoff is an unproved end below owned producer loss',()=>{
  const {accept,effects,pcm}=ledgerHold('held',false);
  accept(terminalEvents.drop);
  accept({type:'source-cutoff',frameMapping:mark('cutoff',1792)});
  accept({type:'release',atUs:160000,frameMapping:{...mark('release',2560),mappingPending:true}});
  accept(terminalEvents.eof);
  const draft=effects.find(e=>e.type==='draft');
  assert.equal(draft?.reason,'producer_drop');
  assert.equal(draft.continuity,'unconfirmed');
  assert.deepEqual(draft.pcm,pcm.slice(draft.first,draft.end));
});


{
const MOD=2**24;
const tags=(first,length)=>Float32Array.from({length},(_,i)=>((first+i)%MOD+1)/MOD);
const block=first=>({epoch:'f',sourceEpoch:'s',firstFrame:first,rawFirstFrame:first,length:128,present:true});
const mark=(id,frame)=>({epoch:'f',sourceEpoch:'s',markId:id,frameLow:frame,frameHigh:frame,lowerKnown:true,mappingValid:true});
const settle=()=>new Promise(setImmediate);
const zeros=length=>new Float32Array(length);
const plane=(chunk,index)=>Array.from(chunk.data.subarray(index*chunk.numberOfFrames,(index+1)*chunk.numberOfFrames));
function nativeRelay(t, {rejectWrite, gateWrite, counters = false, workerOffsetUs = 0, attachedOffsetUs = 0, clockTimeoutMs, routeCount, onEffect} = {}) {
  t.mock.timers.enable({apis:['setTimeout']});
  let elapsed = 0;
  t.mock.method(performance, 'now', () => elapsed + Math.max(0, -workerOffsetUs) / 1000);
  const savedAudioData = globalThis.AudioData;
  globalThis.AudioData = class {
    constructor(init) { Object.assign(this, init); }
    close() {}
  };
  t.after(() => { globalThis.AudioData = savedAudioData; });
  const timeOriginUs = performance.timeOrigin * 1000 - workerOffsetUs;
  const effects = [], payload = [];
  const core = createCaptureCore({host:workerOffsetUs ? 'worker' : 'test', post(message) {
    if (message.type === 'effect' || message.type === 'effect-start') {
      effects.push(message.effect);
      onEffect?.(message.effect);
    }
    if (message.type === 'pcm') {
      payload.push(...message.pcm);
      core.receive({type:'pcm-accepted', id:message.id});
    }
  }});
  const send = event => core.receive(event);
  const advance = async ms => {
    elapsed += ms;
    t.mock.timers.tick(ms);
    await settle();
    await settle();
  };

  const attach = source => {
    const frameEpoch = 'f', sourceEpoch = 'source-' + source;
    let raw, input, rendered = 0, discardedFrames = 0, rawFrames = 0, queuedFrames = 0;
    const written = [];
    let aborted = 0;
    const counter = counters ? new MessageChannel() : null;
    if (counter) {
      counter.port1.onmessage = ({data}) => {
        const sample = () => data === "snapshot"
          ? {count:discardedFrames, total:rawFrames + queuedFrames + discardedFrames, live:true}
          : discardedFrames;
        const receipt = sample();
        const reply = () => counter.port1.postMessage(receipt);
        if (routeCount) routeCount(reply, () => counter.port1.postMessage(sample()));
        else reply();
      };
      t.after(() => { counter.port1.close(); counter.port2.close(); });
    }
    send({type:'attach', source, epoch:sourceEpoch, timeKind:'render', nativeFrames:true, sourceMarkers:true,
      frameEpoch, sourceEpoch, frameAnchor:0, rate:16000, tailUs:100000, atUs:timeOriginUs + Math.max(0, workerOffsetUs) + attachedOffsetUs,
      relayTimeOriginUs:timeOriginUs, relayClockTimeoutMs:clockTimeoutMs, relayCounterPort:counter?.port2,
      readable:new ReadableStream({start(controller) { input = controller; }}),
      relayReadable:new ReadableStream({start(controller) { raw = controller; }}),
      relayWritable:new WritableStream({
        write(frame) {
          if (rejectWrite?.(written.length)) throw new Error('generator write rejected');
          written.push(frame);
          return gateWrite?.(written.length, frame);
        },
        abort() {
          aborted++;
        },
      })});
    t.after(() => send({type:'detach', source}));
    const push = async (sampleRate, pcm, timestamp, discards = discardedFrames) => {
      discardedFrames = discards;
      rawFrames++;
      queuedFrames = Math.max(0, queuedFrames - 1);
      raw.enqueue({sampleRate, numberOfChannels:1, numberOfFrames:pcm.length, timestamp,
        copyTo(channel) { channel.set(pcm); }, close() {}});
      await settle();
      await settle();
    };
    const render = async (pcm, markers, withMetadata = true) => {
      const end = rendered + pcm.length;
      for (let first = Math.ceil(rendered / 128) * 128; withMetadata && first < end; first += 128) {
        send({type:'native-block', source, block:{...block(first), sourceEpoch}});
      }
      const planes = [pcm, tags(rendered, pcm.length), markers];
      input.enqueue({sampleRate:16000, numberOfChannels:3, numberOfFrames:pcm.length, timestamp:rendered * 62.5,
        copyTo(channel, {planeIndex}) { channel.set(planes[planeIndex]); }, close() {}});
      rendered = end;
      await settle();
      await settle();
    };
    let played = 0;
    const play = async () => {
      while (played < written.length) {
        const chunk = written[played++];
        await render(plane(chunk, 0), plane(chunk, 1));
      }
    };
    return {source, frameEpoch, sourceEpoch, written, get aborted() { return aborted; }, push, render, play,
      discard(count, queued) { discardedFrames = count; queuedFrames = queued; },
      eof:async (discards = discardedFrames) => { discardedFrames = discards; raw.close(); await settle(); await settle(); },
      close:async () => { input.close(); await settle(); await settle(); }};
  };
  return {send, attach, advance, effects, payload, timeOriginUs};
}

function nativeHold(c, relay, releaseUs, releaseFrame) {
  const atUs = c.timeOriginUs + releaseUs;
  const bracket = (id, frame) => ({...mark(id, frame), sourceEpoch:relay.sourceEpoch});
  c.send({type:'arm', id:'R', mode:'hold', owner:'o', session:'s', pressUs:c.timeOriginUs,
    deliveredUs:c.timeOriginUs, frameMapping:bracket('arm', 0)});
  c.send({type:'promote', id:'R'});
  c.send({type:'policy', id:'R', granted:true});
  c.send({type:'release', id:'R', atUs, frameMapping:bracket('release', releaseFrame)});
  c.send({type:'input-barrier', atUs:atUs + 200000});
}

const rawSignal = length => Float32Array.from({length}, (_, i) =>
  0.4 * Math.sin(i * 0.121) + 0.18 * Math.cos(i * 0.077) + 0.07 * Math.sin(i * 1.29));
const quantize = sample => Math.trunc(Math.max(-1, Math.min(1, sample)) * (sample < 0 ? 32768 : 32767));

// Direct convolution of the entire clip including both edges. This uses no streaming converter,
// phase tables, shared capture quantizer or relay chunk boundaries.
function offlinePcm(input, rate) {
  if (rate === 16000) return Array.from(input, quantize);
  const samples = Array.from(input, quantize);
  const cutoff = 0.9 * 16000 / rate;
  const radius = Math.ceil(16 * rate / 14400);
  return Array.from({length:Math.round(samples.length * 16000 / rate)}, (_, n) => {
    const position = n * rate;
    const center = Math.floor(position / 16000);
    const fraction = (position % 16000) / 16000;
    const taps = [];
    for (let index = center - radius + 1; index <= center + radius; index++) {
      const distance = index - center - fraction;
      const angle = Math.PI * (cutoff * distance);
      const phase = ((distance / radius + 1) / 2) * 2 * Math.PI;
      const window = 0.42 - 0.5 * Math.cos(phase) + 0.08 * Math.cos(2 * phase);
      const weight = cutoff * (angle === 0 ? 1 : Math.sin(angle) / angle) * window;
      taps.push({sample:samples[index] ?? 0, weight});
    }
    const total = taps.reduce((sum, {weight}) => sum + weight, 0);
    const value = taps.reduce((sum, {sample, weight}) => sum + sample * (weight / total), 0);
    return Math.max(-32768, Math.min(32767, Math.round(value)));
  });
}

async function feedPacket(c, relay, rate, pcm, timeUs, discards) {
  await relay.push(rate, pcm, timeUs, discards);
  await c.advance(10);
  await relay.play();
}

const rawOutput = relay => relay.written.flatMap(frame => plane(frame, 0).map(quantize));
const outcome = (c, type) => c.effects.find(effect => effect.type === type && effect.id === 'R');
async function finishReviewedRelay(relay) {
  await relay.eof();
  await relay.play();
  await relay.render(zeros(768), zeros(768));
  await relay.close();
}

function ledgerHold(mode, pendingCutoff) {
  const ledger=new TurnLedger(), effects=[];
  const accept=event=>effects.push(...ledger.accept({source:1,id:'R',...event}));
  accept({type:'attach',epoch:'e',frameEpoch:'f',sourceEpoch:'s',nativeFrames:true,timeKind:'render',
    rate:16000,atUs:0,tailUs:100000,relayTimeOriginUs:0,rawCounterRequired:true});
  accept({type:'arm',mode:'hold',owner:'o',session:'s',pressUs:0,deliveredUs:0,frameMapping:mark('arm',0)});
  accept({type:'promote'});
  accept({type:'policy',granted:true});
  const pcm=Int16Array.from({length:2048},(_,i)=>-1-i);
  accept({type:'native-raw-span',first:0,end:pcm.length,timestampUs:0,clockEndUs:128000,
    rate:16000,losses:[],timestampRealm:'page',clockEpoch:0});
  for (let first=0;first<pcm.length;first+=128) accept({type:'read',rate:16000,
    pcm:pcm.slice(first,first+128),frameEpoch:'f',sourceEpoch:'s',frameBlocks:[{...block(first),relayFirst:first}]});
  if (mode==='released') accept({type:'release',atUs:96000,frameMapping:mark('release',1536)});
  if (mode==='interrupted') accept({type:'interrupt',atUs:112000,frameMapping:mark('interrupt',1792)});
  const cutoff=mark('cutoff',1792);
  if (pendingCutoff) accept({type:'source-cutoff',frameMapping:{...cutoff,mappingPending:true}});
  return {accept,effects,pcm,cutoff};
}

const terminalEvents={
  drop:{type:'native-raw-counter',through:2048,discardedFrames:1,
    losses:[{first:511,end:512,count:1}],final:true},
  fault:{type:'fault',reason:'readable_error',atUs:112000,frameMapping:mark('fault',1792)},
  eof:{type:'eof'},
};

for (const mode of ['released', 'interrupted']) {
  for (const reason of ['readable_error', 'relay_clock_changed']) {
    test(`final5: ${mode} ${reason} survives cutoff after owned drop`, () => {
      const {accept, effects, pcm, cutoff} = ledgerHold(mode, true);
      accept(terminalEvents.drop);
      accept({...terminalEvents.fault, reason});
      assert.equal(effects.some(e => e.type === 'draft'), false);
      accept({type:'source-cutoff', frameMapping:cutoff});
      accept(terminalEvents.eof);
      const drafts = effects.filter(e => e.type === 'draft');
      assert.equal(drafts.length, 1);
      assert.deepEqual(drafts[0].pcm, pcm.slice(drafts[0].first, drafts[0].end));
      assert.deepEqual([drafts[0].reason, drafts[0].continuity], [reason, 'unconfirmed']);
    });
  }
}

async function tickRelay(t, {rate = 16000, gateWrite, onEffect} = {}) {
  await import('../../../src/therapy/server/static/capture-v62/mic-capture-clock.js');
  const ticks = 383000000000, offset = 419300;
  const c = nativeRelay(t, {workerOffsetUs:offset, counters:true, gateWrite, onEffect,
    clockTimeoutMs:new NativeCaptureClock.Provider().timeoutMs});
  const relay = c.attach(1), pressUs = c.timeOriginUs + offset;
  const map = (name, frame) => ({...mark(name, frame), sourceEpoch:relay.sourceEpoch});
  c.send({type:'arm', id:'R', mode:'hold', owner:'o', session:'s', pressUs, deliveredUs:pressUs,
    frameMapping:map('arm', 0)});
  c.send({type:'promote', id:'R'});
  c.send({type:'policy', id:'R', granted:true});
  const pcm = rawSignal(rate / 100 * 40);
  let packet = 0;
  const feed = async label => {
    const first = packet++ * rate / 100;
    await feedPacket(c, relay, rate, pcm.subarray(first, first + rate / 100), ticks + label);
  };
  await c.advance(49.2);
  await feed(0);
  c.send({type:'native-relay-clock', source:1, lowerUs:c.timeOriginUs + 455000 - ticks,
    upperUs:c.timeOriginUs + 456000 - ticks});
  const release = (us, frame) => c.send({type:'release', id:'R', atUs:pressUs + us, frameMapping:map('release', frame)});
  const faults = () => c.effects.filter(e => e.type === 'fault').map(e => e.reason);
  return {c, relay, pcm, pressUs, map, feed, release, faults};
}

for (const rate of [16000, 48000]) {
  for (const terminal of ['release', 'EOF']) {
    test(`final5: clean ${rate} Hz take publishes exact PCM at ${terminal}`, async t => {
      const {c, relay, pcm, pressUs, feed, release, faults} = await tickRelay(t, {rate});
      for (let i = 1; i < 40; i++) await feed(i * 10000);
      release(100000, 1600);
      if (terminal === 'release') c.send({type:'input-barrier', atUs:pressUs + 1000000});
      else assert.equal(outcome(c, 'publication'), undefined);
      if (terminal === 'EOF') await finishReviewedRelay(relay);
      const sent = outcome(c, 'publication');
      assert.ok(sent);
      assert.deepEqual(c.payload, offlinePcm(pcm, rate).slice(sent.first, sent.end));
      assert.equal(outcome(c, 'draft'), undefined);
      assert.deepEqual(faults(), []);
      if (terminal === 'release') await finishReviewedRelay(relay);
    });
  }
}

for (const terminal of ['release', 'deadline', 'EOF']) {
  test(`final5: rollback at release mark followed by ${terminal}`, async t => {
    const {c, relay, pressUs, feed, release, faults} = await tickRelay(t);
    for (let i = 1; i < 20; i++) await feed(i * 10000);
    await feed(270000);
    await feed(280000);
    await feed(200000); // Arrival #23 jumps back to the release's 3200-frame edge.
    assert.equal(rawOutput(relay).length, 3200);
    if (terminal !== 'release') release(200000, 3200);
    if (terminal === 'release') {
      c.send({type:'input-barrier', atUs:pressUs + 1000000});
      release(200000, 3200);
    }
    if (terminal === 'deadline') c.send({type:'deadline', id:'R', atUs:pressUs + 11000000});
    await finishReviewedRelay(relay);
    c.send({type:'detach', source:1});
    assert.deepEqual(faults(), ['relay_clock_changed']);
    assert.equal(outcome(c, 'publication'), undefined);
    assert.equal(outcome(c, 'draft')?.reason, 'relay_clock_changed');
  });
}

for (const when of ['before', 'after']) {
  test(`final5: cancel ${when} rollback, then EOF and detach`, async t => {
    const {c, relay, pressUs, map, feed, faults} = await tickRelay(t);
    for (let i = 1; i < 8; i++) await feed(i * 10000);
    const cancel = () => c.send({type:'cancel', id:'R', atUs:pressUs + 200000, frameMapping:map('cancel', 3200)});
    if (when === 'before') cancel();
    await feed(105000);
    await feed(40000);
    if (when === 'after') cancel();
    await finishReviewedRelay(relay);
    c.send({type:'detach', source:1});
    assert.deepEqual(faults(), ['relay_clock_changed']);
    assert.equal(outcome(c, 'publication'), undefined);
    assert.equal(outcome(c, 'draft'), undefined);
    assert.equal(outcome(c, 'discarded')?.id, 'R');
  });
}

test('final5: release preflight must fence a proved prefix before the barrier can publish', async t => {
  const {c, relay, pressUs, feed, release, faults} = await tickRelay(t);
  for (let i = 1; i < 30; i++) await feed(i * 10000);
  await feed(370000);
  await feed(150000);
  assert.equal(rawOutput(relay).length, 4800);
  c.send({type:'input-barrier', atUs:pressUs + 1000000});
  release(100000, 1600);
  const observed = {
    faults:faults(),
    publication:outcome(c, 'publication')?.type,
    draft:outcome(c, 'draft')?.reason,
  };
  await finishReviewedRelay(relay);
  assert.deepEqual(observed, {faults:['relay_clock_changed'], publication:undefined, draft:'relay_clock_changed'});
});

test('final5: preflight then EOF then deadline during a gated hole-and-rollback drain', async t => {
  let gated = false, unblock;
  const gateWrite = () => gated ? new Promise(resolve => { unblock = resolve; }) : undefined;
  const {c, relay, pressUs, feed, release, faults} = await tickRelay(t, {gateWrite});
  for (let i = 1; i < 8; i++) await feed(i * 10000);
  await feed(150000);
  await feed(40000);
  assert.equal(rawOutput(relay).length, 1280);
  release(200000, 3200);
  const afterPreflight = faults();
  gated = true;
  await relay.eof();
  assert.ok(unblock, 'writer is blocked in staged EOF drain');
  c.send({type:'deadline', id:'R', atUs:pressUs + 11000000});
  const draft = outcome(c, 'draft');
  gated = false;
  unblock();
  await settle();
  await relay.play();
  await relay.render(zeros(768), zeros(768));
  await relay.close();
  c.send({type:'detach', source:1});
  assert.deepEqual({
    afterPreflight, afterRetirement:faults(), publication:outcome(c, 'publication')?.type,
    reason:draft?.reason, continuity:draft?.continuity,
  }, {
    afterPreflight:['relay_clock_changed'], afterRetirement:['relay_clock_changed'], publication:undefined,
    reason:'relay_clock_changed', continuity:'unconfirmed',
  });
});

for (const terminal of ['deadline', 'EOF']) {
  test(`final5: clean release beyond delivered PCM drafts at ${terminal}`, async t => {
    const {c, relay, pcm, pressUs, feed, release, faults} = await tickRelay(t);
    for (let i = 1; i < 8; i++) await feed(i * 10000);
    release(200000, 3200);
    if (terminal === 'deadline') c.send({type:'deadline', id:'R', atUs:pressUs + 11000000});
    await finishReviewedRelay(relay);
    const draft = outcome(c, 'draft');
    assert.equal(outcome(c, 'publication'), undefined);
    assert.deepEqual(faults(), []);
    assert.deepEqual([draft?.reason, draft?.continuity],
      [terminal === 'deadline' ? 'deadline' : 'source_ended', 'unverified']);
    assert.deepEqual(c.payload, offlinePcm(pcm, 16000).slice(draft.first, draft.end));
  });
}

test('final5: raw EOF starts inside the fault notification during release preflight', async t => {
  let relay, eof;
  const setup = await tickRelay(t, {onEffect(effect) {
    if (effect.type === 'fault' && effect.reason === 'relay_clock_changed' && !eof) eof = relay.eof();
  }});
  ({relay} = setup);
  const {c, pressUs, feed, release, faults, pcm} = setup;
  for (let i = 1; i < 8; i++) await feed(i * 10000);
  await feed(105000);
  await feed(40000);
  assert.equal(rawOutput(relay).length, 1280);
  release(200000, 3200);
  const eofStartedDuringRelease = !!eof;
  await (eof ?? relay.eof());
  await relay.play();
  await relay.render(zeros(768), zeros(768));
  await relay.close();
  c.send({type:'detach', source:1});
  assert.deepEqual(rawOutput(relay), offlinePcm(pcm.subarray(0, 1600), 16000));
  assert.deepEqual({eofStartedDuringRelease, faults:faults(), publication:outcome(c, 'publication')?.type},
    {eofStartedDuringRelease:true, faults:['relay_clock_changed'], publication:undefined});
});

test('final5: B cancellation and retirement leave A rollback untouched until A EOF', async t => {
  const {c, relay:a, pressUs, feed, release} = await tickRelay(t);
  release(200000, 3200);
  await feed(35000);
  await feed(-30000);
  const b = c.attach(2);
  const map = (name, frame) => ({...mark(name, frame), sourceEpoch:b.sourceEpoch});
  c.send({type:'arm', id:'B', mode:'hold', owner:'o', session:'s', pressUs, deliveredUs:pressUs,
    frameMapping:map('armB', 0)});
  c.send({type:'promote', id:'B'});
  c.send({type:'policy', id:'B', granted:true});
  const ticks = 383000000000, pcm = rawSignal(480);
  await feedPacket(c, b, 16000, pcm.subarray(0, 160), ticks);
  c.send({type:'native-relay-clock', source:2, lowerUs:c.timeOriginUs + 455000 - ticks,
    upperUs:c.timeOriginUs + 456000 - ticks});
  await feedPacket(c, b, 16000, pcm.subarray(160, 320), ticks + 35000);
  await feedPacket(c, b, 16000, pcm.subarray(320), ticks - 30000);
  const faultSources = () => c.effects.filter(e => e.type === 'fault' && e.reason === 'relay_clock_changed')
    .map(e => e.source);
  const staged = [rawOutput(a).length, rawOutput(b).length];
  c.send({type:'cancel', id:'B', atUs:pressUs + 220000, frameMapping:map('cancelB', 3200)});
  const afterCancel = faultSources();
  c.send({type:'detach', source:2});
  await settle();
  const afterDetach = faultSources();
  await finishReviewedRelay(a);
  assert.deepEqual({staged, afterCancel, afterDetach, afterEof:faultSources(),
    bOutcomes:c.effects.filter(e=>e.id === 'B' && ['discarded','draft','publication'].includes(e.type)).map(e=>e.type),
    aPublishes:!!outcome(c, 'publication')},
  {staged:[160,160], afterCancel:[2], afterDetach:[2], afterEof:[2,1], bOutcomes:['discarded'], aPublishes:false});
});

test('final5: suspend with a clean release beyond delivered PCM keeps the end reason', () => {
  const {accept, effects, pcm} = ledgerHold('held', false);
  accept({type:'native-raw-counter', through:pcm.length, discardedFrames:0, losses:[], final:true});
  accept({type:'release', atUs:200000, frameMapping:mark('release', 3200)});
  accept({type:'flush', reason:'suspend'});
  accept(terminalEvents.eof);
  const outcomes = effects.filter(e => ['publication', 'draft'].includes(e.type));
  assert.equal(outcomes.length, 1);
  const [draft] = outcomes;
  assert.deepEqual([draft.type, draft.reason, draft.continuity], ['draft', 'source_ended', 'unverified']);
  assert.deepEqual(draft.pcm, pcm.slice(draft.first, draft.end));
});

}

test('final5: a rollback fence invalidates a pending publication acknowledgement', async t => {
  await import('../../../src/therapy/server/static/capture-v62/mic-capture-clock.js');
  const c=nativeRelay(t,{workerOffsetUs:419300,counters:true,
    clockTimeoutMs:new NativeCaptureClock.Provider().timeoutMs});
  const relay=c.attach(1),ticks=383000000000,pcm=rawSignal(32*160);
  await c.advance(49.2);
  nativeHold({...c,timeOriginUs:c.timeOriginUs+419300},relay,100000,1600);
  for(let packet=0;packet<30;packet++) {
    await feedPacket(c,relay,16000,pcm.subarray(packet*160,(packet+1)*160),ticks+packet*10000);
    if(!packet)c.send({type:'native-relay-clock',source:1,
      lowerUs:c.timeOriginUs+455000-ticks,upperUs:c.timeOriginUs+456000-ticks});
  }
  const proposal=outcome(c,'publication');
  assert.ok(proposal);
  await feedPacket(c,relay,16000,pcm.subarray(30*160,31*160),ticks+370000);
  await feedPacket(c,relay,16000,pcm.subarray(31*160),ticks+150000);
  c.send({type:'source-cutoff',source:1,frameMapping:{...mark('pending-cutoff',6000),
    sourceEpoch:relay.sourceEpoch,mappingPending:true}});
  c.send({type:'published',id:'R',revision:proposal.revision});
  assert.equal(outcome(c,'sealed'),undefined,'an old acknowledgement cannot seal a fenced row');
  assert.equal(c.effects.filter(e=>e.type==='fault'&&e.reason==='relay_clock_changed').length,1);
  c.send({type:'detach',source:1});
});


for (const firstFault of ['readable_error', 'relay_clock_changed']) {
  test(`final5: a later explicit fault cannot replace ${firstFault}`, () => {
    const {accept,effects,pcm,cutoff}=ledgerHold('released',true);
    accept({...terminalEvents.fault,reason:firstFault});
    accept(terminalEvents.drop);
    accept({...terminalEvents.fault,reason:firstFault==='readable_error' ? 'relay_clock_changed' : 'readable_error'});
    accept({...terminalEvents.fault,reason:'source_ended'});
    accept({type:'source-cutoff',frameMapping:cutoff});
    accept(terminalEvents.eof);
    const draft=effects.find(e=>e.type==='draft');
    assert.equal(draft?.reason,firstFault);
    assert.equal(draft.continuity,'unconfirmed');
    assert.deepEqual(draft.pcm,pcm.slice(draft.first,draft.end));
    assert.equal(effects.some(e=>e.type==='publication'),false);
  });
}


{
const finalEffects = c => c.effects.filter(e => e.id === 'R' &&
  ['draft','sealed','discarded','not-recorded'].includes(e.type));
test('F1 counted PAGE rollback must be recorded before a blocked write lets deadline settle', async t => {
  await import('../../../src/therapy/server/static/capture-v62/mic-capture-clock.js');
  let gated = false, unblock;
  const c = nativeRelay(t, {workerOffsetUs:320900, attachedOffsetUs:160100, counters:true,
    clockTimeoutMs:new NativeCaptureClock.Provider().timeoutMs,
    gateWrite:() => gated ? new Promise(resolve => { unblock = resolve; }) : undefined});
  const relay = c.attach(1), pcm = rawSignal(8*160), pressUs = c.timeOriginUs + 481000;
  await c.advance(197.2);
  nativeHold({...c,timeOriginUs:pressUs},relay,100000,1600);
  for (let i = 0; i < 7; i++) await feedPacket(c,relay,16000,pcm.subarray(i*160,(i+1)*160),462800+i*10000);
  gated = true;
  await relay.push(16000,pcm.subarray(1120),-1000000,1);
  for (let i = 0; i < 5 && !unblock; i++) await c.advance(10);
  assert.ok(unblock, 'rollback entered the counted branch and reached writer.write');
  const faults = () => c.effects.filter(e => e.type === 'fault').map(e => e.reason);
  c.send({type:'deadline',id:'R',atUs:pressUs+11000000});
  const draft = outcome(c,'draft'), beforeWrite = faults();
  gated = false;
  unblock();
  await settle();
  await finishReviewedRelay(relay);
  assert.deepEqual(faults(), ['relay_clock_changed']);
  assert.equal(outcome(c,'publication'), undefined);
  assert.deepEqual([beforeWrite,draft?.reason], [['relay_clock_changed'],'relay_clock_changed']);
});

test('F2 a counted rollback after proposal cannot seal while its writer is blocked', async t => {
  await import('../../../src/therapy/server/static/capture-v62/mic-capture-clock.js');
  let gated = false, unblock;
  const c = nativeRelay(t, {workerOffsetUs:320900, attachedOffsetUs:160100, counters:true,
    clockTimeoutMs:new NativeCaptureClock.Provider().timeoutMs,
    gateWrite:() => gated ? new Promise(resolve => { unblock = resolve; }) : undefined});
  const relay = c.attach(1), pcm = rawSignal(31*160), pressUs = c.timeOriginUs + 481000;
  await c.advance(197.2);
  nativeHold({...c,timeOriginUs:pressUs},relay,100000,1600);
  for (let i = 0; i < 30; i++) await feedPacket(c,relay,16000,pcm.subarray(i*160,(i+1)*160),462800+i*10000);
  const proposal = outcome(c,'publication');
  assert.ok(proposal,'clean prefix produces a proposal');
  gated = true;
  await relay.push(16000,pcm.subarray(4800),-1000000,1);
  for (let i = 0; i < 5 && !unblock; i++) await c.advance(10);
  assert.ok(unblock,'rollback entered the counted branch and reached writer.write');
  c.send({type:'published',id:'R',revision:proposal.revision});
  gated = false;
  unblock();
  await settle();
  await finishReviewedRelay(relay);
  assert.equal(c.effects.filter(e=>e.type==='fault' && e.reason==='relay_clock_changed').length,1);
  assert.deepEqual(finalEffects(c).map(e=>[e.type,e.reason]),[['draft','relay_clock_changed']]);
});

test('F3 a rejected write cannot swallow a detected counted rollback', async t => {
  await import('../../../src/therapy/server/static/capture-v62/mic-capture-clock.js');
  let rejectWrite = false, rejected = false;
  const c = nativeRelay(t, {workerOffsetUs:320900, attachedOffsetUs:160100, counters:true,
    clockTimeoutMs:new NativeCaptureClock.Provider().timeoutMs,
    rejectWrite() { return rejectWrite && (rejected = true); }});
  const relay = c.attach(1), pcm = rawSignal(8*160), pressUs = c.timeOriginUs + 481000;
  await c.advance(197.2);
  nativeHold({...c,timeOriginUs:pressUs},relay,100000,1600);
  for (let i = 0; i < 7; i++) await feedPacket(c,relay,16000,pcm.subarray(i*160,(i+1)*160),462800+i*10000);
  rejectWrite = true;
  await feedPacket(c,relay,16000,pcm.subarray(1120),-1000000,1);
  assert.ok(rejected,'rollback reached the writer and its write rejected');
  c.send({type:'deadline',id:'R',atUs:pressUs+11000000});
  await settle();
  c.send({type:'detach',source:1});
  await settle();
  assert.equal(outcome(c,'publication'),undefined);
  assert.deepEqual({
    clockFaults:c.effects.filter(e=>e.type==='fault' && e.reason==='relay_clock_changed').length,
    reason:outcome(c,'draft')?.reason,
  }, {clockFaults:1,reason:'relay_clock_changed'});
});

}

for (const failure of ['relay_format_changed', 'relay_write_error']) {
  test(`fault audit: ${failure} fences a proposal before its pending drain`, async t => {
    let gated=false,unblock,reject=false;
    const c=nativeRelay(t,{
      gateWrite:()=>gated ? new Promise(resolve=>{unblock=resolve}) : undefined,
      rejectWrite:()=>reject,
    });
    const relay=c.attach(1),rate=failure==='relay_format_changed' ? 48000 : 16000;
    const size=rate/100,pcm=rawSignal(32*size);
    nativeHold(c,relay,100000,1600);
    for(let i=0;i<30;i++)await feedPacket(c,relay,rate,pcm.subarray(i*size,(i+1)*size),i*10000);
    const proposal=outcome(c,'publication');
    assert.ok(proposal);
    if(failure==='relay_format_changed'){
      gated=true;
      await relay.push(16000,rawSignal(160),300000);
      await settle();
      assert.ok(unblock,'format detection is paused in the sinc-flush write');
    }else{
      await relay.push(rate,pcm.subarray(30*size,31*size),300000);
      reject=true;
      await relay.push(rate,pcm.subarray(31*size),310000);
    }
    c.send({type:'published',id:'R',revision:proposal.revision});
    const sealedBeforeDrain=outcome(c,'sealed');
    c.send({type:'deadline',id:'R',atUs:c.timeOriginUs+11000000});
    const draft=outcome(c,'draft');
    if(unblock){gated=false;unblock();await settle();}
    c.send({type:'detach',source:1});
    await settle();
    assert.equal(sealedBeforeDrain,undefined,'an explicit fault fences the pending proposal at detection');
    assert.equal(draft?.reason,failure);
    assert.equal(c.effects.filter(e=>e.type==='draft').length,1);
  });
}

test('fault audit: raw reader rejection fences a proposal before its pending drain', async t => {
  const RealStream=globalThis.ReadableStream,controllers=[];
  globalThis.ReadableStream=class extends RealStream {
    constructor(init,...rest) {
      super({...init,start(controller){controllers.push(controller);return init.start(controller);}},...rest);
    }
  };
  t.after(()=>{globalThis.ReadableStream=RealStream;});
  const c=nativeRelay(t),relay=c.attach(1),pcm=rawSignal(31*160);
  nativeHold(c,relay,100000,1600);
  for(let i=0;i<30;i++)await feedPacket(c,relay,16000,pcm.subarray(i*160,(i+1)*160),i*10000);
  const proposal=outcome(c,'publication');
  assert.ok(proposal);
  await relay.push(16000,pcm.subarray(30*160),300000);
  controllers[1].error(new Error('raw reader rejected'));
  await settle();
  c.send({type:'published',id:'R',revision:proposal.revision});
  const sealedBeforeDrain=outcome(c,'sealed');
  c.send({type:'deadline',id:'R',atUs:c.timeOriginUs+11000000});
  c.send({type:'detach',source:1});
  await settle();
  assert.equal(sealedBeforeDrain,undefined,'reader rejection fences the proposal at detection');
  assert.equal(outcome(c,'draft')?.reason,'relay_read_error');
  assert.equal(c.effects.filter(e=>e.type==='draft').length,1);
});

test('fault audit: writer rejection records before unwinding its awaited callees', async t => {
  let reject=false,proposal,c,acknowledged=false;
  c=nativeRelay(t,{rejectWrite:()=>reject});
  const relay=c.attach(1),pcm=rawSignal(32*160);
  nativeHold(c,relay,100000,1600);
  for(let i=0;i<30;i++)await feedPacket(c,relay,16000,pcm.subarray(i*160,(i+1)*160),i*10000);
  proposal=outcome(c,'publication');
  assert.ok(proposal);
  t.mock.method(AudioData.prototype,'close',()=>queueMicrotask(()=>{
    if(acknowledged)return;
    acknowledged=true;
    c.send({type:'published',id:'R',revision:proposal.revision});
  }));
  await relay.push(16000,pcm.subarray(30*160,31*160),300000);
  reject=true;
  await relay.push(16000,pcm.subarray(31*160),310000);
  assert.equal(acknowledged,true,'ACK interleaved while the rejected writer unwound');
  const sealed=outcome(c,'sealed');
  c.send({type:'deadline',id:'R',atUs:c.timeOriginUs+11000000});
  c.send({type:'detach',source:1});
  await settle();
  assert.equal(sealed,undefined,'the writer catch records before yielding to its callers');
  assert.equal(outcome(c,'draft')?.reason,'relay_write_error');
});


for (const rate of [16000, 48000]) {
  for (const finish of ['hard cutoff', 'clean publication']) {
    test(`raw retention keeps every pre-release sample at ${rate} Hz through ${finish}`, async t => {
      const c = nativeRelay(t);
      const relay = c.attach(1);
      const packetSize = rate / 100, raw = rawSignal(12 * packetSize);
      c.send({type:'arm',id:'R',mode:'hold',owner:'o',session:'s',pressUs:c.timeOriginUs,
        deliveredUs:c.timeOriginUs,frameMapping:{...mark('arm',0),sourceEpoch:relay.sourceEpoch}});
      for (let packet = 0; packet < 12; packet++) {
        await relay.push(rate, raw.subarray(packet * packetSize, (packet + 1) * packetSize), packet * 10000);
        await c.advance(10);
        if (packet < 4) await relay.play();
      }
      nativeHold(c, relay, 120000, 1920);
      if (finish === 'hard cutoff') {
        c.send({type:'source-cutoff', source:relay.source, hardRelayCutoff:true,
          frameMapping:{...mark('pagehide', 640), sourceEpoch:relay.sourceEpoch}});
        await relay.close();
        assert.equal(outcome(c, 'publication'), undefined);
        assert.ok(outcome(c, 'draft'), 'the interrupted tail remains a durable draft');
        assert.equal(c.payload.length, 1920, 'the draft retains the entire upstream prefix');
        assert.deepEqual(c.payload, offlinePcm(raw, rate),
          'every sample already read upstream before release is kept, including the stopped relay suffix');
      } else {
        assert.equal(outcome(c, 'publication'), undefined, 'upstream audio cannot be cut at the downstream count');
        for (let packet = 12; packet < 24; packet++) {
          await feedPacket(c, relay, rate, zeros(packetSize), packet * 10000);
        }
        await relay.render(zeros(128), zeros(128));
        const publication = outcome(c, 'publication');
        assert.ok(publication, 'a proved clean release publishes');
        assert.deepEqual(c.payload.slice(0, 1920), offlinePcm(raw, rate),
          'the published take also retains every pre-release upstream sample');
        await relay.close();
      }
    });
  }
}

for (const rate of [16000,44100,48000]) {
  const split=Math.floor(rate*0.03)+7;
  const input=rawSignal(Math.floor(rate*0.05)+51);
  const prefix=floatToPcm16(input.subarray(0,split));
  const suffix=floatToPcm16(input.subarray(split));
  test(`tail preview returns only exact owed PCM at ${rate} Hz`,()=>{
    const r=new PcmResampler(rate,16000),written=r.push(prefix);
    assert.equal(typeof r.previewTail,'function');
    assert.deepEqual(Array.from(r.previewTail([suffix])),offlinePcm(input,rate).slice(written.length));
  });
  test(`tail preview is read-only and repeatable at ${rate} Hz`,()=>{
    const r=new PcmResampler(rate,16000);r.push(prefix);
    const before={...r,history:r.history?.slice()};
    assert.equal(typeof r.previewTail,'function');
    const first=r.previewTail([suffix]),second=r.previewTail([suffix]);
    assert.deepEqual(first,second);
    assert.deepEqual({...r,history:r.history?.slice()},before);
  });
  test(`tail preview leaves the next live conversion unchanged at ${rate} Hz`,()=>{
    const r=new PcmResampler(rate,16000),control=new PcmResampler(rate,16000);
    r.push(prefix);control.push(prefix);
    assert.equal(typeof r.previewTail,'function');
    r.previewTail([suffix]);
    assert.deepEqual(r.push(suffix),control.push(suffix));
    assert.deepEqual(r.flush(),control.flush());
  });
  test(`tail preview restores live state after a mid-preview exception at ${rate} Hz`,t=>{
    const r=new PcmResampler(rate,16000),control=new PcmResampler(rate,16000);
    r.push(prefix);control.push(prefix);
    assert.equal(typeof r.previewTail,'function');
    const push=r.push;
    t.mock.method(r,'push',function(pcm){push.call(this,pcm);throw new Error('preview failed after push');});
    const before={...r,history:r.history?.slice()};
    assert.throws(()=>r.previewTail([suffix]),/preview failed after push/);
    assert.deepEqual({...r,history:r.history?.slice()},before);
    t.mock.restoreAll();
    assert.deepEqual(r.push(suffix),control.push(suffix));
    assert.deepEqual(r.flush(),control.flush());
  });
}

for (const rate of [16000,48000]) {
  for (const state of ['partial final packet','staged rollback','waiting counter']) {
    test(`raw retention matrix ${rate} Hz ${state} keeps the available suffix`,async t=>{
      let defer=false;
      const c=nativeRelay(t,{counters:state==='waiting counter',routeCount(reply){if(!defer)reply();}});
      const relay=c.attach(1),size=rate/100;
      c.send({type:'arm',id:'R',mode:'hold',owner:'o',session:'s',pressUs:c.timeOriginUs,
        deliveredUs:c.timeOriginUs,frameMapping:{...mark('arm',0),sourceEpoch:relay.sourceEpoch}});
      const count=state==='staged rollback' ? 10 : state==='waiting counter' ? 5 : 4;
      const length=state==='partial final packet' ? 3*size+51 : count*size;
      const pcm=rawSignal(length);
      const split=state==='staged rollback' ? 8*size : state==='waiting counter' ? 4*size : null;
      for(let i=0;i<count;i++) {
        if(state==='waiting counter'&&i===4)defer=true;
        const label=state==='staged rollback'&&i>=8 ? (i===8 ? 150000 : 40000)
          : state==='waiting counter'&&i===4 ? 150000 : i*10000;
        await relay.push(rate,pcm.subarray(i*size,Math.min((i+1)*size,length)),label);
        await c.advance(10);
        if(i<(state==='partial final packet' ? 1 : count-2))await relay.play();
      }
      nativeHold(c,relay,200000,3200);
      c.send({type:'source-cutoff',source:1,hardRelayCutoff:true,
        frameMapping:{...mark('cutoff',3200),sourceEpoch:relay.sourceEpoch}});
      await relay.close();
      const expected=split===null ? offlinePcm(pcm,rate)
        : [...offlinePcm(pcm.subarray(0,split),rate),...offlinePcm(pcm.subarray(split),rate)];
      assert.equal(outcome(c,'publication'),undefined);
      assert.ok(outcome(c,'draft'));
      assert.equal(c.payload.length,expected.length,'no unconverted or sinc-withheld sample disappears');
      assert.deepEqual(c.payload,expected);
      if(state==='staged rollback'){
        assert.equal(c.effects.filter(e=>e.type==='fault'&&e.reason==='relay_clock_changed').length,1);
        assert.equal(outcome(c,'draft').reason,'relay_clock_changed');
      }
    });
  }
  test(`raw retention matrix ${rate} Hz assigns adjacent holds without duplicating their tails`,async t=>{
    const c=nativeRelay(t),relay=c.attach(1),size=rate/100,pcm=rawSignal(8*size);
    const map=(name,frame)=>({...mark(name,frame),sourceEpoch:relay.sourceEpoch});
    const arm=(id,at,frame)=>{
      c.send({type:'arm',id,mode:'hold',owner:'o',session:'s',pressUs:c.timeOriginUs+at,
        deliveredUs:c.timeOriginUs+at,frameMapping:map('arm'+id,frame)});
      c.send({type:'promote',id});c.send({type:'policy',id,granted:true});
    };
    arm('A',0,0);
    for(let i=0;i<6;i++){
      await relay.push(rate,pcm.subarray(i*size,(i+1)*size),i*10000);
      await c.advance(10);if(i<4)await relay.play();
    }
    c.send({type:'release',id:'A',atUs:c.timeOriginUs+60000,frameMapping:map('releaseA',960)});
    arm('B',60000,960);
    for(let i=6;i<8;i++){
      await relay.push(rate,pcm.subarray(i*size,(i+1)*size),i*10000);await c.advance(10);
    }
    c.send({type:'release',id:'B',atUs:c.timeOriginUs+80000,frameMapping:map('releaseB',1280)});
    c.send({type:'input-barrier',atUs:c.timeOriginUs+1000000});
    c.send({type:'source-cutoff',source:1,hardRelayCutoff:true,frameMapping:map('cutoff',1280)});
    await relay.close();
    const drafts=c.effects.filter(e=>e.type==='draft');
    assert.deepEqual(drafts.map(e=>e.id),['A','B']);
    assert.deepEqual(drafts.map(e=>e.end-e.first),[960,320]);
    assert.equal(drafts[0].end,drafts[1].first,'recovered ownership intervals remain adjacent');
    assert.deepEqual(c.payload,offlinePcm(pcm,rate),'each raw sample belongs to exactly one saved hold');
    assert.equal(c.effects.some(e=>e.type==='publication'),false);
  });
}

for (const rate of [16000,48000]) {
  test(`raw retention matrix ${rate} Hz previews a draft while its successor keeps capturing`,async t=>{
    const c=nativeRelay(t),relay=c.attach(1),size=rate/100,pcm=rawSignal(8*size);
    const map=(name,frame)=>({...mark(name,frame),sourceEpoch:relay.sourceEpoch});
    const arm=(id,at,frame)=>{
      c.send({type:'arm',id,mode:'hold',owner:'o',session:'s',pressUs:c.timeOriginUs+at,
        deliveredUs:c.timeOriginUs+at,frameMapping:map('arm'+id,frame)});
      c.send({type:'promote',id});c.send({type:'policy',id,granted:true});
    };
    arm('A',0,0);
    for(let i=0;i<6;i++){
      await relay.push(rate,pcm.subarray(i*size,(i+1)*size),i*10000);
      await c.advance(10);if(i<4)await relay.play();
    }
    c.send({type:'release',id:'A',atUs:c.timeOriginUs+60000,frameMapping:map('releaseA',960)});
    arm('B',60000,960);
    c.send({type:'deadline',id:'A',atUs:c.timeOriginUs+11000000});
    const first=c.effects.find(e=>e.type==='draft'&&e.id==='A');
    assert.ok(first);
    const supported=new PcmResampler(rate).push(floatToPcm16(pcm.subarray(0,6*size))).length;
    assert.deepEqual(c.payload,offlinePcm(pcm.subarray(0,6*size),rate).slice(0,supported));
    for(let i=6;i<8;i++)await feedPacket(c,relay,rate,pcm.subarray(i*size,(i+1)*size),i*10000);
    assert.deepEqual(rawOutput(relay),offlinePcm(pcm,rate).slice(0,rawOutput(relay).length),
      'the shared converter and writer continue on the original sample history');
    c.send({type:'release',id:'B',atUs:c.timeOriginUs+80000,frameMapping:map('releaseB',1280)});
    c.send({type:'source-cutoff',source:1,hardRelayCutoff:true,frameMapping:map('cutoff',1280)});
    await relay.close();
    const drafts=c.effects.filter(e=>e.type==='draft');
    assert.deepEqual(drafts.map(e=>e.id),['A','B']);
    assert.equal(drafts[0].end,supported);
    assert.equal(drafts[1].first,960);
    assert.deepEqual(drafts[0].missingPcm,[{first:supported,end:supported,unknown:true}],
      'an uncovered successor boundary claims no exact tail');
    assert.deepEqual(c.payload.slice(supported),offlinePcm(pcm,rate).slice(960));
    assert.equal(c.effects.some(e=>e.type==='publication'),false);
  });
}

for (const rate of [16000,48000]) {
  for (const shape of ['interior','partial cache','release edge']) {
    test(`raw retention hole ${rate} Hz ${shape} preserves only fully available audio`,async t=>{
      let tail;
      if(shape==='partial cache'){
        const set=TurnLedger.prototype.setNativeRelayTail;
        t.mock.method(TurnLedger.prototype,'setNativeRelayTail',function(source,value){tail=value;return set.call(this,source,value);});
      }
      const c=nativeRelay(t),relay=c.attach(1),size=rate/100;
      const packets=shape==='release edge' ? 14 : shape==='partial cache' ? 5 : 12;
      const pcm=rawSignal(packets*size);
      const arm=()=>c.send({type:'arm',id:'R',mode:'hold',owner:'o',session:'s',pressUs:c.timeOriginUs,
        deliveredUs:c.timeOriginUs,frameMapping:{...mark('arm',0),sourceEpoch:relay.sourceEpoch}});
      if(shape!=='partial cache')arm();
      for(let i=0;i<packets;i++){
        await relay.push(rate,pcm.subarray(i*size,(i+1)*size),i*10000);await c.advance(10);
        if(shape==='partial cache'&&i===0){tail.chunks.length=0;tail.packets.clear();arm();}
      }
      nativeHold(c,relay,packets*10000,shape==='release edge' ? 1600 : packets*160);
      await relay.eof();
      const indices=shape==='partial cache' ? [3,4]
        : shape==='release edge' ? [...Array(10).keys(),11]
        : [...Array(packets).keys()].filter(i=>i!==2);
      for(const index of indices){
        const chunk=relay.written[index];assert.ok(chunk);
        await relay.render(Float32Array.from(plane(chunk,0)),Float32Array.from(plane(chunk,1)));
      }
      c.send({type:'source-cutoff',source:1,hardRelayCutoff:true,
        frameMapping:{...mark('cutoff',packets*160),sourceEpoch:relay.sourceEpoch}});
      await relay.close();
      const draft=outcome(c,'draft');assert.ok(draft);
      assert.equal(outcome(c,'publication'),undefined);
      assert.equal(draft.continuity,'unconfirmed');
      assert.equal(draft.reason,'producer_drop');
      if(shape==='partial cache'){
        assert.deepEqual(c.payload,offlinePcm(pcm,rate).slice(480));
        assert.deepEqual(draft.missingPcm,[{first:0,end:0,undeliveredSamples:480}],
          'a partially cached hole remains wholly missing, without invented samples');
      }else{
        assert.deepEqual(c.payload,offlinePcm(pcm,rate),'cached hole and suffix each occur exactly once');
        assert.deepEqual(draft.missingPcm,[],'only the exactly recovered hole is removed');
      }
    });
  }
  test(`raw retention hole ${rate} Hz splits cached audio across a successor boundary`,async t=>{
    const c=nativeRelay(t),relay=c.attach(1),size=rate/100,pcm=rawSignal(8*size);
    const map=(name,frame)=>({...mark(name,frame),sourceEpoch:relay.sourceEpoch});
    const arm=(id,at,frame)=>{
      c.send({type:'arm',id,mode:'hold',owner:'o',session:'s',pressUs:c.timeOriginUs+at,
        deliveredUs:c.timeOriginUs+at,frameMapping:map('arm'+id,frame)});
      c.send({type:'promote',id});c.send({type:'policy',id,granted:true});
    };
    arm('A',0,0);
    for(let i=0;i<6;i++){
      await relay.push(rate,pcm.subarray(i*size,(i+1)*size),i*10000);await c.advance(10);
    }
    c.send({type:'release',id:'A',atUs:c.timeOriginUs+60000,frameMapping:map('releaseA',800)});
    arm('B',60000,800);
    for(let i=6;i<8;i++){
      await relay.push(rate,pcm.subarray(i*size,(i+1)*size),i*10000);await c.advance(10);
    }
    c.send({type:'release',id:'B',atUs:c.timeOriginUs+80000,frameMapping:map('releaseB',960)});
    c.send({type:'input-barrier',atUs:c.timeOriginUs+1000000});
    await relay.eof();
    for(const index of [0,1,2,3,4,7]){
      const chunk=relay.written[index];assert.ok(chunk);
      await relay.render(Float32Array.from(plane(chunk,0)),Float32Array.from(plane(chunk,1)));
    }
    c.send({type:'source-cutoff',source:1,hardRelayCutoff:true,frameMapping:map('cutoff',960)});
    await relay.close();
    const drafts=c.effects.filter(e=>e.type==='draft');
    assert.deepEqual(drafts.map(e=>e.id),['A','B']);
    assert.deepEqual(drafts.map(e=>e.end-e.first),[960,320]);
    assert.deepEqual(c.payload,offlinePcm(pcm,rate),'the two owned halves are kept once, in source order');
    assert.deepEqual(drafts.map(e=>e.missingPcm),[[],[]]);
    assert.deepEqual(drafts.map(e=>[e.reason,e.continuity]),[
      ['producer_drop','unconfirmed'],['producer_drop','unconfirmed']]);
    assert.equal(c.effects.some(e=>e.type==='publication'),false);
  });
}

test('raw retention hole clears only its owned recovered samples and shifts the remaining omission',async t=>{
  const c=nativeRelay(t),relay=c.attach(1),pcm=rawSignal(10*160);
  c.send({type:'arm',id:'R',mode:'hold',owner:'o',session:'s',pressUs:c.timeOriginUs,
    deliveredUs:c.timeOriginUs,frameMapping:{...mark('arm',0),sourceEpoch:relay.sourceEpoch}});
  for(let i=0;i<6;i++){
    await relay.push(16000,pcm.subarray(i*160,(i+1)*160),i*10000);await c.advance(10);
  }
  nativeHold(c,relay,60000,800);
  for(let i=6;i<10;i++){
    await relay.push(16000,pcm.subarray(i*160,(i+1)*160),i*10000);await c.advance(10);
  }
  await relay.eof();
  for(const index of [0,1,2,3,4,7,8,9]){
    const chunk=relay.written[index];
    await relay.render(Float32Array.from(plane(chunk,0)),Float32Array.from(plane(chunk,1)));
  }
  c.send({type:'source-cutoff',source:1,hardRelayCutoff:true,
    frameMapping:{...mark('cutoff',1280),sourceEpoch:relay.sourceEpoch}});
  await relay.close();
  const draft=outcome(c,'draft');assert.ok(draft);
  assert.deepEqual(c.payload,[...int16(pcm.subarray(0,960)),...int16(pcm.subarray(1120))]);
  assert.deepEqual(draft.missingPcm,[{first:960,end:960,undeliveredSamples:160}]);
  assert.equal(draft.continuity,'unconfirmed');
  assert.equal(outcome(c,'publication'),undefined);
});

test('raw retention hole cancellation erases transferred PCM in the existing retention store',async t=>{
  const recoveries=[],accept=TurnLedger.prototype.accept;
  t.mock.method(TurnLedger.prototype,'accept',function(event){
    if(event.type==='read')recoveries.push(...(event.recoveredPcm??[]).map(part=>part.pcm));
    return accept.call(this,event);
  });
  const c=nativeRelay(t),relay=c.attach(1),pcm=rawSignal(8*160);
  c.send({type:'arm',id:'R',mode:'hold',owner:'o',session:'s',pressUs:c.timeOriginUs,
    deliveredUs:c.timeOriginUs,frameMapping:{...mark('arm',0),sourceEpoch:relay.sourceEpoch}});
  c.send({type:'promote',id:'R'});c.send({type:'policy',id:'R',granted:true});
  for(let i=0;i<8;i++){
    await relay.push(16000,pcm.subarray(i*160,(i+1)*160),i*10000);await c.advance(10);
  }
  await relay.eof();
  for(const index of [0,1,2,3,4,7]){
    const chunk=relay.written[index];
    await relay.render(Float32Array.from(plane(chunk,0)),Float32Array.from(plane(chunk,1)));
  }
  assert.equal(recoveries.length,1);assert.ok(recoveries[0].some(value=>value!==0));
  c.send({type:'cancel',id:'R',atUs:c.timeOriginUs+80000,
    frameMapping:{...mark('cancel',960),sourceEpoch:relay.sourceEpoch}});
  assert.ok(recoveries[0].every(value=>value===0),'cancel erases recovered bytes alongside ordinary PCM');
  assert.equal(c.effects.filter(e=>e.type==='discarded').length,1);
  assert.equal(c.effects.some(e=>['draft','publication'].includes(e.type)),false);
  await relay.close();
});

for (const [when, lost] of [['before the worker was busy',20],['while the worker was busy',45]]) {
  test(`a block lost ${when} across the release leaves no cut and no early end`,async t=>{
    const c=nativeRelay(t),relay=c.attach(1),pcm=rawSignal(140*160),waiting=[];
    let next=0,frames=0;
    const render=async()=>{
      if(next===lost&&relay.written[next])next++;
      const chunk=relay.written[next];
      if(chunk)next++;
      await relay.render(chunk ? Float32Array.from(plane(chunk,0)) : zeros(160),
        chunk ? Float32Array.from(plane(chunk,1)) : zeros(160));
      frames+=160;
    };
    const at=id=>({...mark(id,Math.floor(frames/128)*128),sourceEpoch:relay.sourceEpoch});
    for(let i=0;i<140;i++){
      const read=()=>relay.push(16000,pcm.subarray(i*160,(i+1)*160),i*10000);
      if(i>=40&&i<100)waiting.push(read);
      else {
        for(const late of waiting.splice(0))await late();
        await read();
      }
      await c.advance(10);await render();
      const atUs=c.timeOriginUs+(i+1)*10000+1;
      if(i===10){
        c.send({type:'arm',id:'R',mode:'hold',owner:'o',session:'s',pressUs:atUs,deliveredUs:atUs,frameMapping:at('arm')});
        c.send({type:'promote',id:'R'});c.send({type:'policy',id:'R',granted:true});
      }
      if(i===70){
        const release={type:'release',id:'R',atUs,frameMapping:at('release')};
        waiting.unshift(()=>c.send(release));
      }
    }
    await relay.eof();
    for(let i=0;i<20;i++)await render();
    await relay.close();
    const said=int16(pcm),first=said.findIndex((_,i)=>c.payload.slice(0,8).every((v,k)=>v===said[i+k]));
    assert.ok(first>=0&&first<=11*160);
    assert.deepEqual(c.payload,said.slice(first,first+c.payload.length),'the message lost sound the page still had');
    assert.ok(first+c.payload.length>=71*160,'the message ends before its release');
    assert.deepEqual(outcome(c,'draft')?.missingPcm,[]);
  });
}

for (const lost of [null,20]) {
  test(`a press while the worker is still busy takes nothing said before it${lost===null ? '' : ' from a kept message'}`,async t=>{
    const c=nativeRelay(t),relay=c.attach(1),pcm=rawSignal(260*160),asked=[],waiting=[],published=new Set();
    let next=0,frames=0;
    const render=async()=>{
      if(next===lost&&relay.written[next])next++;
      const chunk=relay.written[next];
      if(chunk)next++;
      await relay.render(chunk ? Float32Array.from(plane(chunk,0)) : zeros(160),
        chunk ? Float32Array.from(plane(chunk,1)) : zeros(160));
      frames+=160;
    };
    const at=id=>({...mark(id,Math.floor(frames/128)*128),sourceEpoch:relay.sourceEpoch});
    const gestures=new Map([[10,['arm','A']],[70,['release','A']],[95,['arm','B']],[165,['release','B']]]);
    for(let i=0;i<260;i++){
      const read=()=>relay.push(16000,pcm.subarray(i*160,(i+1)*160),i*10000);
      if(i>=40&&i<100)waiting.push(read);
      else {
        for(const late of [...asked.splice(0),...waiting.splice(0)])await late();
        await read();
      }
      await c.advance(10);await render();
      for(const effect of c.effects)if(effect.type==='publication'&&!published.has(effect.id)){
        published.add(effect.id);c.send({type:'published',id:effect.id,revision:effect.revision});
      }
      if(!gestures.has(i))continue;
      const [type,id]=gestures.get(i),atUs=c.timeOriginUs+(i+1)*10000+1,frameMapping=at(type+id);
      const send=()=>{
        if(type==='release')return c.send({type,id,atUs,frameMapping});
        c.send({type,id,mode:'hold',owner:'o',session:'s',pressUs:atUs,deliveredUs:atUs,frameMapping});
        c.send({type:'promote',id});c.send({type:'policy',id,granted:true});
      };
      if(i>=40&&i<100)asked.push(send);
      else send();
    }
    await relay.eof();
    for(let i=0;i<20;i++)await render();
    await relay.close();
    const first=c.effects.find(effect=>effect.id==='A'&&['draft','publication'].includes(effect.type));
    const said=int16(pcm),payload=c.payload.slice(0,first.pcm.length);
    const from=said.findIndex((_,i)=>payload.slice(0,8).every((v,k)=>v===said[i+k]));
    assert.deepEqual(payload,said.slice(from,from+payload.length));
    assert.ok(from+payload.length>=71*160,`the first message ends ${71*160-from-payload.length} samples before its release`);
  });
}

for (const [where, lost] of [['before its press',7],['after its press',12]]) {
  test(`raw retention hole ${where} leaves no cut in a held message of an audio thread that is behind`,async t=>{
    const c=nativeRelay(t),relay=c.attach(1),pcm=rawSignal(30*160);
    let played=0;
    const play=async upTo=>{
      for(;played<upTo;played++)if(played!==lost){
        const chunk=relay.written[played];
        await relay.render(Float32Array.from(plane(chunk,0)),Float32Array.from(plane(chunk,1)));
      }
    };
    const at=id=>({...mark(id,Math.floor((played-(lost<played ? 1 : 0))*160/128)*128),sourceEpoch:relay.sourceEpoch});
    for(let i=0;i<30;i++){
      await relay.push(16000,pcm.subarray(i*160,(i+1)*160),i*10000);await c.advance(10);
      await play(Math.max(0,i-2));
      const atUs=c.timeOriginUs+(i+1)*10000+1;
      if(i===8){
        c.send({type:'arm',id:'R',mode:'hold',owner:'o',session:'s',pressUs:atUs,deliveredUs:atUs,frameMapping:at('arm')});
        c.send({type:'promote',id:'R'});c.send({type:'policy',id:'R',granted:true});
      }
      if(i===18)c.send({type:'release',id:'R',atUs,frameMapping:at('release')});
    }
    await relay.eof();await play(30);await relay.close();
    const said=int16(pcm),first=said.findIndex((_,i)=>c.payload.slice(0,8).every((v,k)=>v===said[i+k]));
    assert.ok(first>=0&&first<9*160,'the message starts before its press here');
    assert.deepEqual(c.payload,said.slice(first,first+c.payload.length),'the message lost sound the page still had');
    assert.deepEqual(outcome(c,'draft')?.missingPcm,[]);
  });
}

for (const [what, sounding, told, unread] of [['silence',null,'no sound',0],['a sound',18,'a kept recording',0],
  ['silence but for 14 ms never read',null,'no sound',14],['silence but for 25 ms never read',null,'no verdict',25]]) {
  test(`hiding with ${what} the audio thread had not played yet gives ${told}`,async t=>{
    const c=nativeRelay(t),relay=c.attach(1);
    for(let i=0;i<(unread ? 20 : 30);i++){
      const pcm=new Float32Array(160);
      if(i===sounding)pcm.fill(0.25);
      await relay.push(16000,pcm,i*10000);await c.advance(10);
      if(i<16){const chunk=relay.written[i];await relay.render(Float32Array.from(plane(chunk,0)),Float32Array.from(plane(chunk,1)));}
      if(i===3){
        const atUs=c.timeOriginUs+40001;
        c.send({type:'arm',id:'R',mode:'hold',owner:'o',session:'s',pressUs:atUs,deliveredUs:atUs,
          frameMapping:{...mark('arm',640),sourceEpoch:relay.sourceEpoch}});
        c.send({type:'promote',id:'R'});c.send({type:'policy',id:'R',granted:true});
      }
      if(i===19)c.send({type:'interrupt',atUs:c.timeOriginUs+200001+unread*1000,
        frameMapping:{...mark('hide',2432),sourceEpoch:relay.sourceEpoch}});
    }
    await relay.close();
    const outcomes=c.effects.filter(e=>['not-recorded','draft','publication'].includes(e.type));
    assert.deepEqual(outcomes.map(e=>[e.type,e.reason]),
      [told==='no verdict' ? ['not-recorded','unproved_capture'] : sounding===null ? ['not-recorded','no_sound'] : ['draft','source_ended']]);
    assert.equal(c.payload.some(x=>x!==0),sounding!==null);
  });
}

test('closing an empty native relay after rendered silence passes release gives unproved_capture',async t=>{
  const c=nativeRelay(t),relay=c.attach(1);
  const zero=new Float32Array(160);
  for(let i=0;i<16;i++){
    await relay.render(zero,zero);await c.advance(10);
    if(i===3){
      const atUs=c.timeOriginUs+40001;
      c.send({type:'arm',id:'R',mode:'hold',owner:'o',session:'s',pressUs:atUs,deliveredUs:atUs,
        frameMapping:{...mark('arm',640),sourceEpoch:relay.sourceEpoch}});
      c.send({type:'promote',id:'R'});c.send({type:'policy',id:'R',granted:true});
    }
    if(i===8){
      c.send({type:'release',id:'R',atUs:c.timeOriginUs+90001,
        frameMapping:{...mark('release',1280),sourceEpoch:relay.sourceEpoch}});
    }
  }
  await relay.eof();await relay.close();
  const outcomes=c.effects.filter(e=>['not-recorded','draft','publication'].includes(e.type));
  assert.deepEqual(outcomes.map(e=>[e.type,e.reason]),[['not-recorded','unproved_capture']]);
});

for (const [where, lost] of [['before its onset',4],['after its onset',8],['at its end',14]]) {
  test(`raw retention hole ${where} leaves no cut in a hands-free message`,async t=>{
    const c=nativeRelay(t),relay=c.attach(1),pcm=rawSignal(24*160);
    const onset=6*160,endpoint=14*160-(lost<14 ? 160 : 0);
    for(let i=0;i<24;i++){
      await relay.push(16000,pcm.subarray(i*160,(i+1)*160),i*10000);await c.advance(10);
      if(i!==lost){
        const chunk=relay.written[i];
        await relay.render(Float32Array.from(plane(chunk,0)),Float32Array.from(plane(chunk,1)));
      }
      if(i===10){
        c.send({type:'arm',id:'H',mode:'auto',owner:'o',session:'s',source:1,nativeUs:onset*62.5,
          deliveredUs:c.timeOriginUs+110000,pressSample:onset});
        c.send({type:'promote',id:'H'});c.send({type:'policy',id:'H',granted:true});
      }
      if(i===20)c.send({type:'release',id:'H',source:1,nativeUs:endpoint*62.5,releaseSample:endpoint});
    }
    await relay.eof();await relay.close();
    const sent=c.effects.find(e=>['draft','publication'].includes(e.type));
    assert.ok(sent);
    const said=int16(pcm).slice(0,lost<14 ? 14*160 : endpoint);
    assert.deepEqual(c.payload,said,'the message lost sound the page still had');
    assert.deepEqual(sent.missingPcm??[],[]);
  });
}

test('raw retention hole keeps its release boundary after downstream progress prunes the suffix cache',async t=>{
  const c=nativeRelay(t),relay=c.attach(1),pcm=rawSignal(12*160);
  c.send({type:'arm',id:'R',mode:'hold',owner:'o',session:'s',pressUs:c.timeOriginUs,
    deliveredUs:c.timeOriginUs,frameMapping:{...mark('arm',0),sourceEpoch:relay.sourceEpoch}});
  for(let i=0;i<12;i++){
    await relay.push(16000,pcm.subarray(i*160,(i+1)*160),i*10000);await c.advance(10);
  }
  await relay.eof();
  for(const index of [...Array(12).keys()].filter(i=>i!==2)){
    const chunk=relay.written[index];
    await relay.render(Float32Array.from(plane(chunk,0)),Float32Array.from(plane(chunk,1)));
  }
  await relay.render(zeros(128),zeros(128));
  nativeHold(c,relay,120000,1920);
  c.send({type:'source-cutoff',source:1,hardRelayCutoff:true,
    frameMapping:{...mark('cutoff',1920),sourceEpoch:relay.sourceEpoch}});
  await relay.close();
  assert.deepEqual(c.payload,int16(pcm));
  assert.deepEqual(outcome(c,'draft')?.missingPcm,[]);
  assert.equal(outcome(c,'draft').continuity,'unconfirmed');
  assert.equal(outcome(c,'publication'),undefined);
});

for(const rate of [16000,48000]) {
  test(`raw retention matrix ${rate} Hz keeps a packet blocked in writer.write`,async t=>{
    let gated=false,unblock;
    const c=nativeRelay(t,{gateWrite:()=>gated ? new Promise(resolve=>{unblock=resolve}) : undefined});
    const relay=c.attach(1),size=rate/100,pcm=rawSignal(5*size);
    c.send({type:'arm',id:'R',mode:'hold',owner:'o',session:'s',pressUs:c.timeOriginUs,
      deliveredUs:c.timeOriginUs,frameMapping:{...mark('arm',0),sourceEpoch:relay.sourceEpoch}});
    for(let i=0;i<4;i++)await feedPacket(c,relay,rate,pcm.subarray(i*size,(i+1)*size),i*10000);
    gated=true;
    await relay.push(rate,pcm.subarray(4*size),40000);await c.advance(10);
    assert.ok(unblock);
    nativeHold(c,relay,50000,800);
    c.send({type:'source-cutoff',source:1,hardRelayCutoff:true,
      frameMapping:{...mark('cutoff',800),sourceEpoch:relay.sourceEpoch}});
    await relay.close();
    assert.equal(outcome(c,'publication'),undefined);
    assert.deepEqual(c.payload,offlinePcm(pcm,rate));
    assert.equal(outcome(c,'draft')?.end-outcome(c,'draft')?.first,800);
    gated=false;unblock();await settle();
  });
  test(`raw retention matrix ${rate} Hz keeps known loss precedence inside the recovered suffix`,async t=>{
    const c=nativeRelay(t,{counters:true}),relay=c.attach(1),size=rate/100,pcm=rawSignal(9*size);
    c.send({type:'arm',id:'R',mode:'hold',owner:'o',session:'s',pressUs:c.timeOriginUs,
      deliveredUs:c.timeOriginUs,frameMapping:{...mark('arm',0),sourceEpoch:relay.sourceEpoch}});
    for(const packet of [0,1,2,3,4,5,7,8]){
      await relay.push(rate,pcm.subarray(packet*size,(packet+1)*size),packet*10000,Number(packet>6));
      await c.advance(10);if(packet<4)await relay.play();
    }
    nativeHold(c,relay,100000,1600);
    c.send({type:'source-cutoff',source:1,hardRelayCutoff:true,
      frameMapping:{...mark('cutoff',1600),sourceEpoch:relay.sourceEpoch}});
    await relay.close();
    const draft=outcome(c,'draft');assert.ok(draft);
    assert.equal(draft.reason,'producer_drop','owned loss in the suffix outranks the unproved end');
    assert.equal(draft.continuity,'unconfirmed');
    assert.equal(draft.rawCapture.discardedFrames,1);
    assert.deepEqual(c.payload,[...offlinePcm(pcm.subarray(0,6*size),rate),...offlinePcm(pcm.subarray(7*size),rate)]);
    assert.equal(outcome(c,'publication'),undefined);
  });
}

test('raw retention hole cancel erases only the predecessor half of a shared cached hole',async t=>{
  const parts=[],accept=TurnLedger.prototype.accept;
  t.mock.method(TurnLedger.prototype,'accept',function(event){
    if(event.type==='read')parts.push(...(event.recoveredPcm??[]).map(part=>part.pcm));
    return accept.call(this,event);
  });
  const c=nativeRelay(t),relay=c.attach(1),pcm=rawSignal(8*160);
  const map=(name,frame)=>({...mark(name,frame),sourceEpoch:relay.sourceEpoch});
  const arm=(id,at,frame)=>{
    c.send({type:'arm',id,mode:'hold',owner:'o',session:'s',pressUs:c.timeOriginUs+at,
      deliveredUs:c.timeOriginUs+at,frameMapping:map('arm'+id,frame)});
    c.send({type:'promote',id});c.send({type:'policy',id,granted:true});
  };
  arm('A',0,0);
  for(let i=0;i<6;i++){await relay.push(16000,pcm.subarray(i*160,(i+1)*160),i*10000);await c.advance(10);}
  c.send({type:'release',id:'A',atUs:c.timeOriginUs+60000,frameMapping:map('releaseA',800)});
  arm('B',60000,800);
  for(let i=6;i<8;i++){await relay.push(16000,pcm.subarray(i*160,(i+1)*160),i*10000);await c.advance(10);}
  await relay.eof();
  for(const index of [0,1,2,3,4,7]){
    const chunk=relay.written[index];
    await relay.render(Float32Array.from(plane(chunk,0)),Float32Array.from(plane(chunk,1)));
  }
  assert.equal(parts.length,1);
  c.send({type:'cancel',id:'A',atUs:c.timeOriginUs+80000,frameMapping:map('cancelA',800)});
  assert.deepEqual(Array.from(parts[0].subarray(0,160)),Array(160).fill(0));
  assert.deepEqual(Array.from(parts[0].subarray(160)),Array(160).fill(0),
    'the ending take owns input read exactly at its end');
  c.send({type:'release',id:'B',atUs:c.timeOriginUs+80000,frameMapping:map('releaseB',960)});
  c.send({type:'source-cutoff',source:1,hardRelayCutoff:true,frameMapping:map('cutoff',960)});
  await relay.close();
  assert.deepEqual(c.effects.filter(e=>['discarded','draft'].includes(e.type)).map(e=>[e.id,e.type]),[['A','discarded'],['B','draft']]);
  assert.deepEqual(c.payload,int16(pcm.subarray(1120)));
});

for(const rate of [16000,48000]) {
  test(`raw retention matrix ${rate} Hz keeps an already-resolved lookahead frame during a blocked drain`,async t=>{
    let defer=false,reply,gated=false,unblock,ready=false;
    const c=nativeRelay(t,{counters:true,routeCount(send){if(defer)reply=send;else send();},
      gateWrite:()=>gated ? new Promise(resolve=>{unblock=resolve}) : undefined});
    const read=ReadableStreamDefaultReader.prototype.read;
    t.mock.method(ReadableStreamDefaultReader.prototype,'read',function(...args){
      return read.apply(this,args).then(result=>{
        if(result.value?.numberOfChannels===1&&result.value.timestamp===60000)ready=true;
        return result;
      });
    });
    const relay=c.attach(1),size=rate/100,pcm=rawSignal(7*size);
    c.send({type:'arm',id:'R',mode:'hold',owner:'o',session:'s',pressUs:c.timeOriginUs,
      deliveredUs:c.timeOriginUs,frameMapping:{...mark('arm',0),sourceEpoch:relay.sourceEpoch}});
    for(let i=0;i<4;i++)await feedPacket(c,relay,rate,pcm.subarray(i*size,(i+1)*size),i*10000);
    defer=true;gated=true;
    await relay.push(rate,pcm.subarray(5*size,6*size),50000,1);await c.advance(10);
    assert.equal(typeof reply,'function');reply();
    for(let i=0;i<6&&!unblock;i++)await settle();
    assert.ok(unblock,'counter-woken drain is blocked in the writer');
    await relay.push(rate,pcm.subarray(6*size),60000,1);
    assert.equal(ready,true,'read() resolved the lookahead before the cutoff');
    nativeHold(c,relay,50000,960);
    c.send({type:'source-cutoff',source:1,hardRelayCutoff:true,
      frameMapping:{...mark('cutoff',960),sourceEpoch:relay.sourceEpoch}});
    await relay.close();
    const kept=[...c.payload],draft=outcome(c,'draft');
    gated=false;unblock();await settle();
    assert.deepEqual(kept,[...offlinePcm(pcm.subarray(0,4*size),rate),...offlinePcm(pcm.subarray(5*size),rate)]);
    assert.equal(draft?.reason,'producer_drop');
    assert.equal(draft.continuity,'unconfirmed');
    assert.equal(draft.rawCapture.discardedFrames,1);
    assert.equal(outcome(c,'publication'),undefined);
  });
}

test('raw retention hole with an unknown trailing portion remains wholly missing',async t=>{
  const c=nativeRelay(t),relay=c.attach(1),pcm=rawSignal(3*160);
  c.send({type:'arm',id:'R',mode:'hold',owner:'o',session:'s',pressUs:c.timeOriginUs,
    deliveredUs:c.timeOriginUs,frameMapping:{...mark('arm',0),sourceEpoch:relay.sourceEpoch}});
  for(let i=0;i<3;i++){await relay.push(16000,pcm.subarray(i*160,(i+1)*160),i*10000);await c.advance(10);}
  nativeHold(c,relay,30000,800);
  await relay.render(pcm.subarray(0,160),tags(640,160));
  c.send({type:'source-cutoff',source:1,hardRelayCutoff:true,
    frameMapping:{...mark('cutoff',160),sourceEpoch:relay.sourceEpoch}});
  await relay.close();
  assert.deepEqual(c.payload,int16(pcm.subarray(0,160)));
  assert.deepEqual(outcome(c,'draft')?.missingPcm,[{first:0,end:0,undeliveredSamples:640}]);
  assert.equal(outcome(c,'publication'),undefined);
});

test('raw retention hole outside the frame-owned range cannot be prepended to a draft',async t=>{
  const c=nativeRelay(t),relay=c.attach(1),pcm=rawSignal(8*160);
  await c.advance(100);
  c.send({type:'arm',id:'R',mode:'hold',owner:'o',session:'s',pressUs:c.timeOriginUs+50000,
    deliveredUs:c.timeOriginUs+100000,frameMapping:{...mark('arm',800),sourceEpoch:relay.sourceEpoch}});
  c.send({type:'promote',id:'R'});c.send({type:'policy',id:'R',granted:true});
  for(let i=0;i<8;i++){await relay.push(16000,pcm.subarray(i*160,(i+1)*160),i*10000);await c.advance(10);}
  c.send({type:'release',id:'R',atUs:c.timeOriginUs+180000,
    frameMapping:{...mark('release',960),sourceEpoch:relay.sourceEpoch}});
  await relay.eof();
  for(const index of [0,1,3,4,5,6,7]){
    const chunk=relay.written[index];
    await relay.render(Float32Array.from(plane(chunk,0)),Float32Array.from(plane(chunk,1)));
  }
  await relay.render(zeros(32),zeros(32));
  c.send({type:'source-cutoff',source:1,hardRelayCutoff:true,
    frameMapping:{...mark('cutoff',1120),sourceEpoch:relay.sourceEpoch}});
  await relay.close();
  assert.deepEqual(c.payload,int16(pcm.subarray(960)));
  assert.equal(outcome(c,'draft')?.reason,'source_ended');
  assert.equal(outcome(c,'draft').continuity,'unverified');
  assert.deepEqual(outcome(c,'draft').missingPcm,[]);
  assert.equal(outcome(c,'publication'),undefined);
});

for(const rate of [16000,48000]) {
  test(`raw retention buffer ${rate} Hz stores only uncounted PCM and clears at cancellation`,async t=>{
    let tail,ledger;
    assert.equal(typeof TurnLedger.prototype.setNativeRelayTail,'function');
    const set=TurnLedger.prototype.setNativeRelayTail;
    t.mock.method(TurnLedger.prototype,'setNativeRelayTail',function(source,value){tail=value;ledger=this;return set.call(this,source,value);});
    const c=nativeRelay(t),relay=c.attach(1),size=rate/100,pcm=rawSignal(8*size);
    c.send({type:'arm',id:'R',mode:'hold',owner:'o',session:'s',pressUs:c.timeOriginUs,
      deliveredUs:c.timeOriginUs,frameMapping:{...mark('arm',0),sourceEpoch:relay.sourceEpoch}});
    for(let i=0;i<8;i++)await feedPacket(c,relay,rate,pcm.subarray(i*size,(i+1)*size),i*10000);
    assert.ok(tail);
    const counted=ledger.sourceSampleCount(1);
    assert.ok(tail.chunks.every(chunk=>chunk.first>=counted),'the tail is not a copy of the recorded prefix');
    assert.ok(tail.chunks.reduce((count,chunk)=>count+chunk.pcm.length,0)<=320);
    assert.equal(tail.packets.size,0,'converted input has no duplicate pending copy');
    c.send({type:'cancel',id:'R',atUs:c.timeOriginUs+80000,
      frameMapping:{...mark('cancel',1280),sourceEpoch:relay.sourceEpoch}});
    assert.equal(tail.chunks.length,0);assert.equal(tail.reads.length,0);assert.equal(tail.packets.size,0);
    c.send({type:'detach',source:1});await settle();
  });
}

test('raw retention hole at a successor opening remains a draft after its release proof completes',async t=>{
  const c=nativeRelay(t),relay=c.attach(1),pcm=rawSignal(8*160);
  const map=(name,frame)=>({...mark(name,frame),sourceEpoch:relay.sourceEpoch});
  const arm=(id,at,frame)=>{
    c.send({type:'arm',id,mode:'hold',owner:'o',session:'s',pressUs:c.timeOriginUs+at,
      deliveredUs:c.timeOriginUs+at,frameMapping:map('arm'+id,frame)});
    c.send({type:'promote',id});c.send({type:'policy',id,granted:true});
  };
  arm('A',0,0);
  for(let i=0;i<6;i++){await relay.push(16000,pcm.subarray(i*160,(i+1)*160),i*10000);await c.advance(10);}
  c.send({type:'release',id:'A',atUs:c.timeOriginUs+60000,frameMapping:map('releaseA',800)});
  arm('B',60000,800);
  for(let i=6;i<8;i++){await relay.push(16000,pcm.subarray(i*160,(i+1)*160),i*10000);await c.advance(10);}
  c.send({type:'release',id:'B',atUs:c.timeOriginUs+80000,frameMapping:map('releaseB',960)});
  c.send({type:'input-barrier',atUs:c.timeOriginUs+1000000});
  for(let i=8;i<24;i++){await relay.push(16000,zeros(160),i*10000);await c.advance(10);}
  for(let index=0;index<relay.written.length;index++){
    if(index===5||index===6)continue;
    const chunk=relay.written[index];
    await relay.render(Float32Array.from(plane(chunk,0)),Float32Array.from(plane(chunk,1)));
  }
  await relay.render(zeros(128),zeros(128));
  const a=c.effects.find(e=>e.id==='A'&&e.type==='draft'),b=c.effects.find(e=>e.id==='B'&&e.type==='draft');
  assert.equal(c.effects.some(e=>e.id==='B'&&e.type==='publication'),false,'recovered PCM is not render proof');
  assert.ok(a);assert.ok(b);
  assert.deepEqual([b.reason,b.continuity,b.missingPcm],['producer_drop','unconfirmed',[]]);
  assert.deepEqual(c.payload.slice(a.end-a.first,a.end-a.first+320),int16(pcm.subarray(960)));
  await relay.close();
});

test('raw retention release snapshot cannot enlarge a proposed cut from a later same-tick read',async t=>{
  const c=nativeRelay(t),relay=c.attach(1),pcm=rawSignal(41*160);
  c.send({type:'arm',id:'R',mode:'hold',owner:'o',session:'s',pressUs:c.timeOriginUs,
    deliveredUs:c.timeOriginUs,frameMapping:{...mark('arm',0),sourceEpoch:relay.sourceEpoch}});
  for(let i=0;i<40;i++)await feedPacket(c,relay,16000,pcm.subarray(i*160,(i+1)*160),i*10000);
  nativeHold(c,relay,400000,4800);
  await relay.render(zeros(128),zeros(128));
  const proposal=outcome(c,'publication');assert.ok(proposal);
  assert.equal(proposal.end,6400);
  await relay.push(16000,pcm.subarray(6400),400000);
  await relay.play();
  await relay.render(zeros(96),zeros(96));
  assert.equal(c.effects.filter(e=>e.type==='publication'&&e.id==='R').length,1,
    'later reads in the same clock tick cannot change the publication at the same revision');
  assert.deepEqual(c.payload,int16(pcm.subarray(0,6400)));
  await relay.close();
});

test('raw retention matrix keeps per-epoch sinc rounding at a staged partial boundary',async t=>{
  const c=nativeRelay(t),relay=c.attach(1),pcm=rawSignal(34);
  c.send({type:'arm',id:'R',mode:'hold',owner:'o',session:'s',pressUs:c.timeOriginUs,
    deliveredUs:c.timeOriginUs,frameMapping:{...mark('arm',0),sourceEpoch:relay.sourceEpoch}});
  await relay.push(48000,pcm.subarray(0,17),0);await c.advance(1);
  await relay.push(48000,pcm.subarray(17),100000);await c.advance(1);
  nativeHold(c,relay,2000,0);
  c.send({type:'source-cutoff',source:1,hardRelayCutoff:true,
    frameMapping:{...mark('cutoff',128),sourceEpoch:relay.sourceEpoch}});
  await relay.close();
  const expected=[...offlinePcm(pcm.subarray(0,17),48000),...offlinePcm(pcm.subarray(17),48000)];
  assert.equal(expected.length,12);
  assert.deepEqual(c.payload,expected,'rounding belongs to each existing sinc epoch, not a guessed combined length');
  assert.ok(outcome(c,'draft'));assert.equal(outcome(c,'publication'),undefined);
});

function final7Relay(t, {rejectWrite, gateWrite, counters = false, workerOffsetUs = 0, attachedOffsetUs = 0, clockTimeoutMs, routeCount, onEffect} = {}) {
  t.mock.timers.enable({apis:['setTimeout']});
  let elapsed = 0;
  t.mock.method(performance, 'now', () => elapsed + Math.max(0, -workerOffsetUs) / 1000);
  const savedAudioData = globalThis.AudioData;
  globalThis.AudioData = class {
    constructor(init) { Object.assign(this, init); }
    close() {}
  };
  t.after(() => { globalThis.AudioData = savedAudioData; });
  const timeOriginUs = performance.timeOrigin * 1000 - workerOffsetUs;
  const effects = [], payload = [];
  const core = createCaptureCore({host:workerOffsetUs ? 'worker' : 'test', post(message) {
    if (message.type === 'effect' || message.type === 'effect-start') {
      effects.push(message.effect);
      onEffect?.(message.effect);
    }
    if (message.type === 'pcm') {
      payload.push(...message.pcm);
      core.receive({type:'pcm-accepted', id:message.id});
    }
  }});
  const send = event => core.receive(event);
  const advance = async ms => {
    elapsed += ms;
    t.mock.timers.tick(ms);
    await settle();
    await settle();
  };

  const attach = source => {
    const frameEpoch = 'f', sourceEpoch = 'source-' + source;
    let raw, input, rendered = 0, discardedFrames = 0, rawFrames = 0, queuedFrames = 0;
    const written = [];
    let aborted = 0;
    const counter = counters ? new MessageChannel() : null;
    if (counter) {
      counter.port1.onmessage = ({data}) => {
        const sample = () => data === "snapshot"
          ? {count:discardedFrames, total:rawFrames + queuedFrames + discardedFrames, live:true}
          : discardedFrames;
        const receipt = sample();
        const reply = () => counter.port1.postMessage(receipt);
        if (routeCount) routeCount(reply, () => counter.port1.postMessage(sample()), receipt);
        else reply();
      };
      t.after(() => { counter.port1.close(); counter.port2.close(); });
    }
    send({type:'attach', source, epoch:sourceEpoch, timeKind:'render', nativeFrames:true, sourceMarkers:true,
      frameEpoch, sourceEpoch, frameAnchor:0, rate:16000, tailUs:100000, atUs:timeOriginUs + Math.max(0, workerOffsetUs) + attachedOffsetUs,
      relayTimeOriginUs:timeOriginUs, relayClockTimeoutMs:clockTimeoutMs, relayCounterPort:counter?.port2,
      readable:new ReadableStream({start(controller) { input = controller; }}),
      relayReadable:new ReadableStream({start(controller) { raw = controller; }}),
      relayWritable:new WritableStream({
        write(frame) {
          if (rejectWrite?.(written.length)) throw new Error('generator write rejected');
          written.push(frame);
          return gateWrite?.(written.length, frame);
        },
        abort() {
          aborted++;
        },
      })});
    t.after(() => send({type:'detach', source}));
    const push = async (sampleRate, pcm, timestamp, discards = discardedFrames) => {
      discardedFrames = discards;
      rawFrames++;
      queuedFrames = Math.max(0, queuedFrames - 1);
      raw.enqueue({sampleRate, numberOfChannels:1, numberOfFrames:pcm.length, timestamp,
        copyTo(channel) { channel.set(pcm); }, close() {}});
      await settle();
      await settle();
    };
    const render = async (pcm, markers, withMetadata = true) => {
      const end = rendered + pcm.length;
      for (let first = Math.ceil(rendered / 128) * 128; withMetadata && first < end; first += 128) {
        send({type:'native-block', source, block:{...block(first), sourceEpoch}});
      }
      const planes = [pcm, tags(rendered, pcm.length), markers];
      input.enqueue({sampleRate:16000, numberOfChannels:3, numberOfFrames:pcm.length, timestamp:rendered * 62.5,
        copyTo(channel, {planeIndex}) { channel.set(planes[planeIndex]); }, close() {}});
      rendered = end;
      await settle();
      await settle();
    };
    let played = 0;
    const play = async () => {
      while (played < written.length) {
        const chunk = written[played++];
        await render(plane(chunk, 0), plane(chunk, 1));
      }
    };
    return {source, frameEpoch, sourceEpoch, written, get aborted() { return aborted; }, push, render, play,
      discard(count, queued) { discardedFrames = count; queuedFrames = queued; },
      eof:async (discards = discardedFrames) => { discardedFrames = discards; raw.close(); await settle(); await settle(); },
      close:async () => { input.close(); await settle(); await settle(); }};
  };
  return {send, attach, advance, effects, payload, timeOriginUs};
}

for (const settleWith of ['ACK','deadline']) {
test(`F7-1 counted PAGE rollback on resolved lookahead fences ${settleWith} during previous write`, async t => {
  await import('../../../src/therapy/server/static/capture-v62/mic-capture-clock.js');
  let holdReceipt = false, gated = false, unblock;
  const receipts = [];
  const c = final7Relay(t, {workerOffsetUs:320900, attachedOffsetUs:160100, counters:true,
    clockTimeoutMs:new NativeCaptureClock.Provider().timeoutMs,
    routeCount(reply, _, receipt) { if (holdReceipt) receipts.push({reply, receipt}); else reply(); },
    gateWrite:() => gated ? new Promise(resolve => { unblock = resolve; }) : undefined});
  const relay = c.attach(1), pcm = rawSignal(32*160), pressUs = c.timeOriginUs + 481000;
  await c.advance(197.2);
  nativeHold({...c,timeOriginUs:pressUs},relay,100000,1600);
  for (let i = 0; i < 30; i++) await feedPacket(c,relay,16000,pcm.subarray(i*160,(i+1)*160),462800+i*10000);
  const proposal = outcome(c,'publication');
  assert.ok(proposal);
  holdReceipt = gated = true;
  await relay.push(16000,pcm.subarray(4800,4960),772800,1);
  await c.advance(10);
  assert.equal(receipts.length,1);
  assert.deepEqual(receipts[0].receipt,{count:1,total:32,live:true});
  receipts.shift().reply();
  for (let i = 0; i < 8 && !unblock; i++) await settle();
  assert.ok(unblock,'the first staged packet is blocked in writer.write');
  await relay.push(16000,pcm.subarray(4960),-1000000,2);
  await c.advance(10);
  assert.equal(receipts.length,1,'the lookahead rollback was copied and sent its own counter request');
  assert.deepEqual(receipts[0].receipt,{count:2,total:34,live:true});
  receipts.shift().reply();
  await settle(); await settle();
  if(settleWith==='ACK') c.send({type:'published',id:'R',revision:proposal.revision});
  const sealed = outcome(c,'sealed');
  c.send({type:'deadline',id:'R',atUs:pressUs+11000000});
  const draft = outcome(c,'draft');
  gated = holdReceipt = false;
  unblock();
  for(let i=0;i<6;i++) await c.advance(10);
  assert.equal(c.effects.filter(e=>e.type==='fault'&&e.reason==='relay_clock_changed').length,1,
    'draining the same lookahead eventually detects the clock fault');
  c.send({type:'detach',source:1});
  await settle();
  assert.deepEqual([sealed?.type,draft?.reason],[undefined,'relay_clock_changed']);
});
}

test('F7-2 staged 44.1 kHz packet and its owed sinc samples survive cutoff', async t => {
  let defer = false;
  const c = final7Relay(t,{counters:true,routeCount(reply){if(!defer)reply();}});
  const relay=c.attach(1),rate=44100,pcm=rawSignal(4*441+233);
  c.send({type:'arm',id:'R',mode:'hold',owner:'o',session:'s',pressUs:c.timeOriginUs,
    deliveredUs:c.timeOriginUs,frameMapping:{...mark('arm',0),sourceEpoch:relay.sourceEpoch}});
  for(let i=0;i<4;i++) await feedPacket(c,relay,rate,pcm.subarray(i*441,(i+1)*441),i*10000);
  defer=true;
  await relay.push(rate,pcm.subarray(4*441),150000);
  await c.advance(5);
  nativeHold(c,relay,45000,640);
  c.send({type:'source-cutoff',source:1,hardRelayCutoff:true,
    frameMapping:{...mark('cutoff',640),sourceEpoch:relay.sourceEpoch}});
  await relay.close();
  assert.ok(outcome(c,'draft'));
  assert.deepEqual(c.payload,[...offlinePcm(pcm.subarray(0,4*441),rate),...offlinePcm(pcm.subarray(4*441),rate)]);
});

for (const finish of ['drain','deadline']) {
  test(`F7-3 late observed 44.1 kHz bound through ${finish}`, async t=>{
    const c=final7Relay(t),relay=c.attach(1),rate=44100,pcm=rawSignal(20*441);
    c.send({type:'arm',id:'R',mode:'hold',owner:'o',session:'s',pressUs:c.timeOriginUs,
      deliveredUs:c.timeOriginUs,frameMapping:{...mark('arm',0),sourceEpoch:relay.sourceEpoch}});
    for(let i=0;i<20;i++){
      await relay.push(rate,pcm.subarray(i*441,(i+1)*441),i*10000);
      await c.advance(10);
      if(i<4) await relay.play();
    }
    nativeHold(c,relay,200000,640);
    assert.equal(outcome(c,'publication'),undefined);
    if(finish==='deadline'){
      c.send({type:'deadline',id:'R',atUs:c.timeOriginUs+11000000});
      assert.ok(outcome(c,'draft'));
      const supported=new PcmResampler(rate).push(floatToPcm16(pcm)).length;
      assert.deepEqual(c.payload,offlinePcm(pcm,rate).slice(0,supported));
    }
    for(let i=20;i<29;i++) await feedPacket(c,relay,rate,zeros(441),i*10000);
    await relay.render(zeros(128),zeros(128));
    if(finish==='drain'){
      assert.ok(outcome(c,'publication'));
      assert.deepEqual(c.payload.slice(0,3200),offlinePcm(pcm,rate));
    }else assert.equal(outcome(c,'publication'),undefined);
    await relay.close();
  });
}

for(const rate of [16000,44100,48000]) for(const delayed of [false,true]){
  test(`F7-4 raw suffix with ${delayed ? "delayed" : "immediate"} arm delivery at ${rate} Hz`,async t=>{
    const c=final7Relay(t),relay=c.attach(1),size=rate/100,pcm=rawSignal(8*size);
    const arm=()=>c.send({type:'arm',id:'R',mode:'hold',owner:'o',session:'s',pressUs:c.timeOriginUs,
      deliveredUs:c.timeOriginUs+(delayed ? 80000 : 0),frameMapping:{...mark('arm',0),sourceEpoch:relay.sourceEpoch}});
    if(!delayed) arm();
    for(let i=0;i<8;i++){
      await relay.push(rate,pcm.subarray(i*size,(i+1)*size),i*10000);
      await c.advance(10);
      if(i<3) await relay.play();
    }
    if(delayed) arm();
    c.send({type:'promote',id:'R'});c.send({type:'policy',id:'R',granted:true});
    c.send({type:'release',id:'R',atUs:c.timeOriginUs+80000,
      frameMapping:{...mark('release',480),sourceEpoch:relay.sourceEpoch}});
    c.send({type:'source-cutoff',source:1,hardRelayCutoff:true,
      frameMapping:{...mark('cutoff',480),sourceEpoch:relay.sourceEpoch}});
    await relay.close();
    const draft=outcome(c,'draft');
    assert.ok(draft);
    assert.equal(c.payload.length,1280,`draft kept ${c.payload.length}/1280 pre-release samples, omissions ${JSON.stringify(draft.missingPcm)}`);
    assert.deepEqual(c.payload,offlinePcm(pcm,rate));
  });
}

for(const rate of [16000,44100,48000]){
  test(`F7-5 release inside a copied packet at ${rate} Hz excludes the next same-tick read`,async t=>{
    const c=final7Relay(t),relay=c.attach(1),size=rate/100,pcm=rawSignal(7*size);
    c.send({type:'arm',id:'R',mode:'hold',owner:'o',session:'s',pressUs:c.timeOriginUs,
      deliveredUs:c.timeOriginUs,frameMapping:{...mark('arm',0),sourceEpoch:relay.sourceEpoch}});
    for(let i=0;i<5;i++) await feedPacket(c,relay,rate,pcm.subarray(i*size,(i+1)*size),i*10000);
    await relay.push(rate,pcm.subarray(5*size,6*size),50000);
    await c.advance(5);
    nativeHold(c,relay,55000,640);
    await relay.push(rate,pcm.subarray(6*size),60000);
    c.send({type:'source-cutoff',source:1,hardRelayCutoff:true,
      frameMapping:{...mark('cutoff',640),sourceEpoch:relay.sourceEpoch}});
    await relay.close();
    const draft=outcome(c,'draft');assert.ok(draft);
    assert.equal(c.payload.length,1120,'keep all available real PCM within the publication end allowance');
    assert.deepEqual(c.payload.slice(0,900),offlinePcm(pcm.subarray(0,6*size),rate).slice(0,900));
    assert.equal(outcome(c,'publication'),undefined);
  });
}

test('F7-1 clock classification preview preserves the live normalization state',async()=>{
  const text=await readFile(new URL('capture-core.js',root),'utf8');
  const factory=vm.runInNewContext(text.slice(text.indexOf('// The relay feeds'),text.indexOf('export function createCaptureCore'))+';relayClock');
  const clock=factory(320900,481000,true),control=factory(320900,481000,true);
  for(const current of [clock,control])current.read(462800,10000,0,500000);
  const expected=JSON.stringify(control.read(185900,10000,1,520000));
  assert.equal(JSON.stringify(clock.preview(185900,10000,1,520000)),expected);
  assert.equal(JSON.stringify(clock.preview(185900,10000,1,520000)),expected);
  assert.equal(JSON.stringify(clock.read(185900,10000,1,520000)),expected,
    'counter preflight does not consume the live clock transition');
});

for(const extra of [-1,0,1]) {
  test(`F7-4 unowned suffix respects the existing render ring at ${extra} samples`,async t=>{
    let tail,ledger;
    const set=TurnLedger.prototype.setNativeRelayTail;
    t.mock.method(TurnLedger.prototype,'setNativeRelayTail',function(source,value){tail=value;ledger=this;return set.call(this,source,value);});
    const c=final7Relay(t),relay=c.attach(1),budget=8448,total=budget+extra,pcm=rawSignal(total);
    for(let first=0;first<total;first+=160){await relay.push(16000,pcm.subarray(first,first+160),first*62.5);await c.advance(10);}
    const first=Math.max(0,total-budget);
    assert.equal(ledger.nativeRelayTailState(1).idleSamples,budget,'the ledger exposes its existing 528ms render-ring budget');
    assert.equal(tail.chunks[0].first,first);
    assert.deepEqual(tail.chunks.flatMap(part=>Array.from(part.pcm)),int16(pcm.subarray(first)));
    assert.ok(tail.reads.every(read=>read.end>first));
    if(extra===1){
      const atUs=c.timeOriginUs+total*62.5;
      c.send({type:'arm',id:'R',mode:'hold',owner:'o',session:'s',pressUs:c.timeOriginUs,
        deliveredUs:atUs,frameMapping:{...mark('arm',0),sourceEpoch:relay.sourceEpoch}});
      c.send({type:'promote',id:'R'});c.send({type:'policy',id:'R',granted:true});
      c.send({type:'release',id:'R',atUs,frameMapping:{...mark('release',0),sourceEpoch:relay.sourceEpoch}});
      c.send({type:'source-cutoff',source:1,hardRelayCutoff:true,
        frameMapping:{...mark('cutoff',0),sourceEpoch:relay.sourceEpoch}});
      await relay.close();
      assert.ok(outcome(c,'draft'));assert.equal(outcome(c,'publication'),undefined);
      assert.deepEqual(c.payload,int16(pcm.subarray(first)),'a delayed arm cannot own samples older than the ring');
    }
  });
}

for(const ending of ['eof','retired','park','cancel']){
  test(`F7-4 unowned suffix is disposed at existing ${ending} settlement`,async t=>{
    let tail;
    const set=TurnLedger.prototype.setNativeRelayTail;
    t.mock.method(TurnLedger.prototype,'setNativeRelayTail',function(source,value){tail=value;return set.call(this,source,value);});
    const c=final7Relay(t),relay=c.attach(1),pcm=rawSignal(8*160);
    for(let i=0;i<8;i++){await relay.push(16000,pcm.subarray(i*160,(i+1)*160),i*10000);await c.advance(10);}
    assert.ok(tail.chunks.length,'an eligible delayed arm can still own this suffix');
    if(ending==='eof')await relay.eof();
    if(ending==='retired')c.send({type:'detach',source:1});
    if(ending==='park')c.send({type:'interrupt',atUs:c.timeOriginUs+80000});
    if(ending==='cancel'){
      c.send({type:'arm',id:'R',mode:'hold',owner:'o',session:'s',pressUs:c.timeOriginUs,
        deliveredUs:c.timeOriginUs+80000,frameMapping:{...mark('arm',0),sourceEpoch:relay.sourceEpoch}});
      c.send({type:'cancel',id:'R',atUs:c.timeOriginUs+80000,
        frameMapping:{...mark('cancel',1280),sourceEpoch:relay.sourceEpoch}});
      assert.equal(outcome(c,'discarded')?.type,'discarded');
    }
    await settle();await settle();
    assert.equal(tail.chunks.length,0);assert.equal(tail.reads.length,0);assert.equal(tail.packets.size,0);
    assert.equal(outcome(c,'draft'),undefined);assert.equal(outcome(c,'publication'),undefined);
  });
}

test('F7-4 cancelling a successor preserves the pending predecessors uncounted suffix',async t=>{
  const c=final7Relay(t),relay=c.attach(1),pcm=rawSignal(12*160);
  const mapping=(name,frame)=>({...mark(name,frame),sourceEpoch:relay.sourceEpoch});
  const arm=(id,at,frame)=>{
    c.send({type:'arm',id,mode:'hold',owner:'o',session:'s',pressUs:c.timeOriginUs+at,
      deliveredUs:c.timeOriginUs+at,frameMapping:mapping('arm'+id,frame)});
    c.send({type:'promote',id});c.send({type:'policy',id,granted:true});
  };
  arm('A',0,0);
  for(let i=0;i<8;i++){
    await relay.push(16000,pcm.subarray(i*160,(i+1)*160),i*10000);await c.advance(10);
    if(i<3)await relay.play();
  }
  c.send({type:'release',id:'A',atUs:c.timeOriginUs+80000,frameMapping:mapping('releaseA',1280)});
  arm('B',80000,1280);
  for(let i=8;i<12;i++){await relay.push(16000,pcm.subarray(i*160,(i+1)*160),i*10000);await c.advance(10);}
  c.send({type:'cancel',id:'B',atUs:c.timeOriginUs+120000,frameMapping:mapping('cancelB',1920)});
  c.send({type:'source-cutoff',source:1,hardRelayCutoff:true,frameMapping:mapping('cutoff',480)});
  await relay.close();
  assert.equal(c.effects.find(e=>e.type==='draft')?.id,'A');
  assert.equal(c.effects.some(e=>e.type==='publication'),false);
  assert.deepEqual(c.payload,int16(pcm.subarray(0,1280)),'a cancelled successor cannot prune audio still owned by its predecessor');
});

test('hands-free page-clock close preserves recovered PCM at the successor boundary without duplication',async t=>{
  const c=nativeRelay(t),relay=c.attach(1),pcm=rawSignal(24*160);
  const mapping=(name,frame)=>({...mark(name,frame),sourceEpoch:relay.sourceEpoch});
  const onset=6*160;
  for(let i=0;i<24;i++){
    await relay.push(16000,pcm.subarray(i*160,(i+1)*160),i*10000);await c.advance(10);
    if(i!==14){
      const chunk=relay.written[i];
      await relay.render(Float32Array.from(plane(chunk,0)),Float32Array.from(plane(chunk,1)));
    }
    if(i===10){
      c.send({type:'arm',id:'H',mode:'auto',owner:'o',session:'s',source:1,nativeUs:onset*62.5,
        deliveredUs:c.timeOriginUs+110000,pressSample:onset});
      c.send({type:'promote',id:'H',mode:'hands-free'});c.send({type:'policy',id:'H',granted:true});
    }
    if(i===14){
      // Close hands-free by page clock right as packet 14 is dropped, then immediately press manual hold B.
      c.send({type:'release',id:'H',atUs:c.timeOriginUs+150000,frameMapping:mapping('releaseH',14*160)});
      c.send({type:'arm',id:'B',mode:'hold',owner:'o',session:'s',pressUs:c.timeOriginUs+150000,
        deliveredUs:c.timeOriginUs+150000,frameMapping:mapping('armB',14*160)});
      c.send({type:'promote',id:'B',mode:'hold'});c.send({type:'policy',id:'B',granted:true});
    }
  }
  c.send({type:'release',id:'B',atUs:c.timeOriginUs+240000,frameMapping:mapping('releaseB',23*160)});
  c.send({type:'input-barrier',atUs:c.timeOriginUs+1000000});
  await relay.eof();await relay.close();
  const h=c.effects.find(e=>e.id==='H'&&['draft','publication'].includes(e.type));
  const b=c.effects.find(e=>e.id==='B'&&['draft','publication'].includes(e.type));
  assert.ok(h,'hands-free turn produced no outcome');
  assert.ok(b,'successor manual hold produced no outcome');
  assert.equal(h.type,'draft');
  assert.deepEqual(c.payload,int16(pcm),'recovered packet at the timed hands-free successor boundary must not be lost or duplicated');
});

test('hands-free page-clock close preserves unrendered raw tail during a render stall',async t=>{
  const c=nativeRelay(t),relay=c.attach(1),pcm=rawSignal(15*160);
  const mapping=(name,frame)=>({...mark(name,frame),sourceEpoch:relay.sourceEpoch});
  const onset=6*160;
  for(let i=0;i<15;i++){
    await relay.push(16000,pcm.subarray(i*160,(i+1)*160),i*10000);await c.advance(10);
    if(i<12)await relay.play();
    if(i===10){
      c.send({type:'arm',id:'H',mode:'auto',owner:'o',session:'s',source:1,nativeUs:onset*62.5,
        deliveredUs:c.timeOriginUs+110000,pressSample:onset});
      c.send({type:'promote',id:'H',mode:'hands-free'});c.send({type:'policy',id:'H',granted:true});
    }
  }
  c.send({type:'release',id:'H',atUs:c.timeOriginUs+150000,frameMapping:mapping('releaseH',15*160)});
  c.send({type:'source-cutoff',source:1,hardRelayCutoff:true,frameMapping:mapping('cutoff',15*160)});
  await relay.close();
  const h=c.effects.find(e=>e.id==='H'&&e.type==='draft');
  assert.ok(h,'stalled hands-free page-clock close produced no draft');
  assert.deepEqual(c.payload,int16(pcm),'unrendered raw tail before timed hands-free close must not be dropped');
});
