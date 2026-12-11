import assert from 'node:assert/strict';
import {test} from 'node:test';
import {readFile} from 'node:fs/promises';
import vm from 'node:vm';
import {TurnLedger} from '../../../src/therapy/server/static/capture-v62/turn-ledger.js';
import {createCaptureCore} from '../../../src/therapy/server/static/capture-v62/capture-core.js';
import {PcmResampler, floatToPcm16} from '../../../src/therapy/server/static/capture-v61/mic-capture-pcm.js';
const MOD=2**24;
const tags=(first,length)=>Float32Array.from({length},(_,i)=>((first+i)%MOD+1)/MOD);
const block=first=>({epoch:'f',sourceEpoch:'s',firstFrame:first,rawFirstFrame:first,length:128,present:true});
const mark=(id,frame)=>({epoch:'f',sourceEpoch:'s',markId:id,frameLow:frame,frameHigh:frame,lowerKnown:true,mappingValid:true});
const settle=()=>new Promise(setImmediate);
const zeros=length=>new Float32Array(length);
const plane=(chunk,index)=>Array.from(chunk.data.subarray(index*chunk.numberOfFrames,(index+1)*chunk.numberOfFrames));
function nativeRelay(t, {rejectWrite, gateWrite, counters = false, workerOffsetUs = 0, attachedOffsetUs = 0, clockTimeoutMs, routeCount, onEffect, onRawRead, frameAnchor = 0} = {}) {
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
      frameEpoch, sourceEpoch, frameAnchor, rate:16000, tailUs:100000, atUs:timeOriginUs + Math.max(0, workerOffsetUs) + attachedOffsetUs,
      relayTimeOriginUs:timeOriginUs, relayClockTimeoutMs:clockTimeoutMs, relayCounterPort:counter?.port2,
      readable:new ReadableStream({start(controller) { input = controller; }}),
      relayReadable:new ReadableStream({start(controller) { raw = controller; }}),
      relayWritable:new WritableStream({
        write(frame) {
          if (rejectWrite?.(written.length)) throw new Error('generator write rejected');
          written.push(frame);
          return gateWrite?.(written.length, frame);
        },
      })});
    t.after(() => send({type:'detach', source}));
    const push = async (sampleRate, pcm, timestamp, discards = discardedFrames) => {
      discardedFrames = discards;
      rawFrames++;
      queuedFrames = Math.max(0, queuedFrames - 1);
      raw.enqueue({sampleRate, numberOfChannels:1, numberOfFrames:pcm.length, timestamp,
        copyTo(channel) { channel.set(pcm); onRawRead?.({pcm:pcm.slice(),atUs:timeOriginUs+performance.now()*1000}); }, close() {}});
      await settle();
      await settle();
    };
    const render = async (pcm, markers, withMetadata = true) => {
      const end = rendered + pcm.length;
      for (let first = Math.ceil(rendered / 128) * 128; withMetadata && first < end; first += 128) {
        send({type:'native-block', source, block:{...block(first+frameAnchor), sourceEpoch}});
      }
      const planes = [pcm, tags(rendered+frameAnchor, pcm.length), markers];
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
    return {source, frameEpoch, sourceEpoch, written, push, render, play, fail:async error => { input.error(error); await settle(); await settle(); await settle(); },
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


const root=new URL('../../../src/therapy/server/static/capture-v62/',import.meta.url);
const int16=pcm=>Array.from(floatToPcm16(pcm));
const clockFaults=c=>c.effects.filter(e=>e.type==='fault'&&e.reason==='relay_clock_changed').length;
const summary=e=>e&&{type:e.type,id:e.id,reason:e.reason,disposition:e.disposition,continuity:e.continuity,
  first:e.first,end:e.end,missingPcm:e.missingPcm,pcm:e.pcm?.length};
const armAt=(c,relay,id,pressUs,deliveredUs,frame=0)=>c.send({type:'arm',id,mode:'hold',owner:'o',session:'s',
  pressUs:c.timeOriginUs+pressUs,deliveredUs:c.timeOriginUs+deliveredUs,frameMapping:{...mark('arm'+id,frame),sourceEpoch:relay.sourceEpoch}});
const grant=(c,id)=>{c.send({type:'promote',id});c.send({type:'policy',id,granted:true});};
const mapping=(relay,name,frame)=>({...mark(name,frame),sourceEpoch:relay.sourceEpoch});
// Q9/Q10: realistic read-ahead. The renderer trails the raw reader by `lag` relay blocks; nothing
// is lost and every sample is eventually rendered. Base keeps what the render ring holds.
function laggedRelay(t,rate){
  const c=nativeRelay(t),relay=c.attach(1),size=rate/100;
  let played=0,pushed=0;
  const playTo=async n=>{while(played<n){const chunk=relay.written[played++];await relay.render(plane(chunk,0),plane(chunk,1));}};
  const step=async(pcm,lag)=>{
    await relay.push(rate,pcm.subarray(pushed*size,(pushed+1)*size),pushed*10000);pushed++;
    await c.advance(10);await playTo(Math.max(played,relay.written.length-lag));
  };
  const renderedCount=()=>relay.written.slice(0,played).reduce((n,chunk)=>n+chunk.numberOfFrames,0);
  return {c,relay,size,step,playTo,renderedCount,get pushed(){return pushed;}};
}

const offlineCache=new Map();
const offlineOf=(pcm,rate)=>{const key=pcm.length+':'+rate;if(!offlineCache.has(key))offlineCache.set(key,offlinePcm(pcm,rate).map(v=>v|0));return offlineCache.get(key);};
const finalOf=(c,id)=>c.effects.find(e=>e.id===id&&['draft','publication','not-recorded','discarded'].includes(e.type));
// Payload slices per turn, in effect order.
function turnPayloads(c){
  const out=[];let offset=0;
  for(const e of c.effects)if(['draft','publication'].includes(e.type)){
    const n=e.end-e.first;out.push({id:e.id,type:e.type,first:e.first,end:e.end,pcm:c.payload.slice(offset,offset+n)});offset+=n;
  }
  return out;
}
function assertDraftTiles(effect,pcm,all,opening,end){
  pcm=Array.from(pcm);all=Array.from(all,sample=>sample|0);
  assert.equal(effect.type,'draft');
  let raw=opening,stored=0;
  for(const hole of effect.missingPcm??[]){
    assert.ok(Number.isSafeInteger(hole.first)&&hole.first>=stored&&hole.first<=pcm.length,'holes are ordered and do not overlap PCM');
    assert.equal(hole.end,hole.first,'uncaptured samples occupy no stored PCM');
    const length=hole.first-stored;
    assert.deepEqual(pcm.slice(stored,hole.first),all.slice(raw,raw+length),'stored span exactly precedes its hole');
    raw+=length;stored=hole.first;
    assert.ok(Number.isSafeInteger(hole.undeliveredSamples)&&hole.undeliveredSamples>0,'each hole has an exact positive extent');
    raw+=hole.undeliveredSamples;
    assert.ok(raw<=end,'a hole cannot overlap the end or another owned range');
  }
  assert.deepEqual(pcm.slice(stored),all.slice(raw,end),'the final stored span reaches the owned end');
  raw+=pcm.length-stored;
  assert.equal(raw,end,'PCM and missing spans tile the publication-mapped range exactly');
}
function assertCompositionTiles(turns,gaps,all){
  all=Array.from(all,sample=>sample|0);
  const intervals=[...gaps.map(([first,end])=>({first,end,gap:true})),...turns].sort((a,b)=>a.first-b.first);
  let cursor=0;
  for(const interval of intervals){
    assert.equal(interval.first,cursor,'PCM and unowned gaps neither overlap nor leave a gap');
    assert.ok(interval.end>=interval.first);
    if(!interval.gap)assert.deepEqual(interval.pcm,all.slice(interval.first,interval.end),'each owned sample appears exactly once');
    cursor=interval.end;
  }
  assert.equal(cursor,all.length,'both turns and explicitly unowned audio tile the cached range');
}

// ---------------------------------------------------------------- round 10 review probes
const effectsOf=(c,id)=>turnPayloads(c).filter(e=>e.id===id);
const reasonsOf=c=>c.effects.filter(e=>e.type==='draft').map(e=>e.reason);
// Walks a draft (stored PCM plus zero-width holes) from `opening` in source order and returns
// the source interval it covers, asserting every stored sample is the offline sample there.
function coveredRaw(effect,pcm,all,opening){
  pcm=Array.from(pcm);all=Array.from(all,sample=>sample|0);
  let raw=opening,stored=0;
  for(const hole of effect.missingPcm??[]){
    assert.equal(hole.end,hole.first);
    assert.deepEqual(pcm.slice(stored,hole.first),all.slice(raw,raw+hole.first-stored),'stored span exact');
    raw+=hole.first-stored;stored=hole.first;raw+=hole.undeliveredSamples;
  }
  assert.deepEqual(pcm.slice(stored),all.slice(raw,raw+pcm.length-stored),'final stored span exact');
  return {first:opening,end:raw+pcm.length-stored};
}
// Where a gapless payload sits in the offline stream (first index whose next 32 samples match).
function locate(pcm,all){
  pcm=Array.from(pcm);all=Array.from(all,sample=>sample|0);
  const n=Math.min(32,pcm.length);
  for(let i=0;i+pcm.length<=all.length;i++){
    let ok=true;for(let k=0;k<n&&ok;k++)ok=all[i+k]===pcm[k];
    if(ok)return i;
  }
  return -1;
}
function laggedRelayWith(t,rate,options){
  let ledger,tail;
  const accept=TurnLedger.prototype.accept,set=TurnLedger.prototype.setNativeRelayTail;
  t.mock.method(TurnLedger.prototype,'accept',function(event){ledger=this;return accept.call(this,event);});
  if(typeof set==='function')t.mock.method(TurnLedger.prototype,'setNativeRelayTail',function(source,value){tail=value;return set.call(this,source,value);});
  const c=nativeRelay(t,options),relay=c.attach(1),size=rate/100;
  let played=0,pushed=0;
  const playTo=async n=>{while(played<n){const chunk=relay.written[played++];await relay.render(plane(chunk,0),plane(chunk,1));}};
  const step=async(pcm,lag)=>{
    await relay.push(rate,pcm.subarray(pushed*size,(pushed+1)*size),pushed*10000);pushed++;
    await c.advance(10);await playTo(Math.max(played,relay.written.length-lag));
  };
  const renderedCount=()=>relay.written.slice(0,played).reduce((n,chunk)=>n+chunk.numberOfFrames,0);
  const readCount=()=>relay.written.reduce((n,chunk)=>n+chunk.numberOfFrames,0);
  return {c,relay,size,step,playTo,renderedCount,readCount,ledgerCount:()=>ledger.sourceSampleCount(1),tail:()=>tail,get pushed(){return pushed;}};
}
function walk(effect,pcm,all,opening){
  pcm=Array.from(pcm);all=Array.from(all,sample=>sample|0);
  let raw=opening,stored=0,firstMismatch=null;
  const check=(from,to)=>{for(let k=from;k<to&&firstMismatch===null;k++)if(pcm[k]!==all[raw+k-from])firstMismatch=raw+k-from;};
  for(const hole of effect.missingPcm??[]){check(stored,hole.first);raw+=hole.first-stored;stored=hole.first;raw+=hole.undeliveredSamples??0;}
  check(stored,pcm.length);
  return {first:opening,end:raw+pcm.length-stored,firstMismatch};
}

// ---------------------------------------------------------------- round 11 review probes
const pushRange=async(c,relay,rate,pcm,from,to)=>{const size=rate/100;for(let i=from;i<to;i++){await relay.push(rate,pcm.subarray(i*size,(i+1)*size),i*10000);await c.advance(10);}};
const pushAfterAdvance=async(c,relay,rate,pcm,from,to)=>{const size=rate/100;for(let i=from;i<to;i++){await c.advance(10);await relay.push(rate,pcm.subarray(i*size,(i+1)*size),i*10000);}};
const draftOf=(c,id)=>c.effects.find(e=>e.type==='draft'&&e.id===id);

// X1: an unrendered hold press 960 frames past the delivered end. WebAudio has already rendered
// `stall` frames of stall fill after the delivered end, but their 128-frame block is incomplete, so
// the assembler still holds them: the ledger has not been told. The draft is cut while the render
// stream is open. The opening must be the press's source sample, or carry an unknown marker.
for(const rate of [16000,44100,48000])for(const stall of [0,32,127,200])for(const ending of ['deadline','suspend']){
  test(`X1 ${rate} Hz unrendered hold 960 frames past the delivered end, ${stall} undrained stall frames, ${ending}`,async t=>{
    const r=laggedRelayWith(t,rate,{}),{c,relay}=r,pcm=rawSignal(80*r.size);
    for(let i=0;i<20;i++)await r.step(pcm,0);
    const through=r.renderedCount();
    if(stall)await relay.render(zeros(stall),zeros(stall));
    const pressFrame=through+960,pressRaw=through+960-stall;
    await pushRange(c,relay,rate,pcm,20,30);
    armAt(c,relay,'R',300000,300000,pressFrame);grant(c,'R');
    await pushRange(c,relay,rate,pcm,30,60);
    c.send({type:'release',id:'R',atUs:c.timeOriginUs+600000,frameMapping:mapping(relay,'release',pressFrame+4800)});
    if(ending==='suspend')c.send({type:'flush',source:1,reason:'suspend'});
    if(!finalOf(c,'R'))c.send({type:'deadline',id:'R',atUs:c.timeOriginUs+20000000});
    const fin=finalOf(c,'R'),all=offlineOf(pcm,rate),kept=c.payload,at=kept.length?locate(kept,all):null;
    t.diagnostic(JSON.stringify({through,stall,pressFrame,pressRaw,at,kept:kept.length,point:r.tail()?.sourcePoint?.()??null,outcome:summary(fin)}));
    assert.equal(fin?.type,'draft');
    assert.ok(at>=pressRaw,`opens ${pressRaw-at} samples before the press`);
    const unknown=(fin.missingPcm??[]).some(g=>g.unknown===true&&g.first===0);
    assert.ok(at===pressRaw||unknown,`opens ${at-pressRaw} samples after the press, missingPcm ${JSON.stringify(fin.missingPcm)}`);
  });
}

// X2: hold A released 800 frames past the delivered end, hold B pressed 1200 frames past it, both
// unrendered, with `stall` undrained stall frames right after the delivered end. A drafts first;
// then everything renders. A must keep nothing of B; B (or nobody, if cancelled) owns B's opening.
for(const rate of [16000,48000])for(const stall of [0,64,127])for(const cancelled of [false,true]){
  test(`X2 ${rate} Hz hold A then hold B, ${stall} undrained stall frames before B's unrendered press, B ${cancelled?'cancelled':'live'}`,async t=>{
    const r=laggedRelayWith(t,rate,{}),{c,relay}=r,pcm=rawSignal(100*r.size);
    armAt(c,relay,'A',0,0,0);grant(c,'A');
    for(let i=0;i<20;i++){await c.advance(10);await relay.push(rate,pcm.subarray(i*r.size,(i+1)*r.size),i*10000);await r.playTo(relay.written.length);}
    const through=r.renderedCount();
    if(stall)await relay.render(zeros(stall),zeros(stall));
    await pushAfterAdvance(c,relay,rate,pcm,20,26);
    c.send({type:'release',id:'A',atUs:c.timeOriginUs+255000,frameMapping:mapping(relay,'releaseA',through+800)});
    armAt(c,relay,'B',275000,275000,through+1200);grant(c,'B');
    const readBound=r.tail().reads.filter(read=>read.atUs<c.timeOriginUs+275000).at(-1)?.end??0;
    await pushAfterAdvance(c,relay,rate,pcm,26,60);
    if(cancelled)c.send({type:'cancel',id:'B',atUs:c.timeOriginUs+600000,frameMapping:mapping(relay,'cancelB',through+6400)});
    c.send({type:'deadline',id:'A',atUs:c.timeOriginUs+20000000});
    await r.playTo(relay.written.length);
    if(!cancelled)c.send({type:'release',id:'B',atUs:c.timeOriginUs+600000,frameMapping:mapping(relay,'releaseB',through+6400)});
    c.send({type:'input-barrier',atUs:c.timeOriginUs+1000000});
    await pushAfterAdvance(c,relay,rate,pcm,60,100);
    await r.playTo(relay.written.length);await relay.render(zeros(2048),zeros(2048));
    if(!cancelled&&!finalOf(c,'B'))c.send({type:'deadline',id:'B',atUs:c.timeOriginUs+20000000});
    const all=offlineOf(pcm,rate),turns=turnPayloads(c).map(({pcm:p,...x})=>({...x,raw:locate(p,all),length:p.length}));
    const a=turns.find(x=>x.id==='A'),b=turns.find(x=>x.id==='B'),trueB=through+1200-stall,owned=Math.max(trueB,readBound);
    t.diagnostic(JSON.stringify({through,stall,trueB,readBound,turns,A:summary(finalOf(c,'A')),B:summary(finalOf(c,'B'))}));
    assert.equal(a?.type,'draft');assert.equal(a.raw,0);
    assert.ok(a.raw+a.length<=owned,`A keeps ${a.raw+a.length-owned} samples neither read before B's press nor before B's press frame`);
    if(cancelled)assert.equal(b,undefined);
    else{assert.ok(b);assert.equal(b.raw,Math.max(trueB,a.raw+a.length),`B's ${b.type} opens ${b.raw-trueB} samples after its press frame`);}
  });
}

// X2c: the round-10 E3 composition with a real pending source pair, but `extra` stall frames follow
// the first relay sample before the next one renders. B's press source sample is 9000-extra.
for(const rate of [16000,48000])for(const delay of [0,160,1600])for(const extra of [0,30])for(const cancelled of [false,true]){
  test(`X2c ${rate} Hz E3 with a pending source pair at D=${delay}, ${extra} stall frames after the first relay sample, B ${cancelled?'cancelled':'live'}`,async t=>{
    const anchor=8192,c=nativeRelay(t,{frameAnchor:anchor}),relay=c.attach(1),size=rate/100,pcm=rawSignal(80*size);
    await pushAfterAdvance(c,relay,rate,pcm,0,30);armAt(c,relay,'A',0,300000,anchor);grant(c,'A');
    await pushAfterAdvance(c,relay,rate,pcm,30,60);
    c.send({type:'release',id:'A',atUs:c.timeOriginUs+500000,frameMapping:mapping(relay,'releaseA',anchor+delay+8000)});
    armAt(c,relay,'B',562500,600000,anchor+delay+9000);grant(c,'B');
    await pushAfterAdvance(c,relay,rate,pcm,60,80);
    if(cancelled)c.send({type:'cancel',id:'B',atUs:c.timeOriginUs+800000,frameMapping:mapping(relay,'cancelB',anchor+delay+12800)});
    if(delay)await relay.render(zeros(delay),zeros(delay));
    const chunk=relay.written[0];
    await relay.render(plane(chunk,0).slice(0,1),plane(chunk,1).slice(0,1));
    if(extra)await relay.render(zeros(extra),zeros(extra));
    c.send({type:'deadline',id:'A',atUs:c.timeOriginUs+20000000});
    await relay.eof();
    for(let i=0;i<relay.written.length;i++){const w=relay.written[i],skip=i===0?1:0;await relay.render(plane(w,0).slice(skip),plane(w,1).slice(skip));}
    if(!cancelled)c.send({type:'release',id:'B',atUs:c.timeOriginUs+800000,frameMapping:mapping(relay,'releaseB',anchor+delay+12800)});
    await relay.render(zeros(2048),zeros(2048));await relay.close();
    if(!cancelled&&!finalOf(c,'B'))c.send({type:'deadline',id:'B',atUs:c.timeOriginUs+20000000});
    const all=offlineOf(pcm,rate),turns=turnPayloads(c).map(({pcm:p,...x})=>({...x,raw:locate(p,all),length:p.length}));
    const a=turns.find(x=>x.id==='A'),b=turns.find(x=>x.id==='B'),trueB=9000-extra,owned=Math.max(trueB,8960);
    t.diagnostic(JSON.stringify({delay,extra,trueB,readBound:8960,turns,A:summary(finalOf(c,'A')),B:summary(finalOf(c,'B'))}));
    assert.equal(a?.type,'draft');
    assert.ok(a.raw+a.length<=owned,`A keeps ${a.raw+a.length-owned} samples neither read before B's press nor before B's press frame`);
    if(cancelled)assert.equal(b,undefined);
    else{assert.ok(b);assert.equal(b.raw,Math.max(trueB,a.raw+a.length),`B's ${b.type} opens ${b.raw-trueB} samples after its press frame`);}
  });
}

// X3: the source point view is undefined before any real marker, exact while one is pending, a
// fresh copy, and has no effect on the assembler or the ledger.
test('X3 sourcePoint states and read-only behaviour',async t=>{
  const anchor=8192,r=laggedRelayWith(t,16000,{frameAnchor:anchor}),{c,relay}=r,pcm=rawSignal(40*160);
  await pushRange(c,relay,16000,pcm,0,5);
  const tail=r.tail(),states=[];
  states.push(['nothing rendered',tail.sourcePoint()]);
  await relay.render(zeros(40),zeros(40));
  states.push(['stall only pending',tail.sourcePoint()]);
  const w0=relay.written[0];
  await relay.render(plane(w0,0).slice(0,1),plane(w0,1).slice(0,1));
  const first=tail.sourcePoint();states.push(['one real pending',first]);
  first.frame=-1;first.sourceSample=-1;
  const effectsBefore=c.effects.length,payloadBefore=c.payload.length;
  for(let i=0;i<200;i++)tail.sourcePoint();
  states.push(['after mutation and 200 calls',tail.sourcePoint()]);
  assert.equal(c.effects.length,effectsBefore);assert.equal(c.payload.length,payloadBefore);
  await relay.render(plane(w0,0).slice(1),plane(w0,1).slice(1));
  states.push(['rest of packet 0 (block incomplete)',tail.sourcePoint()]);
  for(let i=1;i<relay.written.length;i++){const w=relay.written[i];await relay.render(plane(w,0),plane(w,1));}
  states.push(['all written rendered',tail.sourcePoint()]);
  const rendered=40+relay.written.reduce((n,w)=>n+w.numberOfFrames,0);
  await relay.render(zeros(Math.ceil(rendered/128)*128-rendered),zeros(Math.ceil(rendered/128)*128-rendered));
  states.push(['block boundary completed with stall',tail.sourcePoint()]);
  t.diagnostic(JSON.stringify(states));
  assert.equal(states[0][1],undefined);assert.equal(states[1][1],undefined);
  assert.deepEqual(states[2][1],{frame:-1,sourceSample:-1});
  assert.deepEqual(states[3][1],{frame:anchor+40,sourceSample:0});
  assert.equal(states[6][1],undefined);
});

for(const mode of ['hold','auto']){
  test(`X3 sourcePoint calls do not change a ${mode} take`,async t=>{
    const runs=[];
    for(const call of [false,true])await t.test(call?'calls':'control',async child=>{
      const r=laggedRelayWith(child,44100,{}),{c,relay}=r,pcm=rawSignal(120*r.size);
      const step=async(i,lag)=>{await r.step(pcm,lag);if(call)for(let k=0;k<5;k++)r.tail()?.sourcePoint?.();};
      for(let i=0;i<40;i++)await step(i,3);
      const press=r.renderedCount();
      if(mode==='hold')armAt(c,relay,'R',400000,400000,press);
      else c.send({type:'arm',id:'R',mode:'auto',owner:'o',session:'s',pressUs:c.timeOriginUs+400000,deliveredUs:c.timeOriginUs+400000,pressSample:press});
      grant(c,'R');
      for(let i=40;i<70;i++)await step(i,i>=55?1e9:3);
      if(mode==='hold')c.send({type:'release',id:'R',atUs:c.timeOriginUs+700000,frameMapping:mapping(relay,'release',press+4800)});
      else c.send({type:'release',id:'R',releaseSample:press+4800});
      for(let i=70;i<90;i++)await step(i,1e9);
      c.send({type:'deadline',id:'R',atUs:c.timeOriginUs+20000000});
      runs.push({effects:c.effects.map(e=>JSON.stringify(summary(e))),payload:Array.from(c.payload)});
    });
    assert.deepEqual(runs[1],runs[0]);
  });
}

// X4: a single unrendered hold, nothing delivered, start-up offset D, anchors near and past the
// marker modulus. With a pending real source pair the opening is exact and unmarked; without one
// it is the upper bound with a leading unknown marker.
for(const rate of [16000,48000])for(const anchor of [0,2**24-64,2**24-1,2**33+5])for(const delay of [0,1,127,128,129,1600,5000])for(const pointKnown of [false,true]){
  test(`X4 ${rate} Hz unrendered hold, anchor ${anchor}, D=${delay}, ${pointKnown?'pending source pair':'no source pair'}`,async t=>{
    const c=nativeRelay(t,{frameAnchor:anchor}),relay=c.attach(1),size=rate/100,pcm=rawSignal(80*size);
    await pushRange(c,relay,rate,pcm,0,20);
    armAt(c,relay,'R',200000,200000,anchor+delay+3200);grant(c,'R');
    await pushRange(c,relay,rate,pcm,20,60);
    c.send({type:'release',id:'R',atUs:c.timeOriginUs+600000,frameMapping:mapping(relay,'release',anchor+delay+9600)});
    if(delay)await relay.render(zeros(delay),zeros(delay));
    if(pointKnown){const w=relay.written[0];await relay.render(plane(w,0).slice(0,1),plane(w,1).slice(0,1));}
    c.send({type:'deadline',id:'R',atUs:c.timeOriginUs+20000000});
    const fin=finalOf(c,'R'),all=offlineOf(pcm,rate),at=c.payload.length?locate(c.payload,all):null;
    t.diagnostic(JSON.stringify({anchor,delay,pointKnown,at,kept:c.payload.length,outcome:summary(fin)}));
    assert.equal(fin?.type,'draft');
    const leading=(fin.missingPcm??[]).some(g=>g.unknown===true&&g.first===0);
    const w=walk({missingPcm:[]},c.payload,all,at);
    t.diagnostic(JSON.stringify({end:w.end,firstMismatch:w.firstMismatch,fromEnd:w.firstMismatch===null?null:w.end-w.firstMismatch}));
    if(pointKnown){assert.equal(at,3200,'opening mapped from the pending pair');assert.equal(leading,true,'an uncovered press frame remains marked unknown');}
    else{assert.ok(at>=3200);assert.ok(at===3200||leading,'upper bound is marked');}
    assert.ok(w.firstMismatch===null||w.end-w.firstMismatch<=24,'only the converter tail may differ here (checked by X12)');
  });
}

// X5: the pre-press read bound when a read is stamped exactly at, just before, or just after B's press.
for(const rate of [16000,48000])for(const pressUs of [559999,560000,560001]){
  test(`X5 ${rate} Hz hold A, hold B pressed at ${pressUs} us, no source pair`,async t=>{
    let tail;const set=TurnLedger.prototype.setNativeRelayTail;
    t.mock.method(TurnLedger.prototype,'setNativeRelayTail',function(source,value){tail=value;return set.call(this,source,value);});
    const anchor=8192,c=nativeRelay(t,{frameAnchor:anchor}),relay=c.attach(1),size=rate/100,pcm=rawSignal(80*size);
    await pushAfterAdvance(c,relay,rate,pcm,0,30);armAt(c,relay,'A',0,300000,anchor);grant(c,'A');
    await pushAfterAdvance(c,relay,rate,pcm,30,56);
    c.send({type:'release',id:'A',atUs:c.timeOriginUs+500000,frameMapping:mapping(relay,'releaseA',anchor+160+8000)});
    armAt(c,relay,'B',pressUs,pressUs,anchor+160+9000);grant(c,'B');
    const stamps=tail.reads.map(read=>read.atUs-c.timeOriginUs).slice(-3);
    const strict=tail.reads.filter(read=>read.atUs<c.timeOriginUs+pressUs).at(-1)?.end??0;
    await pushAfterAdvance(c,relay,rate,pcm,56,80);
    c.send({type:'deadline',id:'A',atUs:c.timeOriginUs+20000000});
    const a=turnPayloads(c).find(e=>e.id==='A'),manifest=draftOf(c,'A');
    t.diagnostic(JSON.stringify({pressUs,stamps,strict,a:a&&[a.first,a.end],missing:manifest?.missingPcm}));
    assert.equal(a?.type,'draft');
    assert.equal(a.end,strict);
    assert.deepEqual(manifest.missingPcm,[{first:a.pcm.length,end:a.pcm.length,unknown:true}]);
  });
}

// X5b: a single hold released before the relay has read anything, D unknown. The same take as a
// publication (D frames of stall fill rendered first) is the reference; the draft must not keep
// audio the publication would not own.
for(const rate of [16000,48000])for(const delay of [0,4000,12000]){
  test(`X5b ${rate} Hz hold released before any relay read, D=${delay}`,async t=>{
    const bounds={};
    for(const ending of ['draft','rendered'])await t.test(ending,async child=>{
      const anchor=8192,c=nativeRelay(child,{frameAnchor:anchor}),relay=c.attach(1),size=rate/100,pcm=rawSignal(80*size);
      armAt(c,relay,'R',0,0,anchor);grant(c,'R');
      await c.advance(500);
      c.send({type:'release',id:'R',atUs:c.timeOriginUs+500000,frameMapping:mapping(relay,'release',anchor+8000)});
      c.send({type:'input-barrier',atUs:c.timeOriginUs+700000});
      await c.advance(100);
      await pushRange(c,relay,rate,pcm,0,40);
      if(ending==='draft')c.send({type:'deadline',id:'R',atUs:c.timeOriginUs+20000000});
      else{if(delay)await relay.render(zeros(delay),zeros(delay));await relay.play();await relay.render(zeros(4096),zeros(4096));
        if(!finalOf(c,'R'))c.send({type:'deadline',id:'R',atUs:c.timeOriginUs+20000000});}
      const fin=finalOf(c,'R'),out=turnPayloads(c).find(e=>e.id==='R');
      bounds[ending]={type:fin?.type,reason:fin?.reason,first:out?.first??null,end:out?.end??null,length:out?.pcm.length??0,missing:fin?.missingPcm};
      child.diagnostic(JSON.stringify({delay,ending,...bounds[ending]}));
    });
    t.diagnostic(JSON.stringify({rate,delay,bounds}));
  });
}

// X6: a cancelled B with an unresolved (tagged) bound, then a later row C, all unrendered.
for(const rate of [16000,48000])for(const delay of [160,1600])for(const pointBeforeA of [false,true]){
  test(`X6 ${rate} Hz A, cancelled tagged B, later C at D=${delay}, ${pointBeforeA?'source pair before A drafts':'no source pair'}`,async t=>{
    const anchor=8192,c=nativeRelay(t,{frameAnchor:anchor}),relay=c.attach(1),size=rate/100,pcm=rawSignal(140*size);
    await pushAfterAdvance(c,relay,rate,pcm,0,30);armAt(c,relay,'A',0,300000,anchor);grant(c,'A');
    await pushAfterAdvance(c,relay,rate,pcm,30,60);
    c.send({type:'release',id:'A',atUs:c.timeOriginUs+500000,frameMapping:mapping(relay,'releaseA',anchor+delay+8000)});
    armAt(c,relay,'B',562500,600000,anchor+delay+9000);grant(c,'B');
    await pushAfterAdvance(c,relay,rate,pcm,60,80);
    c.send({type:'cancel',id:'B',atUs:c.timeOriginUs+800000,frameMapping:mapping(relay,'cancelB',anchor+delay+12800)});
    await pushAfterAdvance(c,relay,rate,pcm,80,100);
    armAt(c,relay,'C',1002500,1002500,anchor+delay+16040);grant(c,'C');
    await pushAfterAdvance(c,relay,rate,pcm,100,120);
    if(delay)await relay.render(zeros(delay),zeros(delay));
    if(pointBeforeA){const w=relay.written[0];await relay.render(plane(w,0).slice(0,1),plane(w,1).slice(0,1));}
    c.send({type:'deadline',id:'A',atUs:c.timeOriginUs+20000000});
    c.send({type:'release',id:'C',atUs:c.timeOriginUs+1200000,frameMapping:mapping(relay,'releaseC',anchor+delay+19200)});
    await pushAfterAdvance(c,relay,rate,pcm,120,140);
    await relay.eof();
    for(let i=0;i<relay.written.length;i++){const w=relay.written[i],skip=pointBeforeA&&i===0?1:0;await relay.render(plane(w,0).slice(skip),plane(w,1).slice(skip));}
    await relay.render(zeros(2048),zeros(2048));await relay.close();
    if(!finalOf(c,'C'))c.send({type:'deadline',id:'C',atUs:c.timeOriginUs+20000000});
    const all=offlineOf(pcm,rate),turns=turnPayloads(c).map(({pcm:p,...x})=>({...x,raw:locate(p,all),length:p.length,missing:c.effects.find(e=>e.id===x.id&&e.type===x.type)?.missingPcm}));
    t.diagnostic(JSON.stringify({delay,pointBeforeA,turns}));
    assert.equal(turns.some(x=>x.id==='B'),false);
    for(const x of turns){
      assert.ok(x.raw>=0,`${x.id} is one exact run`);
      assert.ok(x.raw+x.length<=9000||x.raw>=12800,`${x.id} carries cancelled audio [${Math.max(x.raw,9000)},${Math.min(x.raw+x.length,12800)})`);
    }
    const sorted=[...turns].sort((p,q)=>p.raw-q.raw);
    for(let i=1;i<sorted.length;i++)assert.ok(sorted[i-1].raw+sorted[i-1].length<=sorted[i].raw,'no double ownership');
    const cTurn=turns.find(x=>x.id==='C');assert.ok(cTurn,'C emits');
    assert.ok(cTurn.raw<=16040||cTurn.missing?.some(g=>g.unknown),`C opens ${cTurn.raw-16040} samples after its press with no marker`);
  });
}

// X7: real ledger drafts with unknown markers through the recovery store and cards.
for(const shape of ['leading','trailing','trailing-empty']){
  test(`X7 a ledger-made ${shape} unknown draft is kept, not retryable by hand, and delivered as captured`,async t=>{
    const {RecoveryStore,canRetryDraft}=await import('../../../src/therapy/server/static/capture-v62/recovery-store.js');
    const anchor=8192,c=nativeRelay(t,{frameAnchor:anchor}),relay=c.attach(1),pcm=rawSignal(80*160);
    if(shape==='leading'){
      await pushRange(c,relay,16000,pcm,0,20);armAt(c,relay,'R',200000,200000,anchor+480+3200);grant(c,'R');
      await pushRange(c,relay,16000,pcm,20,60);
      c.send({type:'release',id:'R',atUs:c.timeOriginUs+600000,frameMapping:mapping(relay,'release',anchor+480+9600)});
      c.send({type:'deadline',id:'R',atUs:c.timeOriginUs+20000000});
    }else if(shape==='trailing'){
      await pushAfterAdvance(c,relay,16000,pcm,0,30);armAt(c,relay,'R',0,300000,anchor);grant(c,'R');
      await pushAfterAdvance(c,relay,16000,pcm,30,60);
      c.send({type:'release',id:'R',atUs:c.timeOriginUs+500000,frameMapping:mapping(relay,'releaseA',anchor+480+8000)});
      armAt(c,relay,'B',562500,600000,anchor+480+9000);grant(c,'B');
      await pushAfterAdvance(c,relay,16000,pcm,60,80);
      c.send({type:'deadline',id:'R',atUs:c.timeOriginUs+20000000});
    }else{
      await c.advance(600);
      c.send({type:'arm',id:'R',mode:'auto',owner:'o',session:'s',pressUs:c.timeOriginUs,deliveredUs:c.timeOriginUs+600000,pressSample:0});grant(c,'R');
      await pushRange(c,relay,16000,pcm,0,80);
      c.send({type:'release',id:'R',releaseSample:8000});
      armAt(c,relay,'B',562500,1400000,9000);grant(c,'B');
      c.send({type:'deadline',id:'R',atUs:c.timeOriginUs+20000000});
    }
    const effect=draftOf(c,'R');
    assert.ok(effect,'draft');
    const pcmOut=Int16Array.from(turnPayloads(c).find(e=>e.id==='R')?.pcm??[]);
    const kept={...effect,owner:'o',session:'s',pcm:pcmOut};
    t.diagnostic(JSON.stringify({shape,missingPcm:effect.missingPcm,continuity:effect.continuity,reason:effect.reason,length:pcmOut.length}));
    assert.ok(effect.missingPcm.some(g=>g.unknown===true));
    assert.ok(effect.reason,'a reason');
    const previous=globalThis.I18n;globalThis.I18n={t:key=>key,locale:()=>'en'};t.after(()=>{globalThis.I18n=previous;});
    const store=new RecoveryStore({open:async()=>{throw new Error('storage unavailable');}});
    t.after(()=>store.close());await store.ready;
    assert.equal(store.retain(kept),true);await store.flush();
    let prepared;await assert.doesNotReject(async()=>{prepared=await store.prepareRetry('R','s');});
    assert.equal(prepared,null,'retry refused');
    assert.equal(store.hasResendableRecovery('R'),false,'not resendable');
    t.diagnostic(JSON.stringify({canRetryDraft:!!canRetryDraft({...store.items()[0].record,session:'s'})}));
    const delivery=await store.prepareDelivery('R','s');
    if(pcmOut.some(v=>v!==0)){
      assert.equal(delivery?.turnId,'R','the released message is delivered under its own id');
      assert.equal(delivery.session,'s');
      assert.deepEqual(Array.from(delivery.pcm),Array.from(pcmOut),'what was captured is what is sent');
    }else assert.equal(delivery,null,'nothing audible is sent');
  });
}

// X8: a raw write error with a released hands-free A still unproved and a held B.
for(const rate of [16000,44100,48000]){
  test(`X8 ${rate} Hz released hands-free A and held B, relay write error`,async t=>{
    let failAt=Infinity,detectedEnd;
    const r=laggedRelayWith(t,rate,{rejectWrite:n=>n>=failAt}),{c,relay}=r,pcm=rawSignal(90*r.size);
    const record=TurnLedger.prototype.recordNativeRelayFault;
    t.mock.method(TurnLedger.prototype,'recordNativeRelayFault',function(source,reason){
      if(reason==='relay_write_error')detectedEnd??=r.tail().reads.at(-1).end;
      return record.call(this,source,reason);
    });
    for(let i=0;i<20;i++)await r.step(pcm,6);
    const pressA=r.renderedCount();
    c.send({type:'arm',id:'A',mode:'auto',owner:'o',session:'s',pressUs:c.timeOriginUs+200000,deliveredUs:c.timeOriginUs+200000,pressSample:pressA});grant(c,'A');
    for(let i=20;i<30;i++)await r.step(pcm,6);
    const releaseA=pressA+1600;
    c.send({type:'release',id:'A',releaseSample:releaseA});
    const pressB=r.readCount();
    armAt(c,relay,'B',305000,305000,pressB);grant(c,'B');
    failAt=relay.written.length+10;
    for(let i=30;i<60;i++){try{await r.step(pcm,6);}catch{break;}}
    await relay.close();
    for(const id of ['A','B'])if(!finalOf(c,id))c.send({type:'deadline',id,atUs:c.timeOriginUs+20000000});
    const all=offlineOf(pcm,rate),faults=c.effects.filter(e=>e.type==='fault').map(e=>e.reason);
    const finals=Object.fromEntries(['A','B'].map(id=>[id,summary(finalOf(c,id))]));
    const outs=turnPayloads(c).map(o=>{const e=c.effects.find(x=>x.id===o.id&&x.type===o.type);
      const opening=o.id==='A'?(o.type==='draft'?Math.max(0,pressA-6400):o.first):pressB;
      return {id:o.id,type:o.type,...walk(e.type==='draft'?e:{missingPcm:[]},o.pcm,all,o.type==='draft'?opening:o.first)};});
    t.diagnostic(JSON.stringify({pressA,releaseA,pressB,detectedEnd,faults,finals,outs}));
    assert.equal(faults.filter(f=>f==='relay_write_error').length,1);
    assert.ok(Object.values(finals).every(f=>f?.reason!==null),'no null reason');
    const a=outs.find(o=>o.id==='A'),b=outs.find(o=>o.id==='B');
    assert.ok(a&&b);
    assert.equal(a.end,releaseA,'A ends at its endpoint');
    assert.ok(a.firstMismatch===null);
    assert.equal(b.first,pressB);assert.equal(b.end,detectedEnd,'B keeps every pre-detection read');
    assert.ok(a.end<=b.first,'no double ownership');
  });
}

// X8b: the render stream fails before the relay has read anything, with a held and a hands-free row.
for(const mode of ['hold','auto']){
  test(`X8b ${mode} row, render stream error before any relay read`,async t=>{
    const c=nativeRelay(t),relay=c.attach(1);
    if(mode==='hold')armAt(c,relay,'R',0,0,0);
    else c.send({type:'arm',id:'R',mode:'auto',owner:'o',session:'s',pressUs:c.timeOriginUs,deliveredUs:c.timeOriginUs,pressSample:0});
    grant(c,'R');
    await c.advance(50);
    await relay.fail(new Error('render stream failed'));
    if(!finalOf(c,'R'))c.send({type:'deadline',id:'R',atUs:c.timeOriginUs+20000000});
    c.send({type:'arm',id:'S',mode:'hold',owner:'o',session:'s',pressUs:c.timeOriginUs+100000,deliveredUs:c.timeOriginUs+100000});
    const fin=finalOf(c,'R');
    t.diagnostic(JSON.stringify({fin:summary(fin),faults:c.effects.filter(e=>e.type==='fault').map(e=>e.reason),S:c.effects.filter(e=>e.id==='S').map(e=>e.type),types:c.effects.map(e=>e.type+(e.id?':'+e.id:''))}));
    assert.ok(fin,'the row settles');
    assert.ok(fin.type!=='draft'||fin.reason,'no null reason');
  });
}

// X9: hands-free row during a render stall: a page cut and an interrupt at different times, either
// order. The earlier known end is the take's end.
for(const rate of [16000,48000])for(const order of ['cut-then-interrupt','interrupt-then-cut']){
  test(`X9 ${rate} Hz hands-free ${order} during a render stall`,async t=>{
    const r=laggedRelayWith(t,rate,{}),{c,relay}=r,pcm=rawSignal(90*r.size);
    for(let i=0;i<20;i++)await r.step(pcm,0);
    const pressSample=r.renderedCount();
    c.send({type:'arm',id:'R',mode:'auto',owner:'o',session:'s',pressUs:c.timeOriginUs+200000,deliveredUs:c.timeOriginUs+200000,pressSample});
    grant(c,'R');
    for(let i=20;i<40;i++)await r.step(pcm,0);
    const stalledAt=r.renderedCount();
    await pushRange(c,relay,rate,pcm,40,50);
    const firstUs=c.timeOriginUs+performance.now()*1000,readAtFirst=r.tail().reads.at(-1).end;
    if(order==='cut-then-interrupt')c.send({type:'draft',id:'R',atUs:firstUs,frameMapping:mapping(relay,'draft',stalledAt+(readAtFirst-stalledAt))});
    else c.send({type:'interrupt',atUs:firstUs});
    await pushRange(c,relay,rate,pcm,50,65);
    const secondUs=c.timeOriginUs+performance.now()*1000;
    if(order==='cut-then-interrupt')c.send({type:'interrupt',atUs:secondUs});
    else c.send({type:'draft',id:'R',atUs:secondUs,frameMapping:mapping(relay,'draft',stalledAt+(r.readCount()-stalledAt))});
    await pushRange(c,relay,rate,pcm,65,80);
    if(!finalOf(c,'R'))c.send({type:'deadline',id:'R',atUs:c.timeOriginUs+20000000});
    const all=offlineOf(pcm,rate),outs=effectsOf(c,'R').map(o=>{const e=c.effects.find(x=>x.id==='R'&&x.type===o.type);return {type:o.type,...coveredRaw(e.type==='draft'?e:{missingPcm:[]},o.pcm,all,o.first)};});
    t.diagnostic(JSON.stringify({order,pressSample,stalledAt,readAtFirst,read:r.readCount(),outs,fin:summary(finalOf(c,'R'))}));
    assert.ok(outs.length);
    for(const o of outs)assert.ok(o.end<=readAtFirst,`${o.type} keeps ${o.end-readAtFirst} samples read after the first known end`);
  });
}

// X10: hands-free endpoint within ±1 sample and ±1 quantum of the rendered end, then a stall.
for(const rate of [16000,44100,48000])for(const lag of [0,3])for(const off of [-129,-1,0,1,128])for(const ending of ['counter-deadline','counter-suspend','fence-after-release']){
  test(`X10 ${rate} Hz hands-free endpoint at rendered end ${off>=0?'+':''}${off}, lag ${lag*10} ms, ${ending}`,async t=>{
    const r=laggedRelayWith(t,rate,ending.startsWith('counter')?{counters:true,routeCount(){}}:{}),{c,relay}=r,pcm=rawSignal(70*r.size);
    for(let i=0;i<20;i++)await r.step(pcm,lag);
    const pressSample=r.renderedCount();
    c.send({type:'arm',id:'R',mode:'auto',owner:'o',session:'s',pressUs:c.timeOriginUs+200000,deliveredUs:c.timeOriginUs+200000,pressSample});
    grant(c,'R');
    for(let i=20;i<40;i++)await r.step(pcm,lag);
    const releaseSample=r.ledgerCount()+off;
    c.send({type:'release',id:'R',releaseSample});
    await pushRange(c,relay,rate,pcm,40,70);
    if(ending==='fence-after-release')c.send({type:'relay-read-fenced',source:1});
    if(ending==='counter-suspend')c.send({type:'flush',source:1,reason:'suspend'});
    if(!finalOf(c,'R'))c.send({type:'deadline',id:'R',atUs:c.timeOriginUs+20000000});
    const all=offlineOf(pcm,rate),opening=Math.max(0,pressSample-6400);
    const outs=effectsOf(c,'R').map(o=>{const e=c.effects.find(x=>x.id==='R'&&x.type===o.type);
      return {type:o.type,missing:e.missingPcm,reason:e.reason,...walk(e.type==='draft'?e:{missingPcm:[]},o.pcm,all,o.first)};});
    t.diagnostic(JSON.stringify({pressSample,releaseSample,read:all.length,outs,fin:summary(finalOf(c,'R'))}));
    assert.ok(outs.length);
    const first=Math.min(...outs.map(o=>o.first)),last=Math.max(...outs.map(o=>o.end));
    assert.equal(first,opening,'opens at the look-back');
    assert.equal(last,releaseSample,'ends exactly at the endpoint');
    for(const o of outs){assert.equal(o.firstMismatch,null,`${o.type} stored PCM is exact`);assert.equal(o.missing?.length??0,0);}
  });
}

// X11: hold release frame on and around quantum edges; draft (render stalled before or after the
// release frame, or suspended) against the publication of the same take.
for(const rate of [16000,44100,48000])for(const rel of [7999,8000,8063,8064,8065,8127,8128]){
  test(`X11 ${rate} Hz hold release frame ${rel}`,async t=>{
    const bounds={};
    for(const ending of ['publication','draft-early','draft-late','suspend-early'])await t.test(ending,async child=>{
      const r=laggedRelayWith(child,rate,{}),{c,relay}=r,pcm=rawSignal(80*r.size);
      armAt(c,relay,'R',0,0,0);grant(c,'R');
      const stallAfter=ending==='publication'?Infinity:ending.endsWith('early')?20:52;
      for(let i=0;i<50;i++)await r.step(pcm,i>=stallAfter?1e9:0);
      c.send({type:'release',id:'R',atUs:c.timeOriginUs+500000,frameMapping:mapping(relay,'release',rel)});
      c.send({type:'input-barrier',atUs:c.timeOriginUs+700000});
      for(let i=50;i<80;i++)await r.step(pcm,i>=stallAfter?1e9:0);
      if(ending==='publication'){await r.playTo(relay.written.length);await relay.render(zeros(2048),zeros(2048));}
      else if(ending==='suspend-early')c.send({type:'flush',source:1,reason:'suspend'});
      if(!finalOf(c,'R'))c.send({type:'deadline',id:'R',atUs:c.timeOriginUs+20000000});
      const fin=finalOf(c,'R'),out=turnPayloads(c).find(e=>e.id==='R');
      assert.ok(out,ending);
      const all=offlineOf(pcm,rate);
      assert.deepEqual(out.pcm,all.slice(out.first,out.end),'exact PCM');
      bounds[ending]={type:fin.type,end:out.end,missing:fin.missingPcm};
    });
    t.diagnostic(JSON.stringify({rate,rel,bounds}));
    for(const e of ['draft-early','draft-late','suspend-early'])assert.equal(bounds[e].end,bounds.publication.end,`${e} ends at ${bounds[e].end}, publication at ${bounds.publication.end}`);
  });
}

// X12: converter preview. A still-held hold and a hold released at the last read, the render
// stalled and the reader paused at the draft; later input exists. No sample of the draft may be
// the converter's zero-padded preview of the last packet.
for(const rate of [44100,48000])for(const mode of ['held','released-at-last-read']){
  test(`X12 ${rate} Hz ${mode} draft keeps no converter preview padding`,async t=>{
    const r=laggedRelayWith(t,rate,{}),{c,relay}=r,pcm=rawSignal(80*r.size);
    armAt(c,relay,'R',0,0,0);grant(c,'R');
    for(let i=0;i<40;i++)await r.step(pcm,i>=20?1e9:0);
    if(mode!=='held')c.send({type:'release',id:'R',atUs:c.timeOriginUs+performance.now()*1000,frameMapping:mapping(relay,'release',r.readCount())});
    c.send({type:'deadline',id:'R',atUs:c.timeOriginUs+20000000});
    await pushRange(c,relay,rate,pcm,40,60);
    const fin=finalOf(c,'R'),all=offlineOf(pcm,rate),out=turnPayloads(c).find(e=>e.id==='R');
    const w=walk(fin,out?.pcm??[],all,0);
    t.diagnostic(JSON.stringify({mode,read:r.readCount(),produced:r.tail()?.produced,fin:summary(fin),covered:w}));
    assert.equal(fin?.type,'draft');
    assert.equal(w.firstMismatch,null,`stored PCM differs from the real audio at ${w.firstMismatch} (draft end ${w.end})`);
    if(mode==='held')assert.equal(fin.missingPcm.some(gap=>gap.undeliveredSamples!==undefined),false,'an unknown end claims no unsupported tail');
  });
}

// X2u: as X2 with read stamps after each packet's capture interval, but the stall fill is rendered
// only after A drafts: at A's draft the ledger has no information about it.
for(const rate of [16000,48000])for(const stall of [0,64,480,1600])for(const cancelled of [false,true]){
  test(`X2u ${rate} Hz hold A then hold B, ${stall} stall frames rendered after A drafts, B ${cancelled?'cancelled':'live'}`,async t=>{
    const r=laggedRelayWith(t,rate,{}),{c,relay}=r,size=r.size,pcm=rawSignal(100*size);
    armAt(c,relay,'A',0,0,0);grant(c,'A');
    for(let i=0;i<20;i++){await c.advance(10);await relay.push(rate,pcm.subarray(i*size,(i+1)*size),i*10000);await r.playTo(relay.written.length);}
    const through=relay.written.reduce((n,w)=>n+w.numberOfFrames,0);
    const initiallyPlayed=relay.written.length;
    await pushAfterAdvance(c,relay,rate,pcm,20,26);
    c.send({type:'release',id:'A',atUs:c.timeOriginUs+255000,frameMapping:mapping(relay,'releaseA',through+800)});
    armAt(c,relay,'B',275000,275000,through+1200);grant(c,'B');
    const readBound=r.tail().reads.filter(read=>read.atUs<c.timeOriginUs+275000).at(-1)?.end??0;
    await pushAfterAdvance(c,relay,rate,pcm,26,60);
    if(cancelled)c.send({type:'cancel',id:'B',atUs:c.timeOriginUs+600000,frameMapping:mapping(relay,'cancelB',through+6400)});
    c.send({type:'deadline',id:'A',atUs:c.timeOriginUs+20000000});
    if(stall)await relay.render(zeros(stall),zeros(stall));
    let played=initiallyPlayed;const playAll=async()=>{while(played<relay.written.length){const w=relay.written[played++];await relay.render(plane(w,0),plane(w,1));}};
    await playAll();
    if(!cancelled)c.send({type:'release',id:'B',atUs:c.timeOriginUs+600000,frameMapping:mapping(relay,'releaseB',through+6400)});
    c.send({type:'input-barrier',atUs:c.timeOriginUs+1000000});
    await pushAfterAdvance(c,relay,rate,pcm,60,100);await playAll();await relay.render(zeros(2048),zeros(2048));
    if(!cancelled&&!finalOf(c,'B'))c.send({type:'deadline',id:'B',atUs:c.timeOriginUs+20000000});
    const all=offlineOf(pcm,rate),turns=turnPayloads(c).map(({pcm:p,...x})=>({...x,raw:locate(p,all),length:p.length}));
    const a=turns.find(x=>x.id==='A'),b=turns.find(x=>x.id==='B'),trueB=through+1200-stall,owned=Math.max(trueB,readBound);
    t.diagnostic(JSON.stringify({through,stall,trueB,readBound,turns,A:summary(finalOf(c,'A')),B:summary(finalOf(c,'B'))}));
    assert.equal(a?.type,'draft');assert.equal(a.raw,0);
    assert.ok(a.raw+a.length<=owned,`A keeps ${a.raw+a.length-owned} samples neither read before B's press nor before B's press frame`);
    if(cancelled)assert.equal(b,undefined);
    else{assert.ok(b);assert.equal(b.raw,Math.max(trueB,a.raw+a.length),`B's ${b.type} opens ${b.raw-trueB} samples after its press frame`);}
  });
}

for(const rate of [16000,44100,48000])for(const later of ['endpoint','equal-time cut','fault']){
  test(`X9b ${rate} Hz ${later} cannot extend the first captured raw end`,async t=>{
    const r=laggedRelayWith(t,rate,{}),{c,relay}=r,pcm=rawSignal(90*r.size);
    for(let i=0;i<20;i++)await r.step(pcm,0);
    const pressSample=r.renderedCount();
    c.send({type:'arm',id:'R',mode:'auto',owner:'o',session:'s',pressUs:c.timeOriginUs+200000,deliveredUs:c.timeOriginUs+200000,pressSample});grant(c,'R');
    for(let i=20;i<40;i++)await r.step(pcm,0);
    await pushRange(c,relay,rate,pcm,40,50);
    const firstUs=c.timeOriginUs+performance.now()*1000,firstEnd=r.tail().reads.at(-1).end;
    c.send({type:'draft',id:'R',atUs:firstUs,frameMapping:mapping(relay,'first',firstEnd)});
    await pushRange(c,relay,rate,pcm,50,65);
    if(later==='endpoint')c.send({type:'release',id:'R',releaseSample:firstEnd+1600});
    else if(later==='equal-time cut')c.send({type:'draft',id:'R',atUs:firstUs,frameMapping:mapping(relay,'later',r.tail().reads.at(-1).end)});
    else c.send({type:'fault',source:1,atUs:c.timeOriginUs+performance.now()*1000,reason:'readable_error',frameMapping:mapping(relay,'fault',r.tail().reads.at(-1).end)});
    await pushRange(c,relay,rate,pcm,65,80);
    if(!finalOf(c,'R'))c.send({type:'deadline',id:'R',atUs:c.timeOriginUs+20000000});
    const fin=finalOf(c,'R'),all=offlineOf(pcm,rate),out=turnPayloads(c).find(e=>e.id==='R');
    assert.equal(fin?.type,'draft');assert.equal(out.end,firstEnd,'the first raw end is retained exactly');
    assert.deepEqual(out.pcm,all.slice(out.first,firstEnd));
    if(later==='fault')assert.equal(fin.reason,'readable_error');
    t.diagnostic(JSON.stringify({rate,later,firstEnd,firstWritten:r.readCount(),out:[out.first,out.end],reason:fin.reason}));
  });
}

for(const rate of [16000,44100,48000])for(const ending of ['eof','fault','retired']){
  test(`X12b ${rate} Hz ${ending} final output never exceeds captured input time`,async t=>{
    const r=laggedRelayWith(t,rate,ending==='fault'?{rejectWrite:n=>n===3}:{}),{c,relay}=r,pcm=rawSignal(6*r.size);
    armAt(c,relay,'R',0,0,0);grant(c,'R');
    for(let i=0;i<6;i++)await r.step(pcm,1e9);
    const captured=r.tail().reads.at(-1).end;
    c.send({type:'interrupt',atUs:c.timeOriginUs+performance.now()*1000});
    if(ending==='eof')await relay.eof();
    else if(ending==='retired')c.send({type:'source-cutoff',source:1,hardRelayCutoff:true,frameMapping:mapping(relay,'retire',0)});
    await relay.close();
    if(!finalOf(c,'R'))c.send({type:'deadline',id:'R',atUs:c.timeOriginUs+20000000});
    const fin=finalOf(c,'R'),out=turnPayloads(c).find(e=>e.id==='R');
    assert.equal(fin?.type,'draft');assert.ok(out);
    assert.ok(out.end<=captured,'final flush output cannot extend the captured duration');
    assert.ok(out.pcm.length<=Math.round(pcm.length*16000/rate));
    t.diagnostic(JSON.stringify({rate,ending,captured,first:out.first,end:out.end,kept:out.pcm.length,reason:fin.reason}));
  });
}

for(const rate of [16000,44100,48000]){
  test(`X12c ${rate} Hz a known live end accounts for its unsupported boundary`,async t=>{
    const c=nativeRelay(t),relay=c.attach(1),size=rate/100,pcm=rawSignal(8*size);
    const arm=(id,at,frame)=>{armAt(c,relay,id,at,at,frame);grant(c,id);};
    arm('A',0,0);
    for(let i=0;i<6;i++){await relay.push(rate,pcm.subarray(i*size,(i+1)*size),i*10000);await c.advance(10);if(i<4)await relay.play();}
    c.send({type:'release',id:'A',atUs:c.timeOriginUs+60000,frameMapping:mapping(relay,'releaseA',960)});
    arm('B',60000,960);c.send({type:'deadline',id:'A',atUs:c.timeOriginUs+11000000});
    const supported=new PcmResampler(rate).push(floatToPcm16(pcm.subarray(0,6*size))).length;
    const a=turnPayloads(c).find(e=>e.id==='A');assert.equal(a.end,supported);
    assert.deepEqual(a.pcm,offlineOf(pcm,rate).slice(0,supported));
    for(let i=6;i<8;i++)await feedPacket(c,relay,rate,pcm.subarray(i*size,(i+1)*size),i*10000);
    c.send({type:'release',id:'B',atUs:c.timeOriginUs+80000,frameMapping:mapping(relay,'releaseB',1280)});
    c.send({type:'source-cutoff',source:1,hardRelayCutoff:true,frameMapping:mapping(relay,'cutoff',1280)});await relay.close();
    const b=turnPayloads(c).find(e=>e.id==='B');assert.equal(b.first,960);assert.equal(b.end,1280);
    assert.deepEqual(b.pcm,offlineOf(pcm,rate).slice(960));
    assert.deepEqual(draftOf(c,'A').missingPcm,[{first:supported,end:supported,unknown:true}],
      'an uncovered successor boundary claims no exact tail');
    t.diagnostic(JSON.stringify({rate,a:[a.first,a.end],b:[b.first,b.end],unowned:[a.end,b.first],A:draftOf(c,'A'),B:summary(draftOf(c,'B'))}));
  });
}

for(const rate of [16000,44100,48000]){
  test(`X12d ${rate} Hz F7-3 known deadline accounts for unsupported real tail`,async t=>{
    const c=nativeRelay(t),relay=c.attach(1),size=rate/100,pcm=rawSignal(20*size);
    armAt(c,relay,'R',0,0,0);grant(c,'R');
    for(let i=0;i<20;i++){
      await relay.push(rate,pcm.subarray(i*size,(i+1)*size),i*10000);
      await c.advance(10);if(i<4)await relay.play();
    }
    c.send({type:'release',id:'R',atUs:c.timeOriginUs+200000,frameMapping:mapping(relay,'release',640)});
    c.send({type:'input-barrier',atUs:c.timeOriginUs+200000});
    c.send({type:'deadline',id:'R',atUs:c.timeOriginUs+11000000});
    const supported=new PcmResampler(rate).push(floatToPcm16(pcm)).length;
    const fin=finalOf(c,'R'),out=turnPayloads(c).find(e=>e.id==='R');
    assert.equal(fin.type,'draft');assert.equal(out.end,supported);
    assert.deepEqual(out.pcm,offlineOf(pcm,rate).slice(0,supported));
    assert.deepEqual(fin.missingPcm,supported<3200?[{first:supported,end:supported,undeliveredSamples:3200-supported}]:[]);
    t.diagnostic(JSON.stringify({rate,supported,publicationEnd:3200,missing:fin.missingPcm}));
  });
}

for(const order of ['cut-then-interrupt','interrupt-then-cut']){
  test(`X9c 48000 Hz upstream read witness ${order}`,async t=>{
    const reads=[],rate=48000,r=laggedRelayWith(t,rate,{onRawRead:read=>reads.push(read)}),{c,relay}=r,pcm=rawSignal(90*r.size);
    for(let i=0;i<20;i++)await r.step(pcm,0);
    c.send({type:'arm',id:'R',mode:'auto',owner:'o',session:'s',pressUs:c.timeOriginUs+200000,deliveredUs:c.timeOriginUs+200000,pressSample:r.renderedCount()});grant(c,'R');
    for(let i=20;i<40;i++)await r.step(pcm,0);
    await pushRange(c,relay,rate,pcm,40,50);
    const firstUs=c.timeOriginUs+performance.now()*1000,before=reads.slice(),bound=r.tail().reads.at(-1).end;
    assert.equal(bound,8000);assert.equal(before.length,50);
    assert.ok(before.every(read=>read.atUs<=firstUs),'all 8000 output centers have pre-cut upstream read stamps');
    assert.deepEqual(before.flatMap(read=>Array.from(read.pcm)),Array.from(pcm.subarray(0,50*r.size)),'the actual upstream reads cover each real input once');
    const first={type:'draft',id:'R',atUs:firstUs,frameMapping:mapping(relay,'first',bound)};
    c.send(order==='cut-then-interrupt'?first:{type:'interrupt',atUs:firstUs});
    await pushRange(c,relay,rate,pcm,50,65);
    const secondUs=c.timeOriginUs+performance.now()*1000;
    c.send(order==='cut-then-interrupt'?{type:'interrupt',atUs:secondUs}:{...first,atUs:secondUs,frameMapping:mapping(relay,'later',10400)});
    await pushRange(c,relay,rate,pcm,65,80);
    if(!finalOf(c,'R'))c.send({type:'deadline',id:'R',atUs:c.timeOriginUs+20000000});
    const out=turnPayloads(c).find(e=>e.id==='R');
    assert.equal(out.end,bound);
    assert.deepEqual(out.pcm,offlineOf(pcm,rate).slice(out.first,bound),'no later input center is emitted');
    assert.ok(reads.slice(50).some(read=>read.atUs>firstUs),'the witness includes reads after the first cut');
    t.diagnostic(JSON.stringify({rate,order,bound,preCutReads:before.length,firstReadUs:before[0].atUs,lastReadUs:before.at(-1).atUs,firstUs,out:[out.first,out.end]}));
  });
}
