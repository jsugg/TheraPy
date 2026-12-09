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
function nativeRelay(t, {rejectWrite, gateWrite, counters = false, workerOffsetUs = 0, attachedOffsetUs = 0, clockTimeoutMs, routeCount, onEffect, frameAnchor = 0} = {}) {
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
        copyTo(channel) { channel.set(pcm); }, close() {}});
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
    return {source, frameEpoch, sourceEpoch, written, push, render, play,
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

// A1: a hands-free endpoint lands on the last rendered sample (the detector's back=0 case), the
// renderer then stops while the reader continues, and the end is not proved. Nothing read after
// the release sample may be kept or sent for this turn.
for(const rate of [16000,44100,48000])for(const lag of [0,3])for(const at of ['end','end-128'])for(const ending of ['fence-before-release','fence-after-release','counter-deadline','counter-suspend']){
  test(`A1 ${rate} Hz hands-free endpoint at rendered ${at}, renderer ${lag*10} ms behind then stalled, ${ending}`,async t=>{
    const counters=ending.startsWith('counter');
    const r=laggedRelayWith(t,rate,counters?{counters:true,routeCount(){}}:{}),{c,relay}=r,pre=40,post=30;
    const pcm=rawSignal((pre+post)*r.size);
    for(let i=0;i<20;i++)await r.step(pcm,lag);
    const pressSample=r.renderedCount();
    c.send({type:'arm',id:'R',mode:'auto',owner:'o',session:'s',pressUs:c.timeOriginUs+200000,deliveredUs:c.timeOriginUs+200000,pressSample});
    grant(c,'R');
    for(let i=20;i<pre;i++)await r.step(pcm,lag);
    const releaseSample=r.ledgerCount()-(at==='end'?0:128),readAtRelease=r.readCount();
    if(ending==='fence-before-release')c.send({type:'relay-read-fenced',source:1});
    c.send({type:'release',id:'R',releaseSample});
    for(let i=pre;i<pre+post;i++){await relay.push(rate,pcm.subarray(i*r.size,(i+1)*r.size),i*10000);await c.advance(10);}
    if(ending==='fence-after-release')c.send({type:'relay-read-fenced',source:1});
    if(ending==='counter-suspend')c.send({type:'flush',source:1,reason:'suspend'});
    if(!c.effects.some(e=>e.id==='R'&&['draft','not-recorded','discarded'].includes(e.type)))c.send({type:'deadline',id:'R',atUs:c.timeOriginUs+20000000});
    const all=offlineOf(pcm,rate),outputs=effectsOf(c,'R'),opening=Math.max(0,pressSample-6400);
    const spans=outputs.map(o=>{
      const effect=c.effects.find(e=>e.id==='R'&&e.type===o.type&&e.first===o.first&&e.end===o.end);
      const exact=o.pcm.findIndex((v,i)=>v!==(all[o.first+i]|0));
      return {type:o.type,reason:effect.reason,missingPcm:effect.missingPcm,first:o.first,end:o.first+o.pcm.length,
        firstMismatch:exact<0?null:o.first+exact};
    });
    t.diagnostic(JSON.stringify({pressSample,releaseSample,readAtRelease,read:all.length,spans,final:summary(finalOf(c,'R'))}));
    assert.ok(outputs.length,'the turn keeps or sends its audio');
    assert.ok(reasonsOf(c).every(Boolean),'no null draft reason');
    for(const span of spans){
      assert.equal(span.missingPcm?.length??0,0);
      assert.ok(span.firstMismatch===null||span.firstMismatch>=releaseSample,`${span.type} differs from the offline stream at ${span.firstMismatch}, before the release`);
      assert.ok(span.first>=opening,`${span.type} starts ${opening-span.first} samples before the look-back`);
      assert.ok(span.end<=releaseSample,`${span.type} carries ${span.end-releaseSample} samples read after the release sample ${releaseSample}`);
    }
  });
}

// A2: a hands-free turn the page interrupts while the renderer is stalled. The reader continues;
// nothing read after the interrupt may be kept.
for(const rate of [16000,44100,48000])for(const via of ['interrupt','page-draft']){
  test(`A2 ${rate} Hz hands-free ${via} during a renderer stall keeps nothing read after it`,async t=>{
    const r=laggedRelayWith(t,rate,{}),{c,relay}=r,pcm=rawSignal(80*r.size);
    for(let i=0;i<20;i++)await r.step(pcm,0);
    const pressSample=r.renderedCount();
    c.send({type:'arm',id:'R',mode:'auto',owner:'o',session:'s',pressUs:c.timeOriginUs+200000,deliveredUs:c.timeOriginUs+200000,pressSample});
    grant(c,'R');
    for(let i=20;i<40;i++)await r.step(pcm,0);
    const stalledAt=r.renderedCount();
    for(let i=40;i<55;i++){await relay.push(rate,pcm.subarray(i*r.size,(i+1)*r.size),i*10000);await c.advance(10);}
    const cutUs=c.timeOriginUs+performance.now()*1000,readAtCut=55*160;
    if(via==='interrupt')c.send({type:'interrupt',atUs:cutUs});
    else c.send({type:'draft',id:'R',atUs:cutUs,frameMapping:mapping(relay,'draft',stalledAt+(readAtCut-stalledAt))});
    await c.advance(1);
    for(let i=55;i<80;i++){await relay.push(rate,pcm.subarray(i*r.size,(i+1)*r.size),i*10000);await c.advance(10);}
    if(!finalOf(c,'R'))c.send({type:'deadline',id:'R',atUs:c.timeOriginUs+20000000});
    const all=offlineOf(pcm,rate),outputs=effectsOf(c,'R');
    const spans=outputs.map(o=>{
      const effect=c.effects.find(e=>e.id==='R'&&e.type===o.type&&e.first===o.first&&e.end===o.end);
      return {type:o.type,reason:effect.reason,missingPcm:effect.missingPcm,...coveredRaw(effect.type==='draft'?effect:{missingPcm:[]},o.pcm,all,o.first)};
    });
    t.diagnostic(JSON.stringify({pressSample,stalledAt,readAtCut,read:all.length,spans,final:summary(finalOf(c,'R'))}));
    assert.ok(outputs.length);
    assert.ok(reasonsOf(c).every(Boolean),'no null draft reason');
    for(const span of spans)assert.ok(span.end<=readAtCut,`${span.type} carries ${span.end-readAtCut} samples read after the ${via}`);
  });
}

// E1: the claimed composition, but the first relay sample renders D frames after the attach
// anchor (relay start-up), and the stall fill before it reaches the ledger only after A drafts.
// A must never keep audio that B then emits; cancelled B audio reaches nobody.
for(const rate of [16000,48000])for(const successor of ['auto','hold'])for(const retired of [false,true])for(const delay of [0,160,480,1600])for(const anchor of [0,8192])for(const fill of ['late','early']){
  if(fill==='early'&&!delay)continue;
  test(`E1 ${rate} Hz ${successor} successor ${retired?'cancelled':'live'}, first relay sample ${delay} frames after anchor ${anchor}, stall fill reported ${fill==='late'?'after':'before'} A drafts`,async t=>{
    const c=nativeRelay(t,{frameAnchor:anchor}),relay=c.attach(1),size=rate/100,pcm=rawSignal(80*size);
    for(let i=0;i<30;i++){await relay.push(rate,pcm.subarray(i*size,(i+1)*size),i*10000);await c.advance(10);}
    c.send({type:'arm',id:'A',mode:'auto',owner:'o',session:'s',pressUs:c.timeOriginUs+300000,deliveredUs:c.timeOriginUs+300000,pressSample:0});grant(c,'A');
    for(let i=30;i<60;i++){await relay.push(rate,pcm.subarray(i*size,(i+1)*size),i*10000);await c.advance(10);}
    c.send({type:'release',id:'A',releaseSample:8000});
    if(successor==='auto')c.send({type:'arm',id:'B',mode:'auto',owner:'o',session:'s',pressUs:c.timeOriginUs+562500,deliveredUs:c.timeOriginUs+600000,pressSample:9000});
    else armAt(c,relay,'B',562500,600000,anchor+delay+9000);
    grant(c,'B');
    for(let i=60;i<80;i++){await relay.push(rate,pcm.subarray(i*size,(i+1)*size),i*10000);await c.advance(10);}
    if(retired)c.send({type:'cancel',id:'B',atUs:c.timeOriginUs+800000,frameMapping:mapping(relay,'cancelB',anchor+delay+12800)});
    if(delay&&fill==='early')await relay.render(zeros(delay),zeros(delay));
    c.send({type:'deadline',id:'A',atUs:c.timeOriginUs+20000000});
    if(delay&&fill==='late')await relay.render(zeros(delay),zeros(delay));
    await relay.eof();await relay.play();await relay.render(zeros(2048),zeros(2048));
    if(!retired){
      if(successor==='auto')c.send({type:'release',id:'B',releaseSample:12000});
      else c.send({type:'release',id:'B',atUs:c.timeOriginUs+800000,frameMapping:mapping(relay,'releaseB',anchor+delay+12800)});
    }
    await relay.render(zeros(2048),zeros(2048));await relay.close();
    const published=c.effects.findLast(e=>e.type==='publication'&&e.id==='B');
    if(published)c.send({type:'published',id:'B',revision:published.revision});
    c.send({type:'deadline',id:'B',atUs:c.timeOriginUs+20000000});
    const turns=turnPayloads(c),all=offlineOf(pcm,rate);
    const located=turns.map(({pcm:p,...x})=>({...x,raw:locate(p,all),length:p.length}));
    t.diagnostic(JSON.stringify({rate,successor,retired,delay,anchor,fill,turns:located,finalB:summary(finalOf(c,'B'))}));
    const a=located.find(x=>x.id==='A'),b=located.find(x=>x.id==='B');
    assert.equal(a?.type,'draft');
    assert.equal(a.raw,0);
    if(retired){
      assert.equal(b,undefined,'cancelled audio reaches nobody');
      assert.ok(a.raw+a.length<=9000,`A keeps ${a.raw+a.length-9000} samples of cancelled B`);
    }else{
      assert.ok(b,'B emits');
      assert.ok(a.raw+a.length<=b.raw,`A's draft overlaps B's ${b.type} by ${a.raw+a.length-b.raw} samples`);
      assert.ok(a.raw+a.length<=9000,`A keeps ${a.raw+a.length-9000} samples after B's press, which B's ${b.type} then lacks`);
      assert.equal(b.raw,successor==='auto'?8000:9000,`B's ${b.type} starts at its existing publication opening`);
    }
  });
}

// E2: three rows, successor cancelled after the predecessor drafted, and a later row; also
// hold before auto. Nothing double-owned, cancelled audio nowhere.
for(const rate of [16000,48000])for(const order of ['auto-auto-auto','hold-auto-hold','auto-hold-auto'])for(const cancelB of ['none','after-A-draft','before-A-draft']){
  test(`E2 ${rate} Hz rows ${order}, B cancelled ${cancelB}`,async t=>{
    const anchor=0,c=nativeRelay(t,{frameAnchor:anchor}),relay=c.attach(1),size=rate/100,pcm=rawSignal(120*size);
    const [ma,mb,mc]=order.split('-');
    const push=async(from,to)=>{for(let i=from;i<to;i++){await relay.push(rate,pcm.subarray(i*size,(i+1)*size),i*10000);await c.advance(10);}};
    const arm=(id,mode,sample,pressMs)=>mode==='auto'
      ?c.send({type:'arm',id,mode:'auto',owner:'o',session:'s',pressUs:c.timeOriginUs+pressMs*1000,deliveredUs:c.timeOriginUs+pressMs*1000,pressSample:sample})
      :armAt(c,relay,id,pressMs*1000,pressMs*1000,anchor+sample);
    const release=(id,mode,sample,ms)=>mode==='auto'?c.send({type:'release',id,releaseSample:sample})
      :c.send({type:'release',id,atUs:c.timeOriginUs+ms*1000,frameMapping:mapping(relay,'release'+id,anchor+sample)});
    await push(0,10);
    arm('A',ma,1600,100);grant(c,'A');
    await push(10,40);release('A',ma,6400,400);
    arm('B',mb,8000,500);grant(c,'B');
    await push(40,70);
    if(cancelB==='before-A-draft')c.send({type:'cancel',id:'B',atUs:c.timeOriginUs+700000,frameMapping:mapping(relay,'cancelB',anchor+11200)});
    else release('B',mb,11200,700);
    c.send({type:'deadline',id:'A',atUs:c.timeOriginUs+20000000});
    if(cancelB==='after-A-draft')c.send({type:'cancel',id:'B',atUs:c.timeOriginUs+720000,frameMapping:mapping(relay,'cancelB',anchor+11200)});
    arm('C',mc,12800,800);grant(c,'C');
    await push(70,100);release('C',mc,16000,1000);
    await push(100,120);
    c.send({type:'deadline',id:'B',atUs:c.timeOriginUs+20000000});
    c.send({type:'deadline',id:'C',atUs:c.timeOriginUs+20000000});
    const turns=turnPayloads(c),all=offlineOf(pcm,rate);
    const located=turns.map(({pcm:p,...x})=>({...x,raw:locate(p,all),length:p.length,missing:c.effects.find(e=>e.id===x.id&&e.type===x.type)?.missingPcm}));
    t.diagnostic(JSON.stringify({rate,order,cancelB,turns:located,finals:['A','B','C'].map(id=>summary(finalOf(c,id)))}));
    assert.ok(reasonsOf(c).every(Boolean),'no null draft reason');
    for(const x of located)assert.ok(x.raw>=0||x.missing?.length,`${x.id} payload is not one exact run`);
    const owned=located.filter(x=>!x.missing?.length).sort((p,q)=>p.raw-q.raw);
    for(let i=1;i<owned.length;i++)assert.ok(owned[i-1].raw+owned[i-1].length<=owned[i].raw,
      `${owned[i-1].id} overlaps ${owned[i].id} by ${owned[i-1].raw+owned[i-1].length-owned[i].raw}`);
    if(cancelB!=='none'){
      assert.equal(located.some(x=>x.id==='B'),false,'cancelled B emits nothing');
      for(const x of owned)assert.ok(x.raw+x.length<=8000||x.raw>=11200,`${x.id} carries cancelled audio [${Math.max(x.raw,8000)},${Math.min(x.raw+x.length,11200)})`);
    }
  });
}

// B1: hold press frame ahead of the last delivered frame with stall fill reported in between.
// The draft opening is the press's source sample: never earlier, and no unreported omission.
for(const rate of [16000,44100,48000])for(const fill of [[0,0],[64,128],[0,320],[160,480]]){
  test(`B1 ${rate} Hz unrendered hold press 960 frames past the delivered end, stall fill [${fill}) beyond it`,async t=>{
    const r=laggedRelayWith(t,rate,{}),{c,relay}=r,pcm=rawSignal(80*r.size);
    for(let i=0;i<20;i++)await r.step(pcm,0);
    const through=r.renderedCount(),after=through;
    const fillFirst=after+fill[0],fillEnd=after+fill[1];
    if(fill[1]>fill[0])c.send({type:'frame-padding',source:1,frameEpoch:relay.frameEpoch,sourceEpoch:relay.sourceEpoch,
      blocks:[{firstFrame:fillFirst,length:fill[1]-fill[0],present:false}]});
    const pressFrame=after+960,padBefore=Math.max(0,Math.min(pressFrame,fillEnd)-Math.max(after,fillFirst));
    const pressRaw=through+960-padBefore;
    for(let i=20;i<30;i++){await relay.push(rate,pcm.subarray(i*r.size,(i+1)*r.size),i*10000);await c.advance(10);}
    armAt(c,relay,'R',300000,300000,pressFrame);grant(c,'R');
    for(let i=30;i<60;i++){await relay.push(rate,pcm.subarray(i*r.size,(i+1)*r.size),i*10000);await c.advance(10);}
    c.send({type:'release',id:'R',atUs:c.timeOriginUs+600000,frameMapping:mapping(relay,'release',pressFrame+4800)});
    c.send({type:'source-cutoff',source:1,hardRelayCutoff:true,frameMapping:mapping(relay,'cutoff',after)});
    await relay.close();
    if(!finalOf(c,'R'))c.send({type:'deadline',id:'R',atUs:c.timeOriginUs+20000000});
    const fin=finalOf(c,'R'),all=offlineOf(pcm,rate),kept=c.payload;
    const at=locate(kept,all);
    t.diagnostic(JSON.stringify({through,pressFrame,fill,padBefore,pressRaw,at,kept:kept.length,outcome:summary(fin)}));
    assert.equal(fin?.type,'draft');
    assert.ok(at>=pressRaw,`draft opens ${pressRaw-at} samples before the press`);
    assert.equal(at,pressRaw,`draft opens ${at-pressRaw} samples after the press with missingPcm ${JSON.stringify(fin.missingPcm)}`);
  });
}

// D1: an explicit raw relay fault in the keep-both stall class. The hole metadata must not mask
// the explicit reason, and no draft in this file may carry a null reason.
for(const rate of [16000,48000])for(const mode of ['hold','auto']){
  test(`D1 ${rate} Hz ${mode} keep-both stall with a relay write error after the arm`,async t=>{
    let failAt=Infinity;
    const r=laggedRelayWith(t,rate,{rejectWrite:n=>n>=failAt}),{c,relay}=r,pre=30,stall=60,post=30;
    const pcm=rawSignal((pre+stall+post)*r.size);
    let detectedEnd;
    const record=TurnLedger.prototype.recordNativeRelayFault;
    t.mock.method(TurnLedger.prototype,'recordNativeRelayFault',function(source,reason){
      if(reason==='relay_write_error')detectedEnd??=r.tail().reads.at(-1).end;
      return record.call(this,source,reason);
    });
    for(let i=0;i<pre;i++)await r.step(pcm,0);
    const through=r.renderedCount(),pressSample=through-800;
    for(let i=pre;i<pre+stall;i++)await r.step(pcm,1e9);
    if(mode==='hold')armAt(c,relay,'R',(pre-5)*10000,(pre+stall)*10000,pressSample);
    else c.send({type:'arm',id:'R',mode:'auto',owner:'o',session:'s',pressUs:c.timeOriginUs+(pre-5)*10000,deliveredUs:c.timeOriginUs+(pre+stall)*10000,pressSample});
    grant(c,'R');
    failAt=relay.written.length+5;
    for(let i=pre+stall;i<pre+stall+post;i++)await r.step(pcm,1e9);
    if(mode==='hold')c.send({type:'release',id:'R',atUs:c.timeOriginUs+(pre+stall+post)*10000,frameMapping:mapping(relay,'release',through)});
    else c.send({type:'release',id:'R',releaseSample:pressSample+8000});
    c.send({type:'source-cutoff',source:1,hardRelayCutoff:true,frameMapping:mapping(relay,'cutoff',through)});
    await relay.close();
    if(!finalOf(c,'R'))c.send({type:'deadline',id:'R',atUs:c.timeOriginUs+20000000});
    const fin=finalOf(c,'R'),faults=c.effects.filter(e=>e.type==='fault').map(e=>e.reason);
    t.diagnostic(JSON.stringify({faults,outcome:summary(fin)}));
    assert.equal(fin?.type,'draft');
    assert.ok(faults.includes('relay_write_error'),'the write error is reported');
    assert.equal(faults.filter(f=>f==='relay_write_error').length,1,'reported once');
    assert.equal(fin.reason,'relay_write_error','explicit fault outranks the retained hole');
    assert.ok(fin.missingPcm.length>0);
    const covered=walk(fin,c.payload,offlineOf(pcm,rate),mode==='hold'?pressSample:Math.max(0,pressSample-6400));
    assert.equal(r.tail().reads.at(-1).end,detectedEnd,'no read after fault detection enters the cache');
    assert.equal(covered.end,Math.min(detectedEnd,mode==='auto'?pressSample+8000:detectedEnd),'all owned pre-fault samples are kept or exactly accounted');
  });
}

// G1: clean takes publish exactly.
for(const rate of [16000,44100,48000])for(const mode of ['hold','auto'])for(const lag of [0,3]){
  test(`G1 ${rate} Hz clean ${mode} take, renderer ${lag*10} ms behind, publishes exactly`,async t=>{
    const r=laggedRelayWith(t,rate,{}),{c,relay}=r,pcm=rawSignal(120*r.size);
    for(let i=0;i<40;i++)await r.step(pcm,lag);
    const press=r.renderedCount();
    if(mode==='hold')armAt(c,relay,'R',400000,400000,press);
    else c.send({type:'arm',id:'R',mode:'auto',owner:'o',session:'s',pressUs:c.timeOriginUs+400000,deliveredUs:c.timeOriginUs+400000,pressSample:press});
    grant(c,'R');
    for(let i=40;i<90;i++)await r.step(pcm,lag);
    const end=press+6400;
    if(mode==='hold'){
      c.send({type:'release',id:'R',atUs:c.timeOriginUs+900000,frameMapping:mapping(relay,'release',end)});
      c.send({type:'input-barrier',atUs:c.timeOriginUs+1100000});
    }else c.send({type:'release',id:'R',releaseSample:end});
    for(let i=90;i<120;i++)await r.step(pcm,lag);
    await r.playTo(relay.written.length);await relay.render(zeros(128),zeros(128));
    const fin=finalOf(c,'R'),all=offlineOf(pcm,rate);
    t.diagnostic(JSON.stringify({press,end,outcome:summary(fin)}));
    assert.equal(fin?.type,'publication');
    assert.equal(fin.first,mode==='hold'?press:Math.max(0,press-6400));
    if(mode==='auto')assert.equal(fin.end,end);
    assert.ok(fin.end>=end);
    assert.deepEqual(c.payload,all.slice(fin.first,fin.end));
  });
}


// B2: an unrendered hold whose source has delivered nothing yet; the first relay sample renders
// D frames after the attach anchor. The draft opening must be the press's sample, or report what
// it omits.
for(const rate of [16000,48000])for(const delay of [0,160,480,1600])for(const anchor of [0,8192]){
  test(`B2 ${rate} Hz unrendered hold, nothing delivered, first relay sample ${delay} frames after anchor ${anchor}`,async t=>{
    const c=nativeRelay(t,{frameAnchor:anchor}),relay=c.attach(1),size=rate/100,pcm=rawSignal(80*size);
    for(let i=0;i<20;i++){await relay.push(rate,pcm.subarray(i*size,(i+1)*size),i*10000);await c.advance(10);}
    armAt(c,relay,'R',200000,200000,anchor+delay+3200);grant(c,'R');
    for(let i=20;i<60;i++){await relay.push(rate,pcm.subarray(i*size,(i+1)*size),i*10000);await c.advance(10);}
    c.send({type:'release',id:'R',atUs:c.timeOriginUs+600000,frameMapping:mapping(relay,'release',anchor+delay+9600)});
    c.send({type:'source-cutoff',source:1,hardRelayCutoff:true,frameMapping:mapping(relay,'cutoff',anchor)});
    await relay.close();
    if(!finalOf(c,'R'))c.send({type:'deadline',id:'R',atUs:c.timeOriginUs+20000000});
    const fin=finalOf(c,'R'),all=offlineOf(pcm,rate),at=c.payload.length?locate(c.payload,all):null;
    t.diagnostic(JSON.stringify({delay,anchor,at,kept:c.payload.length,outcome:summary(fin)}));
    assert.equal(fin?.type,'draft');
    assert.ok(at>=3200,`draft opens ${3200-at} samples before the press`);
    assert.ok(at===3200||fin.missingPcm.length,`draft silently omits the first ${at-3200} samples after the press`);
  });
}

// D2: a relay write error during a hands-free or held turn with normal read-ahead; the generator
// stops, so the renderer stops short of what was read; then the render stream ends. Every cached
// sample read before the fault is kept or reported missing.
function walk(effect,pcm,all,opening){
  pcm=Array.from(pcm);all=Array.from(all,sample=>sample|0);
  let raw=opening,stored=0,firstMismatch=null;
  const check=(from,to)=>{for(let k=from;k<to&&firstMismatch===null;k++)if(pcm[k]!==all[raw+k-from])firstMismatch=raw+k-from;};
  for(const hole of effect.missingPcm??[]){check(stored,hole.first);raw+=hole.first-stored;stored=hole.first;raw+=hole.undeliveredSamples??0;}
  check(stored,pcm.length);
  return {first:opening,end:raw+pcm.length-stored,firstMismatch};
}
for(const rate of [16000,48000])for(const mode of ['auto','hold-held','hold-released'])for(const lag of [3,6]){
  test(`D2 ${rate} Hz ${mode} relay write error mid-turn, renderer ${lag*10} ms behind, then the render stream ends`,async t=>{
    let failAt=Infinity;
    const r=laggedRelayWith(t,rate,{rejectWrite:n=>n>=failAt}),{c,relay}=r,pcm=rawSignal(80*r.size);
    let detectedEnd;
    const record=TurnLedger.prototype.recordNativeRelayFault;
    t.mock.method(TurnLedger.prototype,'recordNativeRelayFault',function(source,reason){
      if(reason==='relay_write_error')detectedEnd??=r.tail().reads.at(-1).end;
      return record.call(this,source,reason);
    });
    for(let i=0;i<20;i++)await r.step(pcm,lag);
    const press=r.renderedCount();
    if(mode==='auto')c.send({type:'arm',id:'R',mode:'auto',owner:'o',session:'s',pressUs:c.timeOriginUs+200000,deliveredUs:c.timeOriginUs+200000,pressSample:press});
    else armAt(c,relay,'R',200000,200000,press);
    grant(c,'R');
    failAt=relay.written.length+20;
    for(let i=20;i<50;i++){try{await r.step(pcm,lag);}catch{break;}}
    const produced=r.tail()?.produced??r.readCount(),rendered=r.renderedCount();
    if(mode==='hold-released')c.send({type:'release',id:'R',atUs:c.timeOriginUs+performance.now()*1000,frameMapping:mapping(relay,'release',rendered+lag*160)});
    await relay.close();
    if(!finalOf(c,'R'))c.send({type:'deadline',id:'R',atUs:c.timeOriginUs+20000000});
    const fin=finalOf(c,'R'),all=offlineOf(pcm,rate),faults=c.effects.filter(e=>e.type==='fault').map(e=>e.reason);
    const opening=mode==='auto'?Math.max(0,press-6400):press;
    const covered=fin?.type==='draft'?walk(fin,c.payload,all,opening):null;
    t.diagnostic(JSON.stringify({press,produced,rendered,faults,covered,outcome:summary(fin)}));
    assert.ok(faults.includes('relay_write_error'));
    assert.equal(fin?.type,'draft');
    assert.equal(fin.reason,'relay_write_error');
    assert.equal(r.tail().reads.at(-1).end,detectedEnd,'no read after fault detection enters the cache');
    assert.equal(covered.end,detectedEnd,'all owned pre-fault samples are kept or exactly accounted');
    // The reader is cancelled at the fault, so the sinc tail is an end-of-stream flush: only its last samples may differ from the whole-clip reference.
    assert.ok(covered.firstMismatch===null||covered.firstMismatch>=produced-64,'stored PCM is exact');
    assert.ok(covered.end>=produced||fin.missingPcm.length>0,
      `draft ends at ${covered.end}; ${produced-covered.end} cached samples read before the fault are dropped with no missingPcm`);
  });
}

for(const rate of [16000,44100,48000])for(const mode of ['auto','hold']){
  test(`D3 ${rate} Hz ${mode} fault retains pre-detection reads and no post-fault input`,async t=>{
    let failAt=Infinity,detectedEnd;
    const r=laggedRelayWith(t,rate,{rejectWrite:n=>n>=failAt}),{c,relay}=r,pcm=rawSignal(80*r.size);
    const record=TurnLedger.prototype.recordNativeRelayFault;
    t.mock.method(TurnLedger.prototype,'recordNativeRelayFault',function(source,reason){
      if(reason==='relay_write_error')detectedEnd??=r.tail().reads.at(-1).end;
      return record.call(this,source,reason);
    });
    for(let i=0;i<20;i++)await r.step(pcm,6);
    const press=r.renderedCount();
    if(mode==='auto')c.send({type:'arm',id:'R',mode,owner:'o',session:'s',pressUs:c.timeOriginUs+200000,deliveredUs:c.timeOriginUs+200000,pressSample:press});
    else armAt(c,relay,'R',200000,200000,press);
    grant(c,'R');failAt=relay.written.length+20;
    for(let i=20;i<60;i++)await r.step(pcm,6);
    assert.ok(Number.isFinite(detectedEnd));
    assert.equal(r.tail().reads.at(-1).end,detectedEnd,'post-fault input is not read into the turn');
    await relay.close();
    if(!finalOf(c,'R'))c.send({type:'deadline',id:'R',atUs:c.timeOriginUs+20000000});
    const fin=finalOf(c,'R'),opening=mode==='auto'?Math.max(0,press-6400):press;
    assert.equal(fin?.type,'draft');assert.equal(fin.reason,'relay_write_error');
    const covered=walk(fin,c.payload,offlineOf(pcm,rate),opening);
    t.diagnostic(JSON.stringify({detectedEnd,covered,outcome:summary(fin)}));
    assert.equal(covered.end,detectedEnd,'all pre-fault reads and no post-fault samples are retained or exactly accounted');
  });
}

for(const rate of [16000,44100,48000])for(const mode of ['auto','hold']){
  test(`A3 ${rate} Hz ${mode} unrendered known release matches its publication end`,async t=>{
    const bounds={};
    for(const ending of ['draft','publication'])await t.test(ending,async child=>{
      const r=laggedRelayWith(child,rate,{}),{c,relay}=r,pcm=rawSignal(80*r.size);
      if(mode==='auto')c.send({type:'arm',id:'R',mode,owner:'o',session:'s',pressUs:c.timeOriginUs,deliveredUs:c.timeOriginUs,pressSample:0});
      else armAt(c,relay,'R',0,0,0);
      grant(c,'R');
      for(let i=0;i<50;i++)await r.step(pcm,ending==='draft'&&i>=20?1e9:0);
      if(mode==='auto')c.send({type:'release',id:'R',releaseSample:8000});
      else c.send({type:'release',id:'R',atUs:c.timeOriginUs+500000,frameMapping:mapping(relay,'release',8000)});
      c.send({type:'input-barrier',atUs:c.timeOriginUs+700000});
      for(let i=50;i<80;i++)await r.step(pcm,ending==='draft'?1e9:0);
      if(ending==='publication'){
        await r.playTo(relay.written.length);await relay.render(zeros(2048),zeros(2048));
      }else c.send({type:'deadline',id:'R',atUs:c.timeOriginUs+20000000});
      const output=turnPayloads(c).find(e=>e.type===ending);
      assert.ok(output,ending);
      assert.deepEqual(output.pcm,offlineOf(pcm,rate).slice(output.first,output.end));
      bounds[ending]=output.end;
      child.diagnostic(JSON.stringify({rate,mode,ending,first:output.first,end:output.end}));
    });
    t.diagnostic(JSON.stringify({rate,mode,bounds}));
    assert.equal(bounds.draft,bounds.publication,'the known release caps the draft at the same publication end, with the existing allowance');
  });
}

for(const rate of [16000,44100,48000]){
  test(`A4 ${rate} Hz same-tick release data stays within its publication allowance`,async t=>{
    const bounds={};
    for(const ending of ['draft','publication'])await t.test(ending,async child=>{
      const c=nativeRelay(child),relay=c.attach(1),size=rate/100,pcm=rawSignal(20*size);
      armAt(c,relay,'R',0,0,0);
      for(let i=0;i<5;i++)await feedPacket(c,relay,rate,pcm.subarray(i*size,(i+1)*size),i*10000);
      await relay.push(rate,pcm.subarray(5*size,6*size),50000);await c.advance(5);
      nativeHold(c,relay,55000,640);
      await relay.push(rate,pcm.subarray(6*size,7*size),60000);
      if(ending==='draft'){
        c.send({type:'source-cutoff',source:1,hardRelayCutoff:true,frameMapping:mapping(relay,'cutoff',640)});
        await relay.close();
      }else{
        await c.advance(10);await relay.play();
        for(let i=7;i<20;i++)await feedPacket(c,relay,rate,pcm.subarray(i*size,(i+1)*size),i*10000);
      }
      const fin=finalOf(c,'R');assert.equal(fin?.type,ending);bounds[ending]=fin.end;
      child.diagnostic(JSON.stringify({rate,ending,first:fin.first,end:fin.end,available:ending==='draft'?1120:3200}));
    });
    assert.equal(bounds.publication,2432);
    assert.equal(bounds.draft,Math.min(1120,bounds.publication),'a hard cutoff keeps only available real PCM within the existing publication allowance');
  });
}

test('A4 unmatched raw suffix is retained only up to the same take publication end',async t=>{
  const c=nativeRelay(t),relay=c.attach(1),pcm=rawSignal(160);
  nativeHold(c,relay,80000,1280);
  for(let i=0;i<20;i++)await feedPacket(c,relay,16000,pcm,i*10000);
  const fin=finalOf(c,'R');
  assert.equal(fin?.type,'publication');assert.equal(fin.end,3072);
  assert.deepEqual(c.payload,Array.from({length:20},()=>int16(pcm)).flat().slice(0,3072));
  t.diagnostic(JSON.stringify({releaseFrame:1280,publicationEnd:fin.end,available:3200}));
});

for(const rate of [16000,44100,48000])for(const delay of [0,160,480,1600])for(const cancelled of [false,true])for(const pointKnown of [false,true]){
  test(`E3 ${rate} Hz ${cancelled?'cancelled':'live'} hold successor at D=${delay}, ${pointKnown?'pending source pair':'only pre-press read bound'}`,async t=>{
    let tail;
    const set=TurnLedger.prototype.setNativeRelayTail;
    t.mock.method(TurnLedger.prototype,'setNativeRelayTail',function(source,value){tail=value;return set.call(this,source,value);});
    const anchor=8192,c=nativeRelay(t,{frameAnchor:anchor}),relay=c.attach(1),size=rate/100,pcm=rawSignal(80*size);
    const push=async(from,to)=>{for(let i=from;i<to;i++){await c.advance(10);await relay.push(rate,pcm.subarray(i*size,(i+1)*size),i*10000);}};
    await push(0,30);armAt(c,relay,'A',0,300000,anchor);grant(c,'A');
    await push(30,60);
    c.send({type:'release',id:'A',atUs:c.timeOriginUs+500000,frameMapping:mapping(relay,'releaseA',anchor+delay+8000)});
    armAt(c,relay,'B',562500,600000,anchor+delay+9000);grant(c,'B');
    const bound=tail.reads.filter(read=>read.atUs<c.timeOriginUs+562500).at(-1)?.end??0;
    assert.equal(bound,8960,'completed-packet reads before the press give the independent bound');
    await push(60,80);
    if(cancelled)c.send({type:'cancel',id:'B',atUs:c.timeOriginUs+800000,frameMapping:mapping(relay,'cancelB',anchor+delay+12800)});
    if(delay)await relay.render(zeros(delay),zeros(delay));
    if(pointKnown){const chunk=relay.written[0];await relay.render(plane(chunk,0).slice(0,1),plane(chunk,1).slice(0,1));}
    c.send({type:'deadline',id:'A',atUs:c.timeOriginUs+20000000});
    const a=turnPayloads(c).find(e=>e.id==='A'),manifest=c.effects.find(e=>e.type==='draft'&&e.id==='A');
    assert.equal(a?.type,'draft');assert.equal(a.first,0);
    assert.equal(a.end,bound,'an uncovered successor frame uses only the independently read pre-press prefix');
    assert.deepEqual(a.pcm,offlineOf(pcm,rate).slice(0,a.end));
    if(!pointKnown)assert.deepEqual(manifest.missingPcm,[{first:a.pcm.length,end:a.pcm.length,unknown:true}]);
    if(pointKnown)assert.deepEqual(manifest.missingPcm,[{first:a.pcm.length,end:a.pcm.length,unknown:true}]);
    await relay.eof();
    for(let i=0;i<relay.written.length;i++){
      const chunk=relay.written[i],skip=pointKnown&&i===0?1:0;
      await relay.render(plane(chunk,0).slice(skip),plane(chunk,1).slice(skip));
    }
    if(!cancelled)c.send({type:'release',id:'B',atUs:c.timeOriginUs+800000,frameMapping:mapping(relay,'releaseB',anchor+delay+12800)});
    await relay.render(zeros(2048),zeros(2048));await relay.close();
    const b=turnPayloads(c).find(e=>e.id==='B');
    if(cancelled)assert.equal(b,undefined,'cancelled audio reaches nobody');
    else{assert.equal(b?.type,'publication');assert.equal(b.first,9000);assert.ok(a.end<=b.first);}
    t.diagnostic(JSON.stringify({rate,delay,cancelled,pointKnown,bound,a:[a.first,a.end],b:b&&[b.first,b.end],missing:manifest.missingPcm}));
  });
}

for(const rate of [16000,44100,48000])for(const delay of [0,160,480,1600]){
  test(`B3 ${rate} Hz unknown startup D=${delay} does not extend a known hold end`,async t=>{
    const bounds={};
    for(const ending of ['draft','publication'])await t.test(ending,async child=>{
      const c=nativeRelay(child),relay=c.attach(1),size=rate/100,pcm=rawSignal(100*size);
      if(ending==='publication'&&delay)await relay.render(zeros(delay),zeros(delay));
      const push=async(from,to)=>{for(let i=from;i<to;i++){await relay.push(rate,pcm.subarray(i*size,(i+1)*size),i*10000);await c.advance(10);if(ending==='publication')await relay.play();}};
      await push(0,20);armAt(c,relay,'R',200000,200000,delay+3200);grant(c,'R');
      await push(20,60);c.send({type:'release',id:'R',atUs:c.timeOriginUs+600000,frameMapping:mapping(relay,'release',delay+9600)});
      c.send({type:'input-barrier',atUs:c.timeOriginUs+800000});
      await push(60,100);
      if(ending==='draft'){
        c.send({type:'source-cutoff',source:1,hardRelayCutoff:true,frameMapping:mapping(relay,'cutoff',0)});await relay.close();
      }
      const fin=finalOf(c,'R');assert.equal(fin?.type,ending);bounds[ending]=fin.end;
      child.diagnostic(JSON.stringify({rate,delay,ending,first:fin.first,end:fin.end,missing:fin.missingPcm}));
    });
    assert.ok(bounds.draft<=bounds.publication,'an unknown startup shift cannot authorize post-end PCM');
  });
}

test('E3 no pre-press read keeps an explicitly unknown empty predecessor',async t=>{
  const c=nativeRelay(t),relay=c.attach(1),pcm=rawSignal(12800);
  await c.advance(600);
  c.send({type:'arm',id:'A',mode:'auto',owner:'o',session:'s',pressUs:c.timeOriginUs,deliveredUs:c.timeOriginUs+600000,pressSample:0});grant(c,'A');
  for(let i=0;i<80;i++){await relay.push(16000,pcm.subarray(i*160,(i+1)*160),i*10000);await c.advance(10);}
  c.send({type:'release',id:'A',releaseSample:8000});
  armAt(c,relay,'B',562500,1400000,9000);grant(c,'B');
  c.send({type:'deadline',id:'A',atUs:c.timeOriginUs+20000000});
  const a=c.effects.find(e=>e.type==='draft'&&e.id==='A');
  assert.ok(a,'an unknown empty take remains a visible draft');assert.equal(a.first,0);assert.equal(a.end,0);
  assert.deepEqual(a.missingPcm,[{first:0,end:0,unknown:true}]);
  assert.equal(a.continuity,'unconfirmed');assert.equal(c.payload.length,0);
  assert.equal(c.effects.some(e=>e.type==='publication'&&e.id==='A'),false);
});

for(const rate of [16000,44100,48000]){
  test(`A5 ${rate} Hz a released successor publication owns its existing allowance after an unsent predecessor`,async t=>{
    const c=nativeRelay(t),relay=c.attach(1),size=rate/100,pcm=rawSignal(32*size);
    armAt(c,relay,'A',0,0,0);grant(c,'A');
    const push=async i=>{await relay.push(rate,pcm.subarray(i*size,(i+1)*size),i*10000);await c.advance(10);};
    for(let i=0;i<8;i++){await push(i);if(i<3)await relay.play();}
    c.send({type:'release',id:'A',atUs:c.timeOriginUs+80000,frameMapping:mapping(relay,'releaseA',1280)});
    armAt(c,relay,'B',80000,80000,1280);grant(c,'B');
    for(let i=8;i<12;i++)await push(i);
    c.send({type:'release',id:'B',atUs:c.timeOriginUs+120000,frameMapping:mapping(relay,'releaseB',1920)});
    c.send({type:'input-barrier',atUs:c.timeOriginUs+320000});
    for(let i=12;i<16;i++)await push(i);
    c.send({type:'deadline',id:'A',atUs:c.timeOriginUs+20000000});
    for(let i=16;i<32;i++){await push(i);await relay.play();}
    const turns=turnPayloads(c),a=turns.find(e=>e.id==='A'),b=turns.find(e=>e.id==='B');
    assert.deepEqual([a?.type,a?.first,a?.end],['draft',0,1280]);
    assert.deepEqual([b?.type,b?.first,b?.end],['publication',1280,3712]);
    assert.deepEqual(b.pcm,offlineOf(pcm,rate).slice(1280,3712));
    t.diagnostic(JSON.stringify({rate,a:[a.first,a.end],b:[b.first,b.end],availableAtCutoff:2560}));
  });
}
