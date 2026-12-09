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

const pushOne=async(c,relay,rate,pcm,i,shiftUs=0)=>{const size=rate/100;await relay.push(rate,pcm.subarray(i*size,(i+1)*size),i*10000+shiftUs);await c.advance(10);};
const supportedOf=(pcm,rate,n)=>rate===16000?n*rate/100:new PcmResampler(rate).push(floatToPcm16(pcm.subarray(0,n*rate/100))).length;
const exactTail=e=>(e?.missingPcm??[]).filter(g=>g.undeliveredSamples!==undefined&&g.first===g.end&&g.first===(e.end-e.first));
const unknowns=e=>(e?.missingPcm??[]).filter(g=>g.unknown===true);

// Y1: the read at the cut is still pending when the draft is made. A label that jumps 25 ms and has
// not caught up keeps the packet out of the sinc (suspect), so its read is stamped but has no span.
// Twin: the same take with on-schedule labels. The draft must tile to the read end at the cut.
for(const rate of [16000,44100,48000])for(const shape of ['interrupt','interrupt+1','cut','cut+1','release'])for(const jitter of [false,true]){
  test(`Y1 ${rate} Hz ${shape}, cut read ${jitter?'pending (label +25 ms)':'spanned'}`,async t=>{
    const r=laggedRelayWith(t,rate,{}),{c,relay}=r,size=r.size,pcm=rawSignal(90*size),shift=jitter?25000:0;
    const hold=shape==='release';
    if(hold){armAt(c,relay,'R',0,0,0);grant(c,'R');}
    for(let i=0;i<20;i++)await r.step(pcm,0);
    if(!hold){c.send({type:'arm',id:'R',mode:'auto',owner:'o',session:'s',pressUs:c.timeOriginUs+200000,deliveredUs:c.timeOriginUs+200000,pressSample:r.renderedCount()});grant(c,'R');}
    for(let i=20;i<40;i++)await r.step(pcm,0);
    await pushRange(c,relay,rate,pcm,40,49);
    await pushOne(c,relay,rate,pcm,49,shift);
    const reads=r.tail().reads,cutEnd=reads.at(-1).end,pendingAtCut=[...(r.tail().packets?.keys?.()??[])];
    const atUs=c.timeOriginUs+performance.now()*1000;
    if(shape.startsWith('interrupt'))c.send({type:'interrupt',atUs});
    else if(shape.startsWith('cut'))c.send({type:'draft',id:'R',atUs,frameMapping:mapping(relay,'cut',cutEnd)});
    else c.send({type:'release',id:'R',atUs,frameMapping:mapping(relay,'release',cutEnd)});
    if(shape.endsWith('+1'))await pushOne(c,relay,rate,pcm,50,shift);
    const pendingAtDraft=[...(r.tail().packets?.keys?.()??[])];
    c.send({type:'deadline',id:'R',atUs:c.timeOriginUs+20000000});
    const fin=finalOf(c,'R'),out=turnPayloads(c).find(e=>e.id==='R'),all=offlineOf(pcm,rate);
    const w=out?walk(fin,out.pcm,all,out.first):null;
    t.diagnostic(JSON.stringify({rate,shape,jitter,cutEnd,pendingAtCut,pendingAtDraft,produced:r.tail().produced,
      out:out&&[out.first,out.end],missing:fin?.missingPcm,reason:fin?.reason,covered:w}));
    assert.equal(fin?.type,'draft');
    assert.equal(w.firstMismatch,null,'stored PCM is the real audio');
    assert.equal(w.end,cutEnd,`PCM plus exact omissions end ${cutEnd-w.end} samples short of the read end at the cut`);
  });
}

// Y2: the exact trailing entry at every rate, with the successor's press frame (and A's release) at
// the supported end and the nominal read end, each ±1. B is then rendered and published. A's PCM plus
// exact omissions and B's PCM must not overlap, and every sample before B's opening is accounted.
const streamRef=(pcm,rate)=>{if(rate===16000)return Array.from(floatToPcm16(pcm));const r=new PcmResampler(rate);return [...r.push(floatToPcm16(pcm)),...r.flush()];};
for(const rate of [8000,22050,32000,44100,48000,96000])for(const at of ['supported','nominal'])for(const delta of [-1,0,1]){
  test(`Y2 ${rate} Hz successor press and A release at ${at}${delta<0?'':'+'}${delta}`,async t=>{
    const c=nativeRelay(t),relay=c.attach(1),size=rate/100,pcm=rawSignal(10*size);
    armAt(c,relay,'A',0,0,0);grant(c,'A');
    for(let i=0;i<6;i++){await relay.push(rate,pcm.subarray(i*size,(i+1)*size),i*10000);await c.advance(10);if(i<4)await relay.play();}
    const S=supportedOf(pcm,rate,6),N=960,F=(at==='supported'?S:N)+delta;
    c.send({type:'release',id:'A',atUs:c.timeOriginUs+60000,frameMapping:mapping(relay,'releaseA',F)});
    armAt(c,relay,'B',60000,60000,F);grant(c,'B');
    c.send({type:'deadline',id:'A',atUs:c.timeOriginUs+11000000});
    for(let i=6;i<8;i++)await feedPacket(c,relay,rate,pcm.subarray(i*size,(i+1)*size),i*10000);
    c.send({type:'release',id:'B',atUs:c.timeOriginUs+80000,frameMapping:mapping(relay,'releaseB',1280)});
    c.send({type:'source-cutoff',source:1,hardRelayCutoff:true,frameMapping:mapping(relay,'cutoff',1280)});await relay.close();
    if(!finalOf(c,'B'))c.send({type:'deadline',id:'B',atUs:c.timeOriginUs+20000000});
    const all=streamRef(pcm,rate),a=draftOf(c,'A'),turns=turnPayloads(c),outA=turns.find(e=>e.id==='A'),outB=turns.find(e=>e.id==='B');
    const w=walk(a,outA.pcm,all,outA.first);
    t.diagnostic(JSON.stringify({rate,S,N,F,A:[outA.first,outA.end],missingA:a.missingPcm,coveredA:w,B:outB&&{type:outB.type,first:outB.first,end:outB.end,missing:finalOf(c,'B')?.missingPcm}}));
    assert.equal(w.firstMismatch,null,'A stored PCM is real');
    assert.ok(outB,'B emits');
    assert.ok(w.end<=outB.first,`A's PCM plus exact omissions reach ${w.end}, past B's opening ${outB.first}`);
    const unmarked=outB.first>w.end&&!unknowns(a).length&&!unknowns(finalOf(c,'B')).length;
    assert.ok(!unmarked,`[${w.end},${outB.first}) belongs to nobody with no marker`);
    if(F<=N&&!unknowns(a).length){assert.equal(w.end,F,'unmarked A tiles exactly to its publication end');assert.equal(outB.first,F,'B opens at its press');}
  });
}

// Y2b: as Y2 at 16 kHz (no converter tail): the successor read bound equals A's own cap, B's press
// frame is not exact, and A drafts before any later read.
for(const back of [128,32,1,0]){
  test(`Y2b 16000 Hz successor press ${back} frames before the read bound`,async t=>{
    const rate=16000,c=nativeRelay(t),relay=c.attach(1),size=rate/100,pcm=rawSignal(10*size);
    armAt(c,relay,'A',0,0,0);grant(c,'A');
    for(let i=0;i<6;i++){await relay.push(rate,pcm.subarray(i*size,(i+1)*size),i*10000);await c.advance(10);if(i<4)await relay.play();}
    const F=960-back;
    c.send({type:'release',id:'A',atUs:c.timeOriginUs+60000,frameMapping:mapping(relay,'releaseA',F)});
    armAt(c,relay,'B',60000,60000,F);grant(c,'B');
    c.send({type:'deadline',id:'A',atUs:c.timeOriginUs+11000000});
    for(let i=6;i<8;i++)await feedPacket(c,relay,rate,pcm.subarray(i*size,(i+1)*size),i*10000);
    c.send({type:'release',id:'B',atUs:c.timeOriginUs+80000,frameMapping:mapping(relay,'releaseB',1280)});
    c.send({type:'source-cutoff',source:1,hardRelayCutoff:true,frameMapping:mapping(relay,'cutoff',1280)});await relay.close();
    if(!finalOf(c,'B'))c.send({type:'deadline',id:'B',atUs:c.timeOriginUs+20000000});
    const turns=turnPayloads(c),outA=turns.find(e=>e.id==='A'),outB=turns.find(e=>e.id==='B'),a=draftOf(c,'A'),b=finalOf(c,'B');
    t.diagnostic(JSON.stringify({F,A:[outA.first,outA.end],missingA:a.missingPcm,B:outB&&[outB.type,outB.first,outB.end],missingB:b?.missingPcm}));
    const marked=unknowns(a).length||unknowns(b).length;
    assert.ok(outA.end<=F||marked,`A keeps [${F},${outA.end}) of B's audio with no marker`);
    assert.ok(outB.first<=F||marked,`B opens ${outB.first-F} samples after its press with no marker`);
  });
}


for(const rate of [16000,44100,48000])for(const shape of ['interrupt','interrupt+1','cut','cut+1','release']){
  test(`Y1c ${rate} Hz ${shape}, cut read waits for counter receipt`,async t=>{
    let holding=false;const replies=[];
    const r=laggedRelayWith(t,rate,{counters:true,routeCount:reply=>holding?replies.push(reply):reply()}),{c,relay}=r,pcm=rawSignal(90*r.size);
    const hold=shape==='release';
    if(hold){armAt(c,relay,'R',0,0,0);grant(c,'R');}
    for(let i=0;i<20;i++)await r.step(pcm,0);
    if(!hold){c.send({type:'arm',id:'R',mode:'auto',owner:'o',session:'s',pressUs:c.timeOriginUs+200000,deliveredUs:c.timeOriginUs+200000,pressSample:r.renderedCount()});grant(c,'R');}
    for(let i=20;i<40;i++)await r.step(pcm,0);
    await pushRange(c,relay,rate,pcm,40,49);holding=true;
    await pushOne(c,relay,rate,pcm,49,10000);
    const packet=r.tail().packets.get(50),cutEnd=r.tail().reads.at(-1).end;
    assert.ok(replies.length,'the receipt is gated');assert.ok(packet?.candidate&&!packet.processed,'the counted candidate has no converted span');
    const atUs=c.timeOriginUs+performance.now()*1000;
    if(shape.startsWith('interrupt'))c.send({type:'interrupt',atUs});
    else if(shape.startsWith('cut'))c.send({type:'draft',id:'R',atUs,frameMapping:mapping(relay,'cut',cutEnd)});
    else c.send({type:'release',id:'R',atUs,frameMapping:mapping(relay,'release',cutEnd)});
    if(shape.endsWith('+1'))await pushOne(c,relay,rate,pcm,50,10000);
    c.send({type:'deadline',id:'R',atUs:c.timeOriginUs+20000000});
    const fin=finalOf(c,'R'),out=turnPayloads(c).find(e=>e.id==='R'),w=out?walk(fin,out.pcm,offlineOf(pcm,rate),out.first):null;
    assert.equal(fin?.type,'draft');assert.equal(w.firstMismatch,null,'all kept PCM is real');
    assert.equal(w.end,cutEnd,'PCM plus exact omissions reaches the pending read end');
    t.diagnostic(JSON.stringify({rate,shape,cutEnd,out:[out.first,out.end],missing:fin.missingPcm,covered:w}));
  });
}

for(const rate of [16000,44100,48000]){
  test(`Y11 ${rate} Hz deadline marker fault with unread raw input keeps no padding`,async t=>{
    let unblock;const gate=new Promise(resolve=>{unblock=resolve;});t.after(()=>unblock());
    const reads=[],r=laggedRelayWith(t,rate,{onRawRead:read=>reads.push(read),gateWrite:n=>n===5?gate:undefined}),{c,relay}=r,pcm=rawSignal(12*r.size);
    armAt(c,relay,'R',0,0,0);grant(c,'R');
    for(let i=0;i<4;i++)await r.step(pcm,0);
    await relay.render(zeros(256),zeros(256),false);
    await pushRange(c,relay,rate,pcm,4,8);
    assert.ok(reads.length<8,'raw input remains unread behind the blocked writer');
    const captured=reads.reduce((length,read)=>length+read.pcm.length,0),input=pcm.subarray(0,captured);
    const supported=new PcmResampler(rate).push(floatToPcm16(input)).length;
    c.send({type:'relay-track-ended',source:1,atUs:c.timeOriginUs+performance.now()*1000});
    await c.advance(11000);
    const fin=finalOf(c,'R'),out=turnPayloads(c).find(e=>e.id==='R');
    assert.equal(fin?.type,'draft');assert.ok(out);
    assert.ok(out.end<=supported,'a render marker fault does not make unread raw input final');
    assert.deepEqual(out.pcm,offlineOf(pcm,rate).slice(out.first,out.end),'no unsupported padding enters the draft');
    t.diagnostic(JSON.stringify({rate,copiedReads:reads.length,captured,supported,out:[out.first,out.end],missing:fin.missingPcm,reason:fin.reason}));
  });
}

for(const rate of [16000,44100,48000])for(const position of ['early','supported-1','nominal'])for(const ending of ['draft','publication','cancelled']){
  test(`Y2c ${rate} Hz successor at ${position}, ${ending}, owns its frame estimate`,async t=>{
    const c=nativeRelay(t),relay=c.attach(1),size=rate/100,pcm=rawSignal(40*size);
    armAt(c,relay,'A',0,0,0);grant(c,'A');
    for(let i=0;i<6;i++){await relay.push(rate,pcm.subarray(i*size,(i+1)*size),i*10000);await c.advance(10);if(i<4)await relay.play();}
    const S=supportedOf(pcm,rate,6),F=position==='early'?832:position==='supported-1'?S-1:960;
    c.send({type:'release',id:'A',atUs:c.timeOriginUs+60000,frameMapping:mapping(relay,'releaseA',F)});
    armAt(c,relay,'B',60000,60000,F);grant(c,'B');
    if(ending==='cancelled')c.send({type:'cancel',id:'B',atUs:c.timeOriginUs+60000,frameMapping:mapping(relay,'cancelB',F)});
    c.send({type:'deadline',id:'A',atUs:c.timeOriginUs+11000000});
    const a=draftOf(c,'A'),outA=turnPayloads(c).find(e=>e.id==='A');
    assert.equal(outA.end,ending==='cancelled'?S:Math.min(F,S),'only a nonempty successor ownership range caps A');
    assert.deepEqual(a.missingPcm,ending==='cancelled'
      ? (S<960?[{first:outA.pcm.length,end:outA.pcm.length,undeliveredSamples:960-S}]:[])
      : [{first:outA.pcm.length,end:outA.pcm.length,unknown:true}],
      'an empty cancelled range preserves A\'s exact tail; a live successor keeps the unresolved boundary');
    assert.deepEqual(outA.pcm,streamRef(pcm,rate).slice(0,outA.end));
    if(ending!=='cancelled'){
      for(let i=6;i<8;i++)await feedPacket(c,relay,rate,pcm.subarray(i*size,(i+1)*size),i*10000);
      c.send({type:'release',id:'B',atUs:c.timeOriginUs+80000,frameMapping:mapping(relay,'releaseB',1280)});
    }
    if(ending==='draft')await pushRange(c,relay,rate,pcm,8,40);
    if(ending==='publication'){
      c.send({type:'input-barrier',atUs:c.timeOriginUs+500000});
      for(let i=8;i<40;i++)await feedPacket(c,relay,rate,pcm.subarray(i*size,(i+1)*size),i*10000);
      await relay.render(zeros(128),zeros(128));
    }else{
      c.send({type:'source-cutoff',source:1,hardRelayCutoff:true,frameMapping:mapping(relay,'cutoff',1280)});await relay.close();
    }
    const outB=turnPayloads(c).find(e=>e.id==='B');
    if(ending==='cancelled')assert.equal(outB,undefined,'cancelled audio reaches no turn');
    else{
      assert.equal(outB?.type,ending);assert.equal(outB.first,F,'B starts at its press estimate once rendered');
      assert.ok(outA.end<=outB.first,'A and B PCM never overlap');
      assert.deepEqual(outB.pcm,streamRef(pcm,rate).slice(outB.first,outB.end));
    }
    t.diagnostic(JSON.stringify({rate,ending,F,S,A:[outA.first,outA.end],missingA:a.missingPcm,B:outB&&[outB.type,outB.first,outB.end]}));
  });
}
