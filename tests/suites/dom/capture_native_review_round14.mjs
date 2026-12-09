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
      rawError:async error => { raw.error(error); await settle(); await settle(); await settle(); },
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

// ---------------------------------------------------------------- round 13 review probes
const streamRef=(pcm,rate)=>{if(rate===16000)return Array.from(floatToPcm16(pcm));const r=new PcmResampler(rate);return [...r.push(floatToPcm16(pcm)),...r.flush()];};
const ordinalEnd=(reads,atUs)=>reads.filter(x=>x.atUs<=atUs).at(-1)?.end??0;
const exactSum=e=>(e?.missingPcm??[]).reduce((n,g)=>n+(g.undeliveredSamples??0),0);
const tailClaim=e=>(e?.missingPcm??[]).filter(g=>g.undeliveredSamples!==undefined&&g.first===g.end&&g.first===(e.end-e.first)).reduce((n,g)=>n+g.undeliveredSamples,0);


const mismatches=(pcm,ref,first)=>{let n=0,at=null;for(let k=0;k<pcm.length;k++)if(pcm[k]!==ref[first+k]){n++;at??=first+k;}return {n,at};};

// V1b: as V1 with full render, the late packet at index k, so the relay's produced count meets a
// 128-frame render boundary (16 kHz: k a multiple of 4) and every settled sample is already delivered.
for(const rate of [16000,15999,16001,22050,44100,48000])for(const k of [44,45,46,47,48])for(const gapMs of [40,200])
for(const settleKind of ['catchup','sustained'])for(const ending of ['interrupt','cut','release','fault']){
  test(`V1b ${rate} Hz late packet ${k} +${gapMs} ms, ${ending}, then ${settleKind}`,async t=>{
    const r=laggedRelayWith(t,rate,{}),{c,relay}=r,size=Math.floor(rate/100),pcm=rawSignal(90*size),shift=gapMs*1000;
    const label=i=>Math.round(i*size*1e6/rate);
    const push=async(i,sh=0,play=true)=>{await relay.push(rate,pcm.subarray(i*size,(i+1)*size),label(i)+sh);await c.advance(10);if(play)await r.playTo(relay.written.length);};
    const hold=ending==='release';
    if(hold){armAt(c,relay,'R',0,0,0);grant(c,'R');}
    for(let i=0;i<20;i++)await push(i);
    if(!hold){c.send({type:'arm',id:'R',mode:'auto',owner:'o',session:'s',pressUs:c.timeOriginUs+200000,deliveredUs:c.timeOriginUs+200000,pressSample:r.renderedCount()});grant(c,'R');}
    for(let i=20;i<k;i++)await push(i);
    await push(k,shift,false);
    const reads=r.tail().reads.map(x=>({...x})),last=reads.at(-1),atUs=last.atUs,pending=r.tail().packets.has(last.ordinal);
    const produced=r.tail().produced,rendered=r.renderedCount();
    if(ending==='interrupt')c.send({type:'interrupt',atUs});
    else if(ending==='cut')c.send({type:'draft',id:'R',atUs,frameMapping:mapping(relay,'cut',last.end)});
    else if(ending==='release')c.send({type:'release',id:'R',atUs,frameMapping:mapping(relay,'release',last.end)});
    else c.send({type:'fault',source:1,atUs,reason:'readable_error',frameMapping:mapping(relay,'fault',last.end)});
    const owned=ending==='release'?r.tail().reads.at(-1).end:last.end;
    if(!finalOf(c,'R'))c.send({type:'deadline',id:'R',atUs:c.timeOriginUs+20000000});
    const fin=finalOf(c,'R'),out=turnPayloads(c).find(e=>e.id==='R');
    for(let i=k+1;i<k+11;i++)await push(i,settleKind==='catchup'?0:shift,false);
    await relay.eof();await c.advance(2000);
    const emitted=rawOutput(relay);
    const w=out?walk(fin,out.pcm,emitted,out.first):null,vsRelay=out?mismatches(out.pcm,emitted,out.first):null;
    t.diagnostic(JSON.stringify({rate,k,gapMs,settleKind,ending,pending,produced,rendered,readEnd:last.end,owned,fin:summary(fin),covered:w,vsRelay,emitted:emitted.length}));
    assert.ok(pending,'the late read is staged at the end');
    assert.equal(fin?.type,'draft',`final is ${fin?.type} ${fin?.reason}`);assert.ok(fin.reason,'non-null reason');
    if(ending==='fault')assert.equal(fin.reason,'readable_error','explicit fault is sticky');
    assert.ok(out,'draft PCM present');
    assert.equal(vsRelay.n,0,`${vsRelay.n} kept samples from ${vsRelay.at} differ from the relay's output`);
    assert.ok(!unknowns(fin).length||!exactSum(fin),'no exact count beside an unknown marker');
    if(!unknowns(fin).length)assert.equal(w.end,owned,`no unknown marker, and PCM plus exact omissions end ${owned-w.end} short of the owned read end ${owned}`);
  });
}

// V1c: V1b's shape over more input rates and every late-packet index from 41 to 48.
for(const rate of [8000,11025,16000,22050,24000,32000,44100,48000,96000])for(const k of [41,42,43,44,45,46,47,48])for(const ending of ['interrupt','release']){
  test(`V1c ${rate} Hz late packet ${k} +40 ms, ${ending}`,async t=>{
    const r=laggedRelayWith(t,rate,{}),{c,relay}=r,size=Math.floor(rate/100),pcm=rawSignal(90*size),shift=40000;
    const label=i=>Math.round(i*size*1e6/rate);
    const push=async(i,sh=0,play=true)=>{await relay.push(rate,pcm.subarray(i*size,(i+1)*size),label(i)+sh);await c.advance(10);if(play)await r.playTo(relay.written.length);};
    const hold=ending==='release';
    if(hold){armAt(c,relay,'R',0,0,0);grant(c,'R');}
    for(let i=0;i<20;i++)await push(i);
    if(!hold){c.send({type:'arm',id:'R',mode:'auto',owner:'o',session:'s',pressUs:c.timeOriginUs+200000,deliveredUs:c.timeOriginUs+200000,pressSample:r.renderedCount()});grant(c,'R');}
    for(let i=20;i<k;i++)await push(i);
    await push(k,shift,false);
    const last=r.tail().reads.at(-1),atUs=last.atUs,pending=r.tail().packets.has(last.ordinal),produced=r.tail().produced,rendered=r.renderedCount();
    if(ending==='interrupt')c.send({type:'interrupt',atUs});
    else c.send({type:'release',id:'R',atUs,frameMapping:mapping(relay,'release',last.end)});
    const owned=ending==='release'?r.tail().reads.at(-1).end:last.end;
    if(!finalOf(c,'R'))c.send({type:'deadline',id:'R',atUs:c.timeOriginUs+20000000});
    const fin=finalOf(c,'R'),out=turnPayloads(c).find(e=>e.id==='R');
    for(let i=k+1;i<k+11;i++)await push(i,0,false);
    await relay.eof();await c.advance(2000);
    const emitted=rawOutput(relay),w=out?walk(fin,out.pcm,emitted,out.first):null,vsRelay=out?mismatches(out.pcm,emitted,out.first):null;
    t.diagnostic(JSON.stringify({rate,k,ending,pending,produced,rendered,owned,fin:summary(fin),covered:w,vsRelay}));
    assert.ok(pending);assert.equal(fin?.type,'draft');assert.ok(out);
    assert.equal(vsRelay.n,0,'kept PCM is the relay output');
    if(!unknowns(fin).length)assert.equal(w.end,owned,`no unknown marker, and PCM plus exact omissions end ${owned-w.end} short of ${owned}`);
  });
}

// V1h: V1b with real timing. After the late packet the raw reads stall; the take ends (release or
// interrupt at the late read) and a core timer drafts it while the packet is still staged.
for(const rate of [16000,48000])for(const k of [44,45,48])for(const gapMs of [40,200])for(const ending of ['release','interrupt']){
  test(`V1h ${rate} Hz late packet ${k} +${gapMs} ms, ${ending}, reads stall`,async t=>{
    const r=laggedRelayWith(t,rate,{}),{c,relay}=r,size=rate/100,pcm=rawSignal(90*size);
    const push=async(i,sh=0,play=true)=>{await relay.push(rate,pcm.subarray(i*size,(i+1)*size),i*10000+sh);await c.advance(10);if(play)await r.playTo(relay.written.length);};
    const hold=ending==='release';
    if(hold){armAt(c,relay,'R',0,0,0);grant(c,'R');}
    for(let i=0;i<20;i++)await push(i);
    if(!hold){c.send({type:'arm',id:'R',mode:'auto',owner:'o',session:'s',pressUs:c.timeOriginUs+200000,deliveredUs:c.timeOriginUs+200000,pressSample:r.renderedCount()});grant(c,'R');}
    for(let i=20;i<k;i++)await push(i);
    await push(k,gapMs*1000,false);
    const last=r.tail().reads.at(-1),atUs=last.atUs;
    if(hold)c.send({type:'release',id:'R',atUs,frameMapping:mapping(relay,'release',last.end)});
    else c.send({type:'interrupt',atUs});
    for(let s=0;s<120&&!finalOf(c,'R');s++)await c.advance(100);
    const fin=finalOf(c,'R'),out=turnPayloads(c).find(e=>e.id==='R'),staged=r.tail().packets.size;
    for(let i=k+1;i<k+8;i++)await push(i,0,false);
    await relay.eof();await c.advance(2000);
    const emitted=rawOutput(relay),w=out?walk(fin,out.pcm,emitted,out.first):null,vsRelay=out?mismatches(out.pcm,emitted,out.first):null;
    t.diagnostic(JSON.stringify({rate,k,gapMs,ending,stagedAfterDraft:staged,readEnd:last.end,fin:summary(fin),covered:w,vsRelay}));
    assert.equal(fin?.type,'draft');assert.ok(fin.reason);assert.ok(out);
    assert.equal(vsRelay.n,0,'kept PCM is the relay output');
    if(!unknowns(fin).length)assert.equal(w.end,last.end,`no unknown marker, and PCM plus exact omissions end ${last.end-w.end} short of ${last.end}`);
  });
}
// V2b (F13-1 x F13-2): hold A released at 960 drafts first with its exact tail; a hands-free B is pressed
// `gap` after A's end; B is cut while a late label (+40 ms) on packet k is staged, with every settled
// block delivered. B opens at A's real end; its kept PCM is the relay's; no silent loss.
for(const rate of [16000,44100,48000])for(const gap of [0,100])for(const k of [8,9,10,11,12])for(const ending of ['interrupt','cut','fault']){
  test(`V2b ${rate} Hz B pressed ${gap} after A, late label on packet ${k}, B ${ending}`,async t=>{
    const r=laggedRelayWith(t,rate,{}),{c,relay}=r,size=rate/100,pcm=rawSignal(40*size);
    const push=async(i,sh=0,play=true)=>{await relay.push(rate,pcm.subarray(i*size,(i+1)*size),i*10000+sh);await c.advance(10);if(play)await r.playTo(relay.written.length);};
    armAt(c,relay,'A',0,0,0);grant(c,'A');
    for(let i=0;i<6;i++)await push(i,0,i<4);
    c.send({type:'release',id:'A',atUs:c.timeOriginUs+60000,frameMapping:mapping(relay,'releaseA',960)});
    c.send({type:'deadline',id:'A',atUs:c.timeOriginUs+11000000});
    const a=draftOf(c,'A'),outA=turnPayloads(c).find(e=>e.id==='A');
    c.send({type:'arm',id:'B',mode:'auto',owner:'o',session:'s',pressUs:c.timeOriginUs+60000,deliveredUs:c.timeOriginUs+60000,pressSample:960+gap});grant(c,'B');
    for(let i=6;i<k;i++)await push(i);
    await push(k,40000,false);
    const last=r.tail().reads.at(-1),atUs=last.atUs,pending=r.tail().packets.has(last.ordinal),produced=r.tail().produced,rendered=r.renderedCount();
    if(ending==='interrupt')c.send({type:'interrupt',atUs});
    else if(ending==='cut')c.send({type:'draft',id:'B',atUs,frameMapping:mapping(relay,'cutB',last.end)});
    else c.send({type:'fault',source:1,atUs,reason:'readable_error',frameMapping:mapping(relay,'fault',last.end)});
    if(!finalOf(c,'B'))c.send({type:'deadline',id:'B',atUs:c.timeOriginUs+20000000});
    const b=finalOf(c,'B'),outB=turnPayloads(c).find(e=>e.id==='B');
    for(let i=k+1;i<k+8;i++)await push(i,0,false);
    await relay.eof();await c.advance(2000);
    const emitted=rawOutput(relay),all=streamRef(pcm,rate),wA=walk(a,outA.pcm,all,outA.first);
    const wB=outB?walk(b,outB.pcm,emitted,outB.first):null,vsRelay=outB?mismatches(outB.pcm,emitted,outB.first):null;
    t.diagnostic(JSON.stringify({rate,gap,k,ending,pending,produced,rendered,readEnd:last.end,A:[outA.first,outA.end],missingA:a.missingPcm,coveredA:wA,B:summary(b),coveredB:wB,vsRelay}));
    assert.ok(pending);
    assert.equal(b?.type,'draft');assert.ok(b.reason);
    if(ending==='fault')assert.equal(b.reason,'readable_error');
    assert.ok(outB,'B draft present');
    assert.equal(vsRelay.n,0,'B kept PCM is the relay output');
    assert.ok(wA.end<=outB.first,'no sample claimed by A and held by B');
    assert.equal(outB.first,wA.end,'B opens at A\'s real end');
    if(!unknowns(b).length)assert.equal(wB.end,last.end,`B: no unknown marker, and PCM plus exact omissions end ${last.end-wB.end} short of ${last.end}`);
  });
}

// V3 (F13-1 claim vs staged packets): A's draft claim reaches A's real end. The next read finds no row
// and trims staged packets that end at or before the claim (trimNativeTail). A packet labelled 21-22 ms
// late is staged but not located, so it is still waiting for the sinc when A drafts. B (hands-free,
// pressed at A's end) is then cut while later packets of the same shifted run are staged.
for(const rate of [16000,22050,44100,48000,96000])for(const shift of [21,22])for(const after of [1,2])for(const ending of ['cut','interrupt','fault']){
  test(`V3 ${rate} Hz staged +${shift} ms at A's end, ${after} more staged, B ${ending}`,async t=>{
    const r=laggedRelayWith(t,rate,{}),{c,relay}=r,size=rate/100,pcm=rawSignal(40*size);
    const push=async(i,sh=0,play=true)=>{await relay.push(rate,pcm.subarray(i*size,(i+1)*size),i*10000+sh);await c.advance(10);if(play)await r.playTo(relay.written.length);};
    armAt(c,relay,'A',0,0,0);grant(c,'A');
    for(let i=0;i<5;i++)await push(i,0,i<4);
    await push(5,shift*1000,false);
    const stagedAtA=[...r.tail().packets.keys()];
    c.send({type:'release',id:'A',atUs:c.timeOriginUs+60000,frameMapping:mapping(relay,'releaseA',960)});
    c.send({type:'deadline',id:'A',atUs:c.timeOriginUs+11000000});
    const a=draftOf(c,'A'),outA=turnPayloads(c).find(e=>e.id==='A');
    await push(6,shift*1000,false);
    const stagedAfterTrim=[...r.tail().packets.keys()];
    c.send({type:'arm',id:'B',mode:'auto',owner:'o',session:'s',pressUs:c.timeOriginUs+60000,deliveredUs:c.timeOriginUs+60000,pressSample:960});grant(c,'B');
    for(let i=7;i<6+after;i++)await push(i,shift*1000,false);
    const last=r.tail().reads.at(-1),atUs=last.atUs,stagedAtB=[...r.tail().packets.keys()];
    if(ending==='interrupt')c.send({type:'interrupt',atUs});
    else if(ending==='cut')c.send({type:'draft',id:'B',atUs,frameMapping:mapping(relay,'cutB',last.end)});
    else c.send({type:'fault',source:1,atUs,reason:'readable_error',frameMapping:mapping(relay,'fault',last.end)});
    if(!finalOf(c,'B'))c.send({type:'deadline',id:'B',atUs:c.timeOriginUs+20000000});
    const b=finalOf(c,'B'),outB=turnPayloads(c).find(e=>e.id==='B');
    for(let i=6+after;i<14+after;i++)await push(i,0,false);
    await relay.eof();await c.advance(2000);
    const emitted=rawOutput(relay),all=streamRef(pcm,rate),wA=walk(a,outA.pcm,all,outA.first);
    const wB=outB?walk(b,outB.pcm,emitted,outB.first):null,vsRelay=outB?mismatches(outB.pcm,emitted,outB.first):null;
    t.diagnostic(JSON.stringify({rate,shift,after,ending,stagedAtA,stagedAfterTrim,stagedAtB,readEnd:last.end,A:[outA.first,outA.end],missingA:a.missingPcm,coveredA:wA,B:summary(b),coveredB:wB,vsRelay}));
    assert.equal(b?.type,'draft',`B ends as ${b?.type} ${b?.reason}`);assert.ok(b.reason);
    assert.ok(outB,'B keeps PCM');
    assert.equal(vsRelay.n,0,`${vsRelay.n} of B's kept samples from ${vsRelay.at} differ from the relay's output`);
    assert.ok(wA.end<=outB.first,'no sample claimed by A and held by B');
    if(!unknowns(b).length)assert.equal(wB.end,last.end,`B: no unknown marker, and PCM plus exact omissions end ${last.end-wB.end} short of ${last.end}`);
  });
}

// V3h: V3 with real timing. Raw reads stall for 11 s after the staged packet, so a core timer (idle drain or stop
// deadline) drafts A with the packet still staged. Reads resume on the same shifted run; the next read
// trims; a hands-free B arms; the relay is then hard-cut, and B drafts at its own deadline 11 s later.
for(const rate of [16000,44100,48000,96000])for(const shift of [21,22])for(const after of [1,2]){
  test(`V3h ${rate} Hz staged +${shift} ms at A's end, 11 s stall, ${after} more staged, hard cutoff`,async t=>{
    const r=laggedRelayWith(t,rate,{}),{c,relay}=r,size=rate/100,pcm=rawSignal(40*size);
    const push=async(i,sh=0,play=true)=>{await relay.push(rate,pcm.subarray(i*size,(i+1)*size),i*10000+sh);await c.advance(10);if(play)await r.playTo(relay.written.length);};
    armAt(c,relay,'A',0,0,0);grant(c,'A');
    for(let i=0;i<5;i++)await push(i,0,i<4);
    await push(5,shift*1000,false);
    c.send({type:'release',id:'A',atUs:c.timeOriginUs+60000,frameMapping:mapping(relay,'releaseA',960)});
    for(let s=0;s<12&&!finalOf(c,'A');s++)await c.advance(1000);
    const a=finalOf(c,'A'),outA=turnPayloads(c).find(e=>e.id==='A'),stagedAtA=[...r.tail().packets.keys()];
    await push(6,shift*1000,false);
    const stagedAfterTrim=[...r.tail().packets.keys()];
    c.send({type:'arm',id:'B',mode:'auto',owner:'o',session:'s',pressUs:c.timeOriginUs+12000000,deliveredUs:c.timeOriginUs+12000000,pressSample:960});grant(c,'B');
    for(let i=7;i<6+after;i++)await push(i,shift*1000,false);
    const last=r.tail().reads.at(-1);
    c.send({type:'source-cutoff',source:1,hardRelayCutoff:true,frameMapping:mapping(relay,'cutoff',r.renderedCount())});try{await relay.close();}catch{}
    for(let s=0;s<13&&!finalOf(c,'B');s++)await c.advance(1000);
    if(!finalOf(c,'B'))c.send({type:'deadline',id:'B',atUs:c.timeOriginUs+40000000});
    const b=finalOf(c,'B'),outB=turnPayloads(c).find(e=>e.id==='B');
    const all=streamRef(pcm,rate),wA=outA?walk(a,outA.pcm,all,outA.first):null;
    const captured=streamRef(pcm.subarray(0,(6+after)*size),rate),wB=outB?walk(b,outB.pcm,captured,outB.first):null;
    t.diagnostic(JSON.stringify({rate,shift,after,stagedAtA,stagedAfterTrim,readEnd:last?.end,A:a&&{type:a.type,reason:a.reason,first:a.first,end:a.end,missing:a.missingPcm},coveredA:wA,B:summary(b),coveredB:wB}));
    assert.equal(a?.type,'draft','A drafts at a core timer while reads stall');
    assert.equal(b?.type,'draft',`B ends as ${b?.type} ${b?.reason}`);assert.ok(outB,'B keeps PCM');
    assert.equal(wB.firstMismatch,null,`B keeps a sample at ${wB.firstMismatch} that is not the conversion of the captured input`);
  });
}
