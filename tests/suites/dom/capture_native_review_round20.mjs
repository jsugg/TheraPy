import assert from 'node:assert/strict';
import {test} from 'node:test';
import {readFile} from 'node:fs/promises';
import vm from 'node:vm';
import {TurnLedger} from '../../../src/therapy/server/static/capture-v62/turn-ledger.js';
import {createCaptureCore} from '../../../src/therapy/server/static/capture-v62/capture-core.js';
import {CAPTURE_RATE, PcmResampler, floatToPcm16} from '../../../src/therapy/server/static/capture-v61/mic-capture-pcm.js';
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

// ===== Round 18 attack probes on the F17-1 branch of nativeTailForTurn =====
// Every test prints one JSON diagnostic with the full outcome of every take (type, reason,
// continuity, first/end, missingPcm, payload length and hash) so head and base can be compared.
// R18_RATES / R18_GROUPS env vars shard the file.
const R18_RATES=[8000,11025,15999,16001,22050,24000,32000,44100,48000,96000];
const R18_ONLY=process.env.R18_RATES?process.env.R18_RATES.split(',').map(Number):null;
const R18_GROUPS=process.env.R18_GROUPS?process.env.R18_GROUPS.split(','):null;
const r18rates=list=>R18_ONLY?list.filter(r=>R18_ONLY.includes(r)):list;
const r18on=g=>!R18_GROUPS||R18_GROUPS.includes(g);
const fnv=p=>{let h=2166136261>>>0;for(const v of p){h^=v&0xffff;h=Math.imul(h,16777619)>>>0;}return h.toString(16);};
const full18=e=>e&&{type:e.type,reason:e.reason??null,disposition:e.disposition??null,continuity:e.continuity??null,first:e.first??null,end:e.end??null,missingPcm:e.missingPcm??null};
const outs18=(c,id)=>turnPayloads(c).filter(e=>e.id===id).map(e=>({type:e.type,first:e.first,len:e.pcm.length,h:fnv(e.pcm)}));
const exact18=e=>(e?.missingPcm??[]).reduce((n,g)=>n+(g.undeliveredSamples??0),0);
const unk18=e=>(e?.missingPcm??[]).filter(g=>g.unknown===true).length;
const TWO_UNKNOWN=[{first:0,end:0,unknown:true},{first:0,end:0,unknown:true}];
function align18(rate,consumed,size,minX=0){
  const r=new PcmResampler(rate);
  for(let x=minX;x<=minX+6*size;x++){r.consumed=consumed;const out=r.supportedOutputCount(x);if(out%640===0)return {x,D:out};}
  return null;
}
function relay18(t,rate,extra={}){
  let ledger;
  const state=TurnLedger.prototype.nativeRelayTailState;
  t.mock.method(TurnLedger.prototype,'nativeRelayTailState',function(id){ledger=this;return state.call(this,id);});
  const r=laggedRelayWith(t,rate,extra),{c,relay}=r,size=Math.floor(rate/100),pcm=rawSignal(160*size);
  let consumed=0;
  const reads=[];
  const push=async(n,play=true,adv=10)=>{
    await relay.push(rate,pcm.subarray(consumed,consumed+n),Math.round(consumed*1e6/rate));consumed+=n;
    const last=r.tail()?.reads?.at(-1);if(last&&reads.at(-1)?.atUs!==last.atUs)reads.push({end:last.end,atUs:last.atUs});
    await c.advance(adv);if(play)await r.playTo(relay.written.length);
  };
  return {...r,size,pcm,push,reads,get consumed(){return consumed;},tailState:()=>ledger?.nativeRelayTailState(1)};
}
const endTake=(c,relay,id,ending,atUs,frame)=>{
  if(ending==='release')c.send({type:'release',id,atUs,frameMapping:mapping(relay,'release'+id,frame)});
  else if(ending==='interrupt')c.send({type:'interrupt',atUs});
  else if(ending==='cut')c.send({type:'draft',id,atUs,frameMapping:mapping(relay,'cut'+id,frame)});
  else c.send({type:'fault',source:1,atUs,reason:'readable_error',frameMapping:mapping(relay,'fault'+id,frame)});
};
const settleTake=async(c,id,trigger,deadlineUs)=>{
  if(trigger==='timer')for(let s=0;s<130&&!finalOf(c,id);s++)await c.advance(100);
  const byDeadline=!finalOf(c,id);
  if(byDeadline)c.send({type:'deadline',id,atUs:c.timeOriginUs+deadlineUs});
  return byDeadline;
};
const drain18=async(R,n=10)=>{for(let i=0;i<n;i++)await R.push(R.size,false);await R.relay.eof();await R.c.advance(2000);};
const reasonsOk=c=>{for(const e of c.effects.filter(e=>e.type==='draft'))assert.ok(e.reason,`draft ${e.id} has a reason`);};
const pcmOk=(c,ref)=>{for(const e of turnPayloads(c))assert.equal(mismatches(e.pcm,ref,e.first).n,0,`${e.id} PCM is the relay's`);};
const faultsOk=(c,ids)=>{for(const id of ids){const f=finalOf(c,id);if(f?.type==='draft'&&f.faulted)assert.equal(f.reason,'readable_error');}};



// ===== Round 20 probes: recovered parts and the press-read floor =====
// Every test prints one JSON diagnostic with the zero state of every recovered part (by relay index),
// A's press read end and raw end, the erase effects and every take's outcome, so head and base can be
// compared sample by sample. P20_RATES / P20_GROUPS shard the file.
const P20_RATES=[8000,11025,15999,16000,16001,22050,24000,32000,44100,48000,96000];
const P20_ONLY=process.env.P20_RATES?process.env.P20_RATES.split(',').map(Number):null;
const P20_GROUPS=process.env.P20_GROUPS?process.env.P20_GROUPS.split(','):null;
const p20rates=l=>P20_ONLY?l.filter(r=>P20_ONLY.includes(r)):l;
const p20on=g=>!P20_GROUPS||P20_GROUPS.includes(g);
const P20_LAGS=process.env.P20_LAGS?process.env.P20_LAGS.split(',').map(Number):[0,2];
const fnv20=p=>{let h=2166136261>>>0;for(const v of p){h^=v&0xffff;h=Math.imul(h,16777619)>>>0;}return h.toString(16);};
const tag20=v=>Math.round(v*MOD)-1;
const full20=e=>e&&{type:e.type,reason:e.reason??null,continuity:e.continuity??null,first:e.first??null,end:e.end??null,missingPcm:e.missingPcm??null};
const ranges20=list=>{const out=[];for(const i of list){const l=out.at(-1);if(l&&l[1]===i)l[1]++;else out.push([i,i+1]);}return out;};
// Stored relay intervals of an outcome: PCM spans between exact holes.
function stored20(e,len){
  const out=[];let raw=e.first,stored=0;
  for(const h of e.missingPcm??[]){if(h.first>stored)out.push([raw,raw+h.first-stored]);raw+=h.first-stored;stored=h.first;raw+=h.undeliveredSamples??0;}
  if(len>stored)out.push([raw,raw+len-stored]);
  return out;
}
const inter20=(a,lo,hi)=>a.reduce((n,[x,y])=>n+Math.max(0,Math.min(y,hi)-Math.max(x,lo)),0);
// Payload provenance by content: payload samples covered by an n-sample window equal to the relay's own
// output at [lo,hi) (A's post-press reads), and zero runs of 8 or more samples (the relay signal has none,
// so a run is a zeroed sample stored as audio).
const hashWin20=(a,k,n)=>{let h=2166136261>>>0;for(let i=0;i<n;i++){h^=a[k+i]&0xffff;h=Math.imul(h,16777619)>>>0;}return h;};
function prov20(pcm,ref,lo,hi){
  const n=Math.min(16,hi-lo);let hits=null;
  if(n>=4){const m=new Map();for(let r=lo;r+n<=hi;r++)m.set(hashWin20(ref,r,n),r);
    const cov=new Uint8Array(pcm.length);
    for(let k=0;k+n<=pcm.length;k++){const r=m.get(hashWin20(pcm,k,n));
      if(r!==undefined){let same=true;for(let i=0;i<n&&same;i++)same=pcm[k+i]===ref[r+i];if(same)cov.fill(1,k,k+n);}}
    hits=cov.reduce((x,v)=>x+v,0);}
  let zeroRuns=0,run=0;for(const v of pcm){if(v===0){run++;if(run===8)zeroRuns++;}else run=0;}
  return {hits,zeroRuns};
}
function outs20(c,ref,lo,hi){
  return turnPayloads(c).map(e=>{const pv=prov20(e.pcm,ref,lo,hi);
    return {id:e.id,type:e.type,first:e.first,end:e.end,len:e.pcm.length,h:fnv20(e.pcm),aPost:pv.hits,zeroRuns:pv.zeroRuns};});
}
function clean20(t){globalThis.__p20erase=[];globalThis.__p20cancel=[];t.after(()=>{delete globalThis.__p20erase;delete globalThis.__p20cancel;});}
function rig20(t,rate){
  let ledger,tail;const parts=[];
  const accept=TurnLedger.prototype.accept,set=TurnLedger.prototype.setNativeRelayTail;
  t.mock.method(TurnLedger.prototype,'accept',function(event){
    ledger=this;
    if(event?.type==='read'&&event.recoveredPcm?.length){
      const base=this.sourceSampleCount(event.source);
      for(const p of event.recoveredPcm)parts.push({at:base+p.at,first:p.first,pcm:p.pcm,orig:Int16Array.from(p.pcm)});
    }
    return accept.call(this,event);
  });
  t.mock.method(TurnLedger.prototype,'setNativeRelayTail',function(s,v){tail=v;return set.call(this,s,v);});
  const c=nativeRelay(t),relay=c.attach(1),size=Math.floor(rate/100),pcm=rawSignal(400*size);
  let consumed=0,next=0,frames=0,win=null;const reads=[],skipped=[];
  const range=k=>{const m=plane(relay.written[k],1);return [tag20(m[0]),tag20(m[m.length-1])+1];};
  const push=async()=>{
    await relay.push(rate,pcm.subarray(consumed,consumed+size),Math.round(consumed*1e6/rate));consumed+=size;
    const last=tail?.reads?.at(-1);if(last&&reads.at(-1)?.atUs!==last.atUs)reads.push({end:last.end,atUs:last.atUs});
    await c.advance(10);
  };
  const renderTo=async n=>{
    while(next<Math.min(n,relay.written.length)){
      const k=next++,[lo,hi]=range(k);
      if(win&&lo<win[1]&&hi>win[0]){skipped.push([lo,hi]);continue;}
      const ch=relay.written[k];await relay.render(plane(ch,0),plane(ch,1));frames+=ch.numberOfFrames;
    }
  };
  const step=async lag=>{await push();await renderTo(relay.written.length-lag);};
  const readEndBefore=us=>reads.filter(r=>r.atUs<us).at(-1)?.end??0;
  const readEndAt=us=>reads.filter(r=>r.atUs<=us).at(-1)?.end??0;
  const report=()=>parts.map(p=>{
    const z=[],nz=[];for(let k=0;k<p.pcm.length;k++){if(p.orig[k]!==0&&p.pcm[k]===0)z.push(p.first+k);else if(p.pcm[k]!==0)nz.push(p.first+k);}
    return {at:p.at,first:p.first,len:p.pcm.length,zeroed:ranges20(z),kept:ranges20(nz)};
  });
  return {c,relay,size,step,push,renderTo,reads,skipped,report,readEndBefore,readEndAt,
    setWindow:w=>{win=w;},get frames(){return frames;},get parts(){return parts;},tail:()=>tail};
}
const pend20=(relay,id)=>({epoch:'f',sourceEpoch:relay.sourceEpoch,markId:id,lowerKnown:true,mappingValid:false,mappingPending:true});
const complete20=(c,relay,id,frame)=>c.send({type:'frame-mapping',markId:id,frameMapping:{...mapping(relay,id,frame)}});


import {normalizePcm} from '../../../src/therapy/server/static/capture-v62/capture-pcm.js';
import {FrameStampProof} from '../../../src/therapy/server/static/capture-v62/render-batcher.js';

// ===== Round 20 LR: a cancel that reaches the ledger before its own reads =====
// A is held from the start and released at T (frame D, all delivered). B is pressed at T+1 (frame D or
// D+16) and its cancel, stamped T+k*10ms+5ms, reaches the ledger BEFORE the k reads B captured during its
// hold (read stamps T+10ms..). Then the renderer stays stalled (tail path) or renders (frame path); A settles
// by deadline. B's true raw range is every read stamped at or after B's press and at or before the cancel.
for(const rate of p20rates([8000,11025,16000,22050,44100,48000,96000]))for(const k of [1,2,3])for(const bFrame of ['D','D+16'])for(const path of ['stall'])for(const aEnd of ['release','interrupt'])for(const cancelAt of ['waiting','retired'])if(cancelAt==='waiting'||bFrame==='D')if(p20on('LR')){
  test(`LR ${rate} Hz B holds ${k} late read(s), press ${bFrame}, ${path}, A ${aEnd}${cancelAt==='retired'?', cancel at D':''}`,async t=>{
    clean20(t);
    const R=rig20(t,rate),{c,relay}=R;
    armAt(c,relay,'A',0,0,0);grant(c,'A');
    for(let i=0;i<24;i++)await R.step(0);
    const D=R.frames,T=R.reads.at(-1).atUs;
    if(aEnd==='release')c.send({type:'release',id:'A',atUs:T+1,frameMapping:mapping(relay,'releaseA',D)});
    const bPressUs=T+2,bf=bFrame==='D'?D:D+16;
    c.send({type:'arm',id:'B',mode:'hold',owner:'o',session:'s',pressUs:bPressUs,deliveredUs:bPressUs,frameMapping:mapping(relay,'armB',bf)});grant(c,'B');
    const cancelUs=T+k*10000+5000;
    c.send({type:'cancel',id:'B',atUs:cancelUs,frameMapping:mapping(relay,'cancelB',cancelAt==='retired'?D:bf+192)});
    for(let i=0;i<k;i++)await R.push();
    const bReads=R.reads.filter(r=>r.atUs>=bPressUs&&r.atUs<=cancelUs);
    const bFirst=R.readEndBefore(bPressUs),bEnd=R.readEndAt(cancelUs);
    if(path==='render')await R.renderTo(relay.written.length);
    c.send({type:'deadline',id:'A',atUs:c.timeOriginUs+80000000});
    const a=finalOf(c,'A');
    let closed=false;for(let i=0;i<3;i++){try{await R.step(0);}catch(e){if(e?.code!=='ERR_INVALID_STATE')throw e;closed=true;break;}}
    if(!closed)await relay.eof();await c.advance(2000);
    const ref=rawOutput(relay).map(v=>v|0);
    const outs=outs20(c,ref,bFirst,bEnd);
    t.diagnostic(JSON.stringify({key:'LR',aEnd,rate,k,bFrame,path,D,T,bPressUs,cancelUs,bReads:bReads.length,bRange:[bFirst,bEnd],
      A:full20(a),B:full20(finalOf(c,'B')),outs,icancel:globalThis.__p20cancel,ierase:globalThis.__p20erase}));
    if(aEnd==='interrupt'){
      assert.ok(c.effects.some(e=>e.type==='refused'&&e.id==='B'),'the overlapping B was never armed');
      assert.equal(finalOf(c,'B'),undefined);
      assert.ok(outs.some(o=>o.id==='A'&&o.aPost>0),'A keeps its own reads after the refused overlapping arm');
    }else{
      assert.equal(finalOf(c,'B')?.type,'discarded');
      for(const o of outs)assert.ok(!o.aPost,`${o.id} stores ${o.aPost} samples B read during its hold`);
    }
  });
}

// ===== Round 20 ER: the reachable (e)(2) shape =====
// The renderer stalls at D. Read s1 is written (c1). B is pressed 1 µs later at frame D+len(c1), holds
// reads s2 and s3 (c2, c3) and is released beyond the delivered end. A is pressed 2 µs after s3 at B's
// release frame +16 and cancelled 1 µs later (raw-empty), or after one more read (raw-non-empty), with a
// mapped cancel (waiting), a cancel mapped 128 frames later, or an unmapped cancel retired by deadline.
// Rendering resumes with ONE read holding c1 then c3, so c2 becomes a recovered part at B's first frame,
// which is exactly where B's pending range clamps A's erasure end while A's press is still past the
// delivered end (rawFirst still tagged). Recorded: the part's zero state, B's payload provenance.
for(const rate of p20rates(P20_RATES))for(const aRange of ['empty','nonempty'])for(const aEnd of ['valid','valid128','deadline','refused'])for(const settle of ['event','timer'])for(const bPress of (process.env.P20_BPRESS?process.env.P20_BPRESS.split(','):['after-s1','before-s1']))if(p20on('ER')){
  test(`ER ${rate} Hz B ${bPress}, A ${aRange} ${aEnd}, B settles by ${settle}`,async t=>{
    clean20(t);
    const R=rig20(t,rate),{c,relay}=R;
    for(let i=0;i<24;i++)await R.step(0);
    const D=R.frames;
    const w0=relay.written.length;
    const armB=(us,frame)=>{c.send({type:'arm',id:'B',mode:'hold',owner:'o',session:'s',pressUs:us,deliveredUs:us,frameMapping:mapping(relay,'armB',frame)});grant(c,'B');};
    const tS1=R.reads.at(-1).atUs+10000;let bPressUs=null;
    const len1Expected=relay.written.at(-1).numberOfFrames;
    if(bPress==='before-s1'){bPressUs=tS1-1;armB(bPressUs,D+len1Expected);}
    await R.push();const s1=R.reads.at(-1);assert.equal(s1.atUs,tS1);
    const c1=relay.written.slice(w0);assert.ok(c1.length>=1);
    const len1=c1.reduce((n,ch)=>n+ch.numberOfFrames,0);
    assert.equal(len1,len1Expected,'one chunk per read of the steady length');
    if(bPress==='after-s1'){bPressUs=s1.atUs+1;armB(bPressUs,D+len1);}
    const w1=relay.written.length;await R.push();const c2=relay.written.slice(w1);
    const w2=relay.written.length;await R.push();const s3=R.reads.at(-1);const c3=relay.written.slice(w2);
    const len2=c2.reduce((n,ch)=>n+ch.numberOfFrames,0),len3=c3.reduce((n,ch)=>n+ch.numberOfFrames,0);
    const bRelFrame=D+len1+len2+len3;
    c.send({type:'release',id:'B',atUs:s3.atUs+1,frameMapping:mapping(relay,'releaseB',bRelFrame)});
    const aPressUs=s3.atUs+2,aFrame=bRelFrame+16;
    c.send({type:'arm',id:'A',mode:'hold',owner:'o',session:'s',pressUs:aPressUs,deliveredUs:aPressUs,frameMapping:mapping(relay,'armA',aFrame)});
    if(aEnd==='refused')c.send({type:'promote',id:'A'});else grant(c,'A');
    if(aRange==='nonempty')await R.push();
    const w3=relay.written.length;
    const cancelUs=R.reads.at(-1).atUs>aPressUs?R.reads.at(-1).atUs+1:aPressUs+1;
    const pressReadEnd=R.readEndBefore(aPressUs),rawEnd=R.readEndAt(cancelUs);
    if(aEnd==='refused')c.send({type:'policy',id:'A',granted:false,atUs:cancelUs});
    else if(aEnd==='deadline')c.send({type:'cancel',id:'A',atUs:cancelUs});
    else c.send({type:'cancel',id:'A',atUs:cancelUs,frameMapping:mapping(relay,'cancelA',aEnd==='valid128'?aFrame+128:aFrame)});
    const cat=(list,k)=>{const parts=list.map(ch=>plane(ch,k));const out=new Float32Array(parts.reduce((n,p)=>n+p.length,0));let o=0;for(const p of parts){out.set(p,o);o+=p.length;}return out;};
    await relay.render(cat([...c1,...c3],0),cat([...c1,...c3],1));
    const gap=c2.length?[R.parts.find(p=>p.at===D+len1)??null]:[null];
    for(let k=w3;k<relay.written.length;k++){const ch=relay.written[k];await relay.render(plane(ch,0),plane(ch,1));}
    if(aEnd==='deadline'||aEnd==='refused')c.send({type:'erasure-deadline',source:1});
    let closed=false;const more=async()=>{if(closed)return c.advance(10);try{await R.step(0);}catch(e){if(e?.code!=='ERR_INVALID_STATE')throw e;closed=true;}};
    for(let i=0;i<4;i++)await more();
    if(!finalOf(c,'B'))await settleTake(c,'B',settle==='timer'?'timer':'event',80000000);
    for(let i=0;i<4;i++)await more();
    if(!closed)await relay.eof();await c.advance(2000);
    const ref=rawOutput(relay).map(v=>v|0);
    const c2first=c2.length?tag20(plane(c2[0],1)[0]):null,c2end=c2first===null?null:c2first+len2;
    const bReadStart=R.readEndBefore(bPressUs),bReadEnd=R.readEndAt(s3.atUs+1);
    const bOut=turnPayloads(c).filter(e=>e.id==='B');
    const prov=bOut.map(e=>({type:e.type,len:e.pcm.length,h:fnv20(e.pcm),c2Real:prov20(e.pcm,ref,c2first,c2end).hits,aPost:prov20(e.pcm,ref,pressReadEnd,rawEnd).hits,zeroRuns:prov20(e.pcm,ref,0,0).zeroRuns}));
    const diag={key:'ER',closed,bPress,rate,aRange,aEnd,settle,D,len1,len2,len3,c2:[c2first,c2end],bRead:[bReadStart,bReadEnd],pressReadEnd,rawEnd,aFrame,
      partFound:!!gap[0],parts:R.report(),erases:c.effects.filter(e=>e.type==='erase').map(e=>[e.first,e.end]),
      A:full20(finalOf(c,'A')),B:full20(finalOf(c,'B')),bOut:prov,icancel:globalThis.__p20cancel,ierase:globalThis.__p20erase};
    t.diagnostic(JSON.stringify(diag));
    assert.ok(!turnPayloads(c).some(e=>e.id==='A'),'A sends nothing');
    for(const p of diag.parts)for(const [x,y] of p.kept)assert.equal(Math.max(0,Math.min(y,rawEnd)-Math.max(x,pressReadEnd)),0,`part at ${p.at} keeps A's post-press samples`);
    for(const o of prov)assert.ok(!o.aPost,'B stores A\'s post-press samples');
    for(const o of prov)assert.equal(o.zeroRuns,0,'B stores zeroed samples as audio');
  });
}

const q8controls=new Map();

// ===== Round 20 Q8c: Q8b with a no-C control and B's press 1 µs before, at, or 1 µs after the last read =====
// B is pressed D+128 into the stall and ends D+200; C (none, waiting, retired) is pressed D+256 at
// last+2 µs and cancelled at last+3 µs. Recorded: B's and C's outcomes and B's raw window.
for(const rate of r18rates(R18_RATES))for(const cancelC of ['none','waiting','retired'])for(const bOff of [-1,0,1])for(const ending of ['release','cut'])for(const trigger of ['event','timer'])if(r18on('Q8c')){
  test(`Q8c ${rate} Hz B at last${bOff>=0?'+':''}${bOff} µs, ends ${ending}, C ${cancelC}, by ${trigger}`,async t=>{
    const R=relay18(t,rate),{c,relay}=R;
    for(let i=0;i<40;i++)await R.push(R.size);
    const a=align18(rate,R.consumed,R.size);assert.ok(a);if(a.x)await R.push(a.x);
    const last=R.tail().reads.at(-1),D=R.renderedCount();assert.equal(R.tail().produced,D);
    const bPressUs=last.atUs+bOff;
    c.send({type:'arm',id:'B',mode:'hold',owner:'o',session:'s',pressUs:bPressUs,deliveredUs:bPressUs,frameMapping:mapping(relay,'armB',D+128)});grant(c,'B');
    endTake(c,relay,'B',ending,last.atUs+1,D+200);
    if(cancelC!=='none'){
      c.send({type:'arm',id:'C',mode:'hold',owner:'o',session:'s',pressUs:last.atUs+2,deliveredUs:last.atUs+2,frameMapping:mapping(relay,'armC',D+256)});grant(c,'C');
      c.send({type:'cancel',id:'C',atUs:last.atUs+3,frameMapping:mapping(relay,'cancelC',cancelC==='waiting'?D+256:D)});
    }
    await settleTake(c,'B',trigger,40000000);
    const b=finalOf(c,'B'),cf=finalOf(c,'C');
    await drain18(R);
    const ref=rawOutput(relay).map(v=>v|0);
    const prevEnd=R.reads.filter(r=>r.atUs<last.atUs).at(-1)?.end??null;
    t.diagnostic(JSON.stringify({key:'Q8c',rate,cancelC,bOff,ending,trigger,D,readEnd:last.end,prevReadEnd:prevEnd,lastAtUs:last.atUs,bPressUs,
      B:full18(b),C:full18(cf),outsB:outs18(c,'B'),outsC:outs18(c,'C'),exactB:exact18(b),unkB:unk18(b)}));
    const controlKey=JSON.stringify([rate,bOff,ending,trigger]);
    const actual={outcome:full18(b),payload:outs18(c,'B')};
    if(cancelC==='none')q8controls.set(controlKey,actual);
    else assert.deepEqual(actual,q8controls.get(controlKey),'a genuinely raw-empty cancel equals no cancel');
    reasonsOk(c);pcmOk(c,ref);
    assert.ok(!turnPayloads(c).some(e=>e.id==='C'));
  });
}

// ===== Round 19 attack probes on raw.cancelledThrough =====
// Every test prints one JSON diagnostic (key S1..S5) with every take's outcome and payload placement
// (relay index, length, hash) so head and base can be compared outcome by outcome.
const S_RATES=R18_RATES;
const ovl=(o,lo,hi)=>o?Math.max(0,Math.min(o.first+o.len,hi)-Math.max(o.first,lo)):0;
const place19=(c,id)=>turnPayloads(c).filter(e=>e.id===id).map(e=>({type:e.type,first:e.first,len:e.pcm.length,h:fnv(e.pcm)}));

// S9 · an earlier pending take's own suffix after a later empty cancel. B is pressed at D0-128 before
// the last read and released after it at frame D (it holds the suffix [D, readEnd) by capture time,
// and by its own tail in frames). A is then pressed and cancelled:
//   none      no A (control: what B owns alone)
//   same-D    A pressed and cancelled at frame D: A's frame range is empty, its erasure retires at once
//   d16       A pressed and cancelled at D+16: the erasure waits (mapped past the delivered end)
//   d0-64     A pressed at D, cancel mapped D+64: waits
//   tap-fill  128 frames of fill, then A pressed and cancelled at D+128 (a short tap in the stall)
// B settles by event (deadline), timer, fault or resume (six packets rendered first).
// Recorded for comparison: B's PCM and missing records at head and base.
for(const rate of r18rates(S_RATES))for(const aShape of ['none','same-D','d16','d0-64','tap-fill'])for(const settle of ['event','timer','fault','resume'])if(r18on('S9')){
  test(`S9 ${rate} Hz earlier B owns the suffix, later A ${aShape}, B settles by ${settle}`,async t=>{
    const R=relay18(t,rate),{c,relay}=R;
    for(let i=0;i<40;i++)await R.push(R.size);
    const a=align18(rate,R.consumed,R.size);assert.ok(a);
    const prev=R.tail().reads.at(-1),u0=Math.round(prev.atUs-c.timeOriginUs),D0=R.renderedCount();
    armAt(c,relay,'B',u0+1,u0+1,Math.max(0,D0-128));grant(c,'B');
    if(a.x)await R.push(a.x);
    const last=R.tail().reads.at(-1),D=R.renderedCount();
    assert.equal(R.tail().produced,D);assert.ok(last.end>D);
    c.send({type:'release',id:'B',atUs:last.atUs+1,frameMapping:mapping(relay,'releaseB',D)});
    const u=Math.round(last.atUs-c.timeOriginUs);
    let fill=0;
    if(aShape==='tap-fill'){await relay.render(zeros(128),zeros(128));fill=128;}
    if(aShape!=='none'){
      const pf=aShape==='d16'?D+16:aShape==='tap-fill'?D+128:D,cf=aShape==='d0-64'?D+64:pf;
      armAt(c,relay,'A',u+2,u+2,pf);grant(c,'A');
      c.send({type:'cancel',id:'A',atUs:last.atUs+3,frameMapping:mapping(relay,'cancelA',cf)});
    }
    if(settle==='fault')c.send({type:'fault',source:1,atUs:last.atUs+4,reason:'readable_error',frameMapping:mapping(relay,'fault',D+fill)});
    if(settle==='resume')for(let i=0;i<6;i++)await R.push(R.size);
    await settleTake(c,'B',settle==='timer'?'timer':'event',80000000);
    const b=finalOf(c,'B'),ob=place19(c,'B');
    await drain18(R);
    const ref=rawOutput(relay).map(v=>v|0);
    t.diagnostic(JSON.stringify({key:'S9',rate,aShape,settle,D0,D,readEnd:last.end,B:full18(b),outsB:ob,suffixKept:ob.reduce((n,o)=>n+ovl(o,D,last.end),0),exact:exact18(b),unk:unk18(b)}));
    reasonsOk(c);pcmOk(c,ref);
    assert.ok(!turnPayloads(c).some(e=>e.id==='A'),'A is cancelled');
  });
}

// The probe-only loader exposes erasure state without changing the product module.
const ledgerProbeSource=await readFile(new URL('turn-ledger.js',root),'utf8');
const probeModule=new Function('normalizePcm','FrameStampProof','CAPTURE_RATE','PcmResampler',
  ledgerProbeSource.replace(/^import .*\n/gm,'').replace('export class TurnLedger {',`class TurnLedger {
    sourceForProbe(id){return this.#sources.get(id);}
    eraseForProbe(source,effects){return this.#erase(source,effects);}
  `)+'\nreturn {TurnLedger,nativeTailForTurn};')(normalizePcm,FrameStampProof,CAPTURE_RATE,PcmResampler);
function erasureSource20(){
  const ledger=new probeModule.TurnLedger();
  ledger.accept({type:'attach',source:1,epoch:'s',atUs:0,timeKind:'render',nativeFrames:true,
    relayTimeOriginUs:0,frameEpoch:'f',sourceEpoch:'s',tailUs:100000,rate:16000});
  return {ledger,source:ledger.sourceForProbe(1)};
}
const exactMap20=frame=>({epoch:'f',sourceEpoch:'s',frameLow:frame,frameHigh:frame,lowerKnown:true,mappingValid:true});
for(const rawEnd of [640,800])test(`H20 idle retention ignores only the raw-empty erasure ending ${rawEnd}`,()=>{
  const {ledger,source}=erasureSource20();
  source.erasures.push({rawFirst:{frame:600,before:640},rawEnd});
  const state=ledger.nativeRelayTailState(1);
  assert.equal(state.needed,false);
  assert.equal(state.retainedThrough,rawEnd===640?0:800,'pre-press input stays cached; a real cancelled suffix is excluded');
});
test('H20 resolving a press behind read-ahead preserves the pre-press recovered prefix',()=>{
  const {ledger,source}=erasureSource20();
  const pcm=Int16Array.from({length:200},(_,i)=>i+1),original=pcm.slice();
  Object.assign(source,{rate:16000,count:1000,blocks:[{first:0,firstFrame:0,length:1000,relayFirst:0}],
    frames:[{first:0,pcm:new Int16Array(1000),recovered:[{at:700,first:600,pcm}]}]});
  source.raw.tail={sourcePoint:()=>({frame:500,sourceSample:500})};
  const erasure={first:0,next:0,rawFirst:{frame:600,before:640},rawEnd:800,mapping:exactMap20(700)};
  source.erasures.push(erasure);
  ledger.eraseForProbe(source,[]);
  assert.deepEqual(pcm.subarray(0,40),original.subarray(0,40),'samples read before the cancelled press belong to the earlier take');
  assert.ok(pcm.subarray(40).every(v=>v===0),'all cancelled recovered samples are erased');
  assert.equal(erasure.rawFirst,640,'resolving the frame cannot move the raw press before its observed read end');
});
test('H20 an exact tagged cap cannot discard input read before the cancelled press',()=>{
  const {source}=erasureSource20();
  const pcm=Int16Array.from({length:1000},(_,i)=>i+1);
  source.raw.spans=[{first:0,end:1000,ordinal:1,readAtUs:0}];
  source.raw.tail={produced:1000,chunks:[{first:0,pcm}],preview:()=>new Int16Array(0),
    reads:[],sourcePoint:()=>({frame:500,sourceSample:500})};
  source.erasures=[{first:0,rawFirst:{frame:600,before:640},rawEnd:800}];
  const row={source,pressSample:0,releaseSample:1000,releaseUs:0,interruptedUs:null,rawReleaseOrdinal:1,priorCancels:[]};
  const result=probeModule.nativeTailForTurn(row,0,0,0,null,false);
  assert.equal(result.end,640,'the exact render estimate cannot take the earlier row\'s pre-press input');
  assert.deepEqual(result.pcm,pcm.subarray(0,640));
});
for(const now of [25,26])test(`H20 raw-empty retirement waits through its cancel instant at clock ${now}`,()=>{
  const {ledger,source}=erasureSource20();
  Object.assign(source,{rate:16000,count:700,blocks:[{first:0,firstFrame:0,length:700,relayFirst:0}]});
  source.raw.spans=[{first:0,end:800,ordinal:1,readAtUs:20}];
  source.raw.tail={reads:[],readNow:()=>now};
  source.erasures.push({first:600,next:600,rawFirst:800,rawEnd:800,rawEndUs:25,mapping:exactMap20(700)});
  ledger.eraseForProbe(source,[]);
  assert.equal(source.erasures.length,now===25?1:0,'equality remains unsettled; a settled empty range is dropped');
  assert.equal(source.raw.cancelledThrough??0,0,'an empty take owns no prior input');
});
test('H20 late reads refresh both recovered erasure and the durable cancelled floor',()=>{
  const {ledger,source}=erasureSource20();
  const pcm=Int16Array.from({length:200},(_,i)=>i+1),original=pcm.slice();
  Object.assign(source,{rate:16000,count:700,blocks:[{first:0,firstFrame:0,length:700,relayFirst:0}],
    frames:[{first:0,pcm:new Int16Array(700),recovered:[{at:700,first:600,pcm}]}]});
  source.raw.spans=[{first:0,end:800,ordinal:1,readAtUs:20}];
  source.raw.tail={reads:[],readNow:()=>30,sourcePoint:()=>({frame:500,sourceSample:500})};
  source.erasures.push({first:0,next:0,rawFirst:{frame:600,before:640},rawEnd:640,rawEndUs:25,mapping:exactMap20(700)});
  ledger.eraseForProbe(source,[]);
  assert.deepEqual(pcm.subarray(0,40),original.subarray(0,40),'the earlier take keeps its pre-press prefix');
  assert.ok(pcm.subarray(40).every(v=>v===0),'late cancelled input is erased');
  assert.equal(source.raw.cancelledThrough,800,'retirement records the settled raw end, never the stale one');
});
for(const terminal of ['ended','stopped'])test(`H20 ${terminal} settles a raw-empty erasure at the cancel instant`,()=>{
  const {ledger,source}=erasureSource20();
  Object.assign(source,{[terminal]:true,rate:16000,count:700,blocks:[{first:0,firstFrame:0,length:700,relayFirst:0}]});
  source.raw.tail={reads:[],readNow:()=>25};
  source.erasures.push({first:600,next:600,rawFirst:800,rawEnd:800,rawEndUs:25,mapping:exactMap20(700)});
  ledger.eraseForProbe(source,[]);
  assert.equal(source.erasures.length,0);
  assert.equal(source.raw.cancelledThrough??0,0);
});
for(const rate of p20rates([16000,44100,48000]))test(`R20 ${rate} Hz readNow uses the copy clock and never reads input`,async t=>{
  const R=rig20(t,rate);await R.push();
  const tail=R.tail();
  assert.equal(typeof tail.readNow,'function');
  const copies=R.reads.length,produced=tail.produced,packets=tail.packets.size;
  for(let i=0;i<8;i++)assert.equal(tail.readNow(),(performance.timeOrigin+performance.now())*1000);
  assert.equal(R.reads.length,copies);assert.equal(tail.produced,produced);assert.equal(tail.packets.size,packets);
  const horizon=tail.readNow();await R.push();
  assert.ok(R.reads.at(-1).atUs>=horizon,'the next copy is stamped from the same monotonic clock');
});
test('H20 current pending reads bound a cancel before its stored raw end is refreshed',()=>{
  const {ledger,source}=erasureSource20();
  const pcm=Int16Array.from({length:1000},(_,i)=>i+1);
  source.raw.spans=[{first:0,end:640,ordinal:1,readAtUs:10}];
  source.raw.tail={produced:640,chunks:[{first:0,pcm:pcm.subarray(0,640)}],
    reads:[{end:640,ordinal:1,atUs:10},{end:800,ordinal:2,atUs:20},{end:1000,ordinal:3,atUs:30}],
    preview:(ordinal=Infinity)=>pcm.subarray(640,ordinal===2?800:1000),readNow:()=>30,
    sourcePoint:()=>({frame:500,sourceSample:500})};
  const erasure={first:0,rawFirst:{frame:600,before:640},rawEnd:640,rawEndUs:25};
  source.erasures=[erasure];
  const row={source,pressSample:0,releaseSample:1000,releaseUs:30,interruptedUs:null,rawReleaseOrdinal:3,priorCancels:[]};
  const result=probeModule.nativeTailForTurn(row,0,0,30,null,false);
  assert.equal(result.end,640,'the earlier draft stops before the cancelled take\'s pending input');
  assert.deepEqual(result.pcm,pcm.subarray(0,640));
  assert.equal(ledger.nativeRelayTailState(1).retainedThrough,800,'idle retention excludes the current cancelled end');
  assert.equal(erasure.rawEnd,640,'range queries are pure reads');
});
for(const rate of p20rates([8000,11025,16000,22050,44100,48000,96000]))for(const k of [1,2,3])for(const bFrame of ['D','D+16'])for(const cancelAt of ['waiting','at-press'])for(const cut of ['interrupt','draft']){
  test(`${cut==='interrupt'?'LRI':'LRC'} ${rate} Hz ${k} late reads, press ${bFrame}, cancel ${cancelAt}`,async t=>{
    const R=rig20(t,rate),{c,relay}=R;
    armAt(c,relay,'A',0,0,0);grant(c,'A');for(let i=0;i<24;i++)await R.step(0);
    const D=R.frames,T=R.reads.at(-1).atUs,bPressUs=T+2,bf=bFrame==='D'?D:D+16;
    if(cut==='interrupt')c.send({type:'interrupt',atUs:T+1,frameMapping:mapping(relay,'interruptA',D)});
    else c.send({type:'draft',id:'A',atUs:T+1,frameMapping:mapping(relay,'draftA',D)});
    c.send({type:'arm',id:'B',mode:'hold',owner:'o',session:'s',pressUs:bPressUs,deliveredUs:bPressUs,frameMapping:mapping(relay,'armB',bf)});grant(c,'B');
    if(cut==='interrupt'){
      assert.ok(c.effects.some(e=>e.type==='refused'&&e.id==='B'),'interrupt freezes the ledger');
      assert.ok(!c.effects.some(e=>e.type==='armed'&&e.id==='B'));
    }else assert.ok(c.effects.some(e=>e.type==='armed'&&e.id==='B'),'page cut permits the next take');
    const cancelUs=T+k*10000+5000;
    c.send({type:'cancel',id:'B',atUs:cancelUs,frameMapping:mapping(relay,'cancelB',cancelAt==='waiting'?bf+192:bf)});
    let closed=false;
    for(let i=0;i<k;i++){
      try{await R.push();}catch(e){if(cut!=='interrupt'||e?.code!=='ERR_INVALID_STATE')throw e;closed=true;break;}
    }
    c.send({type:'deadline',id:'A',atUs:c.timeOriginUs+80000000});
    const bFirst=R.readEndBefore(bPressUs),bEnd=R.readEndAt(cancelUs);
    for(let i=0;i<3;i++){
      if(closed)break;
      try{await R.step(0);}catch(e){if(e?.code!=='ERR_INVALID_STATE')throw e;closed=true;}
    }
    if(!closed)await relay.eof();await c.advance(2000);
    const ref=rawOutput(relay).map(v=>v|0),outs=outs20(c,ref,bFirst,bEnd);
    t.diagnostic(JSON.stringify({key:cut==='interrupt'?'LRI':'LRC',rate,k,bFrame,cancelAt,closed,bRange:[bFirst,bEnd],A:full20(finalOf(c,'A')),B:full20(finalOf(c,'B')),outs}));
    if(cut==='interrupt')assert.equal(finalOf(c,'B'),undefined,'no cancelled B can exist in a frozen ledger');
    else assert.equal(finalOf(c,'B')?.type,'discarded');
    for(const o of outs)assert.ok(!o.aPost,`${o.id} stores cancelled-B input`);
  });
}
const autoEndControls20=new Map();
for(const rate of p20rates([16000,44100,48000]))for(const cancel of ['none','before-A-draft','after-A-draft'])test(`AE20 ${rate} Hz known auto end, ${cancel}`,async t=>{
  const c=nativeRelay(t),relay=c.attach(1),size=rate/100,pcm=rawSignal(120*size);
  const push=async(a,b)=>{for(let i=a;i<b;i++){await relay.push(rate,pcm.subarray(i*size,(i+1)*size),i*10000);await c.advance(10);}};
  const arm=(id,sample,ms)=>{c.send({type:'arm',id,mode:'auto',owner:'o',session:'s',pressUs:c.timeOriginUs+ms*1000,deliveredUs:c.timeOriginUs+ms*1000,pressSample:sample});grant(c,id);};
  await push(0,10);arm('A',1600,100);await push(10,40);
  c.send({type:'release',id:'A',releaseSample:6400});arm('B',8000,500);await push(40,70);
  c.send({type:'release',id:'B',releaseSample:11200});
  if(cancel==='before-A-draft')c.send({type:'cancel',id:'B',atUs:c.timeOriginUs+700000,frameMapping:mapping(relay,'cancelB',11200)});
  c.send({type:'deadline',id:'A',atUs:c.timeOriginUs+20000000});
  if(cancel==='after-A-draft')c.send({type:'cancel',id:'B',atUs:c.timeOriginUs+720000,frameMapping:mapping(relay,'cancelB',11200)});
  arm('C',12800,800);await push(70,100);c.send({type:'release',id:'C',releaseSample:16000});await push(100,120);
  c.send({type:'deadline',id:'B',atUs:c.timeOriginUs+20000000});c.send({type:'deadline',id:'C',atUs:c.timeOriginUs+20000000});
  const out=turnPayloads(c).find(o=>o.id==='C'),all=streamRef(pcm,rate);
  const actual={first:out.first,end:out.end,pcm:out.pcm,missing:finalOf(c,'C').missingPcm};
  if(cancel==='none')autoEndControls20.set(rate,actual);
  t.diagnostic(JSON.stringify({key:'AE20',rate,cancel,publicationEndB:11200,C:[out.first,out.end]}));
  assert.equal(out.first,11200,'C retains input after B\'s known auto endpoint');
  assert.deepEqual(out.pcm,all.slice(11200,16000));
  assert.deepEqual(actual,autoEndControls20.get(rate),'cancelling an ended B cannot claim C\'s post-END input');
});
test('H20 known auto end bounds a partial packet and settles at equality',()=>{
  const {ledger,source}=erasureSource20();
  const pcm=Int16Array.from({length:400},(_,i)=>i+1),original=pcm.slice();
  Object.assign(source,{rate:16000,count:700,blocks:[{first:0,firstFrame:0,length:700,relayFirst:0}],
    frames:[{first:0,pcm:new Int16Array(700),recovered:[{at:700,first:600,pcm}]}]});
  source.raw.spans=[{first:0,end:1000,ordinal:1,readAtUs:25}];
  source.raw.tail={reads:[],readNow:()=>25,sourcePoint:()=>({frame:500,sourceSample:500})};
  source.erasures.push({first:0,next:0,rawFirst:{frame:600,before:640},rawEnd:640,rawEndUs:25,rawEndLimit:800,mapping:exactMap20(700)});
  ledger.eraseForProbe(source,[]);
  assert.deepEqual(pcm.subarray(0,40),original.subarray(0,40),'pre-press input is retained');
  assert.ok(pcm.subarray(40,200).every(v=>v===0),'the cancelled take\'s actual range is erased');
  assert.deepEqual(pcm.subarray(200),original.subarray(200),'input after the known END belongs to another take');
  assert.equal(source.raw.cancelledThrough,800);
  assert.equal(source.erasures.length,0,'a reached finite END cannot grow even at an equal clock stamp');
});

for(const rate of p20rates(P20_RATES))for(const predecessor of [true,false])if(p20on('TAIL20'))test(`TAIL20 ${rate} Hz ${predecessor?'earlier hold keeps pre-cancel input':'no predecessor retires without a hold'}`,async t=>{
  const R=relay18(t,rate),{c,relay}=R;
  for(let i=0;i<40;i++)await R.push(R.size);
  const a=align18(rate,R.consumed,R.size,1);assert.ok(a);
  const pressUs=c.timeOriginUs+performance.now()*1000-1;
  if(predecessor){c.send({type:'arm',id:'B',mode:'hold',owner:'o',session:'s',pressUs,deliveredUs:pressUs,frameMapping:mapping(relay,'armB',a.D-128)});grant(c,'B');}
  await R.push(a.x);const last=R.reads.at(-1),D=R.renderedCount();
  assert.equal(R.tail().produced,D);assert.equal(D,a.D);
  if(predecessor)c.send({type:'release',id:'B',atUs:last.atUs+1,frameMapping:mapping(relay,'releaseB',D)});
  c.send({type:'arm',id:'A',mode:'hold',owner:'o',session:'s',pressUs:last.atUs+2,deliveredUs:last.atUs+2,frameMapping:mapping(relay,'armA',D)});grant(c,'A');
  await R.push(R.size,false);
  c.send({type:'cancel',id:'A',atUs:R.reads.at(-1).atUs+1,frameMapping:mapping(relay,'cancelA',D)});
  c.send({type:'deadline',id:'B',atUs:c.timeOriginUs+80000000});
  const b=finalOf(c,'B'),out=turnPayloads(c).find(o=>o.id==='B');
  t.diagnostic(JSON.stringify({key:'TAIL20',rate,D,preCancelEnd:last.end,rawCancelEnd:R.reads.at(-1).end,B:full18(b),out:out&&{first:out.first,end:out.end,len:out.pcm.length}}));
  if(predecessor){
    assert.equal(out?.end,last.end,'all earlier-held input before A pressed survives');
    const reference=new PcmResampler(rate); const real=reference.push(floatToPcm16(R.pcm.subarray(0,R.consumed)));
    assert.deepEqual(out.pcm,Array.from(real.subarray(out.first,last.end)),'the preserved suffix is real pre-cancel input');
    assert.equal(finalOf(c,'A')?.type,'discarded');
  }else assert.equal(b,undefined);
  const now=R.reads.at(-1).atUs+2;
  c.send({type:'arm',id:'C',mode:'hold',owner:'o',session:'s',pressUs:now,deliveredUs:now,frameMapping:mapping(relay,'armC',D+128)});grant(c,'C');
  c.send({type:'deadline',id:'C',atUs:c.timeOriginUs+90000000});
  assert.equal(finalOf(c,'C')?.type,'not-recorded','the cancelled suffix remains unavailable after the predecessor settles');
});

test('TIE20 a successor excludes its cancelled predecessor current tie read',async t=>{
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
  assert.deepEqual(Array.from(parts[0]),Array(parts[0].length).fill(0),'the tied read belongs to the ending cancelled take');
  c.send({type:'release',id:'B',atUs:c.timeOriginUs+80000,frameMapping:map('releaseB',960)});
  c.send({type:'source-cutoff',source:1,hardRelayCutoff:true,frameMapping:map('cutoff',960)});
  await relay.close();
  assert.deepEqual(c.effects.filter(e=>['discarded','draft'].includes(e.type)).map(e=>[e.id,e.type]),[['A','discarded'],['B','draft']]);
  assert.deepEqual(c.payload,int16(pcm.subarray(1120)),'B keeps only original PCM outside A current cancelled range');
  assert.deepEqual(finalOf(c,'B')?.missingPcm,[]);
  assert.equal(finalOf(c,'B')?.first,1120);
});

for(const rate of p20rates(P20_RATES))if(p20on('TAIL20E'))test(`TAIL20E ${rate} Hz earlier opening equals the cancelled frame fence`,async t=>{
  const R=relay18(t,rate),{c,relay}=R;
  for(let i=0;i<40;i++)await R.push(R.size);
  const a=align18(rate,R.consumed,R.size,1);assert.ok(a);
  const pressUs=c.timeOriginUs+performance.now()*1000-1;
  c.send({type:'arm',id:'B',mode:'hold',owner:'o',session:'s',pressUs,deliveredUs:pressUs,
    frameMapping:mapping(relay,'armB',a.D)});grant(c,'B');
  await R.push(a.x);const last=R.reads.at(-1),D=R.renderedCount();
  assert.equal(R.tail().produced,D);assert.equal(D,a.D);assert.ok(pressUs<last.atUs);
  c.send({type:'release',id:'B',atUs:last.atUs+1,frameMapping:mapping(relay,'releaseB',D)});
  c.send({type:'arm',id:'A',mode:'hold',owner:'o',session:'s',pressUs:last.atUs+2,deliveredUs:last.atUs+2,
    frameMapping:mapping(relay,'armA',D)});grant(c,'A');
  await R.push(R.size,false);
  c.send({type:'cancel',id:'A',atUs:R.reads.at(-1).atUs+1,frameMapping:mapping(relay,'cancelA',D)});
  c.send({type:'deadline',id:'B',atUs:c.timeOriginUs+80000000});
  const b=finalOf(c,'B'),out=turnPayloads(c).find(o=>o.id==='B');
  t.diagnostic(JSON.stringify({key:'TAIL20E',rate,D,preCancelEnd:last.end,cancelEnd:R.reads.at(-1).end,B:full18(b)}));
  assert.equal(finalOf(c,'A')?.type,'discarded');
  if(rate===16000){
    assert.equal(last.end,D,'identity has no converter suffix');
    assert.equal(b?.type,'not-recorded');assert.equal(out,undefined);
  }else{
    assert.ok(last.end>D,'the earlier take owns real pre-cancel input');
    assert.equal(b?.type,'draft');assert.equal(out?.first,D);assert.equal(out?.end,last.end);
    assert.deepEqual(b.missingPcm,[]);
    const reference=new PcmResampler(rate),real=reference.push(floatToPcm16(R.pcm.subarray(0,R.consumed)));
    assert.deepEqual(out.pcm,Array.from(real.subarray(D,last.end)));
  }
});
