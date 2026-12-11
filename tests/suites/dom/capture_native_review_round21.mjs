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

// The probe-only loader exposes erasure state without changing the product module.
const ledgerProbeSource=await readFile(new URL('turn-ledger.js',root),'utf8');
const probeModule=new Function('normalizePcm','FrameStampProof','CAPTURE_RATE','PcmResampler',
  ledgerProbeSource.replace(/^import .*\n/gm,'').replace('export class TurnLedger {',`class TurnLedger {
    sourceForProbe(id){return this.#sources.get(id);}
    eraseForProbe(source,effects){return this.#erase(source,effects);}
    rowsForProbe(){return this.#rows;}
    rangeForProbe(row){return this.#range(row);}
  `)+'\nreturn {TurnLedger,nativeTailForTurn,recoveredParts,nativeCopyRange};')(normalizePcm,FrameStampProof,CAPTURE_RATE,PcmResampler);
function erasureSource20(){
  const ledger=new probeModule.TurnLedger();
  ledger.accept({type:'attach',source:1,epoch:'s',atUs:0,timeKind:'render',nativeFrames:true,
    relayTimeOriginUs:0,frameEpoch:'f',sourceEpoch:'s',tailUs:100000,rate:16000});
  return {ledger,source:ledger.sourceForProbe(1)};
}
const exactMap20=frame=>({epoch:'f',sourceEpoch:'s',frameLow:frame,frameHigh:frame,lowerKnown:true,mappingValid:true});

// ===== Round 21 review probes (independent of the builder's round20 file) =====
// P21_RATES / P21_GROUPS shard the file. Every test prints one JSON diagnostic.
const P21_ONLY=process.env.P21_RATES?process.env.P21_RATES.split(',').map(Number):null;
const P21_GROUPS=process.env.P21_GROUPS?process.env.P21_GROUPS.split(','):null;
const p21rates=l=>P21_ONLY?l.filter(r=>P21_ONLY.includes(r)):l;
const p21on=g=>!P21_GROUPS||P21_GROUPS.includes(g);
// One raw read per call at the CURRENT fake clock (no advance), so a test controls readNow exactly.
function rig21(t,rate){
  let ledger,tail;
  const accept=TurnLedger.prototype.accept,set=TurnLedger.prototype.setNativeRelayTail;
  t.mock.method(TurnLedger.prototype,'accept',function(e){ledger=this;return accept.call(this,e);});
  t.mock.method(TurnLedger.prototype,'setNativeRelayTail',function(s,v){tail=v;return set.call(this,s,v);});
  const c=nativeRelay(t),relay=c.attach(1),size=Math.floor(rate/100),pcm=rawSignal(600*size);
  let consumed=0,played=0;const reads=[];
  const read=async(n=size)=>{
    await relay.push(rate,pcm.subarray(consumed,consumed+n),Math.round(consumed*1e6/rate));consumed+=n;
    const last=tail?.reads?.at(-1);if(last&&reads.at(-1)?.atUs!==last.atUs)reads.push({end:last.end,atUs:last.atUs});
    return last;
  };
  const play=async(n=Infinity)=>{while(played<Math.min(n,relay.written.length)){const ch=relay.written[played++];await relay.render(plane(ch,0),plane(ch,1));}};
  const frames=()=>relay.written.slice(0,played).reduce((n,ch)=>n+ch.numberOfFrames,0);
  const now=()=>c.timeOriginUs+performance.now()*1000;
  const endBefore=us=>reads.filter(r=>r.atUs<us).at(-1)?.end??0;
  const endAt=us=>reads.filter(r=>r.atUs<=us).at(-1)?.end??0;
  return {c,relay,size,pcm,read,play,frames,now,reads,endBefore,endAt,tail:()=>tail,ledger:()=>ledger,get consumed(){return consumed;}};
}
const finish21=async R=>{try{await R.relay.eof();}catch{}await R.c.advance(2000);};
// Samples of [lo,hi) of the relay output found in each payload, and zero runs (zeroed audio).
const check21=(c,ref,lo,hi)=>outs20(c,ref,lo,hi);
const storedEnd21=e=>{const s=stored20(e,e.pcm?.length??(e.end-e.first));return s.at(-1)?.[1]??e.first;};
// Relay end an outcome accounts for: stored PCM plus exact (undeliveredSamples) holes, trailing ones included.
const coverEnd21=e=>e.first+(e.pcm?.length??(e.end-e.first))+(e.missingPcm??[]).reduce((n,g)=>n+(g.undeliveredSamples??0),0);


// X5: TAIL20 when the source stops or ends before the earlier take B drafts. B is released at D with a valid or a
// pending frame mapping; A presses after B's last read, reads one packet and is cancelled frame-empty; then the
// page suspends (flush stop), the render input closes (source end), or nothing; B settles by its deadline.
// B must keep exactly the input read before A pressed (as in TAIL20), with real PCM, or mark what it lacks.
for(const rate of p21rates([8000,11025,16000,22050,44100,48000,96000]))for(const withA of [false,true])for(const term of ['none','stop','close'])for(const bMap of ['valid','pending'])if(p21on('X5')){
  test(`X5 ${rate} Hz ${withA?'A cancelled':'no A'}, ${term}, B release mapping ${bMap}`,async t=>{
    const R=relay18(t,rate),{c,relay}=R;
    for(let i=0;i<40;i++)await R.push(R.size);
    const a=align18(rate,R.consumed,R.size,1);assert.ok(a);
    const pressUs=c.timeOriginUs+performance.now()*1000-1;
    c.send({type:'arm',id:'B',mode:'hold',owner:'o',session:'s',pressUs,deliveredUs:pressUs,frameMapping:mapping(relay,'armB',a.D-128)});grant(c,'B');
    await R.push(a.x);const last=R.reads.at(-1),D=R.renderedCount();
    c.send({type:'release',id:'B',atUs:last.atUs+1,frameMapping:bMap==='valid'?mapping(relay,'releaseB',D):pend20(relay,'releaseB')});
    if(withA){
      c.send({type:'arm',id:'A',mode:'hold',owner:'o',session:'s',pressUs:last.atUs+2,deliveredUs:last.atUs+2,frameMapping:mapping(relay,'armA',D)});grant(c,'A');
      await R.push(R.size,false);
      c.send({type:'cancel',id:'A',atUs:R.reads.at(-1).atUs+1,frameMapping:mapping(relay,'cancelA',D)});
    }else await R.push(R.size,false);
    const early=finalOf(c,'B')?.type??null;
    if(term==='stop')c.send({type:'flush',source:1,reason:'suspend'});
    if(term==='close')await relay.close();
    const afterTerm=finalOf(c,'B')?.type??null;
    if(bMap==='pending')complete20(c,relay,'releaseB',D);
    c.send({type:'deadline',id:'B',atUs:c.timeOriginUs+80000000});
    const b=finalOf(c,'B'),out=turnPayloads(c).find(o=>o.id==='B');
    const real=new PcmResampler(rate).push(floatToPcm16(R.pcm.subarray(0,R.consumed)));
    t.diagnostic(JSON.stringify({key:'X5',rate,withA,term,bMap,D,preCancelEnd:last.end,rawCancelEnd:R.reads.at(-1).end,early,afterTerm,
      B:full18(b),out:out&&{first:out.first,end:out.end,len:out.pcm.length,storedEnd:storedEnd21({...b,pcm:out.pcm})}}));
    if(withA){
      assert.equal(finalOf(c,'A')?.type,'discarded');
      assert.equal(b?.type,'draft');
      const end=storedEnd21({...b,pcm:out.pcm}),marked=(b.missingPcm??[]).some(g=>g.unknown||g.undeliveredSamples);
      assert.ok(end===last.end||end<last.end&&marked,`B keeps all input read before A pressed (stored end ${end}, read end ${last.end})`);
      assert.ok(end<=last.end,'B never keeps A cancelled input');
      assert.deepEqual(Array.from(out.pcm),Array.from(real.subarray(out.first,out.first+out.pcm.length)),'B PCM is real input');
    }
  });
}

// X7: B is released, C presses, then B is refused (policy granted:false after release) or not. The renderer
// stalls after B's release, so C's audio is on the tail path. C must keep its own reads (or mark them).
for(const rate of p21rates([8000,16000,44100,48000]))for(const refuse of [false,true])for(const when of ['beforeCreads','afterCreads'])if(p21on('X7')){
  test(`X7 ${rate} Hz B ${refuse?'refused':'granted'} ${when}`,async t=>{
    const R=rig21(t,rate),{c,relay}=R;
    armAt(c,relay,'B',0,0,0);c.send({type:'promote',id:'B'});
    if(!refuse)c.send({type:'policy',id:'B',granted:true});
    for(let i=0;i<12;i++){await R.read();await c.advance(10);await R.play();}
    const D=R.frames(),T=R.reads.at(-1).atUs;
    c.send({type:'release',id:'B',atUs:T+1,frameMapping:mapping(relay,'releaseB',D)});
    const cPressUs=T+2;
    c.send({type:'arm',id:'C',mode:'hold',owner:'o',session:'s',pressUs:cPressUs,deliveredUs:cPressUs,frameMapping:mapping(relay,'armC',D)});grant(c,'C');
    const refuseNow=()=>{if(refuse)c.send({type:'policy',id:'B',granted:false,atUs:R.now()});};
    if(when==='beforeCreads')refuseNow();
    for(let i=0;i<3;i++){await R.read();await c.advance(10);}
    if(when==='afterCreads')refuseNow();
    const cRel=R.now()+1;
    c.send({type:'release',id:'C',atUs:cRel,frameMapping:mapping(relay,'releaseC',D+3*160)});
    if(!finalOf(c,'B'))c.send({type:'deadline',id:'B',atUs:c.timeOriginUs+80000000});
    c.send({type:'deadline',id:'C',atUs:c.timeOriginUs+80000000});
    await finish21(R);
    const ref=rawOutput(relay).map(v=>v|0);
    const cFirst=R.endBefore(cPressUs),cEnd=R.endAt(cRel);
    const cc=finalOf(c,'C'),cOut=turnPayloads(c).find(o=>o.id==='C');
    const own=cOut?prov20(cOut.pcm,ref,cFirst,cEnd).hits:0;
    t.diagnostic(JSON.stringify({key:'X7',rate,refuse,when,D,cRange:[cFirst,cEnd],B:full20(finalOf(c,'B')),C:full20(cc),cOwn:own}));
    if(refuse)assert.equal(finalOf(c,'B')?.type,'not-recorded');
    const marked=(cc?.missingPcm??[]).some(g=>g.unknown||g.undeliveredSamples);
    assert.ok(own===cEnd-cFirst||marked,`C keeps ${own}/${cEnd-cFirst} of its own reads with no marker (${cc?.type})`);
    const exact=(cc?.missingPcm??[]).reduce((n,g)=>n+(g.undeliveredSamples??0),0);
    assert.ok(own+exact>=cEnd-cFirst,`C keeps or exactly marks all of its own reads (${own}+${exact} of ${cEnd-cFirst}, ${cc?.type}/${cc?.reason})`);
  });
}

// X8: B is released at frame D, C presses at exactly D (before B is cancelled), then B is cancelled with a valid
// mapping at D: by a page cancel event, or by a page cut (`draft`) of an unpromoted B. The renderer stalls, so
// C's audio is on the tail path. C must keep its own reads; nothing of B's may reach C.
for(const rate of p21rates([8000,16000,44100,48000]))for(const how of ['none','cancel','cut-unpromoted'])for(const cFrame of ['D','D+16'])for(const bAt of ['start','after6'])if(p21on('X8')){
  test(`X8 ${rate} Hz B pressed at ${bAt}, ended by ${how} after C pressed at ${cFrame}`,async t=>{
    const R=rig21(t,rate),{c,relay}=R;
    const armB=(us,frame)=>{c.send({type:'arm',id:'B',mode:'hold',owner:'o',session:'s',pressUs:us,deliveredUs:us,frameMapping:mapping(relay,'armB',frame)});
      if(how==='cut-unpromoted')c.send({type:'policy',id:'B',granted:true});else grant(c,'B');};
    if(bAt==='start')armB(c.timeOriginUs,0);
    for(let i=0;i<12;i++){await R.read();await c.advance(10);await R.play();if(bAt==='after6'&&i===5)armB(R.reads.at(-1).atUs+1,R.frames());}
    const D=R.frames(),T=R.reads.at(-1).atUs;
    c.send({type:'release',id:'B',atUs:T+1,frameMapping:mapping(relay,'releaseB',D)});
    const cPressUs=T+2,cf=cFrame==='D'?D:D+16;
    c.send({type:'arm',id:'C',mode:'hold',owner:'o',session:'s',pressUs:cPressUs,deliveredUs:cPressUs,frameMapping:mapping(relay,'armC',cf)});grant(c,'C');
    for(let i=0;i<3;i++){await R.read();await c.advance(10);}
    const endUs=R.now();
    if(how==='cancel')c.send({type:'cancel',id:'B',atUs:endUs,frameMapping:mapping(relay,'cancelB',D)});
    if(how==='cut-unpromoted')c.send({type:'draft',id:'B',atUs:endUs,frameMapping:mapping(relay,'cutB',D)});
    const cRel=R.now()+1;
    c.send({type:'release',id:'C',atUs:cRel,frameMapping:mapping(relay,'releaseC',cf+3*160)});
    if(!finalOf(c,'B'))c.send({type:'deadline',id:'B',atUs:c.timeOriginUs+80000000});
    c.send({type:'deadline',id:'C',atUs:c.timeOriginUs+80000000});
    await finish21(R);
    const ref=rawOutput(relay).map(v=>v|0);
    const cFirst=R.endBefore(cPressUs),cEnd=R.endAt(cRel);
    const cc=finalOf(c,'C'),cOut=turnPayloads(c).find(o=>o.id==='C');
    const own=cOut?prov20(cOut.pcm,ref,cFirst,cEnd).hits:0,bIn=cOut?prov20(cOut.pcm,ref,0,cFirst).hits:0;
    t.diagnostic(JSON.stringify({key:'X8',rate,how,cFrame,bAt,D,cRange:[cFirst,cEnd],B:full20(finalOf(c,'B')),C:full20(cc),cOut:cOut&&[cOut.first,cOut.end],cOwn:own,cHoldsBefore:bIn}));
    if(how!=='none')assert.equal(finalOf(c,'B')?.type,'discarded');
    const exact=(cc?.missingPcm??[]).reduce((n,g)=>n+(g.unknown===true?0:g.undeliveredSamples??0),0);
    const marked=(cc?.missingPcm??[]).some(g=>g.first===0&&g.end===0&&g.unknown===true)
      && (cEnd-cFirst)-(own+exact)<=(cFrame==='D+16'?16:0);
    assert.ok(own+exact>=cEnd-cFirst||marked,`C keeps ${own}/${cEnd-cFirst} of its own reads with no marker (${cc?.type}/${cc?.reason})`);
    assert.ok(own+exact>=cEnd-cFirst||marked,`C keeps or exactly marks all of its own reads (${own}+${exact} of ${cEnd-cFirst}, ${cc?.type}/${cc?.reason})`);
  });
}

test('M3 a listed predecessor excludes its current cancelled range from recovered parts',()=>{
  const {source}=erasureSource20(),pcm=Int16Array.from({length:320},(_,i)=>i+1);
  source.raw.spans=[{ordinal:1,end:960,readAtUs:10}];
  source.frames=[{first:0,pcm:new Int16Array(128),recovered:[{at:0,first:640,pcm}]}];
  const erasure={rawFirst:640,rawEnd:800};source.erasures=[erasure];
  const row={source,rawPressOrdinal:0,rawReleaseOrdinal:1,priorCancels:[erasure]};
  const parts=probeModule.recoveredParts(row,0,128,10);
  assert.equal(parts.length,1);assert.equal(parts[0].first,800);
  assert.deepEqual(parts[0].pcm,pcm.subarray(160));assert.equal(source.raw.cancelledThrough??0,0);
});
test('M4 an unsettled empty cancel caps earlier raw PCM before late reads arrive',()=>{
  const {source}=erasureSource20(),pcm=Int16Array.from({length:1000},(_,i)=>i+1);
  source.raw.spans=[{ordinal:1,end:1000,readAtUs:30}];
  source.raw.tail={produced:1000,chunks:[{first:0,pcm}],preview:()=>new Int16Array(0),reads:[],readNow:()=>25};
  source.erasures=[{first:640,rawFirst:640,rawEnd:640,rawEndUs:25}];
  const row={source,pressSample:0,releaseSample:1000,releaseUs:30,interruptedUs:null,rawReleaseOrdinal:1,priorCancels:[]};
  const result=probeModule.nativeTailForTurn(row,0,0,30,null,false);
  assert.equal(result.end,640);assert.deepEqual(result.pcm,pcm.subarray(0,640));
});
test('M5 a predecessor that copied through rawFirst cannot prolong erasure retention',()=>{
  const {ledger,source}=erasureSource20();
  Object.assign(source,{rate:16000,count:640,blocks:[{first:0,firstFrame:0,length:640,relayFirst:0}]});
  source.raw.retainedThrough=640;source.raw.tail={reads:[],readNow:()=>30};
  const row={id:'B',source,mode:'hold',pressUs:0,nativePressUs:null,pressSample:0,releaseSample:640,
    releaseUs:10,nativeReleaseUs:null,interruptedUs:null,pressFrames:exactMap20(0),endFrames:exactMap20(640),priorCancels:[]};
  ledger.rowsForProbe().set('B',row);
  source.erasures=[{first:640,next:640,rawFirst:640,rawEnd:800,mapping:exactMap20(640)}];
  ledger.eraseForProbe(source,[]);
  assert.equal(source.erasures.length,0,'the copied predecessor no longer holds the erasure');
  assert.equal(source.raw.cancelledThrough,800);
});

test('M9 a later equal-frame take cannot hold an earlier cancellation',()=>{
  const {ledger,source}=erasureSource20();
  Object.assign(source,{rate:16000,count:640,blocks:[{first:0,firstFrame:0,length:640,relayFirst:0}]});
  source.raw.tail={reads:[],readNow:()=>30};
  const row={id:'C',source,mode:'hold',pressUs:20,nativePressUs:null,pressSample:640,releaseSample:1000,
    releaseUs:30,nativeReleaseUs:null,interruptedUs:null,pressFrames:exactMap20(640),endFrames:exactMap20(1000),priorCancels:[]};
  ledger.rowsForProbe().set('C',row);
  source.erasures=[{pressUs:10,first:640,next:640,rawFirst:640,rawEnd:800,mapping:exactMap20(640)}];
  ledger.eraseForProbe(source,[]);
  assert.equal(source.erasures.length,0);assert.equal(source.raw.cancelledThrough,800);
});

// X8: B is released at frame D, C presses at exactly D (before B is cancelled), then B is cancelled with a valid
// mapping at D: by a page cancel event, or by a page cut (`draft`) of an unpromoted B. The renderer stalls, so
// C's audio is on the tail path. C must keep its own reads; nothing of B's may reach C.
for(const rate of p21rates([8000,11025,15999,16000,16001,22050,24000,32000,44100,48000,96000]))for(const how of ['cancel'])for(const cFrame of ['D'])for(const bAt of ['after6'])if(p21on('X8')){
  test(`A21 ${rate} Hz B pressed at ${bAt}, ended by ${how} after C pressed at ${cFrame}`,async t=>{
    const R=rig21(t,rate),{c,relay}=R;
    const armB=(us,frame)=>{c.send({type:'arm',id:'B',mode:'auto',owner:'o',session:'s',nativeUs:us,source:1,deliveredUs:us,pressSample:frame});
      if(how==='cut-unpromoted')c.send({type:'policy',id:'B',granted:true});else c.send({type:'promote',id:'B'});};
    if(bAt==='start')armB(c.timeOriginUs,0);
    for(let i=0;i<12;i++){await R.read();await c.advance(10);await R.play();if(bAt==='after6'&&i===5)armB(R.reads.at(-1).atUs+1,R.frames());}
    const D=R.frames(),T=R.reads.at(-1).atUs;
    c.send({type:'release',id:'B',releaseSample:D});
    const cPressUs=T+2,cf=cFrame==='D'?D:D+16;
    c.send({type:'arm',id:'C',mode:'hold',owner:'o',session:'s',pressUs:cPressUs,deliveredUs:cPressUs,frameMapping:mapping(relay,'armC',cf)});grant(c,'C');
    for(let i=0;i<3;i++){await R.read();await c.advance(10);}
    const endUs=R.now();
    if(how==='cancel')c.send({type:'cancel',id:'B',atUs:endUs,frameMapping:mapping(relay,'cancelB',D)});
    if(how==='cut-unpromoted')c.send({type:'draft',id:'B',atUs:endUs,frameMapping:mapping(relay,'cutB',D)});
    const cRel=R.now()+1;
    c.send({type:'release',id:'C',atUs:cRel,frameMapping:mapping(relay,'releaseC',cf+3*160)});
    if(!finalOf(c,'B'))c.send({type:'deadline',id:'B',atUs:c.timeOriginUs+80000000});
    c.send({type:'deadline',id:'C',atUs:c.timeOriginUs+80000000});
    await finish21(R);
    const ref=rawOutput(relay).map(v=>v|0);
    const cFirst=R.endBefore(cPressUs),cEnd=R.endAt(cRel);
    const cc=finalOf(c,'C'),cOut=turnPayloads(c).find(o=>o.id==='C');
    const own=cOut?prov20(cOut.pcm,ref,cFirst,cEnd).hits:0,bIn=cOut?prov20(cOut.pcm,ref,0,cFirst).hits:0;
    t.diagnostic(JSON.stringify({key:'X8',rate,how,cFrame,bAt,D,cRange:[cFirst,cEnd],B:full20(finalOf(c,'B')),C:full20(cc),cOut:cOut&&[cOut.first,cOut.end],cOwn:own,cHoldsBefore:bIn}));
    if(how!=='none')assert.equal(finalOf(c,'B')?.type,'discarded');
    const exact=(cc?.missingPcm??[]).reduce((n,g)=>n+(g.unknown===true?0:g.undeliveredSamples??0),0);
    const marked=(cc?.missingPcm??[]).some(g=>g.first===0&&g.end===0&&g.unknown===true)
      && (cEnd-cFirst)-(own+exact)<=(cFrame==='D+16'?16:0);
    assert.ok(own+exact>=cEnd-cFirst||marked,`C keeps ${own}/${cEnd-cFirst} of its own reads with no marker (${cc?.type}/${cc?.reason})`);
    assert.ok(own+exact>=cEnd-cFirst||marked,`C keeps or exactly marks all of its own reads (${own}+${exact} of ${cEnd-cFirst}, ${cc?.type}/${cc?.reason})`);
  });
}


for(const rowClock of ['page','native'])for(const cancelClock of ['page','native'])for(const order of ['earlier','later'])test(`A21-mixed ${rowClock} row, ${cancelClock} cancel, ${order} take`,()=>{
  const {source}=erasureSource20(),pcm=Int16Array.from({length:1000},(_,i)=>i+1);
  source.raw.spans=[{ordinal:1,end:1000,readAtUs:30}];
  source.raw.tail={produced:1000,chunks:[{first:0,pcm}],preview:()=>new Int16Array(0),reads:[],readNow:()=>40};
  source.erasures=[{first:640,rawFirst:640,rawEnd:800,...(cancelClock==='page'?{pressUs:10}:{})}];
  const opening=order==='earlier'?0:800;
  source.count=opening;source.blocks=opening?[{first:0,firstFrame:0,length:opening,relayFirst:0}]:[];
  const row={source,pressSample:opening,releaseSample:1000,releaseUs:30,interruptedUs:null,
    rawReleaseOrdinal:1,priorCancels:[],...(rowClock==='page'?{pressUs:order==='earlier'?0:20}:{})};
  const result=probeModule.nativeTailForTurn(row,opening,opening,30,null,false);
  const end=order==='earlier'?640:1000;
  assert.equal(result?.first,opening);assert.equal(result?.end,end);
  assert.deepEqual(result.pcm,pcm.subarray(opening,end));
});

// ===== Round 22 review probes =====
// Product-shaped hands-free arms: voice-dock.js detectorEdge sends {type:'arm',mode:'auto',nativeUs,source,deliveredUs,pressSample}
// with NO pressUs, and capture-graph #toRenderClock returns it unchanged (pressUs not finite), so the ledger row has
// pressUs === undefined. Its release is {type:'release',id,nativeUs,source,releaseSample}.
const autoArm=(c,id,nativeUs,sample)=>c.send({type:'arm',id,mode:'auto',owner:'o',session:'s',nativeUs,source:1,deliveredUs:nativeUs,pressSample:sample});
const autoRelease=(c,id,nativeUs,sample)=>c.send({type:'release',id,nativeUs,source:1,releaseSample:sample});
const holdArm=(c,relay,id,us,frame)=>c.send({type:'arm',id,mode:'hold',owner:'o',session:'s',pressUs:us,deliveredUs:us,frameMapping:mapping(relay,'arm'+id,frame)});
// The approved X8 retention rule: kept in full, or exactly marked, or a LEADING unknown with a shortfall within the
// press-uncertainty bracket.
const retained22=(cc,own,exact,need,bracket)=>own===need||own+exact>=need
  ||(cc?.missingPcm??[]).some(g=>g.first===0&&g.end===0&&g.unknown===true)&&need-(own+exact)<=bracket;

// Y1: O21-1 with a hands-free B. B (auto, no pressUs) is released by endpoint at D; C presses (hold, or auto) at D;
// then B is refused by its late policy (the #resolveAdmission path), cancelled by the page, or nothing. The renderer
// stalls after D, so C's audio is on the tail path. C must keep its own input; nothing of B's may reach C.
for(const rate of p21rates([8000,44100,48000]))for(const how of ['refuse-before','refuse-after','cancel'])for(const cMode of ['auto'])if(p21on('Y1')){
  test(`Y1 ${rate} Hz hands-free B ended by ${how}, C ${cMode} pressed at D`,async t=>{
    const R=rig21(t,rate),{c,relay}=R;
    autoArm(c,'B',c.timeOriginUs,0);c.send({type:'promote',id:'B',mode:'hands-free'});
    if(how==='none'||how==='cancel')c.send({type:'policy',id:'B',granted:true});
    for(let i=0;i<12;i++){await R.read();await c.advance(10);await R.play();}
    const D=R.frames(),T=R.reads.at(-1).atUs;
    autoRelease(c,'B',T+1,D);
    const cPressUs=T+2;
    if(cMode==='hold'){holdArm(c,relay,'C',cPressUs,D);grant(c,'C');}
    else{autoArm(c,'C',cPressUs,D);c.send({type:'promote',id:'C',mode:'hands-free'});c.send({type:'policy',id:'C',granted:true});}
    const end=()=>{
      if(how.startsWith('refuse'))c.send({type:'policy',id:'B',granted:false,atUs:R.now()});
      if(how==='cancel')c.send({type:'cancel',id:'B',atUs:R.now(),frameMapping:mapping(relay,'cancelB',D)});
    };
    if(how==='refuse-before')end();
    for(let i=0;i<3;i++){await R.read();await c.advance(10);}
    if(how!=='refuse-before')end();
    const cRel=R.now()+1,cEndRead=R.reads.at(-1).end;
    if(cMode==='hold')c.send({type:'release',id:'C',atUs:cRel,frameMapping:mapping(relay,'releaseC',D+3*160)});
    else autoRelease(c,'C',cRel,cEndRead);
    if(!finalOf(c,'B'))c.send({type:'deadline',id:'B',atUs:c.timeOriginUs+80000000});
    c.send({type:'deadline',id:'C',atUs:c.timeOriginUs+80000000});
    await finish21(R);
    const ref=rawOutput(relay).map(v=>v|0);
    const cFirst=R.endBefore(cPressUs),cEnd=cMode==='hold'?R.endAt(cRel):cEndRead;
    const cc=finalOf(c,'C'),cOut=turnPayloads(c).find(o=>o.id==='C');
    const own=cOut?prov20(cOut.pcm,ref,cFirst,cEnd).hits:0,bIn=cOut?prov20(cOut.pcm,ref,0,D).hits:0;
    const exact=(cc?.missingPcm??[]).reduce((n,g)=>n+(g.undeliveredSamples??0),0);
    const src=R.ledger()?.sourceForProbe?.(1);
    t.diagnostic(JSON.stringify({key:'Y1',rate,how,cMode,D,cRange:[cFirst,cEnd],B:full20(finalOf(c,'B')),C:full20(cc),cOut:cOut&&[cOut.first,cOut.end],cOwn:own,cHoldsBefore:bIn,erasuresLeft:src?.erasures?.length??null}));
    if(how.startsWith('refuse'))assert.equal(finalOf(c,'B')?.type,'not-recorded');
    if(how==='cancel')assert.equal(finalOf(c,'B')?.type,'discarded');
    assert.ok(bIn<=1664,'the raw tail adds none of B cancelled input beyond the pre-existing frame prefix');
    assert.ok(retained22(cc,own,exact,cEnd-cFirst,0),`C keeps or exactly marks its own input (${own}+${exact} of ${cEnd-cFirst}, ${cc?.type}/${cc?.reason})`);
  });
}

// Y2: the same with a manual B for a direct twin (B hold with pressUs), so Y1's hands-free result can be compared case
// by case with the pressUs-scoped path.
for(const rate of p21rates([8000,44100,48000]))for(const how of ['refuse-before','refuse-after','cancel'])for(const cMode of ['auto'])if(p21on('Y2')){
  test(`Y2 ${rate} Hz hold B ended by ${how}, C ${cMode} pressed at D`,async t=>{
    const R=rig21(t,rate),{c,relay}=R;
    holdArm(c,relay,'B',c.timeOriginUs,0);c.send({type:'promote',id:'B'});
    if(how==='none'||how==='cancel')c.send({type:'policy',id:'B',granted:true});
    for(let i=0;i<12;i++){await R.read();await c.advance(10);await R.play();}
    const D=R.frames(),T=R.reads.at(-1).atUs;
    c.send({type:'release',id:'B',atUs:T+1,frameMapping:mapping(relay,'releaseB',D)});
    const cPressUs=T+2;
    if(cMode==='hold'){holdArm(c,relay,'C',cPressUs,D);grant(c,'C');}
    else{autoArm(c,'C',cPressUs,D);c.send({type:'promote',id:'C',mode:'hands-free'});c.send({type:'policy',id:'C',granted:true});}
    const end=()=>{
      if(how.startsWith('refuse'))c.send({type:'policy',id:'B',granted:false,atUs:R.now()});
      if(how==='cancel')c.send({type:'cancel',id:'B',atUs:R.now(),frameMapping:mapping(relay,'cancelB',D)});
    };
    if(how==='refuse-before')end();
    for(let i=0;i<3;i++){await R.read();await c.advance(10);}
    if(how!=='refuse-before')end();
    const cRel=R.now()+1,cEndRead=R.reads.at(-1).end;
    if(cMode==='hold')c.send({type:'release',id:'C',atUs:cRel,frameMapping:mapping(relay,'releaseC',D+3*160)});
    else autoRelease(c,'C',cRel,cEndRead);
    if(!finalOf(c,'B'))c.send({type:'deadline',id:'B',atUs:c.timeOriginUs+80000000});
    c.send({type:'deadline',id:'C',atUs:c.timeOriginUs+80000000});
    await finish21(R);
    const ref=rawOutput(relay).map(v=>v|0);
    const cFirst=R.endBefore(cPressUs),cEnd=cMode==='hold'?R.endAt(cRel):cEndRead;
    const cc=finalOf(c,'C'),cOut=turnPayloads(c).find(o=>o.id==='C');
    const own=cOut?prov20(cOut.pcm,ref,cFirst,cEnd).hits:0,bIn=cOut?prov20(cOut.pcm,ref,0,D).hits:0;
    const exact=(cc?.missingPcm??[]).reduce((n,g)=>n+(g.undeliveredSamples??0),0);
    t.diagnostic(JSON.stringify({key:'Y2',rate,how,cMode,D,cRange:[cFirst,cEnd],B:full20(finalOf(c,'B')),C:full20(cc),cOut:cOut&&[cOut.first,cOut.end],cOwn:own,cHoldsBefore:bIn}));
    if(how.startsWith('refuse'))assert.equal(finalOf(c,'B')?.type,'not-recorded');
    if(how==='cancel')assert.equal(finalOf(c,'B')?.type,'discarded');
    assert.ok(bIn<=1664,'the raw tail adds none of B cancelled input beyond the pre-existing frame prefix');
    assert.ok(retained22(cc,own,exact,cEnd-cFirst,0),`C keeps or exactly marks its own input (${own}+${exact} of ${cEnd-cFirst}, ${cc?.type}/${cc?.reason})`);
  });
}


if (p21on('CACHE')) test('an END delivered during a cached copy excludes its PCM from the successor', () => {
  const {source} = erasureSource20();
  const pcm = Int16Array.from({length:128}, (_, i) => i + 1);
  Object.assign(source, {count:64, blocks:[{first:0, firstFrame:0, relayFirst:0, length:64}],
    raw:{spans:[{ordinal:1, readAtUs:10, end:128}], erasureReadEnds:new Map()}});
  source.erasures.push({pressUs:0, rawFirst:32, rawEnd:128, rawEndUs:10, releaseSample:96});
  const row = {source, pressUs:20};
  probeModule.nativeCopyRange(row, {first:0, end:64});
  probeModule.nativeCopyRange(row, {first:0, end:64});
  source.blocks.push({first:64, firstFrame:64, relayFirst:64, length:64});
  source.count = 128;
  const copy = probeModule.nativeCopyRange(row, {first:0, end:128});
  assert.deepEqual(Array.from(pcm.slice(copy.first, copy.end)), Array.from(pcm.slice(96)),
    'the successor keeps every sample after END and none of the erased prefix');
});
