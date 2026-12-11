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


// ===== Round 19 attack probes on raw.cancelledThrough =====
// Every test prints one JSON diagnostic (key S1..S5) with every take's outcome and payload placement
// (relay index, length, hash) so head and base can be compared outcome by outcome.
const S_RATES=R18_RATES;
const ovl=(o,lo,hi)=>o?Math.max(0,Math.min(o.first+o.len,hi)-Math.max(o.first,lo)):0;
const place19=(c,id)=>turnPayloads(c).filter(e=>e.id===id).map(e=>({type:e.type,first:e.first,len:e.pcm.length,h:fnv(e.pcm)}));
// S2 · preservation. B is the EARLIER take: pressed before the last read, released after it (it owns
// the suffix by time), and still pending when A is pressed and cancelled. A's erasure may retire
// while B is pending only when nothing in #erase holds it (B's opening at or past A's intended end,
// or B's range unknown). Shapes of B's press: d128 (exact D-128), atD (exact D), wide ([D-128,D]).
// Recorded for comparison with the base: every PCM sample B keeps at the base must be kept.
for(const rate of r18rates(S_RATES))for(const bPress of ['d128','atD','wide'])for(const aShape of ['mapped-D','refused'])for(const settle of ['event','timer','fault'])if(r18on('S2')){
  test(`S2 ${rate} Hz earlier B (${bPress}) owns the suffix, later A ${aShape}, B settles by ${settle}`,async t=>{
    const R=relay18(t,rate),{c,relay}=R;
    for(let i=0;i<40;i++)await R.push(R.size);
    const a=align18(rate,R.consumed,R.size);assert.ok(a);
    const prev=R.tail().reads.at(-1),u0=Math.round(prev.atUs-c.timeOriginUs);
    const D0=R.renderedCount();
    const bMap=bPress==='wide'?{...mapping(relay,'armB',0),frameLow:Math.max(0,D0-128),frameHigh:D0}:mapping(relay,'armB',bPress==='atD'?D0:Math.max(0,D0-128));
    c.send({type:'arm',id:'B',mode:'hold',owner:'o',session:'s',pressUs:c.timeOriginUs+u0+1,deliveredUs:c.timeOriginUs+u0+1,frameMapping:bMap});grant(c,'B');
    if(a.x)await R.push(a.x);
    const last=R.tail().reads.at(-1),D=R.renderedCount();
    assert.equal(R.tail().produced,D);assert.ok(last.end>D);
    c.send({type:'release',id:'B',atUs:last.atUs+1,frameMapping:mapping(relay,'releaseB',D)});
    const u=Math.round(last.atUs-c.timeOriginUs);
    armAt(c,relay,'A',u+2,u+2,D);
    if(aShape==='refused'){c.send({type:'promote',id:'A'});c.send({type:'policy',id:'A',granted:false,atUs:last.atUs+3});}
    else{grant(c,'A');c.send({type:'cancel',id:'A',atUs:last.atUs+3,frameMapping:mapping(relay,'cancelA',D)});}
    const erasuresAfterCancel=R.tailState()?.retainedThrough;
    if(settle==='fault')c.send({type:'fault',source:1,atUs:last.atUs+4,reason:'readable_error',frameMapping:mapping(relay,'fault',D)});
    if(settle==='resume')for(let i=0;i<6;i++)await R.push(R.size);
    await settleTake(c,'B',settle==='timer'?'timer':'event',80000000);
    const b=finalOf(c,'B'),ob=place19(c,'B');
    await drain18(R);
    const ref=rawOutput(relay).map(v=>v|0);
    t.diagnostic(JSON.stringify({key:'S2',rate,bPress,aShape,settle,D0,D,readEnd:last.end,erasuresAfterCancel,A:full18(finalOf(c,'A')),B:full18(b),outsB:ob,suffixKept:ob.reduce((n,o)=>n+ovl(o,D,last.end),0)}));
    reasonsOk(c);pcmOk(c,ref);
    assert.ok(!turnPayloads(c).some(e=>e.id==='A'),'A is cancelled');
    if(bPress==='wide'){
      assert.equal(b?.type,'not-recorded','the existing wide-opening rejection stays unchanged');
      assert.equal(ob.length,0);
    }else{
      assert.equal(b?.type,'draft');
      assert.equal(exact18(b),last.end-D,'B retains its own exact suffix read before A pressed');
      assert.equal(unk18(b),0,'known suffix ownership needs no unknown marker');
    }
  });
}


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
for(const rate of r18rates(S_RATES))for(const aShape of ['none','same-D','d0-64'])for(const settle of ['event','timer','fault'])if(r18on('S9')){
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
    assert.equal(b?.type,'draft');
    assert.equal(exact18(b),last.end-D,'B retains its own exact suffix read before A pressed');
    assert.equal(unk18(b),0,'known suffix ownership needs no unknown marker');
  });
}

for(const rate of r18rates(S_RATES))test(`OWN19 ${rate} Hz A post-press rendered audio is fully erased`,async t=>{
  const R=relay18(t,rate),{c,relay}=R;
  for(let i=0;i<20;i++)await R.push(R.size);
  const press=R.renderedCount(),before=R.tail().reads.at(-1),u=Math.round(before.atUs-c.timeOriginUs)+1;
  armAt(c,relay,'A',u,u,press);grant(c,'A');
  for(let i=0;i<10;i++)await R.push(R.size);
  const end=R.renderedCount(),last=R.tail().reads.at(-1),at=c.effects.length;
  c.send({type:'cancel',id:'A',atUs:last.atUs+1,frameMapping:mapping(relay,'cancelA',end)});
  await relay.render(zeros(128),zeros(128));
  const erases=c.effects.slice(at).filter(e=>e.type==='erase').sort((a,b)=>a.first-b.first);
  let through=press;
  for(const e of erases){assert.ok(e.first<=through,'erasure leaves no rendered post-press hole');through=Math.max(through,e.end);}
  assert.ok(through>=end,'every rendered post-press sample is erased');
  assert.equal(finalOf(c,'A')?.type,'discarded');
  assert.equal(turnPayloads(c).some(e=>e.id==='A'),false);
  t.diagnostic(JSON.stringify({key:'OWN19',rate,press,end,pressReadEnd:before.end,cancelReadEnd:last.end,erases}));
});
