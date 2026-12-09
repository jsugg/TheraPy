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

// Z1 (F12-1): the read at the end is still pending (late label 25 ms, late label 40 ms, or a gated
// counter receipt) when a cut, interrupt, release or explicit fault arrives at the read time −1/0/+1 µs.
// '+1' adds a later read in the same pending state; 'catchup' adds an on-schedule read that settles it.
// Oracle: the source's read end at the end time; every kept sample equals the real signal.
for(const rate of [16000,22050,44100,48000,96000])for(const kind of ['label25','label40','counter'])
for(const ending of ['interrupt','cut','release','fault'])for(const later of ['','+1','catchup'])for(const off of [-1,0,1]){
  if(kind==='counter'&&later==='catchup')continue;
  test(`Z1 ${rate} Hz ${kind} pending, ${ending}${later?' '+later:''} at read${off<0?off:'+'+off}us`,async t=>{
    let holding=false;const replies=[];
    const opts=kind==='counter'?{counters:true,routeCount:reply=>holding?replies.push(reply):reply()}:{};
    const r=laggedRelayWith(t,rate,opts),{c,relay}=r,pcm=rawSignal(90*r.size);
    const hold=ending==='release';
    if(hold){armAt(c,relay,'R',0,0,0);grant(c,'R');}
    for(let i=0;i<20;i++)await r.step(pcm,0);
    if(!hold){c.send({type:'arm',id:'R',mode:'auto',owner:'o',session:'s',pressUs:c.timeOriginUs+200000,deliveredUs:c.timeOriginUs+200000,pressSample:r.renderedCount()});grant(c,'R');}
    for(let i=20;i<40;i++)await r.step(pcm,0);
    await pushRange(c,relay,rate,pcm,40,49);
    if(kind==='counter')holding=true;
    const shift=kind==='label25'?25000:kind==='label40'?40000:10000;
    await pushOne(c,relay,rate,pcm,49,shift);
    const reads=r.tail().reads.map(x=>({...x})),last=reads.at(-1);
    const pending=r.tail().packets.has(last.ordinal);
    const atUs=last.atUs+off,expected=ordinalEnd(reads,atUs);
    if(ending==='interrupt')c.send({type:'interrupt',atUs});
    else if(ending==='cut')c.send({type:'draft',id:'R',atUs,frameMapping:mapping(relay,'cut',expected)});
    else if(ending==='release')c.send({type:'release',id:'R',atUs,frameMapping:mapping(relay,'release',expected)});
    else c.send({type:'fault',source:1,atUs,reason:'readable_error',frameMapping:mapping(relay,'fault',expected)});
    if(later==='+1')await pushOne(c,relay,rate,pcm,50,shift);
    if(later==='catchup')await pushOne(c,relay,rate,pcm,50,0);
    const pendingAtDraft=[...r.tail().packets.keys()];
    // A release's publication end carries its tail allowance, which covers every later read here.
    const owned=ending==='release'?r.tail().reads.at(-1).end:expected;
    if(!finalOf(c,'R'))c.send({type:'deadline',id:'R',atUs:c.timeOriginUs+20000000});
    const fin=finalOf(c,'R'),out=turnPayloads(c).find(e=>e.id==='R'),all=offlineOf(pcm,rate);
    const w=out?walk(fin,out.pcm,all,out.first):null;
    t.diagnostic(JSON.stringify({rate,kind,ending,later,off,pending,expected,owned,readEnd:last.end,pendingAtDraft,out:out&&[out.first,out.end],missing:fin?.missingPcm,reason:fin?.reason,covered:w}));
    assert.ok(pending,'the read at the end is pending');
    assert.equal(fin?.type,'draft');assert.ok(fin.reason,'non-null reason');
    if(ending==='fault')assert.equal(fin.reason,'readable_error','explicit fault is sticky');
    assert.ok(out,'draft PCM present');
    assert.equal(w.firstMismatch,null,'every kept sample is the real signal');
    // An end whose pending read has an unsettled located guess may be marked unknown instead (no count).
    if(!(kind==='label40'&&unknowns(fin).length&&!exactSum(fin)))assert.equal(w.end,owned,`PCM plus exact omissions end ${owned-w.end} short of the owned read end`);
    assert.ok(!unknowns(fin).length||!exactSum(fin),'no exact count beside an unknown marker');
  });
}

// Z2h: hands-free A (exact press sample) and hold A, with a hold or hands-free B, at S±1 and N±1.
for(const rate of [16000,44100,48000])for(const aMode of ['auto','hold'])for(const bMode of ['auto','hold'])for(const pos of ['S-1','S','S+1','N-1','N','N+1']){
  test(`Z2h ${rate} Hz A ${aMode}, B ${bMode} at ${pos}`,async t=>{
    const c=nativeRelay(t),relay=c.attach(1),size=rate/100,pcm=rawSignal(40*size);
    if(aMode==='hold'){armAt(c,relay,'A',0,0,0);grant(c,'A');}
    else{c.send({type:'arm',id:'A',mode:'auto',owner:'o',session:'s',pressUs:c.timeOriginUs,deliveredUs:c.timeOriginUs,pressSample:0});grant(c,'A');}
    for(let i=0;i<6;i++){await relay.push(rate,pcm.subarray(i*size,(i+1)*size),i*10000);await c.advance(10);if(i<4)await relay.play();}
    const S=supportedOf(pcm,rate,6),N=960,[base,delta]=pos.match(/^([A-Z]+)([+-]\d+)?$/).slice(1),F={S,N}[base]+Number(delta??0);
    if(aMode==='hold')c.send({type:'release',id:'A',atUs:c.timeOriginUs+60000,frameMapping:mapping(relay,'releaseA',F)});
    else c.send({type:'release',id:'A',releaseSample:F});
    if(bMode==='hold'){armAt(c,relay,'B',60000,60000,F);grant(c,'B');}
    else{c.send({type:'arm',id:'B',mode:'auto',owner:'o',session:'s',pressUs:c.timeOriginUs+60000,deliveredUs:c.timeOriginUs+60000,pressSample:F});grant(c,'B');}
    c.send({type:'deadline',id:'A',atUs:c.timeOriginUs+11000000});
    const a=draftOf(c,'A'),outA=turnPayloads(c).find(e=>e.id==='A');
    for(let i=6;i<8;i++)await feedPacket(c,relay,rate,pcm.subarray(i*size,(i+1)*size),i*10000);
    if(bMode==='hold')c.send({type:'release',id:'B',atUs:c.timeOriginUs+80000,frameMapping:mapping(relay,'releaseB',1280)});
    else c.send({type:'release',id:'B',releaseSample:1280});
    c.send({type:'source-cutoff',source:1,hardRelayCutoff:true,frameMapping:mapping(relay,'cutoff',1280)});await relay.close();
    if(!finalOf(c,'B'))c.send({type:'deadline',id:'B',atUs:c.timeOriginUs+20000000});
    const all=streamRef(pcm,rate),cap8=streamRef(pcm.subarray(0,8*size),rate),outB=turnPayloads(c).find(e=>e.id==='B'),b=finalOf(c,'B');
    const wA=outA?walk(a,outA.pcm,all,outA.first):null;
    t.diagnostic(JSON.stringify({rate,aMode,bMode,pos,S,N,F,A:outA&&[outA.first,outA.end],missingA:a?.missingPcm,coveredA:wA,B:outB&&[outB.type,outB.first,outB.end],missingB:b?.missingPcm}));
    assert.ok(a&&outA);assert.equal(wA.firstMismatch,null);
    assert.ok(outB);assert.deepEqual(Array.from(outB.pcm),cap8.slice(outB.first,outB.end),'B PCM is real (final flush at the cutoff)');
    assert.ok(outA.end<=outB.first,'no double ownership');
    assert.ok(wA.end<=outB.first,'no exact claim on B');
    assert.ok(!(unknowns(a).length&&exactSum(a)),'no exact count beside an unknown marker');
    if(wA.end<outB.first)assert.ok(unknowns(a).length||unknowns(b).length,`[${wA.end},${outB.first}) unmarked`);
    assert.ok(wA.end<=F,'nothing past A\'s publication end');
  });
}

// Z1r (F12-1 at off-grid rates): 10 ms packets of floor(rate/100) frames, labels from the frame count,
// so per-packet output is fractional and per-epoch rounding matters.
for(const rate of [15999,16001,44099,44101,47999,48001])for(const kind of ['label25','label40','counter'])for(const ending of ['interrupt','cut','release','fault'])for(const later of ['','+1']){
  test(`Z1r ${rate} Hz ${kind} pending, ${ending}${later?' '+later:''}`,async t=>{
    let holding=false;const replies=[];
    const opts=kind==='counter'?{counters:true,routeCount:reply=>holding?replies.push(reply):reply()}:{};
    const r=laggedRelayWith(t,rate,opts),{c,relay}=r,size=Math.floor(rate/100),pcm=rawSignal(90*size);
    const label=i=>Math.round(i*size*1e6/rate);
    const push=async(i,shift=0,render=true)=>{await relay.push(rate,pcm.subarray(i*size,(i+1)*size),label(i)+shift);await c.advance(10);if(render)await r.playTo(relay.written.length);};
    const hold=ending==='release';
    if(hold){armAt(c,relay,'R',0,0,0);grant(c,'R');}
    for(let i=0;i<20;i++)await push(i);
    if(!hold){c.send({type:'arm',id:'R',mode:'auto',owner:'o',session:'s',pressUs:c.timeOriginUs+200000,deliveredUs:c.timeOriginUs+200000,pressSample:r.renderedCount()});grant(c,'R');}
    for(let i=20;i<40;i++)await push(i);
    for(let i=40;i<49;i++)await push(i,0,false);
    if(kind==='counter')holding=true;
    const shift=kind==='label25'?25000:kind==='label40'?40000:10000;
    await push(49,shift,false);
    const last=r.tail().reads.at(-1),atUs=last.atUs,pending=r.tail().packets.has(last.ordinal);
    if(ending==='interrupt')c.send({type:'interrupt',atUs});
    else if(ending==='cut')c.send({type:'draft',id:'R',atUs,frameMapping:mapping(relay,'cut',last.end)});
    else if(ending==='release')c.send({type:'release',id:'R',atUs,frameMapping:mapping(relay,'release',last.end)});
    else c.send({type:'fault',source:1,atUs,reason:'readable_error',frameMapping:mapping(relay,'fault',last.end)});
    if(later)await push(50,shift,false);
    const owned=ending==='release'?r.tail().reads.at(-1).end:last.end;
    if(!finalOf(c,'R'))c.send({type:'deadline',id:'R',atUs:c.timeOriginUs+20000000});
    // Oracle: the protected converter run continuously over the whole clip (the offline convolution
    // is not the converter's design when upsampling).
    const fin=finalOf(c,'R'),out=turnPayloads(c).find(e=>e.id==='R'),all=streamRef(pcm,rate),w=out?walk(fin,out.pcm,all,out.first):null;
    t.diagnostic(JSON.stringify({rate,kind,ending,later,pending,readEnd:last.end,owned,out:out&&[out.first,out.end],missing:fin?.missingPcm,reason:fin?.reason,covered:w}));
    assert.ok(pending);assert.equal(fin?.type,'draft');assert.ok(fin.reason);assert.ok(out);
    assert.equal(w.firstMismatch,null,'every kept sample is the real signal');
    if(!(kind==='label40'&&unknowns(fin).length&&!exactSum(fin)))assert.equal(w.end,owned,`PCM plus exact omissions end ${owned-w.end} short of the owned read end`);
  });
}

const mismatches=(pcm,ref,first)=>{let n=0,at=null;for(let k=0;k<pcm.length;k++)if(pcm[k]!==ref[first+k]){n++;at??=first+k;}return {n,at};};
// W1: a raw label that jumps more than RAW_BURST_US (32 ms) and has not caught up when the take ends.
// 'catchup': the next read is on schedule, so the relay converts continuously (the designed rebuffering
// case). 'sustained': later reads keep the shift, so the relay locates a timestamp loss. The draft is
// compared with the real signal and with what the relay itself finally emits for the same indices.
for(const rate of [22050,44100,48000,96000])for(const gapMs of [33,40,60])for(const settle of ['catchup','sustained'])for(const ending of ['interrupt','cut','release','fault']){
  test(`W1 ${rate} Hz label +${gapMs} ms pending, ${ending}, then ${settle}`,async t=>{
    const r=laggedRelayWith(t,rate,{}),{c,relay}=r,pcm=rawSignal(90*r.size),shift=gapMs*1000;
    const hold=ending==='release';
    if(hold){armAt(c,relay,'R',0,0,0);grant(c,'R');}
    for(let i=0;i<20;i++)await r.step(pcm,0);
    if(!hold){c.send({type:'arm',id:'R',mode:'auto',owner:'o',session:'s',pressUs:c.timeOriginUs+200000,deliveredUs:c.timeOriginUs+200000,pressSample:r.renderedCount()});grant(c,'R');}
    for(let i=20;i<40;i++)await r.step(pcm,0);
    await pushRange(c,relay,rate,pcm,40,49);
    await pushOne(c,relay,rate,pcm,49,shift);
    const last=r.tail().reads.at(-1),atUs=last.atUs,pending=r.tail().packets.has(last.ordinal);
    if(ending==='interrupt')c.send({type:'interrupt',atUs});
    else if(ending==='cut')c.send({type:'draft',id:'R',atUs,frameMapping:mapping(relay,'cut',last.end)});
    else if(ending==='release')c.send({type:'release',id:'R',atUs,frameMapping:mapping(relay,'release',last.end)});
    else c.send({type:'fault',source:1,atUs,reason:'readable_error',frameMapping:mapping(relay,'fault',last.end)});
    const early=finalOf(c,'R');
    if(!early)c.send({type:'deadline',id:'R',atUs:c.timeOriginUs+20000000});
    const fin=finalOf(c,'R'),out=turnPayloads(c).find(e=>e.id==='R');
    for(let i=50;i<60;i++)await pushOne(c,relay,rate,pcm,i,settle==='catchup'?0:shift);
    await relay.eof();await c.advance(2000);
    const emitted=rawOutput(relay),all=offlineOf(pcm,rate);
    const vsSignal=out?mismatches(out.pcm,all,out.first):null,vsRelay=out?mismatches(out.pcm,emitted,out.first):null;
    t.diagnostic(JSON.stringify({rate,gapMs,settle,ending,pending,readEnd:last.end,out:out&&[out.first,out.end],missing:fin?.missingPcm,reason:fin?.reason,vsSignal,vsRelay,emitted:emitted.length}));
    assert.ok(pending,'the read at the end is staged');
    assert.equal(fin?.type,'draft');assert.ok(out);
    assert.equal(vsRelay.n,0,`${vsRelay.n} kept samples from ${vsRelay.at} differ from what the relay emits for them`);
  });
}

// W2: a hands-free successor's lookback against the predecessor's exact trailing entry. A ends at F
// (hold release or hands-free endpoint), B is hands-free with press sample F. A drafts before B.
for(const rate of [16000,22050,44100,48000,96000])for(const aMode of ['hold','auto'])for(const pos of ['S-1','S','S+1','N-1','N'])for(const ending of ['draft','publication']){
  test(`W2 ${rate} Hz A ${aMode} ends at ${pos}, hands-free B ${ending}`,async t=>{
    const c=nativeRelay(t),relay=c.attach(1),size=rate/100,pcm=rawSignal(40*size);
    if(aMode==='hold'){armAt(c,relay,'A',0,0,0);grant(c,'A');}
    else{c.send({type:'arm',id:'A',mode:'auto',owner:'o',session:'s',pressUs:c.timeOriginUs,deliveredUs:c.timeOriginUs,pressSample:0});grant(c,'A');}
    for(let i=0;i<6;i++){await relay.push(rate,pcm.subarray(i*size,(i+1)*size),i*10000);await c.advance(10);if(i<4)await relay.play();}
    const S=supportedOf(pcm,rate,6),N=960,[base,delta]=pos.match(/^([A-Z]+)([+-]\d+)?$/).slice(1),F={S,N}[base]+Number(delta??0);
    if(aMode==='hold')c.send({type:'release',id:'A',atUs:c.timeOriginUs+60000,frameMapping:mapping(relay,'releaseA',F)});
    else c.send({type:'release',id:'A',releaseSample:F});
    c.send({type:'arm',id:'B',mode:'auto',owner:'o',session:'s',pressUs:c.timeOriginUs+60000,deliveredUs:c.timeOriginUs+60000,pressSample:F});grant(c,'B');
    c.send({type:'deadline',id:'A',atUs:c.timeOriginUs+11000000});
    const a=draftOf(c,'A'),outA=turnPayloads(c).find(e=>e.id==='A');
    for(let i=6;i<8;i++)await feedPacket(c,relay,rate,pcm.subarray(i*size,(i+1)*size),i*10000);
    c.send({type:'release',id:'B',releaseSample:1280});
    if(ending==='publication'){
      c.send({type:'input-barrier',atUs:c.timeOriginUs+500000});
      for(let i=8;i<40;i++)await feedPacket(c,relay,rate,pcm.subarray(i*size,(i+1)*size),i*10000);
      await relay.render(zeros(128),zeros(128));
    }else{c.send({type:'source-cutoff',source:1,hardRelayCutoff:true,frameMapping:mapping(relay,'cutoff',1280)});try{await relay.close();}catch{}}
    if(!finalOf(c,'B'))c.send({type:'deadline',id:'B',atUs:c.timeOriginUs+20000000});
    const outB=turnPayloads(c).find(e=>e.id==='B'),b=finalOf(c,'B'),all=streamRef(pcm,rate);
    const wA=walk(a,outA.pcm,all,outA.first);
    t.diagnostic(JSON.stringify({rate,aMode,pos,ending,S,N,F,A:[outA.first,outA.end],missingA:a.missingPcm,coveredA:wA,B:outB&&[outB.type,outB.first,outB.end],missingB:b?.missingPcm}));
    assert.equal(wA.firstMismatch,null);assert.ok(outB,'B emits');
    assert.ok(outA.end<=outB.first,'no PCM held twice');
    assert.ok(wA.end<=outB.first,`A's exact omissions reach ${wA.end}; B holds PCM from ${outB.first}`);
  });
}

// W2b: as W2, with the hands-free successor pressed 0, 100 or 1000 samples after A's end (inside its
// 400 ms lookback). A ends at the nominal read end 960.
for(const rate of [44100,48000])for(const gap of [0,100,1000])for(const ending of ['draft','publication']){
  test(`W2b ${rate} Hz hands-free B pressed ${gap} after A's end, ${ending}`,async t=>{
    const c=nativeRelay(t),relay=c.attach(1),size=rate/100,pcm=rawSignal(40*size);
    armAt(c,relay,'A',0,0,0);grant(c,'A');
    for(let i=0;i<6;i++){await relay.push(rate,pcm.subarray(i*size,(i+1)*size),i*10000);await c.advance(10);if(i<4)await relay.play();}
    c.send({type:'release',id:'A',atUs:c.timeOriginUs+60000,frameMapping:mapping(relay,'releaseA',960)});
    c.send({type:'deadline',id:'A',atUs:c.timeOriginUs+11000000});
    const a=draftOf(c,'A'),outA=turnPayloads(c).find(e=>e.id==='A');
    c.send({type:'arm',id:'B',mode:'auto',owner:'o',session:'s',pressUs:c.timeOriginUs+60000,deliveredUs:c.timeOriginUs+60000,pressSample:960+gap});grant(c,'B');
    for(let i=6;i<16;i++)await feedPacket(c,relay,rate,pcm.subarray(i*size,(i+1)*size),i*10000);
    c.send({type:'release',id:'B',releaseSample:2400});
    if(ending==='publication'){
      c.send({type:'input-barrier',atUs:c.timeOriginUs+500000});
      for(let i=16;i<40;i++)await feedPacket(c,relay,rate,pcm.subarray(i*size,(i+1)*size),i*10000);
      await relay.render(zeros(128),zeros(128));
    }else{c.send({type:'source-cutoff',source:1,hardRelayCutoff:true,frameMapping:mapping(relay,'cutoff',2560)});try{await relay.close();}catch{}}
    if(!finalOf(c,'B'))c.send({type:'deadline',id:'B',atUs:c.timeOriginUs+20000000});
    const outB=turnPayloads(c).find(e=>e.id==='B'),all=streamRef(pcm,rate),wA=walk(a,outA.pcm,all,outA.first);
    t.diagnostic(JSON.stringify({rate,gap,ending,A:[outA.first,outA.end],missingA:a.missingPcm,coveredA:wA,B:outB&&[outB.type,outB.first,outB.end]}));
    assert.ok(outB,'B emits');
    assert.ok(wA.end<=outB.first,`A's exact omissions reach ${wA.end}; B holds PCM from ${outB.first}`);
  });
}

for(const rate of [22050,44100,48000,96000]){
  test(`W1u ${rate} Hz unsettled located label retains only settled PCM and unknown extent`,async t=>{
    const r=laggedRelayWith(t,rate,{}),{c,relay}=r,pcm=rawSignal(60*r.size);
    armAt(c,relay,'R',0,0,0);grant(c,'R');
    for(let i=0;i<20;i++)await r.step(pcm,0);
    await pushRange(c,relay,rate,pcm,20,49);
    await pushOne(c,relay,rate,pcm,49,40000);
    assert.ok(r.tail().packets.has(50),'the located label is still unsettled');
    const atUs=r.tail().reads.at(-1).atUs;
    c.send({type:'fault',source:1,atUs,reason:'readable_error',frameMapping:mapping(relay,'fault',8000)});
    const out=turnPayloads(c).find(e=>e.id==='R'),fin=finalOf(c,'R');
    const settled=new PcmResampler(rate).push(floatToPcm16(pcm.subarray(0,49*r.size)));
    assert.equal(fin?.type,'draft');assert.equal(fin.reason,'readable_error');
    assert.equal(out.end,settled.length,'nothing after the settled support edge is copied');
    assert.deepEqual(out.pcm,Array.from(settled));
    assert.deepEqual(fin.missingPcm,[{first:out.pcm.length,end:out.pcm.length,unknown:true}],'an unsettled label never invents an exact count');
    t.diagnostic(JSON.stringify({rate,settledEnd:settled.length,out:[out.first,out.end],missing:fin.missingPcm}));
  });
}
