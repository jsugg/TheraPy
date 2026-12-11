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

// Q2 · prior cancels against the suffix. The last aligned input is split into three reads so that
// read ends R1 < R2 fall inside (D, readEnd). A1/A2 are pressed at the delivered end and cancelled
// right after a chosen read, so their erasures end at R1, R2 or readEnd (the cap). `below-D`
// cancels before the split, at a read end at or below D. B is then pressed D+128 into the stall.
// Oracle (ruling 2): B drafts with two unknowns iff readEnd > max(D, every rawEnd); otherwise B
// ends not-recorded with no payload. B never keeps PCM.
const Q2_SHAPES={'at-cap':[null,null,'A1'],'partial-then-cap':[null,'A1','A2'],'two-partial-then-cap':['A1','A2','A3']};
for(const rate of r18rates(R18_RATES))for(const shape of Object.keys(Q2_SHAPES))for(const ending of ['fault','release','interrupt','cut'])for(const trigger of ['event','timer'])if(r18on('Q2')){
  test(`Q2 ${rate} Hz ${shape} prior cancels, B pressed D+128, ${ending}, by ${trigger}`,async t=>{
    const R=relay18(t,rate),{c,relay}=R;
    for(let i=0;i<40;i++)await R.push(R.size);
    const a=align18(rate,R.consumed,R.size,R.size);assert.ok(a);
    const out=n=>Math.round(n*16000/rate),base=R.consumed,readEndP=out(base+a.x),sP=readEndP-a.D;
    const cut=T=>{for(let d=1;d<a.x;d++){const e=out(base+a.x-d);if(e<=T)return e>a.D?d:null;}return null;};
    const dA=cut(a.D+Math.max(1,Math.floor(sP/3))),dB=cut(a.D+Math.max(1,Math.floor(2*sP/3)));
    if(!dA||!dB||dA<=dB||out(base+a.x-dA)>=out(base+a.x-dB)){t.diagnostic(JSON.stringify({key:'Q2',rate,shape,skip:'no split',sP,x:a.x,dA,dB}));return;}
    const cancels=[];
    let pending=null;
    const press=id=>{const read=R.reads.at(-1),frame=R.renderedCount(),pressUs=Math.round(read.atUs-c.timeOriginUs)-2000;
      armAt(c,relay,id,pressUs,pressUs,frame);grant(c,id);pending=id;};
    const cancel=()=>{const read=R.reads.at(-1),id=pending;
      c.send({type:'cancel',id,atUs:read.atUs+1,frameMapping:mapping(relay,'cancel'+id,R.renderedCount())});
      cancels.push({id,readEnd:read.end,retained:R.tailState()?.retainedThrough,final:finalOf(c,id)?.type??null});pending=null;};
    const plan=Q2_SHAPES[shape];
    if(shape==='below-D'){press('A1');cancel();}
    const pieces=[a.x-dA,dA-dB,dB];
    for(let i=0;i<3;i++){
      if(plan[i]&&!pending)press(plan[i]);
      await R.push(pieces[i]);
      if(plan[i])cancel();
      if(plan[i+1])press(plan[i+1]);
    }
    const last=R.tail().reads.at(-1),D=R.renderedCount();
    assert.equal(R.tail().produced,D,'precondition: every converted sample is delivered');
    assert.equal(last.end,readEndP);assert.equal(D,a.D);
    const pressUs=Math.round(last.atUs-c.timeOriginUs)+1;
    armAt(c,relay,'B',pressUs,pressUs,D+128);grant(c,'B');
    endTake(c,relay,'B',ending,last.atUs+2,D+129);
    await settleTake(c,'B',trigger,80000000);
    const b=finalOf(c,'B'),ob=turnPayloads(c).find(e=>e.id==='B');
    await drain18(R);
    const ref=rawOutput(relay).map(v=>v|0);
    const bound=Math.max(D,...cancels.map(x=>x.readEnd)),owns=last.end>bound;
    t.diagnostic(JSON.stringify({key:'Q2',rate,shape,ending,trigger,D,readEnd:last.end,reads:R.reads.slice(-4).map(x=>x.end),cancels,bound,owns,clockFaults:clockFaults(c),
      B:full18(b),outs:outs18(c,'B'),others:['A1','A2','A3'].map(id=>full18(finalOf(c,id))?.type??null)}));
    reasonsOk(c);if(ending==='fault'&&b?.type==='draft')assert.equal(b.reason,'readable_error');
    pcmOk(c,ref);
    for(const id of ['A1','A2','A3'])assert.ok(!turnPayloads(c).some(e=>e.id===id),`${id} is cancelled`);
    assert.equal(ob?.pcm.length??0,0,'B keeps no PCM');
    if(owns){
      assert.equal(b?.type,'draft',`B owns [${bound},${last.end}); final is ${b?.type} ${b?.reason}`);
      assert.deepEqual(b.missingPcm,TWO_UNKNOWN);
    }else{
      assert.equal(b?.type,'not-recorded',`the suffix is cancelled through ${bound}; final is ${b?.type} ${b?.reason}`);
      assert.equal(ob,undefined);
    }
  });
}


// Q9 · ruling 2 with a retired erasure. A is pressed at the delivered end D after the last read and
// cancelled so that its erasure covers the whole suffix [D, readEnd). B is then pressed into the
// stall. Ruling 2: B ends not-recorded with no markers-only draft. Shapes differ only in whether
// A's erasure is still in source.erasures when B arms:
//   control-waiting   cancel mapped at D+64 (past the delivered end), B at D+128 at once (C17 shape)
//   mapped-at-D       cancel mapped at D (delivered), so the erasure retires in the cancel event
//   fill-then-press   cancel mapped at D+64, then 128 frames of fill are reported (control: the
//                     erasure is still listed when B arms), B at D+256 (estimate D+128)
//   unmapped-deadline cancel without a frame mapping; the 11 s erasure deadline passes; B at D+128
//   refused-deadline  A's policy is refused; the erasure deadline passes; B at D+128
//   fill-then-cancel  128 frames of fill are reported, then A is cancelled at D+64 (control: the
//                     erasure is still listed when B arms); B at D+256
//   mapped-below-D    A is pressed at D-640 and cancelled after the last read at frame D-64 (the
//                     renderer trails the reader), so rawEnd is the read end and the erasure retires
//                     in the cancel event; B at D+128
//   *-deadline-fill   as the deadline shapes, with the renderer reporting stall fill for the 12 s,
//                     and B pressed 128 frames past the reported fill
//   *-real            as the deadline shapes, with B's press frame advanced by the elapsed time
const Q9_SHAPES=['control-waiting','mapped-at-D','fill-then-press','unmapped-deadline','refused-deadline','fill-then-cancel','unmapped-deadline-real','refused-deadline-real','mapped-below-D','unmapped-deadline-fill','refused-deadline-fill'];
for(const rate of r18rates(R18_RATES))for(const shape of Q9_SHAPES)for(const ending of ['fault','release','interrupt','cut'])for(const trigger of ['event','timer'])if(r18on('Q9')){
  test(`Q9 ${rate} Hz A cancelled over the suffix (${shape}), B pressed into the stall, ${ending}, by ${trigger}`,async t=>{
    const R=relay18(t,rate),{c,relay}=R;
    for(let i=0;i<40;i++)await R.push(R.size);
    const a=align18(rate,R.consumed,R.size);assert.ok(a);if(a.x)await R.push(a.x);
    const last=R.tail().reads.at(-1),D=R.renderedCount();
    assert.equal(R.tail().produced,D);assert.ok(last.end>D);
    const pressUs=Math.round(last.atUs-c.timeOriginUs);
    if(shape==='mapped-below-D')armAt(c,relay,'A',pressUs-40000,pressUs-40000,D-640);else armAt(c,relay,'A',pressUs,pressUs,D);
    if(shape==='fill-then-cancel')await relay.render(zeros(128),zeros(128));
    if(shape.startsWith('refused-deadline')){c.send({type:'promote',id:'A'});c.send({type:'policy',id:'A',granted:false,atUs:last.atUs+1});}
    else{
      grant(c,'A');
      const frameMapping=shape==='mapped-at-D'?mapping(relay,'cancelA',D):shape==='mapped-below-D'?mapping(relay,'cancelA',D-64):shape.startsWith('unmapped-deadline')?undefined:mapping(relay,'cancelA',D+64);
      c.send({type:'cancel',id:'A',atUs:last.atUs+1,...(frameMapping?{frameMapping}:{})});
    }
    const afterCancel=R.tailState()?.retainedThrough;
    let bFrame=D+128;
    if(shape==='fill-then-press'){await relay.render(zeros(128),zeros(128));bFrame=D+256;}
    if(shape==='fill-then-cancel')bFrame=D+256;
    let fill=0;
    if(shape.endsWith('-fill'))for(let s=0;s<100;s++){await relay.render(zeros(1920),zeros(1920));fill+=1920;await c.advance(120);}
    else if(shape.includes('deadline'))for(let s=0;s<120;s++)await c.advance(100);
    if(shape.endsWith('-fill'))bFrame=D+fill+128;
    if(shape.endsWith('-real'))bFrame=D+Math.round((performance.now()*1000-(last.atUs-c.timeOriginUs))*16000/1e6);
    const beforeB=R.tailState()?.retainedThrough;
    const bUs=Math.round(c.timeOriginUs+performance.now()*1000-c.timeOriginUs);
    armAt(c,relay,'B',Math.max(pressUs+2,bUs),Math.max(pressUs+2,bUs),bFrame);grant(c,'B');
    endTake(c,relay,'B',ending,c.timeOriginUs+Math.max(pressUs+3,bUs+1),bFrame+1);
    await settleTake(c,'B',trigger,80000000);
    const b=finalOf(c,'B'),ob=turnPayloads(c).find(e=>e.id==='B');
    await drain18(R);
    const ref=rawOutput(relay).map(v=>v|0);
    t.diagnostic(JSON.stringify({key:'Q9',rate,shape,ending,trigger,D,readEnd:last.end,afterCancel,beforeB,bFrame,fill,A:full18(finalOf(c,'A')),B:full18(b),outsB:outs18(c,'B')}));
    reasonsOk(c);pcmOk(c,ref);
    assert.ok(!turnPayloads(c).some(e=>e.id==='A'),'A is cancelled');
    assert.equal(b?.type,'not-recorded',`A's cancelled suffix [${D},${last.end}) is not B's; final is ${b?.type} ${b?.reason} ${JSON.stringify(b?.missingPcm)}`);
    assert.equal(ob,undefined,'no markers-only draft');
  });
}

for(const rate of r18rates(R18_RATES))for(const retired of ['mapped','deadline','refused'])for(const k of [0,1,8])for(const ending of ['fault','release','interrupt','cut']){
  test(`R18 ${rate} Hz retired ${retired} cancellation, B D+${k}, ${ending}`,async t=>{
    const R=relay18(t,rate),{c,relay}=R;
    for(let i=0;i<40;i++)await R.push(R.size);
    const a=align18(rate,R.consumed,R.size);assert.ok(a);if(a.x)await R.push(a.x);
    const last=R.tail().reads.at(-1),D=R.renderedCount(),pressUs=Math.round(last.atUs-c.timeOriginUs);
    armAt(c,relay,'A',pressUs,pressUs,D);
    if(retired==='refused'){c.send({type:'promote',id:'A'});c.send({type:'policy',id:'A',granted:false,atUs:last.atUs+1});}
    else {grant(c,'A');c.send({type:'cancel',id:'A',atUs:last.atUs+1,...(retired==='mapped'?{frameMapping:mapping(relay,'cancelA',D)}:{})});}
    if(retired!=='mapped')for(let n=0;n<120;n++)await c.advance(100);
    const now=Math.round(performance.now()*1000),bUs=Math.max(pressUs+2,now);
    armAt(c,relay,'B',bUs,bUs,D+k);grant(c,'B');
    endTake(c,relay,'B',ending,c.timeOriginUs+bUs+1,D+k+1);
    await settleTake(c,'B','event',80000000);
    const b=finalOf(c,'B'),ob=turnPayloads(c).find(e=>e.id==='B');
    t.diagnostic(JSON.stringify({key:'R18',rate,retired,k,ending,D,readEnd:last.end,B:full18(b),pcm:ob?.pcm.length??0,exact:exact18(b)}));
    assert.equal(b?.type,'not-recorded','a removed cancellation excludes every native tail path');
    assert.equal(ob,undefined,'no PCM, exact omission or unknown marker claims cancelled raw input');
  });
}

for(const rate of r18rates(R18_RATES))test(`EDGE18 ${rate} Hz retired A before two later holds`,async t=>{
 const R=relay18(t,rate),{c,relay}=R;
 for(let i=0;i<40;i++)await R.push(R.size);
 const a=align18(rate,R.consumed,R.size);if(a.x)await R.push(a.x);
 const last=R.tail().reads.at(-1),D=R.renderedCount(),u=Math.round(last.atUs-c.timeOriginUs);
 armAt(c,relay,'A',u,u,D);grant(c,'A');
 c.send({type:'cancel',id:'A',atUs:last.atUs+1,frameMapping:mapping(relay,'cancelA',D)});
 armAt(c,relay,'B',u+2,u+2,D+128);grant(c,'B');
 endTake(c,relay,'B','release',last.atUs+3,D+200);
 armAt(c,relay,'C',u+4,u+4,D+256);grant(c,'C');
 await settleTake(c,'B','event',80000000);
 const b=finalOf(c,'B');t.diagnostic(JSON.stringify({key:'EDGE18',rate,D,readEnd:last.end,B:full18(b),outs:outs18(c,'B')}));
 assert.equal(b?.type,'not-recorded','no old early-return marker may claim the removed cancellation');
});

for(const rate of r18rates(R18_RATES))for(const ending of ['release','fault']){
 test(`KEEP18 ${rate} Hz earlier B owns D-1 before A cancels at D, ${ending}`,async t=>{
  const R=relay18(t,rate),{c,relay}=R;
  for(let i=0;i<40;i++)await R.push(R.size);
  const a=align18(rate,R.consumed,R.size);assert.ok(a);if(a.x)await R.push(a.x);
  const last=R.tail().reads.at(-1),D=R.renderedCount(),pressUs=Math.round(last.atUs-c.timeOriginUs);
  armAt(c,relay,'B',pressUs-4,pressUs-4,D-1);grant(c,'B');
  c.send({type:'release',id:'B',atUs:last.atUs-3,frameMapping:mapping(relay,'endB',D)});
  armAt(c,relay,'A',pressUs-2,pressUs-2,D);grant(c,'A');
  c.send({type:'cancel',id:'A',atUs:last.atUs+1,frameMapping:mapping(relay,'cancelA',D)});
  if(ending==='fault')c.send({type:'fault',source:1,atUs:last.atUs+2,reason:'readable_error',frameMapping:mapping(relay,'fault',D)});
  await settleTake(c,'B','event',80000000);
  const b=finalOf(c,'B'),ob=turnPayloads(c).find(e=>e.id==='B');
  const reference=rawOutput(relay).map(v=>v|0).slice(D-1,D);
  t.diagnostic(JSON.stringify({key:'KEEP18',rate,ending,D,readEnd:last.end,B:full18(b),pcm:ob?.pcm,reference}));
  assert.equal(b.type,'draft');assert.equal(ob.first,D-1);assert.equal(ob.end,D);
  assert.deepEqual(ob.pcm,reference,'the legitimate pre-cancel sample stays byte-identical');
  assert.equal(exact18(b),0,'the cancelled suffix is not counted as missing');
  assert.equal(unk18(b),0,'the cancelled suffix is not inside an unknown span');
 });
}
