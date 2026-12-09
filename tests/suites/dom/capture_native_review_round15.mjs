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

// W1 (F14-1 at every rate): an aligner packet makes the relay's converted count a multiple of 640
// (a 160-sample relay block and a 128-frame quantum), so after playing everything the renderer has
// delivered every converted sample. Then either nothing more (late 'none': the end lacks only
// filter support) or a late label (+40/+200 ms, staged and unsettled) is read. The take ends at that
// read by release, interrupt, page cut, explicit fault or hard cutoff; it drafts by event or by core
// timers only. Oracle: kept PCM is the relay's; with no unknown marker, PCM plus exact omissions
// reach the read end.
const W_RATES=[8000,11025,15999,16000,16001,22050,24000,32000,44100,48000,96000];
function alignSize(rate,consumed,size){
  const r=new PcmResampler(rate);
  for(let x=1;x<=3*size;x++){
    const out=rate===16000?consumed+x:(r.consumed=consumed,r.supportedOutputCount(x));
    if(out%640===0)return x;
  }
  return size;
}
for(const rate of W_RATES)for(const late of ['none'])for(const ending of ['release','interrupt','cut','fault','cutoff'])for(const trigger of ['event','timer']){
  if(ending==='cutoff'&&late!=='none')continue;
  test(`W1 ${rate} Hz late ${late}, ${ending}, drafted by ${trigger}`,async t=>{
    const r=laggedRelayWith(t,rate,{}),{c,relay}=r,size=Math.floor(rate/100),pcm=rawSignal(120*size);
    let consumed=0;
    const push=async(n,sh=0,play=true)=>{await relay.push(rate,pcm.subarray(consumed,consumed+n),Math.round(consumed*1e6/rate)+sh);consumed+=n;await c.advance(10);if(play)await r.playTo(relay.written.length);};
    const hold=ending==='release';
    if(hold){armAt(c,relay,'R',0,0,0);grant(c,'R');}
    for(let i=0;i<20;i++)await push(size);
    if(!hold){c.send({type:'arm',id:'R',mode:'auto',owner:'o',session:'s',pressUs:c.timeOriginUs+200000,deliveredUs:c.timeOriginUs+200000,pressSample:r.renderedCount()});grant(c,'R');}
    for(let i=20;i<40;i++)await push(size);
    await push(alignSize(rate,consumed,size));
    if(late!=='none')await push(size,late*1000,false);
    const last=r.tail().reads.at(-1),atUs=last.atUs,produced=r.tail().produced,rendered=r.renderedCount(),staged=[...r.tail().packets.keys()];
    const aligned=produced%640===0&&rendered===produced;
    if(ending==='release')c.send({type:'release',id:'R',atUs,frameMapping:mapping(relay,'release',last.end)});
    else if(ending==='interrupt')c.send({type:'interrupt',atUs});
    else if(ending==='cut')c.send({type:'draft',id:'R',atUs,frameMapping:mapping(relay,'cut',last.end)});
    else if(ending==='fault')c.send({type:'fault',source:1,atUs,reason:'readable_error',frameMapping:mapping(relay,'fault',last.end)});
    else{c.send({type:'source-cutoff',source:1,hardRelayCutoff:true,frameMapping:mapping(relay,'cutoff',last.end)});try{await relay.close();}catch{}}
    if(trigger==='timer')for(let s=0;s<130&&!finalOf(c,'R');s++)await c.advance(100);
    if(!finalOf(c,'R'))c.send({type:'deadline',id:'R',atUs:c.timeOriginUs+40000000});
    const fin=finalOf(c,'R'),out=turnPayloads(c).find(e=>e.id==='R'),capturedLength=consumed;
    let ref;
    if(ending==='cutoff')ref=streamRef(pcm.subarray(0,capturedLength),rate).map(v=>v|0);
    else{for(let i=0;i<10;i++)await push(size,0,false);await relay.eof();await c.advance(2000);ref=rawOutput(relay);}
    const w=out?walk(fin,out.pcm,ref,out.first):null,vsRef=out?mismatches(out.pcm,ref,out.first):null;
    t.diagnostic(JSON.stringify({rate,late,ending,trigger,aligned,produced,rendered,staged,readEnd:last.end,fin:summary(fin),covered:w,vsRef}));
    assert.equal(fin?.type,'draft',`final is ${fin?.type} ${fin?.reason}`);assert.ok(fin.reason,'non-null reason');
    if(ending==='fault')assert.equal(fin.reason,'readable_error','explicit fault is sticky');
    assert.ok(out,'draft PCM present');
    assert.equal(vsRef.n,0,`${vsRef.n} kept samples from ${vsRef.at} differ from the relay's output`);
    assert.ok(!unknowns(fin).length||!exactSum(fin),'no exact count beside an unknown marker');
    if(!unknowns(fin).length)assert.equal(w.end,last.end,`no unknown marker, and PCM plus exact omissions end ${last.end-w.end} short of the read end ${last.end}`);
  });
}

for(const rate of [16000,44100,48000])for(const pos of ['D-1','D','D+1','832','S-1','S','S+1','N-1','N','N+1','N+64'])for(const fill of [0,'after:64','before:64']){
  test(`L1 ${rate} Hz drafted B at ${pos}, fill ${fill}, carries its boundary uncertainty`,async t=>{
    const c=nativeRelay(t),relay=c.attach(1),size=rate/100,pcm=rawSignal(40*size),f=fill?64:0;
    armAt(c,relay,'A',0,0,0);grant(c,'A');
    let D=0;
    for(let i=0;i<6;i++){await relay.push(rate,pcm.subarray(i*size,(i+1)*size),i*10000);await c.advance(10);if(i<4){await relay.play();D=relay.written.reduce((n,x)=>n+x.numberOfFrames,0);}}
    if(fill==='before:64')await relay.render(zeros(f),zeros(f));
    const S=supportedOf(pcm,rate,6),N=960,[base,delta]=pos.match(/^([A-Z0-9]+)([+-]\d+)?$/).slice(1),at={D,S,N,'832':832}[base]+Number(delta??0),F=at+f;
    c.send({type:'release',id:'A',atUs:c.timeOriginUs+60000,frameMapping:mapping(relay,'releaseA',F)});
    armAt(c,relay,'B',60000,60000,F);grant(c,'B');
    c.send({type:'deadline',id:'A',atUs:c.timeOriginUs+11000000});
    const a=draftOf(c,'A'),outA=turnPayloads(c).find(e=>e.id==='A');
    if(fill==='after:64')await relay.render(zeros(f),zeros(f));
    for(let i=6;i<8;i++)await feedPacket(c,relay,rate,pcm.subarray(i*size,(i+1)*size),i*10000);
    c.send({type:'release',id:'B',atUs:c.timeOriginUs+80000,frameMapping:mapping(relay,'releaseB',1280+f)});
    await pushRange(c,relay,rate,pcm,8,40);
    c.send({type:'source-cutoff',source:1,hardRelayCutoff:true,frameMapping:mapping(relay,'cutoff',1280+f)});await relay.close();
    if(!finalOf(c,'B'))c.send({type:'deadline',id:'B',atUs:c.timeOriginUs+20000000});
    const b=finalOf(c,'B'),outB=turnPayloads(c).find(e=>e.id==='B'),all=streamRef(pcm,rate);
    assert.equal(b?.type,'draft');assert.ok(outB);
    assert.deepEqual(outA.pcm,all.slice(outA.first,outA.end));assert.deepEqual(outB.pcm,all.slice(outB.first,outB.end));
    assert.ok(outA.end<=outB.first,'metadata never changes PCM ownership');
    const uncertain=unknowns(a).some(g=>g.first===outA.pcm.length),leading=(b.missingPcm??[]).filter(g=>g.first===0&&g.end===0&&g.unknown===true);
    t.diagnostic(JSON.stringify({rate,pos,fill,D,S,F,trueB:at,A:[outA.first,outA.end],missingA:a.missingPcm,B:[outB.first,outB.end],missingB:b.missingPcm,uncertain,residual:Math.max(0,outA.end-at)}));
    assert.deepEqual(leading,uncertain?[{first:0,end:0,unknown:true}]:[],'a drafted successor states the same uncertainty as its predecessor');
    assert.equal((b.missingPcm??[]).some(g=>g.undeliveredSamples!==undefined),false,'boundary uncertainty never invents an exact count');
  });
}

for(const rate of [16000,44100,48000])for(const boundary of ['exact','uncovered'])for(const outcome of ['draft','publication','cancelled']){
  test(`L2 ${rate} Hz ${boundary} boundary, B ${outcome}, marker stays draft-only`,async t=>{
    let ledger;
    const accept=TurnLedger.prototype.accept;
    t.mock.method(TurnLedger.prototype,'accept',function(event){ledger=this;return accept.call(this,event);});
    const c=nativeRelay(t),relay=c.attach(1),size=rate/100,pcm=rawSignal(40*size),F=boundary==='exact'?128:832;
    armAt(c,relay,'A',0,0,0);grant(c,'A');
    for(let i=0;i<6;i++){await relay.push(rate,pcm.subarray(i*size,(i+1)*size),i*10000);await c.advance(10);if(i<4)await relay.play();}
    c.send({type:'release',id:'A',atUs:c.timeOriginUs+60000,frameMapping:mapping(relay,'releaseA',F)});
    armAt(c,relay,'B',60000,60000,F);grant(c,'B');
    c.send({type:'deadline',id:'A',atUs:c.timeOriginUs+11000000});
    const a=draftOf(c,'A'),outA=turnPayloads(c).find(e=>e.id==='A');
    assert.equal(unknowns(a).length>0,boundary==='uncovered','A records the boundary state at its own draft');
    if(outcome==='cancelled')c.send({type:'cancel',id:'B',atUs:c.timeOriginUs+80000,frameMapping:mapping(relay,'cancelB',1280)});
    else c.send({type:'release',id:'B',atUs:c.timeOriginUs+80000,frameMapping:mapping(relay,'releaseB',1280)});
    if(outcome==='publication')c.send({type:'input-barrier',atUs:c.timeOriginUs+500000});
    for(let i=6;i<8;i++)await feedPacket(c,relay,rate,pcm.subarray(i*size,(i+1)*size),i*10000);
    if(outcome==='draft')await pushRange(c,relay,rate,pcm,8,40);
    else{
      for(let i=8;i<40;i++)await feedPacket(c,relay,rate,pcm.subarray(i*size,(i+1)*size),i*10000);
      await relay.render(zeros(128),zeros(128));
    }
    if(outcome==='publication'){
      const proposal=c.effects.findLast(e=>e.id==='B'&&e.type==='publication');
      assert.ok(proposal);c.send({type:'published',id:'B',revision:proposal.revision});
    }
    if(outcome!=='publication'){
      c.send({type:'source-cutoff',source:1,hardRelayCutoff:true,frameMapping:mapping(relay,'cutoff',6400)});await relay.close();
    }
    if(outcome==='draft'&&!finalOf(c,'B'))c.send({type:'deadline',id:'B',atUs:c.timeOriginUs+20000000});
    const b=finalOf(c,'B'),outB=turnPayloads(c).find(e=>e.id==='B');
    assert.equal(b?.type,outcome==='cancelled'?'discarded':outcome);
    assert.equal(ledger.sourceForTurn('B'),null,'settlement releases the row and its metadata');
    if(outcome==='cancelled'){
      assert.equal(outB,undefined,'cancelled B emits no PCM');
      assert.equal(c.effects.some(e=>e.id==='B'&&['draft','publication','checkpoint'].includes(e.type)),false);
    }else{
      assert.ok(outB);assert.equal(outB.first,F);assert.ok(outA.end<=outB.first);
      assert.deepEqual(outB.pcm,streamRef(pcm,rate).slice(outB.first,outB.end),'row metadata changes no sample');
      if(outcome==='publication')assert.equal(Object.hasOwn(b,'missingPcm'),false,'publication carries no draft metadata');
      else assert.deepEqual((b.missingPcm??[]).filter(g=>g.first===0&&g.unknown===true),boundary==='uncovered'?[{first:0,end:0,unknown:true}]:[],
        'later frame resolution cannot erase uncertainty already kept by A');
    }
    t.diagnostic(JSON.stringify({rate,boundary,outcome,F,A:[outA.first,outA.end],missingA:a.missingPcm,B:outB&&[outB.first,outB.end],missingB:b.missingPcm}));
  });
}

for(const rate of [16000,44100,48000]){
  test(`L3 ${rate} Hz a non-recorded silent predecessor transfers no uncertainty`,async t=>{
    const c=nativeRelay(t),relay=c.attach(1),size=rate/100,pcm=rawSignal(40*size);pcm.fill(0,0,6*size);
    armAt(c,relay,'A',0,0,0);grant(c,'A');
    for(let i=0;i<6;i++){await relay.push(rate,pcm.subarray(i*size,(i+1)*size),i*10000);await c.advance(10);if(i<4)await relay.play();}
    c.send({type:'release',id:'A',atUs:c.timeOriginUs+60000,frameMapping:mapping(relay,'releaseA',832)});
    armAt(c,relay,'B',60000,60000,832);grant(c,'B');
    c.send({type:'deadline',id:'A',atUs:c.timeOriginUs+11000000});
    assert.equal(finalOf(c,'A')?.type,'not-recorded','A kept no uncertain span in a draft');
    for(let i=6;i<8;i++)await feedPacket(c,relay,rate,pcm.subarray(i*size,(i+1)*size),i*10000);
    c.send({type:'release',id:'B',atUs:c.timeOriginUs+80000,frameMapping:mapping(relay,'releaseB',1280)});
    await pushRange(c,relay,rate,pcm,8,40);
    c.send({type:'source-cutoff',source:1,hardRelayCutoff:true,frameMapping:mapping(relay,'cutoff',1280)});await relay.close();
    if(!finalOf(c,'B'))c.send({type:'deadline',id:'B',atUs:c.timeOriginUs+20000000});
    const b=draftOf(c,'B'),out=turnPayloads(c).find(e=>e.id==='B');
    assert.ok(b);assert.ok(out);assert.deepEqual(out.pcm,streamRef(pcm,rate).slice(out.first,out.end));
    assert.deepEqual((b.missingPcm??[]).filter(g=>g.first===0&&g.unknown===true),[],'only an actual A draft can transfer its boundary uncertainty');
  });
}
