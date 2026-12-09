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

// P5 (F17-1). As P1, with the press k frames into a renderer stall that starts at the delivered end D.
// Every converted sample is delivered (produced === rendered), so every frame in [D, D+k) is stall
// fill and the take truly opens at D: the unconverted suffix [D, readEnd) is rendered after the stall,
// after the press. `stall` says how much of that fill the ledger has seen before the take is settled:
// `none` (none of it; the input then faults or stops), `partial` (all but the last quantum before the
// press), `after` (all of it, reported after the end event, before the trigger).
// Oracle (lead's F16-1 ruling for an opening past the converted end): the take drafts, readable_error
// on a fault, with leading and trailing unknowns and no exact count. It never ends not-recorded.
const P5_RATES=[8000,11025,15999,16000,16001,22050,24000,32000,44100,48000,96000];
function alignTo5(rate,consumed,size,d){
  const r=new PcmResampler(rate),want=((d%640)+640)%640;
  for(let x=0;x<=3*size;x++){
    const out=rate===16000?consumed+x:(r.consumed=consumed,r.supportedOutputCount(x));
    if(out%640===want)return x;
  }
  return null;
}
const trail5=e=>{const n=e?(e.end-e.first):0;return (e?.missingPcm??[]).filter(g=>g.unknown===true&&g.first===n&&g.end===n).length;};
const P5_SHAPES=[[128,'none'],[128,'after'],[160,'none'],[160,'after'],[256,'none'],[256,'partial'],[256,'after'],[1000,'none'],[1000,'partial'],[1000,'after']];
for(const rate of P5_RATES)for(const [k,stall] of P5_SHAPES)for(const ending of ['fault','release','interrupt','cut'])for(const trigger of ['event','timer']){
  test(`P5 ${rate} Hz press D+${k} into a stall, ${stall} reported, ${ending}, by ${trigger}`,async t=>{
    const r=laggedRelayWith(t,rate,{}),{c,relay}=r,size=Math.floor(rate/100),pcm=rawSignal(120*size);
    let consumed=0;
    const push=async(n,play=true)=>{await relay.push(rate,pcm.subarray(consumed,consumed+n),Math.round(consumed*1e6/rate));consumed+=n;await c.advance(10);if(play)await r.playTo(relay.written.length);};
    for(let i=0;i<40;i++)await push(size);
    const x=alignTo5(rate,consumed,size,0);if(x===null){t.diagnostic('no aligner');return;}if(x)await push(x);
    const last=r.tail()?.reads?.at(-1),produced=r.tail()?.produced,D=r.renderedCount();
    if(!last){t.diagnostic(JSON.stringify({key:'P5',rate,k,stall,ending,trigger,identity:true,produced,D,note:'no read past the delivered end'}));return;}
    assert.equal(produced,D,'precondition: every converted sample is delivered');
    const total=Math.ceil((k+1)/128)*128,early=stall==='partial'?Math.floor((k-128)/128)*128:0;
    if(early)await relay.render(zeros(early),zeros(early));
    const pressUs=Math.round(last.atUs-c.timeOriginUs),endFrame=D+k+1;
    armAt(c,relay,'R',pressUs,pressUs,D+k);grant(c,'R');
    if(ending==='release')c.send({type:'release',id:'R',atUs:last.atUs+1,frameMapping:mapping(relay,'release',endFrame)});
    else if(ending==='interrupt')c.send({type:'interrupt',atUs:last.atUs+1});
    else if(ending==='cut')c.send({type:'draft',id:'R',atUs:last.atUs+1,frameMapping:mapping(relay,'cut',endFrame)});
    else c.send({type:'fault',source:1,atUs:last.atUs+1,reason:'readable_error',frameMapping:mapping(relay,'fault',endFrame)});
    const atEvent=!!finalOf(c,'R');
    if(stall==='after')await relay.render(zeros(total),zeros(total));
    if(trigger==='timer')for(let s=0;s<130&&!finalOf(c,'R');s++)await c.advance(100);
    const byDeadline=!finalOf(c,'R');
    if(byDeadline)c.send({type:'deadline',id:'R',atUs:c.timeOriginUs+40000000});
    const fin=finalOf(c,'R'),out=turnPayloads(c).find(e=>e.id==='R');
    for(let i=0;i<10;i++)await push(size,false);await relay.eof();await c.advance(2000);
    const ref=rawOutput(relay).map(v=>v|0),captured=last.end-D,nonzero=ref.slice(D,last.end).filter(v=>v!==0).length;
    const ex=exactSum(fin),un=unknowns(fin).length;
    t.diagnostic(JSON.stringify({key:'P5',rate,k,stall,ending,trigger,D,readEnd:last.end,captured,nonzero,early,atEvent,byDeadline,fin:summary(fin),ex,un}));
    if(fin?.type==='draft'){assert.ok(fin.reason,'non-null reason');if(ending==='fault')assert.equal(fin.reason,'readable_error');}
    if(captured<=0){assert.notEqual(fin?.type,'publication');if(fin?.type==='draft')assert.equal(ex,0);return;}
    assert.equal(fin?.type,'draft',`${captured} captured samples (${nonzero} non-zero) after a press into a stall; final is ${fin?.type} ${fin?.reason}`);
    assert.equal(out?.pcm.length??0,0);
    assert.equal(ex,0,'an estimated opening carries no exact count');
    assert.ok((fin.missingPcm??[]).some(g=>g.unknown&&g.first===0),'leading unknown');
    assert.ok(trail5(fin)>=1,'trailing unknown');
    assert.deepEqual(fin.missingPcm,[{first:0,end:0,unknown:true},{first:0,end:0,unknown:true}],'both estimated edges are unknown, without an exact count');
  });
}

// P6 (identity path, 16 kHz, no converter). The relay tail keeps no read past the delivered end, so
// X1/P1/P5 skip this rate. Here the end time is taken from the last raw read. Oracle: k=-1 keeps the
// delivered sample; k>=0 owns nothing before its end (nothing is read past D), so the take is never
// a publication and never carries an exact count; every draft has a reason, readable_error on a fault.
for(const k of [-1,0,1,8,128,160])for(const stall of ['none','after'])for(const ending of ['fault','release','interrupt','cut'])for(const trigger of ['event','timer']){
  test(`P6 16000 Hz identity press D${k<0?'':'+'}${k}, stall ${stall}, ${ending}, by ${trigger}`,async t=>{
    let lastReadUs=null;
    const r=laggedRelayWith(t,16000,{onRawRead:e=>{lastReadUs=e.atUs;}}),{c,relay}=r,size=160,pcm=rawSignal(120*size);
    let consumed=0;
    const push=async(n,play=true)=>{await relay.push(16000,pcm.subarray(consumed,consumed+n),Math.round(consumed*1e6/16000));consumed+=n;await c.advance(10);if(play)await r.playTo(relay.written.length);};
    for(let i=0;i<40;i++)await push(size);
    const D=r.renderedCount(),produced=r.tail()?.produced,atUs=lastReadUs;
    assert.ok(Number.isFinite(atUs),'a raw read time');
    const S=k>0&&stall==='after'?Math.ceil((k+1)/128)*128:0;
    const pressUs=Math.round(atUs-c.timeOriginUs),endFrame=Math.max(D+k+1,D);
    armAt(c,relay,'R',pressUs,pressUs,D+k);grant(c,'R');
    if(ending==='release')c.send({type:'release',id:'R',atUs:atUs+1,frameMapping:mapping(relay,'release',endFrame)});
    else if(ending==='interrupt')c.send({type:'interrupt',atUs:atUs+1});
    else if(ending==='cut')c.send({type:'draft',id:'R',atUs:atUs+1,frameMapping:mapping(relay,'cut',endFrame)});
    else c.send({type:'fault',source:1,atUs:atUs+1,reason:'readable_error',frameMapping:mapping(relay,'fault',endFrame)});
    if(S)await relay.render(zeros(S),zeros(S));
    if(trigger==='timer')for(let s=0;s<130&&!finalOf(c,'R');s++)await c.advance(100);
    if(!finalOf(c,'R'))c.send({type:'deadline',id:'R',atUs:c.timeOriginUs+40000000});
    const fin=finalOf(c,'R'),out=turnPayloads(c).find(e=>e.id==='R');
    for(let i=0;i<10;i++)await push(size,false);await relay.eof();await c.advance(2000);
    const ref=rawOutput(relay).map(v=>v|0);
    t.diagnostic(JSON.stringify({key:'P6',rate:16000,k,stall,ending,trigger,D,produced,fin:summary(fin),ex:exactSum(fin),un:unknowns(fin).length}));
    if(fin?.type==='draft'){assert.ok(fin.reason,'non-null reason');if(ending==='fault')assert.equal(fin.reason,'readable_error');}
    if(out)assert.equal(mismatches(out.pcm,ref,out.first).n,0,'kept PCM is the relay output');
    if(k<0){
      assert.ok(['draft','publication'].includes(fin?.type),`the delivered sample is kept; final is ${fin?.type} ${fin?.reason}`);
      assert.ok(out.pcm.length>=1);
      return;
    }
    assert.notEqual(fin?.type,'publication');
    if(fin?.type==='draft'){assert.equal(exactSum(fin),0,'no exact count for a take that owns nothing');assert.equal(out?.pcm.length??0,0);}
    assert.equal(fin?.type,'not-recorded','identity input has no captured suffix after the delivered end');
  });
}

// P1 (F16-1 attack). Every converted sample is delivered (aligned to 640k), then a manual hold is
// pressed at the delivered end D + k, k in {-1, 0, 1, 8, 128, 160}. `stall` says what the renderer
// does with the frames past D: `none` (no metadata; the frames are taken as source samples),
// `before` (stall fill rendered and reported as padding before the press) or `after` (stall fill
// reported after the end event, before the trigger runs).
// Rulings: -1 keeps PCM and an exact tail; +0 drafts empty with one exact trailing entry; an opening
// estimated past the converted end drafts with leading and trailing unknowns and no exact count;
// a take with real captured samples never ends not-recorded; every draft has a reason and a fault
// keeps readable_error.
const P_RATES=P5_RATES.filter(rate=>rate!==16000);
const trailOf=e=>{const n=e?(e.end-e.first):0;return (e?.missingPcm??[]).filter(g=>g.unknown===true&&g.first===n&&g.end===n).length;};
function alignTo(rate,consumed,size,d){
  const r=new PcmResampler(rate),want=((d%640)+640)%640;
  for(let x=0;x<=3*size;x++){
    const out=rate===16000?consumed+x:(r.consumed=consumed,r.supportedOutputCount(x));
    if(out%640===want)return x;
  }
  return null;
}
const stallFrames=k=>Math.max(128,Math.ceil((k+1)/128)*128);
async function pRun(t,rate,k,stall,ending,trigger){
  const r=laggedRelayWith(t,rate,{}),{c,relay}=r,size=Math.floor(rate/100),pcm=rawSignal(120*size);
  let consumed=0;
  const push=async(n,play=true)=>{await relay.push(rate,pcm.subarray(consumed,consumed+n),Math.round(consumed*1e6/rate));consumed+=n;await c.advance(10);if(play)await r.playTo(relay.written.length);};
  for(let i=0;i<40;i++)await push(size);
  const x=alignTo(rate,consumed,size,0);
  if(x===null)return {skip:true};
  if(x)await push(x);
  const last=r.tail()?.reads?.at(-1);if(!last)return {skip:true};
  const atUs=last.atUs,produced=r.tail().produced,rendered=r.renderedCount(),D=rendered;
  const S=k>0&&stall!=='none'?stallFrames(k):0;
  if(stall==='before'&&S)await relay.render(zeros(S),zeros(S));
  const pressUs=Math.round(atUs-c.timeOriginUs),pressFrame=D+k;
  armAt(c,relay,'R',pressUs,pressUs,pressFrame);grant(c,'R');
  const endFrame=Math.max(pressFrame+1,last.end+(stall==='none'?0:S));
  if(ending==='release')c.send({type:'release',id:'R',atUs:atUs+1,frameMapping:mapping(relay,'release',endFrame)});
  else if(ending==='interrupt')c.send({type:'interrupt',atUs:atUs+1});
  else if(ending==='cut')c.send({type:'draft',id:'R',atUs:atUs+1,frameMapping:mapping(relay,'cut',endFrame)});
  else c.send({type:'fault',source:1,atUs:atUs+1,reason:'readable_error',frameMapping:mapping(relay,'fault',endFrame)});
  const atEvent=!!finalOf(c,'R');
  if(stall==='after'&&S)await relay.render(zeros(S),zeros(S));
  if(trigger==='timer')for(let s=0;s<130&&!finalOf(c,'R');s++)await c.advance(100);
  const byDeadline=!finalOf(c,'R');
  if(byDeadline)c.send({type:'deadline',id:'R',atUs:c.timeOriginUs+40000000});
  const fin=finalOf(c,'R'),out=turnPayloads(c).find(e=>e.id==='R');
  for(let i=0;i<10;i++)await push(size,false);await relay.eof();await c.advance(2000);
  const ref=rawOutput(relay).map(v=>v|0);
  return {fin,out,ref,last,produced,rendered,x,atEvent,byDeadline,S};
}
const P_SHAPES=[[128,'after'],[160,'after']];
for(const rate of P_RATES)for(const [k,stall] of P_SHAPES)for(const ending of ['fault'])for(const trigger of ['event','timer']){
  test(`P1 ${rate} Hz press D${k<0?'':'+'}${k} stall ${stall}, ${ending}, by ${trigger}`,async t=>{
    const res=await pRun(t,rate,k,stall,ending,trigger);
    if(res.skip){t.diagnostic('no aligner size');return;}
    const {fin,out,ref,last,produced,rendered,atEvent,byDeadline}=res;
    // Source samples the take truly owns before its known end: stall frames carry none.
    const opening=stall==='none'?rendered+k:rendered+Math.min(k,0);
    const captured=last.end-opening,nonzero=ref.slice(Math.max(0,opening),last.end).filter(v=>v!==0).length;
    const w=out?walk(fin,out.pcm,ref,out.first):null,vs=out?mismatches(out.pcm,ref,out.first):null;
    const ex=exactSum(fin),un=unknowns(fin).length,lead=(fin?.missingPcm??[]).filter(g=>g.unknown&&g.first===0).length;
    t.diagnostic(JSON.stringify({key:'P1',rate,k,stall,ending,trigger,produced,rendered,readEnd:last.end,captured,nonzero,
      atEvent,byDeadline,fin:summary(fin),covered:w,vs,ex,un}));
    if(fin?.type==='draft'){
      assert.ok(fin.reason,'non-null reason');
      if(ending==='fault')assert.equal(fin.reason,'readable_error');
    }
    if(out)assert.equal(vs.n,0,'kept PCM is the relay output');
    if(captured<=0){
      assert.notEqual(fin?.type,'publication');
      if(fin?.type==='draft')assert.equal(ex,0,'no exact count for a take that owns nothing');
      return;
    }
    assert.equal(fin?.type,'draft',`${captured} captured samples (${nonzero} non-zero) before the known end; final is ${fin?.type} ${fin?.reason}`);
    if(k<0){
      assert.ok(out.pcm.length>=1,'the delivered sample is kept');
      if(!un)assert.equal(w.end,last.end,'PCM plus exact omissions reach the read end');
      return;
    }
    assert.equal(out?.pcm.length??0,0,'only the unconverted suffix belongs to the take');
    assert.equal(fin.continuity,'unconfirmed');
    if(k===0){
      assert.equal(un,0,'a known opening carries no unknown');
      assert.deepEqual(fin.missingPcm,[{first:0,end:0,undeliveredSamples:captured}],'one exact trailing entry');
    }else{
      assert.equal(ex,0,'an estimated opening carries no exact count');
      assert.ok(lead>=1,'leading unknown');
      assert.ok(trailOf(fin)>=1,'trailing unknown');
    }
  });
}


// P2 (OBS 1). A is pressed at 0; every converted sample is delivered to D; A is released at frame
// D+8 and B pressed there, so A drafts with a trailing unknown and B inherits the leading flag.
// B then: `est` ends at once (only the unconverted suffix past an estimated opening), `exact` first
// is pressed 640 frames past D (a relay block and quantum boundary) and gets its converted count delivered exactly to its press frame, `samples` gets six more delivered
// packets, `late` is pressed one packet past A's read end so it owns nothing before its end.
// Oracle: the inherited flag only annotates a take that drafts on its own; a take with real
// samples drafts; exact counts only between known bounds.
const leadOf=e=>(e?.missingPcm??[]).filter(g=>g.first===0&&g.end===0&&g.unknown===true).length;
const trailOf2=e=>{const n=e?(e.end-e.first):0;return (e?.missingPcm??[]).filter(g=>g.unknown===true&&g.first===n&&g.end===n).length;};
function alignTo2(rate,consumed,size,d){
  const r=new PcmResampler(rate),want=((d%640)+640)%640;
  for(let x=0;x<=3*size;x++){
    const out=rate===16000?consumed+x:(r.consumed=consumed,r.supportedOutputCount(x));
    if(out%640===want)return x;
  }
  return null;
}
for(const rate of [11025,22050,44100,48000])for(const shape of ['late'])for(const ending of ['release','interrupt','fault'])for(const trigger of ['event','timer']){
  test(`P2 ${rate} Hz flagged B ${shape}, ${ending}, by ${trigger}`,async t=>{
    const r=laggedRelayWith(t,rate,{}),{c,relay}=r,size=Math.floor(rate/100),pcm=rawSignal(140*size);
    let consumed=0;
    const push=async(n,play=true)=>{await relay.push(rate,pcm.subarray(consumed,consumed+n),Math.round(consumed*1e6/rate));consumed+=n;await c.advance(10);if(play)await r.playTo(relay.written.length);};
    armAt(c,relay,'A',0,0,0);grant(c,'A');
    for(let i=0;i<40;i++)await push(size);
    const x=alignTo2(rate,consumed,size,0);if(x===null){t.diagnostic('no aligner');return;}if(x)await push(x);
    const lastA=r.tail().reads.at(-1),D=r.renderedCount(),pressUs=Math.round(lastA.atUs-c.timeOriginUs);
    const bFrame=shape==='late'?lastA.end+160:shape==='exact'?D+640:D+8;
    c.send({type:'release',id:'A',atUs:lastA.atUs+1,frameMapping:mapping(relay,'releaseA',bFrame)});
    armAt(c,relay,'B',pressUs+1,pressUs+1,bFrame);grant(c,'B');
    c.send({type:'deadline',id:'A',atUs:c.timeOriginUs+40000000});
    const a=finalOf(c,'A');
    if(shape==='exact'){for(let i=0;i<3;i++)await push(size);const y=alignTo2(rate,consumed,size,0);if(y===null){t.diagnostic('no aligner B');return;}if(y)await push(y);}
    if(shape==='samples')for(let i=0;i<6;i++)await push(size);
    const lastB=r.tail().reads.at(-1),DB=r.renderedCount(),bEndFrame=Math.max(bFrame+1,lastB.end);
    if(ending==='release')c.send({type:'release',id:'B',atUs:lastB.atUs+1,frameMapping:mapping(relay,'releaseB',bEndFrame)});
    else if(ending==='interrupt')c.send({type:'interrupt',atUs:lastB.atUs+1});
    else c.send({type:'fault',source:1,atUs:lastB.atUs+1,reason:'readable_error',frameMapping:mapping(relay,'fault',bEndFrame)});
    if(trigger==='timer')for(let s=0;s<130&&!finalOf(c,'B');s++)await c.advance(100);
    if(!finalOf(c,'B'))c.send({type:'deadline',id:'B',atUs:c.timeOriginUs+80000000});
    const b=finalOf(c,'B'),outs=turnPayloads(c),ob=outs.find(e=>e.id==='B');
    for(let i=0;i<10;i++)await push(size,false);await relay.eof();await c.advance(2000);
    const ref=rawOutput(relay).map(v=>v|0);
    const aTrail=a?.type==='draft'&&trailOf2(a)>0,bOpen=Math.max(bFrame,0),captured=lastB.end-bOpen;
    t.diagnostic(JSON.stringify({key:'P2',rate,shape,ending,trigger,D,DB,bFrame,readEndA:lastA.end,readEndB:lastB.end,captured,aTrail,
      A:summary(a),B:summary(b),bLead:leadOf(b),bTrail:trailOf2(b),bEx:exactSum(b)}));
    for(const e of c.effects.filter(e=>e.type==='draft')){assert.ok(e.reason,`draft ${e.id} has a reason`);}
    if(ending==='fault'&&b?.type==='draft')assert.equal(b.reason,'readable_error');
    for(const e of outs)assert.equal(mismatches(e.pcm,ref,e.first).n,0,`${e.id} PCM is the relay's`);
    if(shape==='late'){
      assert.ok(captured<=0);
      assert.equal(b?.type,'draft','B independently owns the unconverted suffix after a proved stall');
      assert.equal(ob.pcm.length,0);
      assert.deepEqual(b.missingPcm,[{first:0,end:0,unknown:true},{first:0,end:0,unknown:true}]);
      if(b?.type==='draft')assert.ok((ob?.pcm.length??0)>0||trailOf2(b)>0||exactSum(b)>0,'a draft is not created by the inherited flag alone');
      return;
    }
    assert.equal(b?.type,'draft',`B owns ${captured} captured samples; final is ${b?.type} ${b?.reason}`);
    if(aTrail&&shape!=='samples')assert.equal(leadOf(b)>=1,true,'B states A\'s uncertainty');
    if(shape==='est'){
      assert.equal(ob?.pcm.length??0,0);assert.equal(exactSum(b),0,'estimated opening: no exact count');
      assert.ok(trailOf2(b)>=1,'trailing unknown');
    }else if(shape==='exact'){
      assert.equal(DB,bFrame,'B\'s press is exactly at the delivered end');
      assert.equal(ob?.pcm.length??0,0);
      assert.equal(unknowns(b).length,aTrail?1:0,'both bounds known: only the inherited leading unknown');
      assert.deepEqual(b.missingPcm.at(-1),{first:0,end:0,undeliveredSamples:captured},'the exact entry trails');
      assert.equal(exactSum(b),captured,'one exact trailing count to the read end');
    }else{
      assert.ok(ob.pcm.length>0,'B keeps its delivered samples');
    }
  });
}

async function aligned17(t,rate,unrendered=false){
  const r=laggedRelayWith(t,rate,{}),{c,relay}=r,size=Math.floor(rate/100),pcm=rawSignal(120*size);
  let consumed=0;
  const push=async n=>{await relay.push(rate,pcm.subarray(consumed,consumed+n),Math.round(consumed*1e6/rate));consumed+=n;await c.advance(10);};
  for(let i=0;i<40;i++)await push(size);
  const n=alignTo5(rate,consumed,size,0);assert.notEqual(n,null);if(n)await push(n);
  await r.playTo(relay.written.length-(unrendered?1:0));
  return {...r,last:r.tail().reads.at(-1),D:r.renderedCount()};
}
for(const rate of P_RATES)for(const k of [256,1000])for(const ending of ['fault','release','interrupt','cut'])for(const trigger of ['event','timer']){
  test(`U17 ${rate} Hz undelivered converted input, press D+${k}, ${ending}, by ${trigger}`,async t=>{
    const r=await aligned17(t,rate,true),{c,relay,D,last}=r;
    assert.ok(r.tail().produced>D,'converted output remains unrendered');
    assert.ok(D+k>last.end,'the estimated press is beyond the read end');
    const pressUs=Math.round(last.atUs-c.timeOriginUs);
    armAt(c,relay,'R',pressUs,pressUs,D+k);grant(c,'R');
    if(ending==='release')c.send({type:'release',id:'R',atUs:last.atUs+1,frameMapping:mapping(relay,'end',D+k+1)});
    else if(ending==='interrupt')c.send({type:'interrupt',atUs:last.atUs+1});
    else if(ending==='cut')c.send({type:'draft',id:'R',atUs:last.atUs+1,frameMapping:mapping(relay,'end',D+k+1)});
    else c.send({type:'fault',source:1,atUs:last.atUs+1,reason:'readable_error',frameMapping:mapping(relay,'end',D+k+1)});
    if(trigger==='timer')for(let n=0;n<130&&!finalOf(c,'R');n++)await c.advance(100);
    if(!finalOf(c,'R'))c.send({type:'deadline',id:'R',atUs:c.timeOriginUs+40000000});
    const fin=finalOf(c,'R');
    t.diagnostic(JSON.stringify({key:'U17',rate,k,D,produced:r.tail().produced,readEnd:last.end,fin:summary(fin)}));
    assert.equal(fin?.type,'not-recorded','unrendered converted PCM does not prove stall fill before the press');
    assert.equal(turnPayloads(c).some(e=>e.id==='R'),false);
  });
}
for(const rate of P_RATES)for(const prior of ['exact draft','cancelled']){
  test(`C17 ${rate} Hz ${prior} A owns the suffix before B presses D+128`,async t=>{
    const r=await aligned17(t,rate),{c,relay,D,last}=r;
    assert.equal(r.tail().produced,D);assert.ok(last.end>D);
    const readState=TurnLedger.prototype.nativeRelayTailState;
    let state;
    t.mock.method(TurnLedger.prototype,'nativeRelayTailState',function(id){state=readState.call(this,id);return state;});
    const pressUs=Math.round(last.atUs-c.timeOriginUs);
    armAt(c,relay,'A',pressUs,pressUs,D);grant(c,'A');
    if(prior==='cancelled'){
      c.send({type:'cancel',id:'A',atUs:last.atUs+1,frameMapping:mapping(relay,'cancelA',D+64)});
      assert.equal(c.effects.some(e=>e.id==='A'&&e.type==='draft'),false);
      assert.equal(state.retainedThrough,last.end,'the cancellation erasure covers the whole captured suffix');
    }else{
      c.send({type:'release',id:'A',atUs:last.atUs+1,frameMapping:mapping(relay,'endA',last.end)});
      if(!finalOf(c,'A'))c.send({type:'deadline',id:'A',atUs:c.timeOriginUs+40000000});
      const a=finalOf(c,'A');assert.equal(a.type,'draft');
      assert.deepEqual(a.missingPcm,[{first:0,end:0,undeliveredSamples:last.end-D}]);
    }
    armAt(c,relay,'B',pressUs+2,pressUs+2,D+128);grant(c,'B');
    if(prior==='cancelled')assert.equal(state.retainedThrough,0,'the prior-cancel bound is independent of raw.retainedThrough');
    c.send({type:'fault',source:1,atUs:last.atUs+3,reason:'readable_error',frameMapping:mapping(relay,'endB',D+129)});
    if(!finalOf(c,'B'))c.send({type:'deadline',id:'B',atUs:c.timeOriginUs+80000000});
    const b=finalOf(c,'B');
    t.diagnostic(JSON.stringify({key:'C17',rate,prior,D,readEnd:last.end,fin:summary(b)}));
    assert.equal(b?.type,'not-recorded','already owned or cancelled suffix cannot create a markers-only draft');
    assert.equal(turnPayloads(c).some(e=>e.id==='B'),false);
  });
}
