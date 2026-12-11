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
function nativeRelay(t, {rejectWrite, gateWrite, counters = false, workerOffsetUs = 0, attachedOffsetUs = 0, clockTimeoutMs, routeCount, onEffect} = {}) {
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
      frameEpoch, sourceEpoch, frameAnchor:0, rate:16000, tailUs:100000, atUs:timeOriginUs + Math.max(0, workerOffsetUs) + attachedOffsetUs,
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
        send({type:'native-block', source, block:{...block(first), sourceEpoch}});
      }
      const planes = [pcm, tags(rendered, pcm.length), markers];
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

// One clean held take, then a counted packet P whose relay write blocks, then a copied
// lookahead L with its own counted receipt. Returns what the row saw at L's receipt and after.
async function lookaheadCase(t,{rate=16000,pTs=772800,pDiscards=1,lTs,lDiscards=2,settleWith='ACK'}){
  await import('../../../src/therapy/server/static/capture-v62/mic-capture-clock.js');
  let holdReceipt=false,gated=false,unblock;
  const receipts=[];
  const c=nativeRelay(t,{workerOffsetUs:320900,attachedOffsetUs:160100,counters:true,
    clockTimeoutMs:new NativeCaptureClock.Provider().timeoutMs,
    routeCount(reply,_,receipt){if(holdReceipt)receipts.push({reply,receipt});else reply();},
    gateWrite:()=>gated?new Promise(resolve=>{unblock=resolve;}):undefined});
  const size=rate/100,relay=c.attach(1),pcm=rawSignal(33*size),pressUs=c.timeOriginUs+481000;
  await c.advance(197.2);
  nativeHold({...c,timeOriginUs:pressUs},relay,100000,1600);
  for(let i=0;i<30;i++)await feedPacket(c,relay,rate,pcm.subarray(i*size,(i+1)*size),462800+i*10000);
  const proposal=outcome(c,'publication');
  assert.ok(proposal,'clean proposal before P');
  holdReceipt=gated=true;
  await relay.push(rate,pcm.subarray(30*size,31*size),pTs,pDiscards);
  await c.advance(10);
  assert.equal(receipts.length,1,'P asked its count');
  receipts.shift().reply();
  for(let i=0;i<8&&!unblock;i++)await settle();
  assert.ok(unblock,'P is blocked in writer.write');
  await relay.push(rate,pcm.subarray(31*size,32*size),lTs,lDiscards);
  await c.advance(10);
  assert.equal(receipts.length,1,'L was copied and asked its own count');
  receipts.shift().reply();
  await settle();await settle();
  const atReceipt=clockFaults(c);
  if(settleWith==='ACK')c.send({type:'published',id:'R',revision:proposal.revision});
  const sealed=outcome(c,'sealed');
  c.send({type:'deadline',id:'R',atUs:pressUs+11000000});
  const draft=outcome(c,'draft');
  gated=holdReceipt=false;unblock();
  for(let i=0;i<6;i++)await c.advance(10);
  const final=clockFaults(c);
  c.send({type:'detach',source:1});await settle();
  return {atReceipt,final,sealed:sealed?.type??null,draft:draft?.reason??null};
}

// P1: P is a located counted packet (one lost packet before it). At 44.1/48 kHz its epoch flush
// writes owed sinc samples, so writer.write blocks before `previous` becomes P. L rolls back
// 30 ms against P's end but only 10 ms against the packet before P.
for(const rate of [16000,44100,48000])for(const settleWith of ['ACK','deadline']){
  test(`P1 ${rate} Hz counted rollback behind a located packet blocked in its epoch flush fences ${settleWith}`,async t=>{
    const r=await lookaheadCase(t,{rate,lTs:752800,settleWith});
    t.diagnostic(JSON.stringify(r));
    assert.equal(r.final,1,'observe() classifies L as a rollback');
    assert.deepEqual([r.atReceipt,r.sealed,r.draft],[1,null,'relay_clock_changed']);
  });
}

// P2: receipt-time and observe-time classification agree across the PAGE window, the rollback
// allowance and the calibrated-reanchor boundary, for an unlocated P (no flush) at every rate.
const sweep=[];
for(const lTs of [462800-20000,462800-20001,461000,460999,460000,300000,-1000000,
  782800-20000,782800-20001,782800-25000,762800-20000,762800-20001,752800,742800,700000,600000])sweep.push(lTs);
for(const rate of [16000,44100,48000])for(const lTs of sweep){
  test(`P2 ${rate} Hz L at ${lTs}: receipt classification matches observe`,async t=>{
    const r=await lookaheadCase(t,{rate,pTs:772800,pDiscards:0,lTs,lDiscards:1});
    t.diagnostic(JSON.stringify(r));
    assert.equal(r.atReceipt,r.final,'a fault found later was knowable at L\'s receipt, or a receipt fault was spurious');
    if(r.final)assert.deepEqual([r.sealed,r.draft],[null,'relay_clock_changed']);
  });
}

// P3: the same agreement when P is located (counted gap before it).
for(const rate of [16000,44100,48000])for(const lTs of sweep){
  test(`P3 ${rate} Hz located P, L at ${lTs}: receipt classification matches observe`,async t=>{
    const r=await lookaheadCase(t,{rate,pTs:772800,pDiscards:1,lTs,lDiscards:2});
    t.diagnostic(JSON.stringify(r));
    assert.equal(r.atReceipt,r.final,'receipt and observe disagree');
    if(r.final)assert.deepEqual([r.sealed,r.draft],[null,'relay_clock_changed']);
  });
}

// P5: 16 kHz, no sinc. A label jump stages S1..S3; a counted S4 drains them, and S1's write blocks
// with S2..S4 still in the plan. L rolls back 42.8 ms against S4 but only 2.8 ms against S1.
for(const settleWith of ['ACK','deadline']){
  test(`P5 16000 Hz counted rollback behind a drained staged plan fences ${settleWith}`,async t=>{
    await import('../../../src/therapy/server/static/capture-v62/mic-capture-clock.js');
    let holdReceipt=false,gated=false,unblock;
    const receipts=[];
    const c=nativeRelay(t,{workerOffsetUs:320900,attachedOffsetUs:160100,counters:true,
      clockTimeoutMs:new NativeCaptureClock.Provider().timeoutMs,
      routeCount(reply,_,receipt){if(holdReceipt)receipts.push({reply,receipt});else reply();},
      gateWrite:()=>gated?new Promise(resolve=>{unblock=resolve;}):undefined});
    const relay=c.attach(1),pcm=rawSignal(36*160),pressUs=c.timeOriginUs+481000;
    await c.advance(197.2);
    nativeHold({...c,timeOriginUs:pressUs},relay,100000,1600);
    for(let i=0;i<30;i++)await feedPacket(c,relay,16000,pcm.subarray(i*160,(i+1)*160),462800+i*10000);
    const proposal=outcome(c,'publication');
    assert.ok(proposal);
    gated=true;
    for(const [i,ts] of [[30,792800],[31,802800],[32,812800]]){
      await relay.push(16000,pcm.subarray(i*160,(i+1)*160),ts,0);await c.advance(10);
    }
    assert.equal(unblock,undefined,'S1..S3 are staged, nothing written yet');
    holdReceipt=true;
    await relay.push(16000,pcm.subarray(33*160,34*160),832800,1);await c.advance(10);
    assert.equal(receipts.length,1);receipts.shift().reply();
    for(let i=0;i<8&&!unblock;i++)await settle();
    assert.ok(unblock,'S1 blocked in writer.write');
    await relay.push(16000,pcm.subarray(34*160,35*160),800000,2);await c.advance(10);
    assert.equal(receipts.length,1,'L copied and asked its count');
    receipts.shift().reply();
    await settle();await settle();
    const atReceipt=clockFaults(c);
    if(settleWith==='ACK')c.send({type:'published',id:'R',revision:proposal.revision});
    const sealed=outcome(c,'sealed');
    c.send({type:'deadline',id:'R',atUs:pressUs+11000000});
    const draft=outcome(c,'draft');
    gated=holdReceipt=false;unblock();
    for(let i=0;i<8;i++)await c.advance(10);
    const final=clockFaults(c);
    c.send({type:'detach',source:1});await settle();
    t.diagnostic(JSON.stringify({atReceipt,final,sealed:sealed?.type??null,draft:draft?.reason??null}));
    assert.equal(final,1,'observe() classifies L as a rollback');
    assert.deepEqual([atReceipt,sealed?.type??null,draft?.reason??null],[1,null,'relay_clock_changed']);
  });
}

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

for(const rate of [16000,48000])for(const lag of [0,3,6])for(const delayMs of [500,540,560]){
  test(`Q9 ${rate} Hz hold, press ${delayMs} ms before delivery, renderer ${lag*10} ms behind reader`,async t=>{
    const r=laggedRelay(t,rate),{c,relay}=r,total=delayMs/10+40,pcm=rawSignal(total*r.size);
    for(let i=0;i<delayMs/10;i++)await r.step(pcm,lag);
    const ringFloor=Math.max(0,r.renderedCount()-8448);
    armAt(c,relay,'R',0,delayMs*1000);grant(c,'R');
    for(let i=delayMs/10;i<total;i++)await r.step(pcm,lag);
    const releaseMs=delayMs+100;
    c.send({type:'release',id:'R',atUs:c.timeOriginUs+releaseMs*1000,frameMapping:mapping(relay,'release',releaseMs*16)});
    c.send({type:'input-barrier',atUs:c.timeOriginUs+(releaseMs+200)*1000});
    await r.playTo(relay.written.length);await relay.render(zeros(128),zeros(128));
    const fin=c.effects.find(e=>e.id==='R'&&['draft','publication','not-recorded'].includes(e.type));
    t.diagnostic(JSON.stringify({ringFloor,outcome:summary(fin)}));
    assert.ok(fin);
    if(fin.type==='publication'){
      assert.equal(fin.first,0,`published without the first ${fin.first} samples after the press`);
      assert.deepEqual(c.payload.slice(0,fin.end),offlinePcm(pcm,rate).slice(0,fin.end));
    }
  });
}

for(const rate of [16000,48000])for(const lag of [0,3,6,9])for(const backMs of [0,50,100]){
  test(`Q10 ${rate} Hz hands-free onset ${backMs} ms before arm, renderer ${lag*10} ms behind reader`,async t=>{
    const r=laggedRelay(t,rate),{c,relay}=r,idle=100,pcm=rawSignal((idle+80)*r.size);
    for(let i=0;i<idle;i++)await r.step(pcm,lag);
    const rendered=r.renderedCount(),pressSample=rendered-backMs*16,armUs=c.timeOriginUs+idle*10000;
    c.send({type:'arm',id:'R',mode:'auto',owner:'o',session:'s',pressUs:armUs-backMs*1000,deliveredUs:armUs,pressSample});
    grant(c,'R');
    for(let i=idle;i<idle+60;i++)await r.step(pcm,lag);
    c.send({type:'release',id:'R',releaseSample:pressSample+8000});
    for(let i=idle+60;i<idle+80;i++)await r.step(pcm,lag);
    await r.playTo(relay.written.length);await relay.render(zeros(128),zeros(128));
    const fin=c.effects.find(e=>e.id==='R'&&['draft','publication','not-recorded'].includes(e.type));
    const lookback=pressSample-6400;
    t.diagnostic(JSON.stringify({pressSample,lookback,renderedAtArm:rendered,outcome:summary(fin)}));
    assert.equal(fin?.type,'publication');
    assert.equal(fin.first,lookback,`look-back clipped by ${fin.first-lookback} samples`);
    assert.deepEqual(c.payload,offlinePcm(pcm,rate).slice(fin.first,fin.end).map(v=>v|0));
  });
}

test('F8 clock edge is a copy of the last classified normalized packet',async()=>{
  const text=await readFile(new URL('capture-core.js',root),'utf8');
  const factory=vm.runInNewContext(text.slice(text.indexOf('// The relay feeds'),text.indexOf('export function createCaptureCore'))+';relayClock');
  const clock=factory(320900,481000,true);
  assert.equal(clock.edge(),null);
  const page=clock.read(462800,10000,0,500000),edge=clock.edge();
  assert.equal(edge.timestamp,page.timestamp);assert.equal(edge.durationUs,10000);
  assert.equal(edge.timestampRealm,page.timestampRealm);
  edge.timestamp=-1;edge.durationUs=-1;edge.timestampRealm='changed';
  assert.equal(clock.edge().timestamp,462800);assert.equal(clock.edge().durationUs,10000);
  const before=JSON.stringify(clock.edge());
  clock.preview(185900,10000,1,520000);
  assert.equal(JSON.stringify(clock.edge()),before,'a preview is not a classification');
  const worker=clock.read(185900,10000,1,520000);
  assert.equal(clock.edge().timestamp,worker.timestamp);
  assert.equal(clock.edge().timestampRealm,worker.timestampRealm);
  assert.equal(clock.edge().timestamp,506800);
});
