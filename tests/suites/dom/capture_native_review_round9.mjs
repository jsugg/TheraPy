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
function nativeRelay(t, {rejectWrite, gateWrite, counters = false, workerOffsetUs = 0, attachedOffsetUs = 0, clockTimeoutMs, routeCount, onEffect, frameAnchor = 0} = {}) {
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
        copyTo(channel) { channel.set(pcm); }, close() {}});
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

// ---------------------------------------------------------------- round 9: F8-1 clock edge
const relayClockFactory=async()=>{
  const text=await readFile(new URL('capture-core.js',root),'utf8');
  return vm.runInNewContext(text.slice(text.indexOf('// The relay feeds'),text.indexOf('export function createCaptureCore'))+';relayClock');
};
function lcg(seed){let s=seed>>>0;return ()=>(s=(Math.imul(s,1664525)+1013904223)>>>0)/2**32;}

// E1: over random scripts in every realm, edge() is the last read's normalized packet; a preview
// (returning or throwing) leaves it unchanged; mutating it changes nothing; and the receipt-time
// step (preview vs edge) equals the observe-time gap (read vs the previous read).
test('E1 relayClock.edge normalization, copy and preview isolation over random scripts',async()=>{
  const factory=await relayClockFactory();
  let reads=0,previews=0,throws=0,transitions=0,reanchors=0,realms=new Set();
  for(const offset of [0,150,250,5000,320900,-320900])for(const attached of [481000,100000])for(const cal of [true,false]){
    const rnd=lcg(offset*7+attached+(cal?1:0));
    for(let script=0;script<120;script++){
      const clock=factory(offset,attached,cal),control=factory(offset,attached,cal);
      let received=attached+20000+Math.floor(rnd()*40000),prevRaw=null,prevNorm=null;
      const steps=2+Math.floor(rnd()*8);
      for(let i=0;i<steps;i++){
        const dur=rnd()<0.7?10000:128*1e6/48000;
        const kind=Math.floor(rnd()*7);
        const jit=[-40000,-20001,-20000,-19999,0,dur,2*dur,30000][Math.floor(rnd()*8)];
        let ts;
        if(kind<=2&&prevRaw!==null)ts=prevRaw.timestamp+prevRaw.durationUs+jit;
        else if(kind===3)ts=received-Math.floor(rnd()*60000);
        else if(kind===4)ts=received-Math.floor(rnd()*60000)-offset;
        else if(kind===5)ts=(rnd()<0.5?9e9:-9e9)+Math.floor(rnd()*1e6);
        else ts=attached-25000-Math.floor(rnd()*400000);
        const count=Math.floor(rnd()*3);
        const args=[ts,dur,count,received];
        const before=JSON.stringify(clock.edge());
        if(rnd()<0.3){
          const k=1+Math.floor(rnd()*30);let calls=0;
          const bomb={valueOf(){if(++calls===k)throw new Error('boom');return ts;}};
          try{clock.preview(bomb,dur,count,received);}catch{throws++;}
          assert.equal(JSON.stringify(clock.edge()),before,'a throwing preview leaves the edge');
        }
        const p=clock.preview(...args);previews++;
        assert.equal(JSON.stringify(clock.edge()),before,'a preview is not a classification');
        const m=clock.edge();
        if(m){m.timestamp=-123;m.durationUs=-1;m.timestampRealm='mutated';}
        assert.equal(JSON.stringify(clock.edge()),before,'the edge is a copy');
        const edge=clock.edge();
        const r=clock.read(...args),rc=control.read(...args);reads++;
        assert.equal(JSON.stringify(r),JSON.stringify(rc),'mutating edge copies does not touch clock state');
        assert.equal(JSON.stringify(p),JSON.stringify(r),'preview equals the live read');
        const e=clock.edge();
        assert.deepEqual([e.timestamp,e.durationUs,e.timestampRealm],[r.timestamp,dur,r.timestampRealm],
          `edge is the last classified normalized packet (offset ${offset} cal ${cal} script ${script} step ${i})`);
        if(edge&&prevNorm&&!p.reanchored){
          assert.equal(p.timestamp-edge.timestamp-edge.durationUs,r.timestamp-prevNorm.timestamp-prevNorm.durationUs,
            'receipt-time step equals observe-time gap');
        }
        if(r.reanchored)reanchors++;
        if(prevNorm&&r.timestampRealm!==prevNorm.timestampRealm)transitions++;
        realms.add(r.timestampRealm);
        prevRaw={timestamp:ts,durationUs:dur};prevNorm={timestamp:r.timestamp,durationUs:dur,timestampRealm:r.timestampRealm};
        received+=Math.floor(rnd()*30000);
      }
    }
  }
  console.log('# E1',JSON.stringify({reads,previews,throws,transitions,reanchors,realms:[...realms]}));
  assert.ok(transitions>100&&reanchors>50&&throws>100&&realms.size===3);
});

// A held take that published before P. P's relay write blocks; L is copied while P is blocked,
// asks its own count, and that receipt is answered before P unblocks.
async function windowA(t,{rate,settleWith='ACK',pre=i=>462800+i*10000,pTs=772800,pDiscards=1,lTs,lDiscards=2,clock=true}){
  await import('../../../src/therapy/server/static/capture-v62/mic-capture-clock.js');
  let holdReceipt=false,gated=false,unblock;
  const receipts=[];
  const c=nativeRelay(t,{workerOffsetUs:320900,attachedOffsetUs:160100,counters:true,
    clockTimeoutMs:clock?new NativeCaptureClock.Provider().timeoutMs:undefined,
    routeCount(reply,_,receipt){if(holdReceipt)receipts.push({reply,receipt});else reply();},
    gateWrite:()=>gated?new Promise(resolve=>{unblock=resolve;}):undefined});
  const size=rate/100,relay=c.attach(1),pcm=rawSignal(33*size),pressUs=c.timeOriginUs+481000;
  await c.advance(197.2);
  nativeHold({...c,timeOriginUs:pressUs},relay,100000,1600);
  for(let i=0;i<30;i++)await feedPacket(c,relay,rate,pcm.subarray(i*size,(i+1)*size),pre(i));
  const proposal=outcome(c,'publication');
  holdReceipt=gated=true;
  await relay.push(rate,pcm.subarray(30*size,31*size),pTs,pDiscards);
  await c.advance(10);
  assert.equal(receipts.length,1,'P asked its count');
  receipts.shift().reply();
  for(let i=0;i<8&&!unblock;i++)await settle();
  assert.ok(unblock,'P is blocked in writer.write');
  await relay.push(rate,pcm.subarray(31*size,32*size),lTs,lDiscards);
  await c.advance(10);
  const asked=receipts.length;
  receipts.shift()?.reply();
  await settle();await settle();
  const atReceipt=clockFaults(c);
  if(settleWith==='ACK'&&proposal)c.send({type:'published',id:'R',revision:proposal.revision});
  const sealed=outcome(c,'sealed');
  c.send({type:'deadline',id:'R',atUs:pressUs+11000000});
  const draft=outcome(c,'draft');
  gated=holdReceipt=false;unblock();
  for(let i=0;i<6;i++)await c.advance(10);
  const final=clockFaults(c);
  c.send({type:'detach',source:1});await settle();
  return {proposal:!!proposal,asked,atReceipt,final,sealed:sealed?.type??null,draft:draft?.reason??null};
}

// E2: window (a) with P located, in three realm layouts. Normalized L sweep is the same in each.
// 'transition': clean packets are PAGE, P re-origins to WORKER by its counted causal step.
const W=320900;
const layouts={
  page:{pre:i=>462800+i*10000,p:772800,l:v=>v},
  worker:{pre:i=>462800+i*10000-W,p:772800-W,l:v=>v-W},
  transition:{pre:i=>462800+i*10000,p:772800-W,l:v=>v-W},
};
for(const [layout,L] of Object.entries(layouts))for(const rate of [16000,44100,48000])
  for(const lNorm of [792800,782800,762800,762799,757800,752800,742800,700000])for(const settleWith of ['ACK','deadline']){
    test(`E2 ${layout} ${rate} Hz located P blocked, counted L at ${lNorm} (${settleWith})`,async t=>{
      const r=await windowA(t,{rate,settleWith,pre:L.pre,pTs:L.p,lTs:L.l(lNorm)});
      t.diagnostic(JSON.stringify(r));
      const rollback=lNorm-782800< -20000;
      assert.ok(r.proposal,'clean proposal before P');
      assert.equal(r.final,rollback?1:0,'observe() classification');
      assert.equal(r.atReceipt,r.final,'receipt and observe agree');
      if(rollback)assert.deepEqual([r.sealed,r.draft],[null,'relay_clock_changed']);
      else if(settleWith==='ACK')assert.equal(r.sealed,'sealed','a valid take seals');
      else assert.notEqual(r.draft,'relay_clock_changed');
    });
  }

// E2c: count control. L rolls back with no counted rise: no receipt fence by design.
for(const [layout,L] of Object.entries(layouts))for(const rate of [16000,48000]){
  test(`E2c ${layout} ${rate} Hz uncounted rollback L in window (a)`,async t=>{
    const r=await windowA(t,{rate,pre:L.pre,pTs:L.p,lTs:L.l(752800),lDiscards:1});
    t.diagnostic(JSON.stringify(r));
    assert.equal(r.atReceipt,0,'no receipt fence without a counted rise');
    assert.equal(r.sealed,'sealed','the published take ends before P; an unclassified lookahead does not fence it');
  });
}

// E3: window (b). A forward label jump stages S1..S3; counted S4 drains them. L is copied while
// S1 is blocked and its receipt is answered after `late` further writes have started.
async function windowB(t,{rate,shift=0,lNorm,late=0,settleWith='ACK',clock=true}){
  await import('../../../src/therapy/server/static/capture-v62/mic-capture-clock.js');
  let holdReceipt=false,gated=false;
  const receipts=[],blocked=[];
  const c=nativeRelay(t,{workerOffsetUs:W,attachedOffsetUs:160100,counters:true,
    clockTimeoutMs:clock?new NativeCaptureClock.Provider().timeoutMs:undefined,
    routeCount(reply,_,receipt){if(holdReceipt)receipts.push({reply,receipt});else reply();},
    gateWrite:()=>gated?new Promise(resolve=>{blocked.push(resolve);}):undefined});
  const size=rate/100,relay=c.attach(1),pcm=rawSignal(36*size),pressUs=c.timeOriginUs+481000;
  await c.advance(197.2);
  nativeHold({...c,timeOriginUs:pressUs},relay,100000,1600);
  for(let i=0;i<30;i++)await feedPacket(c,relay,rate,pcm.subarray(i*size,(i+1)*size),462800+i*10000-shift);
  const proposal=outcome(c,'publication');
  gated=true;
  for(const [i,ts] of [[30,792800],[31,802800],[32,812800]]){
    await relay.push(rate,pcm.subarray(i*size,(i+1)*size),ts-shift,0);await c.advance(10);
  }
  const stagedClean=blocked.length===0;
  holdReceipt=true;
  await relay.push(rate,pcm.subarray(33*size,34*size),832800-shift,1);await c.advance(10);
  assert.equal(receipts.length,1);receipts.shift().reply();
  for(let i=0;i<8&&!blocked.length;i++)await settle();
  assert.ok(blocked.length,'the drained plan is blocked in writer.write');
  await relay.push(rate,pcm.subarray(34*size,35*size),lNorm-shift,2);await c.advance(10);
  const asked=receipts.length;
  let released=0;
  for(let k=0;k<late;k++){
    const resolve=blocked.shift();if(!resolve)break;
    resolve();released++;
    for(let i=0;i<8&&!blocked.length;i++)await settle();
  }
  const faultsBeforeReceipt=clockFaults(c);
  receipts.shift()?.reply();
  await settle();await settle();
  const atReceipt=clockFaults(c);
  if(settleWith==='ACK'&&proposal)c.send({type:'published',id:'R',revision:proposal.revision});
  const sealed=outcome(c,'sealed');
  c.send({type:'deadline',id:'R',atUs:pressUs+11000000});
  const draft=outcome(c,'draft');
  gated=holdReceipt=false;
  while(blocked.length)blocked.shift()();
  for(let i=0;i<8;i++){await c.advance(10);while(blocked.length)blocked.shift()();}
  const final=clockFaults(c);
  c.send({type:'detach',source:1});await settle();
  return {proposal:!!proposal,stagedClean,asked,released,faultsBeforeReceipt,atReceipt,final,sealed:sealed?.type??null,draft:draft?.reason??null};
}

for(const shift of [0,W])for(const rate of [16000,44100,48000])
  for(const lNorm of [842800,822800,822799,812800,800000])for(const settleWith of ['ACK','deadline']){
    test(`E3 ${shift?'worker':'page'} ${rate} Hz drained staged plan, counted L at ${lNorm} (${settleWith})`,async t=>{
      const r=await windowB(t,{rate,shift,lNorm,settleWith});
      t.diagnostic(JSON.stringify(r));
      const rollback=lNorm-842800< -20000;
      assert.ok(r.proposal&&r.stagedClean);
      assert.equal(r.final,rollback?1:0,'observe() classification');
      assert.equal(r.atReceipt,r.final,'receipt and observe agree');
      if(rollback)assert.deepEqual([r.sealed,r.draft],[null,'relay_clock_changed']);
      else if(settleWith==='ACK')assert.equal(r.sealed,'sealed');
    });
  }

// E3m: several writes of the plan pass before L's receipt is answered.
for(const rate of [16000,48000])for(const late of [1,2,3,6])for(const lNorm of [800000,822799,842800]){
  test(`E3m ${rate} Hz L receipt after ${late} more plan writes, L at ${lNorm}`,async t=>{
    const r=await windowB(t,{rate,lNorm,late});
    t.diagnostic(JSON.stringify(r));
    const rollback=lNorm-842800< -20000;
    assert.equal(r.final,rollback?1:0);
    assert.equal(r.atReceipt,r.final,'receipt and observe agree');
    if(rollback)assert.deepEqual([r.sealed,r.draft],[null,'relay_clock_changed']);
    else assert.equal(r.sealed,'sealed');
  });
}

// E4: TICKS source. S1 jumps forward and is staged; X re-anchors to WORKER, and its drain blocks
// in S1's write. L is copied during that drain, before X becomes the writer's `previous`.
for(const ticks of [-9e9,9e9])for(const rate of [16000,48000])for(const clock of [false,true])
  for(const [name,lOffset,lDiscards] of [['rollback',-30000,1],['counted forward',20000,1],['uncounted rollback',-30000,0]]){
    test(`E4 ticks ${ticks>0?'+':'-'} ${rate} Hz clock-wait ${clock}: ${name} L while X's re-anchor drain is blocked`,async t=>{
      await import('../../../src/therapy/server/static/capture-v62/mic-capture-clock.js');
      let gated=false;const blocked=[];let holdReceipt=false;const receipts=[];
      const c=nativeRelay(t,{workerOffsetUs:W,attachedOffsetUs:160100,counters:true,
        clockTimeoutMs:clock?new NativeCaptureClock.Provider().timeoutMs:undefined,
        routeCount(reply,_,receipt){if(holdReceipt)receipts.push({reply,receipt});else reply();},
        gateWrite:()=>gated?new Promise(resolve=>{blocked.push(resolve);}):undefined});
      const size=rate/100,relay=c.attach(1),pcm=rawSignal(16*size),pressUs=c.timeOriginUs+481000;
      await c.advance(197.2);
      nativeHold({...c,timeOriginUs:pressUs},relay,100000,1600);
      for(let i=0;i<10;i++)await feedPacket(c,relay,rate,pcm.subarray(i*size,(i+1)*size),ticks+i*10000);
      await relay.push(rate,pcm.subarray(10*size,11*size),ticks+10*10000+30000,0);await c.advance(10);
      for(let i=0;i<4;i++)await c.advance(10);
      gated=true;holdReceipt=true;
      const xRaw=600000-W;
      await relay.push(rate,pcm.subarray(11*size,12*size),xRaw,0);await c.advance(10);
      while(receipts.length)receipts.shift().reply();
      for(let i=0;i<8&&!blocked.length;i++)await settle();
      const blockedAtL=blocked.length;
      await relay.push(rate,pcm.subarray(12*size,13*size),xRaw+lOffset,lDiscards);await c.advance(10);
      const asked=receipts.length;
      while(receipts.length)receipts.shift().reply();
      await settle();await settle();
      const atReceipt=clockFaults(c);
      c.send({type:'deadline',id:'R',atUs:pressUs+11000000});
      const draft=outcome(c,'draft');
      gated=holdReceipt=false;
      for(let i=0;i<8;i++){while(blocked.length)blocked.shift()();while(receipts.length)receipts.shift().reply();await c.advance(10);}
      const final=clockFaults(c);
      const r={blockedAtL,asked,atReceipt,final,draft:draft?.reason??null,
        effects:c.effects.filter(e=>['fault','native-relay-clock-needed'].includes(e.type)).map(e=>e.type+':'+(e.reason??''))};
      c.send({type:'detach',source:1});await settle();
      t.diagnostic(JSON.stringify(r));
      assert.ok(blockedAtL,'X drain blocked when L is copied');
      if(name==='rollback'){
        assert.equal(r.final,1);
        assert.equal(r.atReceipt,1,'counted rollback behind a re-anchored edge is fenced at its receipt');
        assert.equal(r.draft,'relay_clock_changed');
      }
      if(name==='counted forward')assert.equal(r.atReceipt,0,'no false fence');
    });
  }

// E5: a second lookahead packet arriving during the same block is not copied until the writer
// resumes, so only the first can be fenced at receipt; the second is classified at observe.
for(const rate of [16000,48000])for(const [l1,l2] of [[792800,752800],[752800,742800],[752800,792800]]){
  test(`E5 ${rate} Hz two lookahead packets during a blocked located P: L1 ${l1}, L2 ${l2}`,async t=>{
    await import('../../../src/therapy/server/static/capture-v62/mic-capture-clock.js');
    let holdReceipt=false,gated=false,unblock;const receipts=[];
    const c=nativeRelay(t,{workerOffsetUs:W,attachedOffsetUs:160100,counters:true,
      clockTimeoutMs:new NativeCaptureClock.Provider().timeoutMs,
      routeCount(reply,_,receipt){if(holdReceipt)receipts.push({reply,receipt});else reply();},
      gateWrite:()=>gated?new Promise(resolve=>{unblock=resolve;}):undefined});
    const size=rate/100,relay=c.attach(1),pcm=rawSignal(34*size),pressUs=c.timeOriginUs+481000;
    await c.advance(197.2);
    nativeHold({...c,timeOriginUs:pressUs},relay,100000,1600);
    for(let i=0;i<30;i++)await feedPacket(c,relay,rate,pcm.subarray(i*size,(i+1)*size),462800+i*10000);
    const proposal=outcome(c,'publication');
    holdReceipt=gated=true;
    await relay.push(rate,pcm.subarray(30*size,31*size),772800,1);await c.advance(10);
    receipts.shift().reply();
    for(let i=0;i<8&&!unblock;i++)await settle();
    await relay.push(rate,pcm.subarray(31*size,32*size),l1,2);await c.advance(10);
    const askedL1=receipts.length;receipts.shift()?.reply();await settle();
    await relay.push(rate,pcm.subarray(32*size,33*size),l2,3);await c.advance(10);
    const askedL2=receipts.length;receipts.shift()?.reply();await settle();
    const atReceipt=clockFaults(c);
    c.send({type:'published',id:'R',revision:proposal.revision});
    const sealed=outcome(c,'sealed')?.type??null;
    gated=false;holdReceipt=false;unblock();
    for(let i=0;i<8;i++){while(receipts.length)receipts.shift().reply();await c.advance(10);}
    const final=clockFaults(c);
    c.send({type:'detach',source:1});await settle();
    const r={askedL1,askedL2,atReceipt,final,sealed};
    t.diagnostic(JSON.stringify(r));
    assert.equal(askedL2,0,'L2 is not copied while the writer is blocked');
    assert.ok(final<=1,'reported at most once');
    if(l1<762800)assert.deepEqual([atReceipt,final,sealed],[1,1,null]);
  });
}

// ---------------------------------------------------------------- round 9: F8-2 rendered floor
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

// F1: hands-free look-back across rates, read-ahead and onset depth including the ring edge.
for(const rate of [16000,44100,48000])for(const lag of [0,3,6,9,12])for(const backMs of [0,100,128,129,200]){
  test(`F1 ${rate} Hz hands-free onset ${backMs} ms before arm, renderer ${lag*10} ms behind`,async t=>{
    const r=laggedRelay(t,rate),{c,relay}=r,idle=100,pcm=rawSignal((idle+80)*r.size);
    for(let i=0;i<idle;i++)await r.step(pcm,lag);
    const rendered=r.renderedCount(),pressSample=rendered-backMs*16,armUs=c.timeOriginUs+idle*10000;
    c.send({type:'arm',id:'R',mode:'auto',owner:'o',session:'s',pressUs:armUs-backMs*1000,deliveredUs:armUs,pressSample});
    grant(c,'R');
    for(let i=idle;i<idle+60;i++)await r.step(pcm,lag);
    c.send({type:'release',id:'R',releaseSample:pressSample+8000});
    for(let i=idle+60;i<idle+80;i++)await r.step(pcm,lag);
    await r.playTo(relay.written.length);await relay.render(zeros(128),zeros(128));
    const fin=finalOf(c,'R'),lookback=pressSample-6400,ringFloor=rendered-8448;
    t.diagnostic(JSON.stringify({pressSample,lookback,ringFloor,renderedAtArm:rendered,outcome:summary(fin)}));
    assert.equal(fin?.type,'publication');
    assert.deepEqual(c.payload,offlineOf(pcm,rate).slice(fin.first,fin.end),'exact, once, in order');
    if(lookback>=ringFloor)assert.equal(fin.first,lookback,`look-back clipped by ${fin.first-lookback}`);
    else assert.ok(fin.first>=Math.floor(ringFloor/128)*128,'no ownership before the render ring');
  });
}

// F2: hold press-start across rates, read-ahead and delivery delay.
for(const rate of [16000,44100,48000])for(const lag of [0,3,6,9])for(const delayMs of [300,500,520,540,560]){
  test(`F2 ${rate} Hz hold press ${delayMs} ms before delivery, renderer ${lag*10} ms behind`,async t=>{
    const r=laggedRelay(t,rate),{c,relay}=r,total=delayMs/10+40,pcm=rawSignal(total*r.size);
    for(let i=0;i<delayMs/10;i++)await r.step(pcm,lag);
    const ringFloor=Math.max(0,r.renderedCount()-8448);
    armAt(c,relay,'R',0,delayMs*1000);grant(c,'R');
    for(let i=delayMs/10;i<total;i++)await r.step(pcm,lag);
    const releaseMs=delayMs+100;
    c.send({type:'release',id:'R',atUs:c.timeOriginUs+releaseMs*1000,frameMapping:mapping(relay,'release',releaseMs*16)});
    c.send({type:'input-barrier',atUs:c.timeOriginUs+(releaseMs+200)*1000});
    await r.playTo(relay.written.length);await relay.render(zeros(128),zeros(128));
    const fin=finalOf(c,'R');
    t.diagnostic(JSON.stringify({ringFloor,outcome:summary(fin)}));
    assert.ok(fin);
    if(ringFloor===0)assert.equal(fin.type,'publication');
    if(fin.type==='publication'){
      assert.equal(fin.first,0,`published without the first ${fin.first} samples after the press`);
      assert.deepEqual(c.payload.slice(0,fin.end),offlineOf(pcm,rate).slice(0,fin.end));
    }else{
      assert.ok(fin.first>=Math.floor(ringFloor/128)*128);
      assert.deepEqual(c.payload,offlineOf(pcm,rate).slice(fin.first,fin.first+c.payload.length));
    }
  });
}

// F3: delayed hold with read-ahead, then release and hard cutoff: rendered prefix plus cached raw
// suffix. The draft must be one exact contiguous run through the release read, never doubled.
for(const rate of [16000,44100,48000])for(const lag of [0,3,6,9])for(const delayMs of [80,400,520]){
  test(`F3 ${rate} Hz delayed hold ${delayMs} ms, renderer ${lag*10} ms behind, hard cutoff`,async t=>{
    const r=laggedRelay(t,rate),{c,relay}=r,packets=delayMs/10+5,pcm=rawSignal(packets*r.size);
    for(let i=0;i<delayMs/10;i++)await r.step(pcm,lag);
    armAt(c,relay,'R',0,delayMs*1000);grant(c,'R');
    for(let i=delayMs/10;i<packets;i++)await r.step(pcm,lag);
    const rendered=r.renderedCount(),atUs=c.timeOriginUs+packets*10000;
    c.send({type:'release',id:'R',atUs,frameMapping:mapping(relay,'release',rendered)});
    c.send({type:'source-cutoff',source:1,hardRelayCutoff:true,frameMapping:mapping(relay,'cutoff',rendered)});
    await relay.close();
    const fin=finalOf(c,'R'),all=offlineOf(pcm,rate);
    t.diagnostic(JSON.stringify({rendered,read:all.length,kept:c.payload.length,outcome:summary(fin)}));
    assert.equal(fin?.type,'draft');
    assert.deepEqual(c.payload,all,'every read sample once, in order');
    assert.deepEqual(fin.missingPcm,[]);
  });
}

// F4: hold A publishes, then hands-free B's look-back reaches back over A. No sample twice.
for(const rate of [16000,48000])for(const lag of [0,6,9])for(const aMode of ['hold','auto']){
  test(`F4 ${rate} Hz ${aMode} A then hands-free B look-back over A, renderer ${lag*10} ms behind`,async t=>{
    const r=laggedRelay(t,rate),{c,relay}=r,pcm=rawSignal(200*r.size);
    for(let i=0;i<50;i++)await r.step(pcm,lag);
    const aPress=r.renderedCount();
    if(aMode==='hold')armAt(c,relay,'A',500000,500000,aPress);
    else c.send({type:'arm',id:'A',mode:'auto',owner:'o',session:'s',pressUs:c.timeOriginUs+500000,deliveredUs:c.timeOriginUs+500000,pressSample:aPress});
    grant(c,'A');
    for(let i=50;i<70;i++)await r.step(pcm,lag);
    if(aMode==='hold'){
      c.send({type:'release',id:'A',atUs:c.timeOriginUs+700000,frameMapping:mapping(relay,'releaseA',r.renderedCount())});
      c.send({type:'input-barrier',atUs:c.timeOriginUs+900000});
    }else c.send({type:'release',id:'A',releaseSample:aPress+3200});
    for(let i=70;i<90;i++)await r.step(pcm,lag);
    const pa=finalOf(c,'A');
    if(pa?.type==='publication')c.send({type:'published',id:'A',revision:pa.revision});
    const pressSample=r.renderedCount();
    c.send({type:'arm',id:'B',mode:'auto',owner:'o',session:'s',pressUs:c.timeOriginUs+900000,deliveredUs:c.timeOriginUs+900000,pressSample});
    grant(c,'B');
    for(let i=90;i<150;i++)await r.step(pcm,lag);
    c.send({type:'release',id:'B',releaseSample:pressSample+8000});
    for(let i=150;i<170;i++)await r.step(pcm,lag);
    await r.playTo(relay.written.length);await relay.render(zeros(128),zeros(128));
    const turns=turnPayloads(c),all=offlineOf(pcm,rate);
    t.diagnostic(JSON.stringify({pressSample,turns:turns.map(({pcm,...x})=>x),A:summary(finalOf(c,'A')),B:summary(finalOf(c,'B'))}));
    for(const turn of turns)assert.deepEqual(turn.pcm,all.slice(turn.first,turn.end),`${turn.id} exact`);
    const a=turns.find(x=>x.id==='A'),b=turns.find(x=>x.id==='B');
    assert.ok(a&&b);
    assert.ok(b.first>=a.end,`B re-publishes ${a.end-b.first} samples of A`);
  });
}

// F5: hold B cancelled, then hands-free C's look-back reaches over B. Cancelled audio in nobody.
for(const rate of [16000,48000])for(const lag of [0,6,9]){
  test(`F5 ${rate} Hz B cancelled then hands-free C look-back over B, renderer ${lag*10} ms behind`,async t=>{
    const r=laggedRelay(t,rate),{c,relay}=r,pcm=rawSignal(200*r.size);
    for(let i=0;i<50;i++)await r.step(pcm,lag);
    armAt(c,relay,'B',500000,500000,r.renderedCount());grant(c,'B');
    for(let i=50;i<70;i++)await r.step(pcm,lag);
    const cancelFrame=r.renderedCount();
    c.send({type:'cancel',id:'B',atUs:c.timeOriginUs+700000,frameMapping:mapping(relay,'cancelB',cancelFrame)});
    for(let i=70;i<80;i++)await r.step(pcm,lag);
    const pressSample=r.renderedCount();
    c.send({type:'arm',id:'C',mode:'auto',owner:'o',session:'s',pressUs:c.timeOriginUs+800000,deliveredUs:c.timeOriginUs+800000,pressSample});
    grant(c,'C');
    for(let i=80;i<140;i++)await r.step(pcm,lag);
    c.send({type:'release',id:'C',releaseSample:pressSample+8000});
    for(let i=140;i<160;i++)await r.step(pcm,lag);
    await r.playTo(relay.written.length);await relay.render(zeros(128),zeros(128));
    const turns=turnPayloads(c),all=offlineOf(pcm,rate);
    t.diagnostic(JSON.stringify({cancelFrame,pressSample,turns:turns.map(({pcm,...x})=>x),B:summary(finalOf(c,'B')),C:summary(finalOf(c,'C'))}));
    assert.equal(turns.some(x=>x.id==='B'),false);
    const ct=turns.find(x=>x.id==='C');assert.ok(ct);
    assert.deepEqual(ct.pcm,all.slice(ct.first,ct.end));
    assert.ok(ct.first>=cancelFrame,`C carries ${cancelFrame-ct.first} cancelled samples`);
  });
}

// F6: renderer stalls with no row while the reader keeps going past the 528 ms cache, then an
// arm, release and hard cutoff. Records what each pin keeps and what it reports.
for(const rate of [16000,48000])for(const mode of ['hold','auto'])for(const stallMs of [300,600,900]){
  test(`F6 ${rate} Hz ${mode} after a ${stallMs} ms renderer stall, hard cutoff`,async t=>{
    const r=laggedRelay(t,rate),{c,relay}=r,pre=30,stall=stallMs/10,post=30,pcm=rawSignal((pre+stall+post)*r.size);
    for(let i=0;i<pre;i++)await r.step(pcm,0);
    const stalledAt=r.renderedCount();
    for(let i=pre;i<pre+stall;i++)await r.step(pcm,1e9);
    const armUs=(pre+stall)*10000;
    if(mode==='hold')armAt(c,relay,'R',(pre-5)*10000,armUs,stalledAt-800);
    else c.send({type:'arm',id:'R',mode:'auto',owner:'o',session:'s',pressUs:c.timeOriginUs+(pre-5)*10000,deliveredUs:c.timeOriginUs+armUs,pressSample:stalledAt-800});
    grant(c,'R');
    for(let i=pre+stall;i<pre+stall+post;i++)await r.step(pcm,1e9);
    if(mode==='hold')c.send({type:'release',id:'R',atUs:c.timeOriginUs+(pre+stall+post)*10000,frameMapping:mapping(relay,'release',stalledAt)});
    else c.send({type:'release',id:'R',releaseSample:stalledAt-800+8000});
    c.send({type:'source-cutoff',source:1,hardRelayCutoff:true,frameMapping:mapping(relay,'cutoff',stalledAt)});
    await relay.close();
    if(!finalOf(c,'R'))c.send({type:'deadline',id:'R',atUs:c.timeOriginUs+20000000});
    const fin=finalOf(c,'R'),all=offlineOf(pcm,rate);
    const kept=c.payload.length,start=kept?all.findIndex((_,i)=>i+kept<=all.length&&all[i]===c.payload[0]&&all[i+1]===c.payload[1]&&all[i+2]===c.payload[2]):-1;
    t.diagnostic(JSON.stringify({stalledAt,read:all.length,kept,start,outcome:summary(fin)}));
    const ownedEnd=Math.min(all.length,mode==='auto'?stalledAt+7200:all.length);
    if(fin?.type==='draft')assertDraftTiles(fin,c.payload,all,mode==='hold'?stalledAt-800:Math.max(0,stalledAt-800-6400),ownedEnd);
  });
}

// F7: the same stall, but the arm is delivered promptly: hold pressed during the stall (its
// frame mapping is the stalled frame), or a hands-free onset at the last rendered sample.
for(const rate of [16000,48000])for(const mode of ['hold','auto'])for(const stallMs of [300,600,900]){
  test(`F7 ${rate} Hz prompt ${mode} arm with a ${stallMs} ms renderer stall, hard cutoff`,async t=>{
    const r=laggedRelay(t,rate),{c,relay}=r,pre=30,stall=stallMs/10,post=30,pcm=rawSignal((pre+stall+post)*r.size);
    for(let i=0;i<pre;i++)await r.step(pcm,0);
    const stalledAt=r.renderedCount();
    let armAtPacket;
    if(mode==='auto'){
      armAtPacket=pre;
      c.send({type:'arm',id:'R',mode:'auto',owner:'o',session:'s',pressUs:c.timeOriginUs+pre*10000,deliveredUs:c.timeOriginUs+pre*10000,pressSample:stalledAt});
      grant(c,'R');
    }
    for(let i=pre;i<pre+stall;i++)await r.step(pcm,1e9);
    if(mode==='hold'){
      armAtPacket=pre+stall;
      armAt(c,relay,'R',(pre+stall)*10000,(pre+stall)*10000,stalledAt);grant(c,'R');
    }
    for(let i=pre+stall;i<pre+stall+post;i++)await r.step(pcm,1e9);
    if(mode==='hold')c.send({type:'release',id:'R',atUs:c.timeOriginUs+(pre+stall+post)*10000,frameMapping:mapping(relay,'release',stalledAt)});
    else c.send({type:'release',id:'R',releaseSample:stalledAt+8000});
    c.send({type:'source-cutoff',source:1,hardRelayCutoff:true,frameMapping:mapping(relay,'cutoff',stalledAt)});
    await relay.close();
    if(!finalOf(c,'R'))c.send({type:'deadline',id:'R',atUs:c.timeOriginUs+20000000});
    const fin=finalOf(c,'R'),all=offlineOf(pcm,rate);
    const kept=c.payload.length,start=kept?all.findIndex((_,i)=>i+kept<=all.length&&all[i]===c.payload[0]&&all[i+1]===c.payload[1]&&all[i+2]===c.payload[2]):-1;
    const armRead=armAtPacket*160;
    t.diagnostic(JSON.stringify({stalledAt,armRead,read:all.length,kept,start,outcome:summary(fin)}));
    const ownedEnd=Math.min(all.length,mode==='auto'?stalledAt+8000:all.length);
    if(fin?.type==='draft')assertDraftTiles(fin,c.payload,all,mode==='hold'?stalledAt:Math.max(0,stalledAt-6400),ownedEnd);
    assert.ok(fin);
    if(kept)assert.deepEqual(c.payload,all.slice(start,start+kept),'one exact contiguous run');
    assert.equal(start+kept,ownedEnd,'the draft ends at the known publication end or the last available sample');
  });
}

// F8: normal read-ahead, prompt arm, then the renderer delivers `extra` more chunks and stops
// before reaching the reader's position at the arm; release and hard cutoff follow.
for(const ending of ['cutoff','deadline'])for(const rate of [16000,44100,48000])for(const mode of ['hold','auto'])for(const lag of [0,3,6])for(const extra of [0,1,2]){
  test(`F8 ${rate} Hz prompt ${mode}, renderer ${lag*10} ms behind, stops ${extra} chunks after the arm, ${ending==='cutoff'?'hard cutoff':'deadline while stalled'}`,async t=>{
    const r=laggedRelay(t,rate),{c,relay}=r,pre=40,post=30,pcm=rawSignal((pre+post)*r.size);
    for(let i=0;i<pre;i++)await r.step(pcm,lag);
    const pressFrame=r.renderedCount(),readAtArm=relay.written.reduce((n,chunk)=>n+chunk.numberOfFrames,0);
    if(mode==='hold')armAt(c,relay,'R',pre*10000,pre*10000,pressFrame);
    else c.send({type:'arm',id:'R',mode:'auto',owner:'o',session:'s',pressUs:c.timeOriginUs+pre*10000,deliveredUs:c.timeOriginUs+pre*10000,pressSample:pressFrame});
    grant(c,'R');
    for(let k=0;k<extra;k++){const chunk=relay.written[pressFrame/160+k];if(chunk)await relay.render(plane(chunk,0),plane(chunk,1));}
    const delivered=r.renderedCount()+extra*160;
    for(let i=pre;i<pre+post;i++){await relay.push(rate,pcm.subarray(i*r.size,(i+1)*r.size),i*10000);await c.advance(10);}
    if(mode==='hold')c.send({type:'release',id:'R',atUs:c.timeOriginUs+(pre+post)*10000,frameMapping:mapping(relay,'release',delivered)});
    else c.send({type:'release',id:'R',releaseSample:pressFrame+8000});
    if(ending==='cutoff'){
      c.send({type:'source-cutoff',source:1,hardRelayCutoff:true,frameMapping:mapping(relay,'cutoff',delivered)});
      await relay.close();
    }
    if(!finalOf(c,'R'))c.send({type:'deadline',id:'R',atUs:c.timeOriginUs+20000000});
    const fin=finalOf(c,'R'),all=offlineOf(pcm,rate);
    const supportedEnd=ending==='deadline'?new PcmResampler(rate).push(floatToPcm16(pcm)).length:all.length;
    const kept=c.payload.length,first=fin?.first??0;
    t.diagnostic(JSON.stringify({pressFrame,readAtArm,delivered,read:all.length,kept,outcome:summary(fin)}));
    if(fin?.type==='draft')assertDraftTiles(fin,c.payload,all,mode==='hold'?pressFrame:Math.max(0,pressFrame-6400),all.length);
    assert.ok(fin);
    assert.deepEqual(c.payload,all.slice(first,first+kept),'one exact contiguous run from the draft start');
    assert.equal(first+kept,supportedEnd,'every real converted sample through the owned end is kept exactly once');
    const missingTail=all.length-supportedEnd;
    assert.deepEqual((fin.missingPcm??[]).filter(hole=>hole.first===kept&&hole.end===kept&&hole.undeliveredSamples!==undefined),
      missingTail?[{first:kept,end:kept,undeliveredSamples:missingTail}]:[],'the known end accounts for every unsupported trailing sample');
  });
}

for(const rate of [16000,44100,48000])for(const mode of ['hold','auto'])for(const lag of [0,3,6,'unrendered']){
  test(`F9 paired ${rate} Hz ${mode}, renderer ${lag==='unrendered'?'unrendered':lag*10+' ms behind'}`,async t=>{
    const results={},coverage={};
    for(const ending of ['draft','publication'])await t.test(ending,async child=>{
      const r=laggedRelay(child,rate),{c,relay}=r,pre=mode==='auto'&&lag==='unrendered'?50:40,post=40;
      const pcm=rawSignal((pre+post+20)*r.size);
      for(let i=0;i<pre;i++)await r.step(pcm,lag==='unrendered'?1e9:lag);
      const pressFrame=r.renderedCount(),pressSample=mode==='auto'&&lag==='unrendered'?7000:pressFrame;
      if(mode==='hold')armAt(c,relay,'R',pre*10000,pre*10000,pressFrame);
      else c.send({type:'arm',id:'R',mode:'auto',owner:'o',session:'s',pressUs:c.timeOriginUs+pre*10000,
        deliveredUs:c.timeOriginUs+pre*10000,pressSample});
      grant(c,'R');
      for(let i=pre;i<pre+post;i++){
        if(ending==='publication')await r.step(pcm,0);
        else {await relay.push(rate,pcm.subarray(i*r.size,(i+1)*r.size),i*10000);await c.advance(10);}
      }
      const releasedAt=(pre+post)*10000;
      if(mode==='hold')c.send({type:'release',id:'R',atUs:c.timeOriginUs+releasedAt,frameMapping:mapping(relay,'release',pressFrame)});
      else c.send({type:'release',id:'R',releaseSample:pressSample+8000});
      if(ending==='draft'){
        c.send({type:'source-cutoff',source:1,hardRelayCutoff:true,frameMapping:mapping(relay,'cutoff',pressFrame)});
        await relay.close();
        if(!finalOf(c,'R'))c.send({type:'deadline',id:'R',atUs:c.timeOriginUs+20000000});
      }else{
        c.send({type:'input-barrier',atUs:c.timeOriginUs+releasedAt+200000});
        for(let i=pre+post;i<pre+post+20;i++)await r.step(pcm,0);
        await r.playTo(relay.written.length);await relay.render(zeros(128),zeros(128));
        await relay.close();
      }
      const fin=finalOf(c,'R');
      child.diagnostic(JSON.stringify({rate,mode,lag,ending,outcome:summary(fin)}));
      assert.equal(fin?.type,ending);
      results[ending]={first:fin.first,pcm:c.payload.slice(0,64),pressFrame,pressSample,readerAtArm:pre*160};
      if(ending==='draft')Object.assign(coverage,{effect:fin,pcm:c.payload.slice(),all:offlinePcm(pcm.subarray(0,(pre+post)*r.size),rate)});
      child.diagnostic(JSON.stringify({rate,mode,lag,ending,...results[ending]}));
    });
    const {draft,publication}=results;
    assert.ok(draft&&publication,'both paired outcomes retain PCM');
    assert.equal(draft.first,publication.first,'the same take starts at the same sample when kept or published');
    assert.deepEqual(draft.pcm,publication.pcm,'the paired takes have the same exact opening PCM');
    assertDraftTiles(coverage.effect,coverage.pcm,coverage.all,publication.first,coverage.all.length);
  });
}

for(const rate of [16000,44100,48000])for(const mode of ['hold','auto'])for(const stallMs of [600,900]){
  test(`F9 keep both ${rate} Hz ${mode} across ${stallMs} ms idle stall`,async t=>{
    const r=laggedRelay(t,rate),{c,relay}=r,pre=30,stall=stallMs/10,post=30;
    const pcm=rawSignal((pre+stall+post)*r.size);
    for(let i=0;i<pre;i++)await r.step(pcm,0);
    const through=r.renderedCount(),pressSample=through-800;
    for(let i=pre;i<pre+stall;i++)await r.step(pcm,1e9);
    const readerAtArm=(pre+stall)*160,cacheFirst=readerAtArm-8448;
    if(mode==='hold')armAt(c,relay,'R',(pre-5)*10000,(pre+stall)*10000,pressSample);
    else c.send({type:'arm',id:'R',mode:'auto',owner:'o',session:'s',pressUs:c.timeOriginUs+(pre-5)*10000,
      deliveredUs:c.timeOriginUs+(pre+stall)*10000,pressSample});
    grant(c,'R');
    for(let i=pre+stall;i<pre+stall+post;i++)await r.step(pcm,1e9);
    if(mode==='hold')c.send({type:'release',id:'R',atUs:c.timeOriginUs+(pre+stall+post)*10000,frameMapping:mapping(relay,'release',through)});
    else c.send({type:'release',id:'R',releaseSample:pressSample+8000});
    c.send({type:'source-cutoff',source:1,hardRelayCutoff:true,frameMapping:mapping(relay,'cutoff',through)});
    await relay.close();
    if(!finalOf(c,'R'))c.send({type:'deadline',id:'R',atUs:c.timeOriginUs+20000000});
    const fin=finalOf(c,'R'),all=offlineOf(pcm,rate),first=mode==='hold'?pressSample:Math.max(0,pressSample-6400);
    const ownedEnd=mode==='auto'?pressSample+8000:all.length;
    const opening=all.slice(first,through),suffix=all.slice(cacheFirst,ownedEnd);
    assert.equal(suffix.length,mode==='hold'?13248:stallMs===600?(rate===16000?6048:5888):(rate===16000?1248:1088),'keep the baseline suffix at or before the known publication end');
    assert.equal(fin?.type,'draft');
    assert.deepEqual(c.payload,[...opening,...suffix],'keep the owned rendered opening and the suffix through the known publication end once');
    assert.deepEqual(fin.missingPcm,[{first:opening.length,end:opening.length,undeliveredSamples:cacheFirst-through}],
      'only the genuinely unavailable interval is missing');
    assert.equal(fin.continuity,'unconfirmed');
    assert.equal(c.effects.some(e=>e.type==='publication'),false);
    assertDraftTiles(fin,c.payload,all,first,ownedEnd);
  });
}

test('F9 empty rendered hands-free range retains sample 600 without a negative-length PCM crash',t=>{
  const ledger=new TurnLedger(),pcm=Int16Array.from(rawSignal(14400),quantize);
  ledger.accept({type:'attach',source:1,epoch:'source-1',timeKind:'render',nativeFrames:true,sourceMarkers:true,
    frameEpoch:'f',sourceEpoch:'source-1',frameAnchor:0,rate:16000,tailUs:100000,atUs:0,relayTimeOriginUs:0});
  ledger.setNativeRelayTail?.(1,{produced:14400,chunks:[{first:0,pcm}],packets:new Map(),
    reads:[{end:8000,atUs:490000,ordinal:1},{end:14400,atUs:890000,ordinal:2}],preview:()=>new Int16Array(0)});
  ledger.accept({type:'native-raw-span',source:1,first:0,end:8000,timestampUs:0,clockEndUs:500000,
    rate:16000,losses:[],labelGapUs:0,timestampRealm:'page',realmTransitions:0,readAtUs:490000,ordinal:1,clockEpoch:0});
  ledger.accept({type:'arm',id:'R',mode:'auto',owner:'o',session:'s',pressUs:500000,deliveredUs:500000,pressSample:7000});
  ledger.accept({type:'promote',id:'R'});ledger.accept({type:'policy',id:'R',granted:true});
  ledger.accept({type:'native-raw-span',source:1,first:8000,end:14400,timestampUs:500000,clockEndUs:900000,
    rate:16000,losses:[],labelGapUs:0,timestampRealm:'page',realmTransitions:0,readAtUs:890000,ordinal:2,clockEpoch:0});
  ledger.accept({type:'release',id:'R',releaseSample:15000});
  let effects;
  assert.doesNotThrow(()=>{effects=ledger.accept({type:'deadline',id:'R',atUs:20000000});},
    /Invalid typed array length: -600/,'an empty rendered range cannot allocate negative PCM');
  const draft=effects.find(e=>e.type==='draft');
  t.diagnostic(JSON.stringify({tailSupported:typeof ledger.setNativeRelayTail==='function',outcomes:effects.filter(e=>['draft','not-recorded'].includes(e.type)).map(summary)}));
  assert.equal(draft?.first,600,'the paired publication starts at the 7000-sample onset minus its 6400-sample look-back');
  assert.deepEqual(Array.from(draft.pcm),Array.from(pcm.subarray(600)));
  assertDraftTiles(draft,draft.pcm,pcm,600,pcm.length);
});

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
    if(hole.unknown===true){
      assert.equal(hole.undeliveredSamples,undefined,'unknown metadata never invents an exact count');
      continue;
    }
    assert.ok(Number.isSafeInteger(hole.undeliveredSamples)&&hole.undeliveredSamples>0,'each hole has an exact positive extent');
    raw+=hole.undeliveredSamples;
    assert.ok(raw<=end,'a hole cannot overlap the end or another owned range');
  }
  assert.deepEqual(pcm.slice(stored),all.slice(raw,end),'the final stored span reaches the owned end');
  raw+=pcm.length-stored;
  assert.equal(raw,end,'PCM and missing spans tile the publication-mapped range exactly');
}

for(const rate of [16000,44100,48000]){
  test(`F9 ${rate} Hz a cancelled raw range is ownership, not a leading loss`,t=>{
    const ledger=new TurnLedger(),all=Int16Array.from(offlinePcm(rawSignal(rate*12800/16000),rate));
    ledger.accept({type:'attach',source:1,epoch:'source-1',timeKind:'render',nativeFrames:true,sourceMarkers:true,
      frameEpoch:'f',sourceEpoch:'source-1',rate:16000,tailUs:100000,atUs:0,relayTimeOriginUs:0});
    const tail={produced:6400,chunks:[{first:0,pcm:all.subarray(0,6400)}],packets:new Map(),
      reads:[{end:6400,atUs:399999,ordinal:1}],frameAnchor:()=>0,preview:()=>new Int16Array(0)};
    ledger.setNativeRelayTail(1,tail);
    const map=(name,frame)=>({...mark(name,frame),sourceEpoch:'source-1'});
    const span=(first,end,ordinal)=>ledger.accept({type:'native-raw-span',source:1,first,end,
      timestampUs:first*62.5,clockEndUs:end*62.5,rate,losses:[],labelGapUs:0,timestampRealm:'page',
      realmTransitions:0,readAtUs:end*62.5-1,ordinal,clockEpoch:0});
    span(0,6400,1);
    ledger.accept({type:'arm',id:'A',mode:'hold',owner:'o',session:'s',pressUs:0,deliveredUs:0,frameMapping:map('armA',0)});
    ledger.accept({type:'cancel',id:'A',atUs:400000,frameMapping:map('cancelA',6400)});
    tail.idleFloor=6400;tail.produced=12800;tail.chunks=[{first:6400,pcm:all.subarray(6400)}];
    tail.reads=[{end:12800,atUs:799999,ordinal:2}];
    ledger.accept({type:'arm',id:'R',mode:'hold',owner:'o',session:'s',pressUs:400000,deliveredUs:400000,frameMapping:map('armR',6400)});
    ledger.accept({type:'promote',id:'R'});ledger.accept({type:'policy',id:'R',granted:true});
    span(6400,12800,2);
    ledger.accept({type:'release',id:'R',atUs:800000,frameMapping:map('releaseR',12800)});
    const effects=ledger.accept({type:'deadline',id:'R',atUs:20000000}),draft=effects.find(e=>e.type==='draft');
    assert.ok(draft);assert.equal(draft.first,6400);
    assert.deepEqual(draft.missingPcm,[],'cancelled predecessor audio must not be reported as the new turn\'s missing opening');
    assertDraftTiles(draft,draft.pcm,all,6400,all.length);
    t.diagnostic(JSON.stringify({rate,first:draft.first,kept:draft.pcm.length,missing:draft.missingPcm}));
  });
}

for(const rate of [16000,44100,48000])for(const successor of ['auto','hold'])for(const retired of [false,true])for(const anchor of [0,8192]){
  test(`F9 composition ${rate} Hz ${successor} successor ${retired?'cancelled':'live'}, anchor ${anchor}`,async t=>{
    const results={};
    for(const output of ['draft','publication'])await t.test(output,async child=>{
      const c=nativeRelay(child,{frameAnchor:anchor}),relay=c.attach(1),size=rate/100,pcm=rawSignal(80*size);
      for(let i=0;i<30;i++){await relay.push(rate,pcm.subarray(i*size,(i+1)*size),i*10000);await c.advance(10);}
      c.send({type:'arm',id:'A',mode:'auto',owner:'o',session:'s',pressUs:c.timeOriginUs+300000,
        deliveredUs:c.timeOriginUs+300000,pressSample:0});grant(c,'A');
      for(let i=30;i<60;i++){await relay.push(rate,pcm.subarray(i*size,(i+1)*size),i*10000);await c.advance(10);}
      c.send({type:'release',id:'A',releaseSample:8000});
      if(successor==='auto')c.send({type:'arm',id:'B',mode:'auto',owner:'o',session:'s',pressUs:c.timeOriginUs+562500,
        deliveredUs:c.timeOriginUs+600000,pressSample:9000});
      else armAt(c,relay,'B',562500,600000,anchor+9000);
      grant(c,'B');
      for(let i=60;i<80;i++){await relay.push(rate,pcm.subarray(i*size,(i+1)*size),i*10000);await c.advance(10);}
      if(retired)c.send({type:'cancel',id:'B',atUs:c.timeOriginUs+800000,frameMapping:mapping(relay,'cancelB',anchor+12800)});
      c.send({type:'deadline',id:'A',atUs:c.timeOriginUs+20000000});
      if(output==='publication'){
        await relay.eof();await relay.play();await relay.render(zeros(2048),zeros(2048));
      }
      if(!retired){
        if(successor==='auto')c.send({type:'release',id:'B',releaseSample:12000});
        else c.send({type:'release',id:'B',atUs:c.timeOriginUs+800000,frameMapping:mapping(relay,'releaseB',anchor+12800)});
      }
      if(output==='draft')c.send({type:'source-cutoff',source:1,hardRelayCutoff:true,frameMapping:mapping(relay,'cutoff',anchor)});
      if(output==='publication')await relay.render(zeros(2048),zeros(2048));
      await relay.close();
      if(output==='publication'){
        const published=c.effects.findLast(e=>e.type==='publication'&&e.id==='B');
        if(published)c.send({type:'published',id:'B',revision:published.revision});
      }
      c.send({type:'deadline',id:'B',atUs:c.timeOriginUs+20000000});
      const turns=turnPayloads(c),a=turns.find(e=>e.id==='A'),b=turns.find(e=>e.id==='B');
      child.diagnostic(JSON.stringify({rate,successor,retired,anchor,output,turns:turns.map(({pcm,...x})=>x),finalB:summary(finalOf(c,'B'))}));
      assert.equal(a?.type,'draft','A is unsent in both composition arms');
      assert.equal(a.end,8000,'the known auto publication end precedes the successor ownership boundary');
      if(retired){
        assert.equal(b,undefined,'cancelled audio reaches nobody');
        assert.equal(finalOf(c,'B')?.type,'discarded');
      }else{
        assert.equal(b?.type,output);
        assert.equal(b.first,successor==='auto'?a.end:9000,'the successor retains its publication opening under the existing look-back rule');
      }
      const all=offlineOf(pcm,rate),gaps=retired?[[a.end,12800]]:[[a.end,b.first],...(b.end<12800?[[b.end,12800]]:[])];
      assertCompositionTiles(turns,gaps,all);
      results[output]=turns.map(({pcm,...x})=>x);
    });
    assert.ok(results.draft&&results.publication,'both composition arms emit the predecessor');
    assert.equal(results.draft[0].end,results.publication[0].end,'A keeps the same bound while B drafts or publishes');
    if(!retired)assert.equal(results.draft[1].first,results.publication[1].first,'B has the same opening after an unsent A');
  });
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

for(const anchor of [8192,{frame:8192,nested:{value:1}}]){
  test(`F9 frame-anchor query is read-only for ${typeof anchor}`,t=>{
    let tail;
    const set=TurnLedger.prototype.setNativeRelayTail;
    t.mock.method(TurnLedger.prototype,'setNativeRelayTail',function(source,value){tail=value;return set.call(this,source,value);});
    const c=nativeRelay(t,{frameAnchor:anchor});c.attach(1);
    assert.equal(typeof tail.frameAnchor,'function');
    const result=tail.frameAnchor();
    if(typeof anchor==='number')assert.equal(result,anchor);
    else{
      assert.deepEqual(result,anchor);assert.notEqual(result,anchor);
      result.nested.value=2;
      assert.equal(anchor.nested.value,1,'query callers cannot mutate the assembler anchor');
    }
  });
}

test('F9 frame-anchor query returns undefined before a native adapter exists',t=>{
  let tail;
  const set=TurnLedger.prototype.setNativeRelayTail;
  t.mock.method(TurnLedger.prototype,'setNativeRelayTail',function(source,value){tail=value;return set.call(this,source,value);});
  const core=createCaptureCore({host:'test',post(){}});
  core.receive({type:'attach',source:1,epoch:'source-1',timeKind:'render',nativeFrames:true,sourceMarkers:true,
    frameEpoch:'f',sourceEpoch:'source-1',frameAnchor:8192,rate:16000,tailUs:100000,atUs:0,relayTimeOriginUs:0,
    relayReadable:new ReadableStream({}),relayWritable:new WritableStream({})});
  t.after(()=>core.receive({type:'detach',source:1}));
  assert.equal(typeof tail.frameAnchor,'function');
  assert.equal(tail.frameAnchor(),undefined,'no adapter must not manufacture an anchor of zero');
});

test('F9 an undefined anchor gives no empty-ring hold boundary',()=>{
  const ledger=new TurnLedger(),pcm=Int16Array.from(rawSignal(12800),quantize);
  ledger.accept({type:'attach',source:1,epoch:'source-1',timeKind:'render',nativeFrames:true,sourceMarkers:true,
    frameEpoch:'f',sourceEpoch:'source-1',rate:16000,tailUs:100000,atUs:0,relayTimeOriginUs:0});
  ledger.setNativeRelayTail(1,{produced:12800,chunks:[{first:0,pcm}],packets:new Map(),
    reads:[{end:12800,atUs:799999,ordinal:1}],frameAnchor:()=>undefined,preview:()=>new Int16Array(0)});
  ledger.accept({type:'native-raw-span',source:1,first:0,end:12800,timestampUs:0,clockEndUs:800000,
    rate:16000,losses:[],labelGapUs:0,timestampRealm:'page',realmTransitions:0,readAtUs:799999,ordinal:1,clockEpoch:0});
  ledger.accept({type:'arm',id:'R',mode:'hold',owner:'o',session:'s',pressUs:500000,deliveredUs:500000,
    frameMapping:{...mark('arm',8192+9000),sourceEpoch:'source-1'}});
  ledger.accept({type:'promote',id:'R'});ledger.accept({type:'policy',id:'R',granted:true});
  ledger.accept({type:'release',id:'R',atUs:800000,frameMapping:{...mark('release',8192+12800),sourceEpoch:'source-1'}});
  const effects=ledger.accept({type:'deadline',id:'R',atUs:20000000});
  assert.equal(effects.some(e=>e.type==='draft'||e.type==='publication'),false,'an unknown epoch must not invent a source-zero ownership cut');
  assert.equal(effects.find(e=>e.type==='not-recorded')?.reason,'unproved_capture');
});

for(const rate of [16000,44100,48000]){
  test(`F9 ${rate} Hz cancelled raw look-back is ownership, not a leading loss`,t=>{
    const ledger=new TurnLedger(),all=Int16Array.from(offlinePcm(rawSignal(rate*12800/16000),rate));
    ledger.accept({type:'attach',source:1,epoch:'source-1',timeKind:'render',nativeFrames:true,sourceMarkers:true,
      frameEpoch:'f',sourceEpoch:'source-1',rate:16000,tailUs:100000,atUs:0,relayTimeOriginUs:0});
    const tail={produced:6400,chunks:[{first:0,pcm:all.subarray(0,6400)}],packets:new Map(),
      reads:[{end:6400,atUs:399999,ordinal:1}],frameAnchor:()=>0,preview:()=>new Int16Array(0)};
    ledger.setNativeRelayTail(1,tail);
    const map=(name,frame)=>({...mark(name,frame),sourceEpoch:'source-1'});
    const span=(first,end,ordinal)=>ledger.accept({type:'native-raw-span',source:1,first,end,
      timestampUs:first*62.5,clockEndUs:end*62.5,rate,losses:[],labelGapUs:0,timestampRealm:'page',
      realmTransitions:0,readAtUs:end*62.5-1,ordinal,clockEpoch:0});
    span(0,6400,1);
    ledger.accept({type:'arm',id:'A',mode:'hold',owner:'o',session:'s',pressUs:0,deliveredUs:0,frameMapping:map('armA',0)});
    ledger.accept({type:'cancel',id:'A',atUs:400000,frameMapping:map('cancelA',6400)});
    tail.idleFloor=6400;tail.produced=12800;tail.chunks=[{first:6400,pcm:all.subarray(6400)}];
    tail.reads=[{end:12800,atUs:799999,ordinal:2}];
    ledger.accept({type:'arm',id:'R',mode:'auto',owner:'o',session:'s',pressUs:400000,deliveredUs:400000,pressSample:6400});
    ledger.accept({type:'promote',id:'R'});ledger.accept({type:'policy',id:'R',granted:true});
    span(6400,12800,2);
    ledger.accept({type:'release',id:'R',atUs:800000,frameMapping:map('releaseR',12800)});
    const effects=ledger.accept({type:'deadline',id:'R',atUs:20000000}),draft=effects.find(e=>e.type==='draft');
    assert.ok(draft);assert.equal(draft.first,6400);
    assert.deepEqual(draft.missingPcm,[],'cancelled predecessor audio must not be reported as the new turn\'s missing opening');
    assertDraftTiles(draft,draft.pcm,all,6400,all.length);
    t.diagnostic(JSON.stringify({rate,first:draft.first,kept:draft.pcm.length,missing:draft.missingPcm}));
  });
}

for(const rate of [16000,44100,48000]){
  test(`F9 ${rate} Hz a proved own end bounds its draft before copying raw tail`,async t=>{
    const r=laggedRelay(t,rate),{c,relay}=r,pcm=rawSignal(40*r.size);
    c.send({type:'arm',id:'R',mode:'auto',owner:'o',session:'s',pressUs:c.timeOriginUs,deliveredUs:c.timeOriginUs,pressSample:0});
    grant(c,'R');
    const prefix=rate===16000?20:21;
    for(let i=0;i<40;i++)await r.step(pcm,i<prefix?0:1e9);
    const through=r.renderedCount();
    c.send({type:'release',id:'R',releaseSample:through});
    c.send({type:'deadline',id:'R',atUs:c.timeOriginUs+20000000});
    const draft=turnPayloads(c).find(e=>e.type==='draft');
    t.diagnostic(JSON.stringify({rate,through,turns:turnPayloads(c).map(({pcm,...x})=>x)}));
    assert.equal(draft?.first,0);
    assert.equal(draft.end,through,'a proved own cut excludes later raw samples');
    assert.deepEqual(draft.pcm,offlineOf(pcm,rate).slice(0,through));
  });
}
