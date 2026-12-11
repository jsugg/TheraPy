import assert from 'node:assert/strict';
import {test} from 'node:test';
import {readFile} from 'node:fs/promises';
import {TurnLedger} from '../../../src/therapy/server/static/capture-v62/turn-ledger.js';
import {createCaptureCore} from '../../../src/therapy/server/static/capture-v62/capture-core.js';
import {normalizePcm} from '../../../src/therapy/server/static/capture-v62/capture-pcm.js';
import {FrameStampProof} from '../../../src/therapy/server/static/capture-v62/render-batcher.js';
import {CAPTURE_RATE, PcmResampler} from '../../../src/therapy/server/static/capture-v61/mic-capture-pcm.js';

// Round 23 review: what a take keeps around a cancelled or refused take.
const MOD=2**24;
const settle=()=>new Promise(setImmediate);
const plane=(chunk,index)=>Array.from(chunk.data.subarray(index*chunk.numberOfFrames,(index+1)*chunk.numberOfFrames));
const quantize=s=>Math.trunc(Math.max(-1,Math.min(1,s))*(s<0?32768:32767));
const rawSignal=length=>Float32Array.from({length},(_,i)=>0.4*Math.sin(i*0.121)+0.18*Math.cos(i*0.077)+0.07*Math.sin(i*1.29));

function nativeRelay(t){
  t.mock.timers.enable({apis:['setTimeout']});
  let elapsed=0;
  t.mock.method(performance,'now',()=>elapsed);
  const savedAudioData=globalThis.AudioData;
  globalThis.AudioData=class{constructor(init){Object.assign(this,init);}close(){}};
  t.after(()=>{globalThis.AudioData=savedAudioData;});
  const timeOriginUs=performance.timeOrigin*1000;
  const effects=[],payload=[];
  const core=createCaptureCore({host:'test',post(message){
    if(message.type==='effect'||message.type==='effect-start')effects.push(message.effect);
    if(message.type==='pcm'){payload.push(...message.pcm);core.receive({type:'pcm-accepted',id:message.id});}
  }});
  const send=event=>core.receive(event);
  const advance=async ms=>{elapsed+=ms;t.mock.timers.tick(ms);await settle();await settle();};
  const attach=source=>{
    const sourceEpoch='source-'+source;
    let raw,input,rendered=0;
    const written=[];
    send({type:'attach',source,epoch:sourceEpoch,timeKind:'render',nativeFrames:true,sourceMarkers:true,frameEpoch:'f',sourceEpoch,
      frameAnchor:0,rate:16000,tailUs:100000,atUs:timeOriginUs,relayTimeOriginUs:timeOriginUs,
      readable:new ReadableStream({start(controller){input=controller;}}),
      relayReadable:new ReadableStream({start(controller){raw=controller;}}),
      relayWritable:new WritableStream({write(frame){written.push(frame);}})});
    t.after(()=>send({type:'detach',source}));
    const push=async(sampleRate,pcm,timestamp)=>{
      raw.enqueue({sampleRate,numberOfChannels:1,numberOfFrames:pcm.length,timestamp,copyTo(channel){channel.set(pcm);},close(){}});
      await settle();await settle();
    };
    const render=async(pcm,markers)=>{
      const end=rendered+pcm.length;
      for(let first=Math.ceil(rendered/128)*128;first<end;first+=128)
        send({type:'native-block',source,block:{epoch:'f',sourceEpoch,firstFrame:first,rawFirstFrame:first,length:128,present:true}});
      const planes=[pcm,Float32Array.from({length:pcm.length},(_,i)=>((rendered+i)%MOD+1)/MOD),markers];
      input.enqueue({sampleRate:16000,numberOfChannels:3,numberOfFrames:pcm.length,timestamp:rendered*62.5,
        copyTo(channel,{planeIndex}){channel.set(planes[planeIndex]);},close(){}});
      rendered=end;
      await settle();await settle();
    };
    return {sourceEpoch,written,push,render,eof:async()=>{raw.close();await settle();await settle();}};
  };
  return {send,attach,advance,effects,payload,timeOriginUs};
}

// One 10 ms raw packet per read. The renderer plays only when asked, so a test can stall it.
function rig(t,rate){
  let tail;
  const set=TurnLedger.prototype.setNativeRelayTail;
  t.mock.method(TurnLedger.prototype,'setNativeRelayTail',function(source,value){tail=value;return set.call(this,source,value);});
  const c=nativeRelay(t),relay=c.attach(1),size=Math.floor(rate/100),pcm=rawSignal(100*size);
  let consumed=0,played=0;
  const reads=[];
  const read=async()=>{
    await relay.push(rate,pcm.subarray(consumed,consumed+size),Math.round(consumed*1e6/rate));consumed+=size;
    const last=tail?.reads?.at(-1);
    if(last&&reads.at(-1)?.atUs!==last.atUs)reads.push({end:last.end,atUs:last.atUs});
  };
  const play=async(n=relay.written.length)=>{while(played<n){const chunk=relay.written[played++];await relay.render(plane(chunk,0),plane(chunk,1));}};
  const step=async(n,render)=>{for(let i=0;i<n;i++){await read();await c.advance(10);if(render)await play();}};
  // One packet whose relay chunk the renderer never plays; returns that chunk's length.
  const stepSkipped=async()=>{await read();await c.advance(10);await play(relay.written.length-1);return relay.written[played++].numberOfFrames;};
  const frames=()=>relay.written.slice(0,played).reduce((n,chunk)=>n+chunk.numberOfFrames,0);
  const now=()=>c.timeOriginUs+performance.now()*1000;
  const endBefore=us=>reads.filter(r=>r.atUs<us).at(-1)?.end??0;
  return {c,relay,step,stepSkipped,frames,now,reads,endBefore};
}
const mapping=(relay,id,frame)=>({epoch:'f',sourceEpoch:relay.sourceEpoch,markId:id,frameLow:frame,frameHigh:frame,lowerKnown:true,mappingValid:true});
const holdArm=(c,relay,id,us,frame)=>{c.send({type:'arm',id,mode:'hold',owner:'o',session:'s',pressUs:us,deliveredUs:us,
  frameMapping:mapping(relay,'arm'+id,frame)});c.send({type:'promote',id});};
// The product's hands-free arm and release: no page press time, a source sample instead.
const autoArm=(c,id,nativeUs,sample)=>{c.send({type:'arm',id,mode:'auto',owner:'o',session:'s',nativeUs,source:1,deliveredUs:nativeUs,
  pressSample:sample});c.send({type:'promote',id,mode:'hands-free'});};
const autoRelease=(c,id,nativeUs,sample)=>c.send({type:'release',id,nativeUs,source:1,releaseSample:sample});
const AUTO_LOOKBACK_SAMPLES=6400;
const finalOf=(c,id)=>c.effects.find(e=>e.id===id&&['draft','publication','not-recorded','discarded'].includes(e.type));
function payloadOf(c,id){
  let offset=0;
  for(const e of c.effects)if(['draft','publication'].includes(e.type)){
    const n=e.end-e.first;
    if(e.id===id)return c.payload.slice(offset,offset+n);
    offset+=n;
  }
  return null;
}
const relayOutput=relay=>relay.written.flatMap(frame=>plane(frame,0).map(quantize)).map(v=>v|0);
const finish=async(c,relay)=>{try{await relay.eof();}catch{}await c.advance(2000);};
// B is a hold released at D after 12 played packets; C (hold) presses right after B's release, at D.
async function holdThenHold(t,rate,how){
  const R=rig(t,rate),{c,relay}=R;
  holdArm(c,relay,'B',c.timeOriginUs,0);
  if(how==='cancelled')c.send({type:'policy',id:'B',granted:true});
  await R.step(12,true);
  const D=R.frames(),T=R.reads.at(-1).atUs;
  c.send({type:'release',id:'B',atUs:T+1,frameMapping:mapping(relay,'releaseB',D)});
  holdArm(c,relay,'C',T+2,D);c.send({type:'policy',id:'C',granted:true});
  const end=()=>how==='refused'?c.send({type:'policy',id:'B',granted:false,atUs:R.now()})
    :c.send({type:'cancel',id:'B',atUs:R.now(),frameMapping:mapping(relay,'cancelB',D)});
  return {R,c,relay,D,bRawEnd:R.endBefore(T+2),end};
}

// The leading-unknown marker compares a take's opening with its own cancel floor.
for(const rate of [8000,44100,48000])for(const how of ['refused','cancelled'])
  test(`${rate} Hz: a hold take pressed as an earlier take is released, then that take is ${how}, opens at the earlier take's last read and marks no unknown start`,async t=>{
    const {R,c,relay,bRawEnd,end}=await holdThenHold(t,rate,how);
    await R.step(3,false);
    end();
    c.send({type:'release',id:'C',atUs:R.now()+1,frameMapping:mapping(relay,'releaseC',R.frames()+480)});
    c.send({type:'deadline',id:'C',atUs:c.timeOriginUs+80000000});
    await finish(c,relay);
    const cc=finalOf(c,'C'),pcm=payloadOf(c,'C');
    assert.equal(cc?.type,'draft');
    assert.equal(cc.first,bRawEnd,'C opens where the earlier take last read before C was pressed');
    assert.ok(pcm.length>0);
    assert.deepEqual(pcm,relayOutput(relay).slice(cc.first,cc.first+pcm.length),'C keeps its own input at its positions');
    assert.deepEqual((cc.missingPcm??[]).filter(gap=>gap.unknown),[],'C claims no unknown audio before its first sample');
  });

// A take whose possible tail ends inside an unsettled cancel's input has no tail and no unknown end.
for(const [rate,how] of [[16000,'refused'],[48000,'refused'],[48000,'cancelled']])
  test(`${rate} Hz: a hold take released before any input of its own, after an earlier take is ${how}, is not recorded`,async t=>{
    const {R,c,relay,D,end}=await holdThenHold(t,rate,how);
    const cReleaseUs=R.now()+3;
    c.send({type:'release',id:'C',atUs:cReleaseUs,frameMapping:mapping(relay,'releaseC',D)});
    // The next press is not rendered yet, so where C's tail could end is unknown.
    holdArm(c,relay,'E',cReleaseUs+1,D+128);c.send({type:'policy',id:'E',granted:true});
    end();
    c.send({type:'deadline',id:'C',atUs:c.timeOriginUs+80000000});
    const cc=finalOf(c,'C');
    await R.step(3,false);
    c.send({type:'release',id:'E',atUs:R.now()+1,frameMapping:mapping(relay,'releaseE',D+480)});
    c.send({type:'deadline',id:'E',atUs:c.timeOriginUs+80000000});
    await finish(c,relay);
    assert.equal(cc?.type,'not-recorded');
    assert.equal(cc.reason,'unproved_capture');
    assert.equal(c.effects.some(e=>e.id==='C'&&e.type==='draft'),false,'no draft claims audio for C');
    assert.equal(payloadOf(c,'C'),null);
  });

// A press whose receipt is still pending is ordered at or before a hands-free cancel.
test('16000 Hz: an earlier hold take whose press receipt is still pending when a later hands-free take is cancelled keeps exactly its own input',async t=>{
  const R=rig(t,16000),{c,relay}=R;
  c.send({type:'arm',id:'B',mode:'hold',owner:'o',session:'s',pressUs:c.timeOriginUs,deliveredUs:c.timeOriginUs,
    frameMapping:{epoch:'f',sourceEpoch:relay.sourceEpoch,markId:'armB',frameLow:0,lowerKnown:false,mappingValid:false,mappingPending:true}});
  c.send({type:'promote',id:'B'});c.send({type:'policy',id:'B',granted:true});
  await R.step(12,true);
  const D=R.frames(),T=R.reads.at(-1).atUs;
  c.send({type:'release',id:'B',atUs:T+1,frameMapping:mapping(relay,'releaseB',D)});
  autoArm(c,'A',T+2,D);c.send({type:'policy',id:'A',granted:true});
  await R.step(2,false);
  c.send({type:'cancel',id:'A',atUs:R.now(),frameMapping:mapping(relay,'cancelA',D)});
  await R.step(2,false);
  c.send({type:'frame-mapping',markId:'armB',frameMapping:mapping(relay,'armB',0)});
  await R.step(1,false);
  c.send({type:'deadline',id:'B',atUs:c.timeOriginUs+80000000});
  await finish(c,relay);
  const b=finalOf(c,'B'),pcm=payloadOf(c,'B');
  assert.equal(finalOf(c,'A')?.type,'discarded');
  assert.equal(b?.type,'draft');
  assert.equal(b.first,0);
  assert.equal(b.end,D,'B ends where it was released, before the cancelled take and the audio after it');
  assert.deepEqual(pcm,relayOutput(relay).slice(0,D),'B keeps its own input at its positions');
});

// A later take does not hold an earlier hands-free cancel, so that cancel's end is settled when the later take drafts.
for(const rate of [16000,48000])
  test(`${rate} Hz: a hands-free take that looks back to where a cancelled hands-free take ended drafts the relay's output at its stated positions, after the renderer missed part of the cancelled take`,async t=>{
    const R=rig(t,rate),{c,relay}=R;
    await R.step(10,true);
    autoArm(c,'B',R.now(),R.frames());
    await R.step(4,true);
    const skipped=await R.stepSkipped();
    await R.step(7,true);
    const D=R.frames(),T=R.reads.at(-1).atUs;
    autoRelease(c,'B',T+1,D);
    await R.step(AUTO_LOOKBACK_SAMPLES/160+1,true);
    autoArm(c,'C',R.reads.at(-1).atUs+1,D+AUTO_LOOKBACK_SAMPLES);
    c.send({type:'cancel',id:'B',atUs:R.now(),frameMapping:mapping(relay,'cancelB',D)});
    await R.step(3,true);
    autoRelease(c,'C',R.now()+1,R.frames());
    await R.step(2,true);
    c.send({type:'deadline',id:'C',atUs:c.timeOriginUs+80000000});
    await finish(c,relay);
    const cc=finalOf(c,'C'),pcm=payloadOf(c,'C');
    assert.equal(finalOf(c,'B')?.type,'discarded');
    assert.equal(cc?.type,'draft');
    assert.equal(cc.first,D+skipped,'C starts at the relay sample where the cancelled take ended');
    assert.ok(pcm.length>0);
    assert.deepEqual(pcm,relayOutput(relay).slice(cc.first,cc.first+pcm.length),'C keeps the relay output at its positions');
  });

// The probe-only loader exposes nativeTailForTurn without changing the product module.
const root=new URL('../../../src/therapy/server/static/capture-v62/',import.meta.url);
const ledgerSource=await readFile(new URL('turn-ledger.js',root),'utf8');
const probe=new Function('normalizePcm','FrameStampProof','CAPTURE_RATE','PcmResampler',
  ledgerSource.replace(/^import .*\n/gm,'').replace('export class TurnLedger {','class TurnLedger {\n    sourceForProbe(id){return this.#sources.get(id);}\n')
  +'\nreturn {TurnLedger,nativeTailForTurn};')(normalizePcm,FrameStampProof,CAPTURE_RATE,PcmResampler);

// Equal page press times order the take at or before the cancelled one.
test('a take pressed in the same page-clock instant as a cancelled take keeps its own input up to that take and none after it',()=>{
  const ledger=new probe.TurnLedger();
  ledger.accept({type:'attach',source:1,epoch:'s',atUs:0,timeKind:'render',nativeFrames:true,
    relayTimeOriginUs:0,frameEpoch:'f',sourceEpoch:'s',tailUs:100000,rate:16000});
  // Relay samples 1..1000 read by 30 µs; the cancelled take's input is relay [640,800).
  const source=ledger.sourceForProbe(1),pcm=Int16Array.from({length:1000},(_,i)=>i+1);
  source.raw.spans=[{ordinal:1,end:1000,readAtUs:30}];
  source.raw.tail={produced:1000,chunks:[{first:0,pcm}],preview:()=>new Int16Array(0),reads:[],readNow:()=>40};
  source.erasures=[{pressUs:10,first:640,rawFirst:640,rawEnd:800}];
  const row={source,pressUs:10,pressSample:0,releaseSample:1000,releaseUs:30,interruptedUs:null,rawReleaseOrdinal:1,priorCancels:[]};
  const tail=probe.nativeTailForTurn(row,0,0,30,null,false);
  assert.equal(tail?.first,0);
  assert.equal(tail.end,640);
  assert.deepEqual(tail.pcm,pcm.subarray(0,640));
});
