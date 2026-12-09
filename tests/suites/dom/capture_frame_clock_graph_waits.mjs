import assert from 'node:assert/strict';
import test from 'node:test';
import {CaptureGraph} from '../../../src/therapy/server/static/capture-v62/capture-graph.js';

class Port extends EventTarget {
  messages=[];
  postMessage(data){data.port?.unref();this.messages.push(data);}
  start(){}
  close(){this.closed=true;}
  emit(data){this.dispatchEvent(new MessageEvent('message',{data}));}
}
class Track extends EventTarget {
  readyState='live';enabled=true;
  clone(){return new Track();}
  stop(){this.readyState='ended';}
  getSettings(){return {latency:0.01};}
}
async function fixture(){
  const saved={document:globalThis.document,window:globalThis.window,AudioWorkletNode:globalThis.AudioWorkletNode,MediaStream:globalThis.MediaStream};
  globalThis.document=new EventTarget();globalThis.window=new EventTarget();
  globalThis.MediaStream=class{constructor(tracks){this.tracks=tracks;}getAudioTracks(){return this.tracks;}};
  globalThis.AudioWorkletNode=class extends EventTarget{port=new Port();connect(){}disconnect(){}};
  const worker=new Port();worker.terminate=()=>{};
  const context=Object.assign(new EventTarget(),{state:'running',sampleRate:16000,currentTime:1,baseLatency:0.01,
    audioWorklet:{addModule:async()=>{}},inputs:[],createMediaStreamSource(stream){const input={track:stream.getAudioTracks()[0],connect(){},disconnect(){this.disconnected=true;}};this.inputs.push(input);return input;},close:async()=>{context.closeCalls=(context.closeCalls??0)+1;}});
  const timers=[];
  const graph=new CaptureGraph({producer:'render',tailMs:100,worker,createContext:()=>context,
    workletSource:async()=>'',requestFrame:()=>{},route:()=>({owner:'owner',session:'session'}),
    admit:()=>true,publish:()=>true,onEffect:()=>{},timers:{start:(callback,delay)=>{const timer={callback,delay};timers.push(timer);return timer;},clear:()=>{}}});
  await graph.renderReady;
  graph.attach(new MediaStream([new Track()]));
  const attachedSource=worker.messages.find(e=>e.type==='attach');
  graph.renderNode.port.emit({type:'render-frame',epoch:attachedSource.frameEpoch,sourceEpoch:attachedSource.sourceEpoch,endFrame:16128,length:128});
  const now=()=> (performance.timeOrigin+performance.now())*1000;
  graph.input({type:'arm',id:'A',mode:'manual',pressUs:now(),deliveredUs:now()});
  const opening=worker.messages.find(e=>e.type==='arm').frameMapping;
  const attached=worker.messages.find(e=>e.type==='attach');
  return {graph,worker,context,opening,attached,now,timers,
    done(){graph.close();Object.assign(globalThis,saved);}};
}
function abandoned(f){return f.worker.messages.find(e=>e.type==='frame-mapping'
  &&e.markId===f.opening.markId&&e.frameMapping.mappingUnavailable);}

for(const exit of ['context-closed','processor-error','source-replaced'])test(`a ${exit} ends marks proved unable to reply`,async()=>{
  const f=await fixture();
  try{
    if(exit==='context-closed'){
      f.context.state='closed';f.context.dispatchEvent(new Event('statechange'));
    }else if(exit==='processor-error')f.graph.renderNode.dispatchEvent(new Event('processorerror'));
    else f.graph.renderNode.port.emit({type:'render-source-opened',source:f.attached.source+1,
      sourceEpoch:'replacement-source',frameEpoch:f.attached.frameEpoch});
    const result=abandoned(f);
    assert.ok(result,'the ledger is told this mark has no possible reply');
    assert.equal(result.frameMapping.mappingPending,false);
    assert.equal(result.frameMapping.mappingValid,false);
    if(exit!=='source-replaced')assert.equal(f.graph.renderNode.port.closed,true);
  }finally{f.done();}
});

for(const boundary of ['source-end','suspend','cap'])test(`a ${boundary} with an open port accepts its later reply`,async()=>{
  const f=await fixture();
  try{
    if(boundary==='source-end')f.graph.renderNode.port.emit({type:'render-source-ended',source:f.attached.source,
      sourceEpoch:f.attached.sourceEpoch,frameEpoch:f.attached.frameEpoch});
    else if(boundary==='suspend'){
      f.context.state='suspended';f.context.dispatchEvent(new Event('statechange'));
    }else {f.graph.park(f.now());await new Promise(resolve=>setTimeout(resolve,280));}
    assert.equal(abandoned(f),undefined);
    f.graph.renderNode.port.emit({type:'frame-mark',markId:f.opening.markId,epoch:f.attached.frameEpoch,
      sourceEpoch:f.attached.sourceEpoch,frame:16000});
    const reply=f.worker.messages.find(e=>e.type==='frame-mapping'&&e.markId===f.opening.markId);
    assert.equal(reply?.frameMapping.mappingValid,true);
  }finally{f.done();}
});


test('a resumed epoch frame closes old waits after disconnecting the old input',async()=>{
  const f=await fixture();
  try{
    f.context.state='suspended';f.context.dispatchEvent(new Event('statechange'));
    assert.equal(abandoned(f),undefined,'suspension does not close the mark port');
    assert.equal(f.context.inputs[0].disconnected,true,'the ended audio epoch has no live input to mix into its successor');
    assert.equal(f.context.inputs[0].track.readyState,'ended');
    f.context.state='running';f.context.dispatchEvent(new Event('statechange'));
    const epoch=f.graph.renderNode.port.messages.findLast(e=>e.clockEpoch).clockEpoch;
    f.graph.renderNode.port.emit({type:'render-frame',epoch,endFrame:16128,length:128});
    const result=abandoned(f);
    assert.ok(result,'a frame stamped in the new epoch proves the preceding clockEpoch command was processed');
    assert.equal(result.frameMapping.reason,'frame-epoch-replaced');
  }finally{f.done();}
});

test('a terminal effect cannot discard a queued direct stop ACK before the final worklet barrier',async()=>{
  const f=await fixture();
  try{
    f.graph.park(f.now());
    const port=f.graph.renderNode.port, received=[];
    port.addEventListener('message',({data})=>{received.push(data.type);});
    f.worker.emit({type:'effect',effect:{type:'not-recorded',id:'A',source:1,reason:'no_sound'}});
    assert.notEqual(port.closed,true,'the worker terminal is not a barrier for the independent worklet port');
    port.emit({type:'harness-natural-batch'});
    port.emit({type:'render-source-ended',source:f.attached.source,sourceEpoch:f.attached.sourceEpoch,frameEpoch:f.attached.frameEpoch});
    assert.deepEqual(received,['harness-natural-batch','render-source-ended']);
    assert.notEqual(port.closed,true);
    port.emit({type:'render-graph-closed',frameEpoch:f.attached.frameEpoch});
    assert.equal(port.closed,true,'only the acknowledged final worklet message closes the port');
  }finally{f.done();}
});


test('a silently dead final responder cannot keep its context beyond the existing retirement cap',async()=>{
  const f=await fixture();
  try{
    f.graph.close();
    const cap=f.timers.find(timer=>timer.delay===13000);
    assert.ok(cap);
    cap.callback();
    await Promise.resolve();
    assert.equal(f.context.closeCalls,1);
    assert.notEqual(f.graph.renderNode.port.closed,true,'the cap closes the context, not queued messages on the independent port');
  }finally{f.done();}
});
