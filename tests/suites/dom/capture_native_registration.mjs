import assert from 'node:assert/strict';
import {test} from 'node:test';
import {CaptureGraph} from '../../../src/therapy/server/static/capture-v62/capture-graph.js';

for(const exit of ['latest','detach','close'])test(`native pre-ready registration keeps only its latest resources on ${exit}`,async()=>{
  const saved={document:globalThis.document,window:globalThis.window,AudioWorkletNode:globalThis.AudioWorkletNode,
    MediaStream:globalThis.MediaStream,MediaStreamAudioDestinationNode:globalThis.MediaStreamAudioDestinationNode};
  class Port extends EventTarget {messages=[];postMessage(m){m.port?.unref();this.messages.push(m);}start(){}close(){}terminate(){}}
  class Track extends EventTarget {readyState='live';enabled=true;clone(){return this.copy=new Track();}stop(){this.readyState='ended';}getSettings(){return {};}}
  globalThis.document=new EventTarget();globalThis.window=new EventTarget();
  globalThis.MediaStream=class {constructor(tracks){this.tracks=tracks;}getAudioTracks(){return this.tracks;}};
  globalThis.AudioWorkletNode=class extends EventTarget {port=new Port();connect(){}disconnect(){}};
  const privateTracks=[];
  globalThis.MediaStreamAudioDestinationNode=class {constructor(){const t=new Track();privateTracks.push(t);this.stream=new MediaStream([t]);}};
  const context=Object.assign(new EventTarget(),{state:'running',sampleRate:16000,currentTime:0,destination:{},
    audioWorklet:{addModule:async()=>{}},createMediaStreamSource:()=>({connect(){},disconnect(){}}),close:async()=>{}});
  const worker=new Port();
  const graph=new CaptureGraph({worker,producer:'native-marked',tailMs:100,createContext:()=>context,
    workletSource:async()=>'',createProcessor:()=>({readable:{}}),requestFrame(){},route:()=>({}),onEffect(){},timers:{start(){return 0;},clear(){}}});
  const tracks=Array.from({length:3},()=>new Track());
  try {
    for(const track of tracks)graph.attach(new MediaStream([track]));
    if(exit==='detach')graph.detach();if(exit==='close')graph.close();
    await graph.renderReady;await new Promise(setImmediate);
    assert.deepEqual(tracks.map(t=>t.copy.readyState),['ended','ended',exit==='latest'?'live':'ended']);
    assert.equal(privateTracks.length,exit==='latest'?1:0);
    if(exit==='latest')assert.deepEqual(worker.messages.filter(m=>m.type==='attach').map(m=>m.source),[3]);
    graph.close();
    assert.ok(privateTracks.every(t=>t.readyState==='ended'),'private native destinations stay owned through cleanup');
  } finally {graph.close();Object.assign(globalThis,saved);}
});
