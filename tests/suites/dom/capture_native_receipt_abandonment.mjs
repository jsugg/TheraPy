import assert from 'node:assert/strict';
import {test} from 'node:test';
import {CaptureGraph} from '../../../src/therapy/server/static/capture-v62/capture-graph.js';

class Port extends EventTarget {
  messages=[];
  postMessage(data) { data.port?.unref(); this.messages.push(data); }
  start() {}
  close() { this.closed=true; }
  emit(data) { this.dispatchEvent(new MessageEvent('message',{data})); }
  terminate() {}
}
class Track extends EventTarget {
  readyState='live'; enabled=true;
  clone() { return new Track(); }
  stop() { this.readyState='ended'; }
  getSettings() { return {}; }
}
for (const failure of ['processor-error','context-closed','source-replaced']) {
  test(`native ${failure} cannot replace an unreceipted press with the page frame`,async t => {
    const saved={document:globalThis.document,window:globalThis.window,AudioWorkletNode:globalThis.AudioWorkletNode,
      MediaStream:globalThis.MediaStream,MediaStreamAudioDestinationNode:globalThis.MediaStreamAudioDestinationNode};
    globalThis.document=new EventTarget(); globalThis.window=new EventTarget();
    globalThis.MediaStream=class { constructor(tracks) { this.tracks=tracks; } getAudioTracks() { return this.tracks; } };
    globalThis.AudioWorkletNode=class extends EventTarget {port=new Port();connect(){}disconnect(){}};
    globalThis.MediaStreamAudioDestinationNode=class {stream=new MediaStream([new Track()]);};
    let elapsed=50;
    t.mock.method(performance,'now',()=>elapsed);
    const context=Object.assign(new EventTarget(),{state:'running',sampleRate:16000,currentTime:1,baseLatency:.01,
      audioWorklet:{addModule:async()=>{}},destination:{},
      createMediaStreamSource:()=>({connect(){},disconnect(){}}),close:async()=>{}});
    const worker=new Port();
    const graph=new CaptureGraph({producer:'native-marked',tailMs:100,worker,createContext:()=>context,
      createProcessor:()=>({readable:{}}),workletSource:async()=>'',requestFrame:()=>{},
      route:()=>({owner:'o',session:'s'}),onEffect:()=>{},timers:{start:()=>0,clear:()=>{}}});
    try {
      await graph.renderReady;
      graph.attach(new MediaStream([new Track()]));
      const attached=worker.messages.find(e=>e.type==='attach');
      graph.renderNode.port.emit({type:'render-frame',epoch:attached.frameEpoch,sourceEpoch:attached.sourceEpoch,
        rawFirstFrame:16000,firstFrame:16000,endFrame:16128,length:128,present:true});
      elapsed=100;
      const now=(performance.timeOrigin+elapsed)*1000;
      graph.input({type:'arm',id:'A',mode:'hold',pressUs:now,deliveredUs:now});
      if (failure==='processor-error') graph.renderNode.dispatchEvent(new Event('processorerror'));
      if (failure==='context-closed') {context.state='closed';context.dispatchEvent(new Event('statechange'));}
      if (failure==='source-replaced') graph.renderNode.port.emit({type:'render-source-opened',
        source:attached.source+1,sourceEpoch:'next',frameEpoch:attached.frameEpoch});
      const abandoned=worker.messages.find(e=>e.type==='frame-mapping'&&e.frameMapping.mappingUnavailable);
      assert.ok(abandoned);
      assert.equal(abandoned.frameMapping.lowerKnown,false,
        'a lost producer receipt cannot authorize the earlier observed block');
    } finally {graph.close();Object.assign(globalThis,saved);}
  });
}
