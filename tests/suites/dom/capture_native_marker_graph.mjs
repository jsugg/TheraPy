import assert from 'node:assert/strict';
import {test} from 'node:test';
import {CaptureGraph} from '../../../src/therapy/server/static/capture-v62/capture-graph.js';

class Port extends EventTarget {
  messages=[];
  postMessage(data) { data.port?.unref(); this.messages.push(data); }
  start() {}
  close() { this.closed=true; }
  emit(data) { this.dispatchEvent(new MessageEvent('message',{data})); }
}
class Track extends EventTarget {
  readyState='live'; enabled=true;
  clone() { return new Track(); }
  stop() { this.stops=(this.stops??0)+1; this.readyState='ended'; }
  getSettings() { return {latency:.01}; }
}
async function fixture(t, {deferOpening = false} = {}) {
  const saved={document:globalThis.document,window:globalThis.window,AudioWorkletNode:globalThis.AudioWorkletNode,
    MediaStream:globalThis.MediaStream,MediaStreamAudioDestinationNode:globalThis.MediaStreamAudioDestinationNode};
  globalThis.document=new EventTarget(); globalThis.window=new EventTarget();
  globalThis.MediaStream=class { constructor(tracks) { this.tracks=tracks; } getAudioTracks() { return this.tracks; } };
  const connections=[];
  globalThis.AudioWorkletNode=class extends EventTarget {
    port=new Port();
    connect(destination, output=0) { connections.push({destination,output}); }
    disconnect() {}
  };
  globalThis.MediaStreamAudioDestinationNode=class { stream=new MediaStream([new Track()]); };
  let elapsed=50;
  t.mock.method(performance,'now',() => elapsed);
  const worker=new Port(); worker.terminate=() => {};
  const context=Object.assign(new EventTarget(),{state:'running',sampleRate:16000,currentTime:1,baseLatency:.01,
    audioWorklet:{addModule:async()=>{}},destination:{},inputs:[],
    createMediaStreamSource(stream) { const input={track:stream.getAudioTracks()[0],connect(){},disconnect(){this.disconnected=true;}};this.inputs.push(input);return input; },close:async()=>{}});
  const graph=new CaptureGraph({producer:'native-marked',tailMs:100,worker,createContext:()=>context,
    createProcessor:()=>({readable:{}}),workletSource:async()=>'',requestFrame:()=>{},
    route:()=>({owner:'owner',session:'session'}),admit:()=>true,publish:()=>true,onEffect:()=>{},
    timers:{start:()=>0,clear:()=>{}}});
  await graph.renderReady;
  graph.attach(new MediaStream([new Track()]), deferOpening
    ? {microphoneDeliveredUs:(performance.timeOrigin+elapsed)*1000} : {});
  const attached=worker.messages.find(e=>e.type==='attach');
  const emitBlock=first => graph.renderNode.port.emit({type:'render-frame',epoch:attached.frameEpoch,
    sourceEpoch:attached.sourceEpoch,firstFrame:first,rawFirstFrame:first,endFrame:first+128,length:128,present:true});
  if (!deferOpening) emitBlock(16000);
  elapsed=100;
  const now=()=>(performance.timeOrigin+elapsed)*1000;
  const arm=()=>graph.input({type:'arm',id:'A',mode:'hold',pressUs:now(),deliveredUs:now()});
  return {graph,worker,context,attached,connections,emitBlock,arm,now,
    done() { graph.close(); Object.assign(globalThis,saved); }};
}

test('native press waits for a producer marker and excludes the earlier observed frame', async t => {
  const f=await fixture(t);
  try {
    f.arm();
    const opening=f.worker.messages.find(e=>e.type==='arm').frameMapping;
    assert.equal(opening.lowerKnown,false,'a page-side observation cannot admit pre-marker native PCM');
    f.emitBlock(16128);
    assert.equal(f.worker.messages.filter(e=>e.type==='frame-mapping').length,0);
    f.graph.renderNode.port.emit({type:'frame-mark',markId:opening.markId,epoch:f.attached.frameEpoch,
      sourceEpoch:f.attached.sourceEpoch,frame:16256});
    const mapping=f.worker.messages.find(e=>e.type==='frame-mapping').frameMapping;
    assert.equal(mapping.mappingValid,true);
    assert.equal(mapping.frameLow,16256);
    assert.equal(mapping.frameHigh,16256);
    assert.equal(f.connections.find(c=>c.output===1).destination.stream.getAudioTracks()[0].readyState,'live');
  } finally { f.done(); }
});

test('native end retains its drain until the turn proof or backstop', async t => {
  const f=await fixture(t);
  try {
    f.arm(); f.graph.park(f.now());
    const privateTrack=f.connections.find(c=>c.output===1).destination.stream.getAudioTracks()[0];
    f.graph.renderNode.port.emit({type:'render-source-ended',source:f.attached.source,
      sourceEpoch:f.attached.sourceEpoch,frameEpoch:f.attached.frameEpoch,processedThrough:16640});
    assert.equal(f.context.inputs[0].track.readyState,'live','the native reader still owns its drain');
    assert.equal(privateTrack.readyState,'live','a partial native packet still needs to drain');
    assert.equal(f.worker.messages.find(e=>e.type==='native-end').processedThrough,16640);
    f.worker.emit({type:'effect',effect:{type:'source-ended',source:f.attached.source}});
    assert.equal(f.context.inputs[0].track.readyState,'live','EOF is not the asynchronous publication proof');
    f.worker.emit({type:'effect',effect:{type:'sealed',id:'A',source:f.attached.source}});
    assert.equal(privateTrack.readyState,'ended');
    assert.equal(f.context.inputs[0].track.stops,1,'the microphone is stopped exactly once');
  } finally { f.done(); }
});

for (const retire of ['close', 'release-source']) {
  test(`a queued native opening still pairs with its delivery mark after ${retire}`, async t => {
    const f = await fixture(t, {deferOpening:true});
    try {
      const port = f.graph.renderNode.port;
      f.graph.freezeInput(f.now());
      const marks = port.messages.filter(message => message.frameMark).map(message => message.frameMark);
      assert.equal(marks.length, 2);
      if (retire === 'close') f.graph.close();
      else f.worker.emit({type:'effect', effect:{type:'release-source', source:f.attached.source}});
      assert.equal(f.context.inputs[0].track.readyState, 'ended');
      // The worklet posted its block and receipt in order before retirement reached its port.
      f.emitBlock(2304);
      for (const mark of marks) port.emit({type:'frame-mark', ...mark, frame:2304});
      const mappings = performance.getEntriesByName('capture.frame_mapping')
        .map(entry => entry.detail).filter(row => row.epoch === f.attached.frameEpoch);
      assert.deepEqual(mappings.map(row => row.type), ['microphone-delivery', 'interrupt']);
      for (const mapping of mappings) {
        assert.equal(mapping.mappingValid, true, JSON.stringify(mapping));
        assert.deepEqual([mapping.frameLow, mapping.frameHigh], [2304, 2304]);
      }
      assert.equal(f.worker.messages.some(message => message.type === 'native-block'), false);
    } finally { f.done(); }
  });
}
