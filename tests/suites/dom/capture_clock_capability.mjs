import assert from 'node:assert/strict';
import {readFile} from 'node:fs/promises';
import vm from 'node:vm';
import {test} from 'node:test';
import {CaptureGraph} from '../../../src/therapy/server/static/capture-v62/capture-graph.js';
import {TurnLedger} from '../../../src/therapy/server/static/capture-v62/turn-ledger.js';

const code = await readFile(new URL('../../../src/therapy/server/static/capture-v62/mic-capture-clock.js', import.meta.url), 'utf8');
for (const navigator of [{}, {userAgentData:{brands:[]}}, {userAgentData:{brands:[{brand:'Unlisted',version:'149'}]}}]) {
  test(`clock eligibility uses APIs with navigator ${JSON.stringify(navigator)}`, async () => {
    let constructions = 0;
    const env = {navigator, performance:{now:() => 0}, AudioData:class {},
      AudioContext:class {constructor() { constructions++; throw Error('construction-proof'); }},
      AudioWorkletNode:class {}, MediaStreamAudioDestinationNode:class {}, MediaStreamTrackProcessor:class {},
      AbortController,setTimeout,clearTimeout};
    vm.runInNewContext(code, env);
    const clock = env.NativeCaptureClock;
    assert.equal(clock.supported(env), true);
    const provider = new clock.Provider({environment:env});
    await assert.rejects(provider.ensure(), /construction-proof/);
    assert.equal(constructions, 1, 'API presence cannot replace construction and measurement');
    for (const name of ['AudioContext','AudioWorkletNode','MediaStreamAudioDestinationNode','MediaStreamTrackProcessor','AudioData']) {
      const missing = {...env, [name]:undefined};
      assert.equal(clock.supported(missing), false, name);
      await assert.rejects(new clock.Provider({environment:missing}).ensure(), /capture_clock_unsupported/);
    }
    assert.equal(clock.supported({...env,performance:{}}), false);
  });
}

class Port extends EventTarget {
  messages=[];
  postMessage(message) { message.port?.unref(); this.messages.push(message); }
  start() {}
  close() {}
  terminate() {}
  emit(data) { this.dispatchEvent(new MessageEvent('message', {data})); }
}
class Track extends EventTarget {
  readyState='live'; enabled=true;
  clone() { return new Track(); }
  stop() { this.readyState='ended'; }
  getSettings() { return {}; }
}

for (const failure of ['reject', 'throw', 'invalid-uncertain']) {
  test(`a native turn settles when relay clock acquisition ${failure}s`, async t => {
    const saved = {window:globalThis.window,document:globalThis.document,MediaStream:globalThis.MediaStream,
      AudioWorkletNode:globalThis.AudioWorkletNode,MediaStreamAudioDestinationNode:globalThis.MediaStreamAudioDestinationNode};
    globalThis.window=new EventTarget(); globalThis.document=new EventTarget();
    globalThis.MediaStream=class {constructor(tracks) {this.tracks=tracks;} getAudioTracks() {return this.tracks;}};
    globalThis.AudioWorkletNode=class extends EventTarget {port=new Port(); connect() {} disconnect() {}};
    globalThis.MediaStreamAudioDestinationNode=class {stream=new MediaStream([new Track()]);};
    const context=Object.assign(new EventTarget(),{state:'running',sampleRate:16000,currentTime:0,
      destination:{},audioWorklet:{addModule:async()=>{}},
      createMediaStreamSource:()=>({connect(){},disconnect(){}}),close:async()=>{}});
    const worker=new Port(),ledger=new TurnLedger(),effects=[];
    worker.postMessage=message => {
      message.port?.unref(); worker.messages.push(message);
      if (['native-block','native-end','detach'].includes(message.type)) return;
      for (const effect of ledger.accept(message)) queueMicrotask(() => worker.emit({type:'effect',effect}));
    };
    const graph=new CaptureGraph({producer:'native-marked',tailMs:100,worker,createContext:()=>context,
      createProcessor:()=>({readable:{}}),createGenerator:()=>Object.assign(new Track(),{writable:{}}),
      workletSource:async()=>'',requestFrame:()=>{},route:()=>({owner:'O',session:'S'}),admit:()=>true,
      publish:()=>{throw Error('unproved clock cannot publish');},onEffect:effect=>effects.push(effect),
      timers:{start:()=>0,clear:()=>{}},acquireClock:()=>{
        if (failure==='throw') throw Error('provider-failure');
        const error=Error(failure==='invalid-uncertain'?'capture_clock_uncertain':'provider-failure');
        return {promise:Promise.reject(error),release:async()=>{}};
      }});
    t.after(() => {graph.close(); Object.assign(globalThis,saved);});
    await graph.renderReady;
    graph.attach(new MediaStream([new Track()]));
    const source=worker.messages.find(message=>message.type==='attach');
    const {frameEpoch,sourceEpoch}=source;
    graph.renderNode.port.emit({type:'render-frame',epoch:frameEpoch,sourceEpoch,firstFrame:0,endFrame:128,length:128,present:true});
    const pressUs=(performance.timeOrigin+performance.now())*1000;
    graph.input({type:'arm',id:'A',mode:'hold',pressUs,deliveredUs:pressUs});
    const arm=worker.messages.find(message=>message.type==='arm');
    graph.renderNode.port.emit({type:'frame-mark',markId:arm.frameMapping.markId,epoch:frameEpoch,sourceEpoch,frame:128});
    graph.input({type:'promote',id:'A'});
    ledger.accept({type:'read',source:source.source,rate:16000,frameEpoch,sourceEpoch,
      pcm:new Int16Array(256).fill(5000),frameBlocks:[{firstFrame:128,rawFirstFrame:128,relayFirst:0,length:256,present:true}]});
    graph.input({type:'release',id:'A',atUs:pressUs+1000});
    worker.emit({type:'effect',effect:{type:'native-relay-clock-needed',source:source.source}});
    await new Promise(setImmediate);
    assert.equal(effects.filter(effect=>effect.type==='fault'&&effect.reason==='clock_unavailable').length,1);
    assert.ok(worker.messages.some(message=>message.type==='fault'&&message.source===source.source));
    const terminal=effects.find(effect=>['draft','not-recorded','discarded'].includes(effect.type)&&effect.id==='A');
    assert.ok(terminal, 'clock rejection must resolve the turn before a stop deadline');
    assert.equal(effects.some(effect=>effect.type==='publication'), false);
  });
}
