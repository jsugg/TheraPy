import assert from 'node:assert/strict';
import {test} from 'node:test';
import {CaptureGraph} from '../../../src/therapy/server/static/capture-v62/capture-graph.js';
import {TurnLedger} from '../../../src/therapy/server/static/capture-v62/turn-ledger.js';

class Port extends EventTarget {
  messages = [];
  postMessage(message) { message.port?.unref(); this.messages.push(message); this.send?.(message); }
  start() {}
  close() {}
  emit(data) { this.dispatchEvent(new MessageEvent('message', {data})); }
}
class Track extends EventTarget {
  readyState = 'live'; enabled = true;
  clone() { return new Track(); }
  stop() { this.readyState = 'ended'; }
  getSettings() { return {latency:0.01}; }
}

test('a native release reaches the ledger before its worklet can fail the frame clock', async t => {
  const saved = Object.fromEntries(['document','window','AudioWorkletNode','MediaStream',
    'MediaStreamAudioDestinationNode'].map(key => [key, globalThis[key]]));
  globalThis.document = new EventTarget(); globalThis.window = new EventTarget();
  globalThis.MediaStream = class {
    constructor(tracks) { this.tracks = tracks; }
    getAudioTracks() { return this.tracks; }
  };
  globalThis.AudioWorkletNode = class extends EventTarget {
    port = new Port();
    connect() {}
    disconnect() {}
  };
  globalThis.MediaStreamAudioDestinationNode = class { stream = new MediaStream([new Track()]); };
  let elapsed = 100;
  t.mock.method(performance, 'now', () => elapsed);
  const ledger = new TurnLedger(), effects = [], worker = new Port();
  worker.terminate = () => {};
  worker.send = message => { if (message.type !== "native-block") effects.push(...ledger.accept(message)); };
  const context = Object.assign(new EventTarget(), {state:'running', sampleRate:16000, currentTime:0,
    audioWorklet:{addModule:async () => {}}, destination:{},
    createMediaStreamSource() { return {connect() {}, disconnect() {}}; }, close:async () => {}});
  const graph = new CaptureGraph({producer:'native-marked', tailMs:100, createGenerator:null, worker,
    createContext:() => context, createProcessor:() => ({readable:{}}), workletSource:async () => '',
    route:() => ({owner:'o',session:'s'}), admit:() => true, publish:() => true,
    onEffect:() => {}, requestFrame:() => {}, timers:{start:() => 0,clear:() => {}}});
  try {
    await graph.renderReady;
    graph.attach(new MediaStream([new Track()]));
    const attached = worker.messages.find(message => message.type === 'attach');
    const block = {epoch:attached.frameEpoch,sourceEpoch:attached.sourceEpoch,
      firstFrame:0,rawFirstFrame:0,endFrame:128,length:128,present:true};
    graph.renderNode.port.emit({type:'render-frame',...block});
    elapsed = 110;
    const now = () => (performance.timeOrigin + elapsed) * 1000;
    graph.input({type:'arm',id:'A',mode:'manual',pressUs:now(),deliveredUs:now()});
    graph.input({type:'promote',id:'A',mode:'hold'});
    await Promise.resolve(); await Promise.resolve();
    const opening = worker.messages.find(message => message.type === 'arm').frameMapping;
    graph.renderNode.port.emit({type:'frame-mark',markId:opening.markId,epoch:attached.frameEpoch,
      sourceEpoch:attached.sourceEpoch,frame:128});
    const pcm = Int16Array.from({length:256}, (_, i) => -i - 1);
    effects.push(...ledger.accept({type:'read',source:attached.source,rate:16000,pcm,
      frameEpoch:attached.frameEpoch,sourceEpoch:attached.sourceEpoch,
      frameBlocks:[{firstFrame:128,rawFirstFrame:128,length:256,present:true}]}));
    graph.renderNode.port.emit({type:'render-frame',...block,firstFrame:256,rawFirstFrame:256,endFrame:384});
    elapsed = 120;
    // The audio thread and worker can finish while the page is still handling this post.
    graph.renderNode.port.send = message => {
      if (message.releaseFrames) effects.push(...ledger.accept({type:'fault',source:attached.source,
        reason:'readable_error'}));
    };
    graph.input({type:'release',id:'A',atUs:now()});
    const draft = effects.find(effect => effect.type === 'draft');
    assert.ok(draft, 'the failed release retains its recording');
    assert.equal(draft.disposition, 'unsent-incomplete');
    assert.deepEqual(draft.pcm, pcm);
    assert.equal(effects.some(effect => effect.type === 'publication'), false);
  } finally {
    graph.close();
    Object.assign(globalThis, saved);
  }
});
