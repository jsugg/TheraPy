import assert from 'node:assert/strict';
import {test} from 'node:test';
import {pathToFileURL} from 'node:url';

const {createCaptureCore} = await import(pathToFileURL(
  process.cwd() + '/src/therapy/server/static/capture-v62/capture-core.js'));
const settle = () => new Promise(setImmediate);

for (const detached of [true, false]) {
  test(`a rejected native writer ${detached ? 'retired by the page leaves the replacement alive' : 'on a live source still faults'}`, async t => {
    const saved = globalThis.AudioData;
    globalThis.AudioData = class {
      constructor(data) { Object.assign(this, data); }
      close() {}
    };
    t.after(() => { globalThis.AudioData = saved; });
    let raw, marked, wrote, writes = 0;
    const rejected = new Promise(resolve => { wrote = resolve; });
    const effects = [];
    const core = createCaptureCore({host:'worker', post(message) {
      if (message.type === 'effect' || message.type === 'effect-start') effects.push(message.effect);
    }});
    const timeOriginUs = performance.timeOrigin * 1000;
    core.receive({type:'attach', source:1, nativeFrames:true, sourceMarkers:true, timeKind:'render',
      frameEpoch:'f', sourceEpoch:'old', frameAnchor:0, rate:16000, tailUs:100000,
      atUs:timeOriginUs + performance.now() * 1000, relayTimeOriginUs:timeOriginUs,
      readable:new ReadableStream({start(controller) { marked = controller; }}),
      relayReadable:new ReadableStream({start(controller) { raw = controller; }}),
      relayWritable:new WritableStream({write() {
        if (++writes === 1) return;
        wrote();
        throw new Error('generator stopped');
      }})});
    const timestamp = performance.now() * 1000;
    for (let packet = 0; packet < 2; packet++) {
      raw.enqueue({sampleRate:16000, numberOfChannels:1, numberOfFrames:160, timestamp:timestamp + packet * 10000,
        copyTo(pcm) { pcm.fill(0.25); }, close() {}});
    }
    await rejected;
    await settle();
    await settle();
    if (detached) {
      core.receive({type:'detach', source:1});
      core.receive({type:'attach', source:2, timeKind:'render', tailUs:100000});
    } else {
      marked.close();
    }
    await settle();
    await settle();
    const faults = effects.filter(effect => effect.type === 'fault');
    assert.deepEqual(faults.map(effect => effect.reason), detached ? [] : ['relay_write_error']);
    const tail = effects.find(effect => effect.name === 'capture.native_relay_tail');
    assert.equal(tail?.undeliveredSamples, 320);
    assert.equal(tail?.unknownRawRemainder, true);
    core.receive({type:'detach', source:1});
    core.receive({type:'detach', source:2});
    await settle();
    assert.deepEqual(effects.filter(effect => effect.type === 'fault'), faults);
  });
}
