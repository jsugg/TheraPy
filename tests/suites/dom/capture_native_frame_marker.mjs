import assert from 'node:assert/strict';
import {readFile} from 'node:fs/promises';
import vm from 'node:vm';
import {test} from 'node:test';
import {FrameStampProof, RenderBatcher} from '../../../src/therapy/server/static/capture-v62/render-batcher.js';

const root = new URL('../../../src/therapy/server/static/capture-v62/', import.meta.url);
const MOD = 2 ** 24;
const tags = (first, length) => Float32Array.from({length}, (_, i) => ((first + i) % MOD + 1) / MOD);

function producer(code) {
  let Processor;
  const messages = [];
  const env = {AudioWorkletProcessor:class { constructor() { this.port = {postMessage:m => messages.push(m)}; } },
    registerProcessor:(_name, value) => { Processor = value; }, FrameStampProof, RenderBatcher, currentFrame:0};
  vm.runInNewContext(code.replace(/^import .*$/m, ''), env);
  return {node:new Processor({processorOptions:{sampleRate:16000, frameEpoch:'f',nativeFrames:true}}), env, messages};
}

test('native producer stamps actual PCM before FIFO buffering, including before control-port setup', async () => {
  const {node, env, messages} = producer(await readFile(new URL('render-worklet.js',root),'utf8'));
  for (const first of [0,128]) {
    env.currentFrame = first;
    const channel = Float32Array.from({length:128},(_,i) => (first + i) / 1024);
    const outputs = [[new Float32Array(128)], [new Float32Array(128),new Float32Array(128)]];
    node.process([[channel]], outputs);
    assert.deepEqual(outputs[1][0], channel, 'native PCM must come from the input, not a second recording');
    assert.deepEqual(outputs[1][1], tags(first,128));
    assert.ok(outputs[0][0].every(v => v === 0), 'private markers must never reach speakers');
  }
  assert.equal(messages.filter(m => m.type === 'render-frame').length,2);
});

async function assembler(options = {}) {
  const {NativeFrameAssembler} = await import(new URL('native-frame-marker.js',root));
  const reads = [];
  const value = new NativeFrameAssembler({frameEpoch:'f',sourceEpoch:'s',anchor:0,
    onRead:(pcm,frameBlocks) => reads.push({pcm,frameBlocks}), ...options});
  return {value,reads};
}
const block = (first, extra = {}) => ({epoch:'f',sourceEpoch:'s',firstFrame:first,
  rawFirstFrame:first,length:128,present:true,...extra});

test('native FIFO repacketization and delayed metadata preserve the exact input prefix', async () => {
  const {value,reads} = await assembler();
  const pcm = Float32Array.from({length:640},(_,i) => i < 129 ? 0 : (i - 128) / 1024);
  for (let first = 0; first < pcm.length; first += 160) value.push(pcm.slice(first,first+160),tags(first,160));
  assert.equal(reads.length,0,'drain time is not producer evidence');
  for (let first = 0; first < pcm.length; first += 128) value.block(block(first));
  assert.deepEqual(reads.flatMap(r => Array.from(r.pcm)),Array.from(pcm));
  const frames = reads.flatMap(r => r.frameBlocks);
  assert.equal(frames[0].firstFrame,0);
  assert.equal(frames.at(-1).firstFrame+frames.at(-1).length,640);
  assert.ok(frames.every(b => b.rawFirstFrame === b.firstFrame && b.present));
  assert.equal(value.pendingSamples,0);
});

test('native markers unwrap and retain real frame holes without inserting PCM', async () => {
  const {value,reads} = await assembler({anchor:MOD-128});
  value.block(block(MOD-128)); value.block(block(MOD)); value.block(block(MOD+256));
  value.push(new Float32Array(256).fill(.25),tags(MOD-128,256));
  value.push(new Float32Array(128).fill(.5),tags(MOD+256,128));
  assert.equal(reads.reduce((n,r) => n+r.pcm.length,0),384);
  assert.deepEqual(reads.flatMap(r => r.frameBlocks.map(b => b.firstFrame)),[MOD-128,MOD,MOD+256]);
});

test('native marker corruption, reversal, epoch mismatch and unbounded metadata waits fail closed', async () => {
  const {value,reads} = await assembler({maxPendingSamples:256});
  assert.equal(value.block(block(0,{epoch:'old'})),false);
  assert.equal(value.block(block(0,{sourceEpoch:'old'})),false);
  assert.throws(() => value.push(new Float32Array(1),new Float32Array([0])),/marker/);
  value.block(block(0)); value.push(new Float32Array(128),tags(0,128));
  assert.throws(() => value.push(new Float32Array(1),tags(127,1)),/marker/);
  assert.equal(reads.reduce((n,r) => n+r.pcm.length,0),128);
  const waiting = (await assembler({maxPendingSamples:128})).value;
  assert.throws(() => waiting.push(new Float32Array(160),tags(0,160)),/buffer/);
});

test('sound rendered before the new source took over never blocks what follows it', async () => {
  for (const metadataFirst of [true,false]) {
    const {value,reads} = await assembler({maxPendingSamples:1024,sourceAnchor:0});
    const push = (first,length) => value.push(
      Float32Array.from({length},(_,i) => first + i < 256 ? -.5 : .5),tags(first,length),tags(first,length));
    if (metadataFirst) value.block(block(256));
    push(0,160); push(160,160);
    if (!metadataFirst) value.block(block(256));
    push(320,160);
    for (let first=384;first<2048;first+=128) { value.block(block(first)); push(first+96,128); }
    assert.equal(reads[0].frameBlocks[0].firstFrame,256,'the source starts at its own first block');
    assert.ok(reads.every(({pcm}) => pcm.every(value => value === .5)),'earlier sound is not this source\'s');
    assert.equal(reads[0].frameBlocks[0].sourceGap,256,'what the microphone gave before it stays accounted for');
    assert.ok(value.pendingSamples < 256);
  }
});

test('native end waits for its real PCM and trims FIFO padding', async () => {
  const {value,reads} = await assembler();
  value.block(block(0)); value.block(block(128));
  value.end(256);
  assert.equal(value.finished,false);
  value.push(new Float32Array(160).fill(.25),tags(0,160));
  assert.equal(value.finished,false);
  value.push(new Float32Array(160).fill(.5),tags(160,160));
  assert.equal(value.finished,true);
  assert.equal(reads.reduce((n,r) => n+r.pcm.length,0),256);
  assert.equal(value.pendingSamples,0);
});

test('native checkpoints use marked producer positions, never packet timestamps or the private channel', async t => {
  const {createCaptureCore} = await import(new URL('capture-core.js',root));
  t.mock.timers.enable({apis:['setTimeout']});
  let elapsed=0, controller, core, copies=0, closed=0, cancelled=0;
  t.mock.method(performance,'now',()=>elapsed);
  const effects=[], payload=[];
  core=createCaptureCore({host:'test',post(message) {
    if (message.type==='effect-start') effects.push(message.effect);
    if (message.type==='pcm') { payload.push(...message.pcm); core.receive({type:'pcm-accepted',id:message.id}); }
  }});
  const receive=event=>core.receive(event);
  const now=performance.timeOrigin*1000;
  receive({type:'enable-checkpoints'});
  receive({type:'attach',source:1,epoch:'e',timeKind:'render',nativeFrames:true,rate:16000,
    frameEpoch:'f',sourceEpoch:'s',frameAnchor:0,tailUs:100000,atUs:now,
    readable:new ReadableStream({start(c) { controller=c; },cancel() { cancelled++; }})});
  receive({type:'arm',id:'A',mode:'hold',pressUs:now,deliveredUs:now,owner:'o',session:'s',
    frameMapping:{epoch:'f',sourceEpoch:'s',frameLow:128,frameHigh:128,mappingValid:true}});
  receive({type:'promote',id:'A'}); receive({type:'policy',id:'A',granted:true});
  const feed=async first=>{
    controller.enqueue({sampleRate:16000,numberOfChannels:2,numberOfFrames:160,timestamp:now+9_000_000-first*1000,
      copyTo(channel,options) {
        copies++;
        channel.set(options.planeIndex===1 ? tags(first,160)
          : Float32Array.from({length:160},(_,i)=>first+i<128 ? -.75 : .25));
      },close() { closed++; }});
    await Promise.resolve(); await Promise.resolve();
  };
  await feed(0); await feed(160);
  for (let first=0;first<384;first+=128) receive({type:'native-block',source:1,block:block(first)});
  elapsed=100; t.mock.timers.tick(100);
  const checkpoint=effects.find(effect=>effect.type==='checkpoint');
  assert.ok(checkpoint,'marked native speech must be checkpointed before short navigation');
  assert.equal(checkpoint.raw.first,128,'all pre-marker PCM is excluded from raw storage');
  assert.ok(payload.length>0 && payload.every(value=>value===8191),'only plane0 reaches storage');
  receive({type:'native-end',source:1,frameEpoch:'f',sourceEpoch:'s',processedThrough:384});
  await feed(320);
  await Promise.resolve(); await Promise.resolve();
  assert.equal(cancelled,1,'the native FIFO stops once its producer end has arrived');
  assert.equal(copies,6); assert.equal(closed,3);
  receive({type:'cancel',id:'A',atUs:now+200000});
});
