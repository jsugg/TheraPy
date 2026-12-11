import assert from 'node:assert/strict';
import {test} from 'node:test';
import {createCaptureCore} from '../../../src/therapy/server/static/capture-v62/capture-core.js';
import {PcmResampler} from '../../../src/therapy/server/static/capture-v61/mic-capture-pcm.js';

function fixture(t, {native = false, committed = false} = {}) {
  t.mock.timers.enable({apis:['setTimeout']});
  let elapsed = 0, inTimer = false, copied = 0, resampled = 0, bytes = 0, controller, core;
  const checkpoints = [], transfers = new Map(), acknowledgements = [];
  t.mock.method(performance,'now',() => elapsed);
  const set = Int16Array.prototype.set, push = PcmResampler.prototype.push;
  t.mock.method(Int16Array.prototype,'set',function (input,...rest) {
    if (inTimer) copied += input.length;
    return Reflect.apply(set,this,[input,...rest]);
  });
  t.mock.method(PcmResampler.prototype,'push',function (input,...rest) {
    if (inTimer) resampled += input.length;
    return Reflect.apply(push,this,[input,...rest]);
  });
  const start = performance.timeOrigin * 1000;
  core = createCaptureCore({host:'test',post(message) {
    if (message.type === 'effect-start') {
      transfers.set(message.id,message.effect);
      if (message.effect.type === 'checkpoint') checkpoints.push({...message.effect,atMs:elapsed});
    }
    if (message.type === 'pcm') {
      if (transfers.get(message.id)?.type === 'checkpoint') bytes += message.pcm.byteLength;
      core.receive({type:'pcm-accepted',id:message.id});
    }
    if (message.type === 'effect-end' && transfers.get(message.id)?.type === 'checkpoint') {
      const effect = transfers.get(message.id);
      acknowledgements.push({type:'checkpoint-ack',id:effect.id,checkpointRevision:effect.revision,committed});
    }
  }});
  const flush = () => { for (const event of acknowledgements.splice(0)) core.receive(event); };
  const tick = ms => {
    elapsed += ms;
    inTimer = true;
    try { t.mock.timers.tick(ms); } finally { inTimer = false; }
    flush();
  };
  const port = {postMessage() {},close() {}};
  core.receive({type:'enable-checkpoints'});
  core.receive({type:'attach',source:1,epoch:'E',atUs:start-1,
    ...(native ? {readable:new ReadableStream({start(value) {controller=value;}})}
      : {port,timeKind:'render',frameEpoch:'C',sourceEpoch:'S',rate:16000,tailUs:100000})});
  if (native) core.receive({type:'evidence',lowerUs:0,upperUs:0});
  core.receive({type:'arm',id:'A',owner:'O',session:'s',mode:'hold',pressUs:start,deliveredUs:start,
    ...(!native ? {frameMapping:{epoch:'C',sourceEpoch:'S',frameLow:0,frameHigh:0,lowerKnown:true,mappingValid:true}} : {})});
  core.receive({type:'promote',id:'A'});
  core.receive({type:'policy',id:'A',granted:true});
  return {
    checkpoints,
    get work() { return {copied,resampled,bytes,attempts:checkpoints.length}; },
    render(first, sound = false) {
      port.onmessage({data:{type:'render-batch',frameEpoch:'C',sourceEpoch:'S',samples:128,filled:1,
        pcm:new Int16Array(128).fill(sound ? 1000 : 0),frames:Float64Array.of(first),rawFrames:Float64Array.of(first),
        lengths:Uint16Array.of(128),present:Uint8Array.of(1)}});
      flush(); tick(8);
    },
    async native(first) {
      controller.enqueue({sampleRate:48000,numberOfFrames:4800,timestamp:start+first*1e6/48000,
        copyTo(channel) {channel.fill(0);},close() {}});
      await Promise.resolve(); await Promise.resolve();
      tick(100);
    },
    async close() {
      core.receive({type:'cancel',id:'A',atUs:start+elapsed*1000});
      controller?.close(); await Promise.resolve();
    },
  };
}

test('a 20-second silent worklet hold bounds checkpoint scans and wakes on sound', async t => {
  const mic = fixture(t);
  try {
    for (let frame=0;frame<320000;frame+=128) mic.render(frame);
    console.log('SILENT_WORKLET_WORK',mic.work);
    assert.equal(mic.checkpoints.length,0);
    assert.ok(mic.work.copied <= 2_500_000,JSON.stringify(mic.work));
    for (let frame=320000;frame<322048;frame+=128) mic.render(frame,true);
    assert.ok(mic.checkpoints.length>0,'first speech waited for the slow checkpoint interval');
    assert.ok(mic.checkpoints[0].atMs<=20128);
  } finally { await mic.close(); }
});

test('a 20-second silent 48 kHz native hold bounds checkpoint resampling', async t => {
  const mic = fixture(t,{native:true});
  try {
    for (let frame=0;frame<960000;frame+=4800) await mic.native(frame);
    console.log('SILENT_NATIVE_WORK',mic.work);
    assert.equal(mic.checkpoints.length,0);
    assert.ok(mic.work.resampled<=6_000_000,JSON.stringify(mic.work));
  } finally { await mic.close(); }
});

test('a 20-second sounded worklet hold backs off rejected writes without advancing the durable prefix', async t => {
  const mic = fixture(t);
  try {
    for (let frame=0;frame<320000;frame+=128) mic.render(frame,true);
    console.log('FAILED_STORAGE_WORK',mic.work);
    assert.ok(mic.checkpoints.length>0);
    assert.ok(mic.checkpoints[0].atMs<=128,'first write lost its short-navigation deadline');
    assert.ok(mic.work.attempts<=12,JSON.stringify(mic.work));
    assert.ok(mic.work.bytes<=800_000,JSON.stringify(mic.work));
    assert.ok(mic.checkpoints.every(effect=>effect.raw.first===0),'a rejected write advanced the durable prefix');
  } finally { await mic.close(); }
});
