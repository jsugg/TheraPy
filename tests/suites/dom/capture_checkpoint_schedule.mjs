import assert from 'node:assert/strict';
import {test} from 'node:test';
import {createCaptureCore} from '../../../src/therapy/server/static/capture-v62/capture-core.js';

test('the first sounded checkpoint is durable before a short navigation; later writes stay batched', async t => {
  t.mock.timers.enable({apis:['setTimeout']});
  let elapsed = 0;
  t.mock.method(performance,'now',() => elapsed);
  const tick = ms => { elapsed += ms; t.mock.timers.tick(ms); };
  const effects = [];
  let core, controller;
  core = createCaptureCore({host:'test', post(message) {
    if (message.type === 'effect-start') effects.push(message.effect);
    if (message.type === 'pcm') core.receive({type:'pcm-accepted', id:message.id});
  }});
  const receive = event => core.receive(event);
  const start = (performance.timeOrigin + performance.now()) * 1000;
  receive({type:'enable-checkpoints'});
  receive({type:'attach',source:1,epoch:'e',atUs:start-1000,
    readable:new ReadableStream({start(value) { controller = value; }})});
  receive({type:'evidence',lowerUs:0,upperUs:0});
  receive({type:'arm',id:'A',pressUs:start,deliveredUs:start,owner:'o',session:'s',mode:'hold'});
  receive({type:'promote',id:'A'});
  receive({type:'policy',id:'A',granted:true});
  const feed = async (first, sound) => {
    controller.enqueue({sampleRate:16000,numberOfFrames:1600,timestamp:start+first*62.5,
      copyTo(channel) { channel.fill(sound ? 0.5 : 0); },close() {}});
    await Promise.resolve(); await Promise.resolve();
  };
  const checkpoints = () => effects.filter(effect => effect.type === 'checkpoint');
  await feed(0, false);
  tick(100);
  assert.equal(checkpoints().length,0);
  await feed(1600,true);
  tick(100);
  assert.equal(checkpoints().length,1);
  const first = checkpoints()[0];
  receive({type:'checkpoint-ack',id:'A',checkpointRevision:first.revision,committed:true});
  await feed(3200,true);
  tick(100);
  assert.equal(checkpoints().length,1);
  tick(1900);
  assert.equal(checkpoints().length,2);
  receive({type:'cancel',id:'A',atUs:start+400000});
  controller.close(); await Promise.resolve();
});
