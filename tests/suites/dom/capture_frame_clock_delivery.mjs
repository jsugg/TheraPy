import assert from 'node:assert/strict';
import test from 'node:test';
import {createCaptureCore} from '../../../src/therapy/server/static/capture-v62/capture-core.js';
function packets(sequence) {
  const effects=[], port={postMessage(){},close(){}};
  const core=createCaptureCore({host:'test',post:message=>{
    if(message.type==='effect'||message.type==='effect-start')effects.push(message.effect);
  }});
  core.receive({type:'attach',source:1,port,rate:16000,epoch:'delivery',frameEpoch:'delivery',
    timeKind:'render',tailUs:100000,atUs:0});
  const send=data=>port.onmessage({data});
  send({type:'render-open',protocolVersion:4,sequence:1,frameEpoch:'delivery',firstContextFrame:0,rate:16000,channelCount:1});
  send({type:'render-batch',protocolVersion:4,sequence,frameEpoch:'delivery',
    pcm:new Int16Array(2048).fill(100),frames:Float64Array.from({length:16},(_,q)=>q*128),
    lengths:new Uint32Array(16).fill(128),present:new Uint8Array(16).fill(1),samples:2048,filled:16,dropped:0});
  send({type:'render-end',protocolVersion:4,sequence:sequence+1,frameEpoch:'delivery',processedThrough:2048,dropped:0});
  return effects;
}
test('a skipped source delivery is a capture fault even if its PCM frames look contiguous',()=>{
  assert.ok(packets(3).some(e=>e.type==='fault'&&e.reason==='delivery_sequence'));
});
test('successive source deliveries do not invent a loss',()=>{
  assert.equal(packets(2).some(e=>e.type==='fault'),false);
});
