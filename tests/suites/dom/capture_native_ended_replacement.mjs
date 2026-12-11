import assert from 'node:assert/strict';
import {test} from 'node:test';
import {pathToFileURL} from 'node:url';
const src = pathToFileURL(process.cwd() + '/src/therapy/server/static/capture-v62/');
const {createCaptureCore} = await import(new URL('capture-core.js',src));
const tags = (start,n) => Float32Array.from({length:n},(_,i)=>(start+i+1)/2**24);
const frame = (start,n) => ({sampleRate:16000,numberOfChannels:2,numberOfFrames:n,timestamp:0,
  copyTo(dst,{planeIndex}){dst.set(planeIndex===1?tags(start,n):new Float32Array(n).fill(.25));},close(){}});

// The page replaces the microphone (an ended clone, then the live track): the graph detaches the
// old native source. Its MSTP reader can hold PCM whose render-frame metadata, sent on the worklet
// port, has not reached the worker yet. A source the page itself detached is not a producer
// failure; faulting it fails the whole graph, and the next press attaches late (`late_source`).
test('detaching a replaced native source with PCM ahead of its block metadata is not a graph fault',async()=>{
  let input;
  const effects=[];
  const core=createCaptureCore({host:'worker',post(m){if(m.type==='effect'||m.type==='effect-start')effects.push(m.effect);}});
  const send=e=>core.receive(e);
  send({type:'attach',source:1,nativeFrames:true,timeKind:'render',epoch:'e',frameEpoch:'f',sourceEpoch:'s1',
    frameAnchor:0,rate:16000,atUs:0,tailUs:100000,readable:new ReadableStream({start(c){input=c;}})});
  // PCM delivered by the processor; its native-block is still in flight on the worklet port.
  input.enqueue(frame(0,160));
  await new Promise(setImmediate);
  send({type:'attach',source:2,timeKind:'render',tailUs:100000});
  send({type:'attach',source:3,nativeFrames:true,timeKind:'render',epoch:'e',frameEpoch:'f',sourceEpoch:'s3',
    frameAnchor:160,rate:16000,atUs:10000,tailUs:100000,readable:new ReadableStream({start(){}})});
  send({type:'detach',source:1});
  await new Promise(setImmediate);await new Promise(setImmediate);
  const faults=effects.filter(e=>e.type==='fault');
  console.log('faults after the page detached source 1',faults);
  assert.deepEqual(faults,[]);
});

// The guard must stay narrow: the same unmatched PCM on a source the page did NOT detach (the
// producer closed the stream) is still a marker fault.
test('a native stream that ends on its own with unmatched PCM is still a marker fault',async()=>{
  let input;
  const effects=[];
  const core=createCaptureCore({host:'worker',post(m){if(m.type==='effect'||m.type==='effect-start')effects.push(m.effect);}});
  core.receive({type:'attach',source:1,nativeFrames:true,timeKind:'render',epoch:'e',frameEpoch:'f',sourceEpoch:'s1',
    frameAnchor:0,rate:16000,atUs:0,tailUs:100000,readable:new ReadableStream({start(c){input=c;}})});
  input.enqueue(frame(0,160));
  await new Promise(setImmediate);
  input.close();
  await new Promise(setImmediate);await new Promise(setImmediate);
  assert.deepEqual(effects.filter(e=>e.type==='fault').map(e=>e.reason),['native_frame_marker']);
});
