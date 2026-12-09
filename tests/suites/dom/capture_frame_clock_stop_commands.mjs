import assert from 'node:assert/strict';
import test from 'node:test';
import {PhysicalInput, realWorklet} from './capture_frame_clock_input.mjs';

function timedSource() {
  const input=new PhysicalInput({kind:'worklet'}), worklet=realWorklet(input);
  for(let at=8;at<=80;at+=8)worklet.process(at,new Float32Array(128).fill(0.25));
  const endFrames=input.mapping(80);
  worklet.command({interruptFrames:endFrames});
  worklet.command({end:true,endFrames});
  return {input,worklet};
}

test('an immediate cut overrides a hidden timed stop without reusing its tail',()=>{
  const {input,worklet}=timedSource();
  worklet.process(88,new Float32Array(128));
  worklet.command({end:true});
  assert.equal(worklet.acknowledgements.filter(e=>e.type==='render-source-ended').length,1);
  assert.equal(input.audio.length,1408,'only the eleven actually rendered blocks are flushed');
  assert.equal(worklet.processor.batcher,null);
  worklet.process(96,new Float32Array(128));
  assert.equal(input.audio.length,1408,'a later callback contributes nothing after the immediate cut');
});

test('an explicit timed end still waits for its inclusive frame target',()=>{
  const {input,worklet}=timedSource();
  for(let at=88;at<192;at+=8)worklet.process(at,new Float32Array(128));
  assert.equal(worklet.acknowledgements.filter(e=>e.type==='render-source-ended').length,0);
  worklet.process(192,new Float32Array(128));
  assert.equal(worklet.acknowledgements.filter(e=>e.type==='render-source-ended').length,1);
  assert.equal(input.audio.length,3072);
});

test('a replacement ACK is ordered after every reply the old source can produce',()=>{
  const input=new PhysicalInput({kind:'worklet'}), worklet=realWorklet(input);
  worklet.command({frameMark:{markId:'old',epoch:'physical-input',sourceEpoch:'source-1'}});
  worklet.process(8,new Float32Array(128));
  worklet.processor.port.onmessage({data:{port:{postMessage(){}},source:2,
    sourceEpoch:'source-2',frameEpoch:'physical-input',tailMs:100}});
  const messages=worklet.acknowledgements;
  const reply=messages.findIndex(e=>e.type==='frame-mark'&&e.markId==='old');
  const barrier=messages.findIndex(e=>e.type==='render-source-opened'&&e.sourceEpoch==='source-2');
  assert.ok(reply>=0&&barrier>reply);
  worklet.command({frameMark:{markId:'too-late',epoch:'physical-input',sourceEpoch:'source-1'}});
  assert.equal(messages.some(e=>e.type==='frame-mark'&&e.markId==='too-late'),false);
});

test('the final worklet barrier follows its batches, marks and direct source-end ACK',()=>{
  const input=new PhysicalInput({kind:'worklet'}), worklet=realWorklet(input);
  worklet.process(8,new Float32Array(128).fill(0.25));
  worklet.command({frameMark:{markId:'last-mark',epoch:'physical-input',sourceEpoch:'source-1'}});
  worklet.process(16,new Float32Array(128));
  worklet.command({close:true});
  const messages=worklet.acknowledgements;
  const barrier=messages.findIndex(e=>e.type==='render-graph-closed');
  const sourceEnd=messages.findIndex(e=>e.type==='render-source-ended');
  const mark=messages.findIndex(e=>e.type==='frame-mark'&&e.markId==='last-mark');
  assert.ok(barrier>sourceEnd&&sourceEnd>mark);
  assert.equal(barrier,messages.length-1,'this is the last message the graph can need');
  const count=messages.length;
  worklet.command({frameMark:{markId:'after-close',epoch:'physical-input',sourceEpoch:'source-1'}});
  assert.equal(messages.length,count,'closed worklet cannot send a reply behind its barrier');
});
