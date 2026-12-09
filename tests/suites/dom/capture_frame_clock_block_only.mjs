import assert from 'node:assert/strict';
import test from 'node:test';
import fs from 'node:fs';
import vm from 'node:vm';
import {FrameClock} from '../../../src/therapy/server/static/capture-v62/frame-clock.js';
import {PhysicalInput} from './capture_frame_clock_input.mjs';
const fixtures=name=>JSON.parse(fs.readFileSync(new URL('./fixtures/'+name,import.meta.url),'utf8'));
function block(c,first,arrivedMs,sourceEpoch='S') {return c.observeBlock({epoch:c.epoch,sourceEpoch,endFrame:first+128,length:128,arrivedMs});}

test('the retained first-pair trace maps only from its first block and the process receipt',()=>{
  const raw=fixtures('capture_frame_clock_first_pair.json').raw[0];
  const c=new FrameClock({epoch:raw.epoch,rate:16000});
  for(const row of raw.observations)c.observe(row);
  const id=raw.receipt.markId,sourceEpoch=raw.receipt.sourceEpoch;
  c.map(raw.eventMs,{markId:id,sourceEpoch});
  block(c,1664,706.6,sourceEpoch);
  const m=c.receipt({...raw.receipt,epoch:raw.epoch});
  assert.deepEqual([m.mappingValid,m.frameLow,m.frameHigh,m.widthFrames],[true,1664,1664,0]);
});

for(let i=0;i<20;i++)test(`the measured pre-first-process shape ${i} uses no page-clock coordinate`,()=>{
  const c=new FrameClock({epoch:'E',rate:16000});
  c.observe({beforeMs:10,afterMs:10,frame:640});
  const pending=c.map(11,{markId:'M',sourceEpoch:'S'});
  assert.equal(pending.mappingPending,true);
  block(c,512,12);
  const m=c.receipt({markId:'M',epoch:'E',sourceEpoch:'S',frame:512,arrivedMs:13});
  assert.deepEqual([m.mappingValid,m.frameLow,m.frameHigh],[true,512,512]);
});

test('corrected block reversal is a fault within an epoch and a lower new epoch is allowed',()=>{
  const c=new FrameClock({epoch:'E',rate:16000});
  block(c,1600,10);assert.equal(block(c,1472,11),false);
  assert.equal(c.map(12,{sourceEpoch:'S'}).mappingValid,false);
  c.reset('next');assert.equal(block(c,0,13),true);
  c.map(14,{markId:'M',sourceEpoch:'S'});
  assert.equal(c.receipt({markId:'M',epoch:'next',sourceEpoch:'S',frame:128,arrivedMs:15}).mappingValid,true);
});

test('a new source cannot borrow the predecessor source block',()=>{
  const c=new FrameClock({epoch:'E',rate:16000});block(c,4096,10,'old');
  c.map(11,{markId:'M',sourceEpoch:'new'});block(c,512,12,'new');
  const m=c.receipt({markId:'M',epoch:'E',sourceEpoch:'new',frame:512,arrivedMs:13});
  assert.deepEqual([m.mappingValid,m.frameLow,m.frameHigh],[true,512,512]);
});

function producer(onBatch=()=>{}) {
  const root=new URL('../../../src/therapy/server/static/capture-v62/',import.meta.url);
  const code=fs.readFileSync(new URL('render-batcher.js',root),'utf8').replace(/^export /gm,'')+'\n'+fs.readFileSync(new URL('render-worklet.js',root),'utf8').replace(/^import .*$/m,'');
  let Type;const messages=[],batches=[];
  const scope={currentFrame:0,sampleRate:16000,AudioWorkletProcessor:class{constructor(){this.port={postMessage:e=>messages.push(e)};}},registerProcessor:(_,C)=>Type=C};
  vm.runInNewContext(code,scope);const p=new Type();
  const attach=(source=1,sourceEpoch='S')=>p.port.onmessage({data:{source,sourceEpoch,frameEpoch:'E',tailMs:100,port:{postMessage:b=>{
    if(b.type!=='render-batch')return;
    const copy={pcm:Int16Array.from(b.pcm.slice(0,b.samples)),blocks:Array.from(b.frames.slice(0,b.filled),(firstFrame,i)=>({firstFrame,rawFirstFrame:b.rawFrames?.[i]??null,length:b.lengths[i],present:b.present[i]===1})),staleStamps:b.staleStamps??0};
    batches.push(copy);onBatch(copy);p.batcher?.giveBack(b);
  }}}});
  attach();
  return {scope,p,messages,batches,attach,mark:id=>p.port.onmessage({data:{frameMark:{markId:id,epoch:'E',sourceEpoch:p.sourceEpoch}}}),
    process(stamp,pcm=new Int16Array(128)){scope.currentFrame=stamp;p.process([[Float32Array.from(pcm,v=>v/32768)]]);},
    flush(){p.port.onmessage({data:{flush:true}});},end(){p.port.onmessage({data:{end:true}});}};
}

for(const [name,stamps,positions,stale] of [
 ['stale then continuation',[1024,1024,1280],[1024,1152,1280],1],
 ['stale then real jump',[1024,1024,1408],[1024,1152,1408],1],
 ['more than one quantum backwards',[1024,256,1280],[1024,1152,1280],1],
])test(name,()=>{
  const w=producer();for(let i=0;i<stamps.length;i++)w.process(stamps[i],Int16Array.from({length:128},(_,j)=>-(i*128+j+1)));w.end();
  assert.deepEqual(w.batches.flatMap(b=>b.blocks.map(x=>x.firstFrame)),positions);
  assert.deepEqual(w.batches.flatMap(b=>Array.from(b.pcm)),Array.from({length:384},(_,i)=>-i-1));
  assert.equal(w.batches.reduce((n,b)=>n+b.staleStamps,0),stale);
});

test('the first block of a new source starts at its own raw stamp',()=>{
  const w=producer();w.process(4096);w.attach(2,'next');w.process(128);w.end();
  assert.deepEqual(w.batches.map(b=>b.blocks[0].firstFrame),[4096,128]);
});

test('a mark waits for the corrected next process entry and cannot reply after its barrier',()=>{
  const w=producer();w.process(1024);w.mark('M');
  assert.equal(w.messages.some(m=>m.type==='frame-mark'),false);
  w.process(1024);
  assert.equal(w.messages.find(m=>m.type==='frame-mark').frame,1152);
  w.mark('unrendered');w.p.port.onmessage({data:{close:true}});
  assert.equal(w.messages.some(m=>m.type==='frame-mark'&&m.markId==='unrendered'),false);
  assert.equal(w.messages.at(-1).type,'render-graph-closed');
});

for(const trace of fixtures('capture_frame_clock_stale.json'))test(`continuous captured input stays complete: ${trace.id}`,()=>{
  const s=new PhysicalInput({kind:'worklet'});s.arm('A',trace.press/16);
  let physical=trace.origin;const delivered=[];
  const original=trace.blocks.flatMap(b=>b.runs.flatMap(([v,n,step])=>Array.from({length:n},(_,i)=>v+i*step)));
  const expectedPCM=[...original,...new Array(13*128).fill(0)];
  const w=producer(batch=>{
    assert.deepEqual(Array.from(batch.pcm),expectedPCM.slice(delivered.length,delivered.length+batch.pcm.length));
    s.read(batch.pcm,Array.from({length:batch.pcm.length},(_,i)=>trace.origin+delivered.length+i),{frameBlocks:batch.blocks});
    delivered.push(...batch.pcm);
  });
  for(const b of trace.blocks){
    const pcm=Int16Array.from(b.runs.flatMap(([value,n,step])=>Array.from({length:n},(_,i)=>value+i*step)));
    assert.equal(pcm.length,b.n);w.process(b.stamp,pcm);physical+=b.n;
  }
  // The retained prefix ends at the old fault. Independent present-zero tail isolates that fault.
  const release=physical-128;s.end('A',release/16);
  for(let i=0;i<13;i++){w.process(physical);physical+=128;}
  w.end();s.barrier(physical/16+100);s.complete('A');
  assert.deepEqual(delivered,expectedPCM,'every original captured sample is delivered once');
  assert.deepEqual(w.batches.flatMap(b=>b.blocks.map(x=>x.firstFrame)),Array.from({length:expectedPCM.length/128},(_,i)=>trace.origin+i*128));
  const sent=s.proposals.get('A');
  assert.equal(sent.frameClock.staleStamps,trace.blocks.filter((b,i)=>b.stamp<trace.origin+i*128).length);
  assert.deepEqual(sent.frameClock.catchUp.map(r=>r.result),['exact']);
  assert.deepEqual(Array.from(sent.pcm),expectedPCM.slice(sent.first,sent.end));
  assert.deepEqual(Array.from(sent.pcm),s.audio.slice(sent.first,sent.end));
  assert.deepEqual(s.effects.filter(e=>e.type==='fault'),[]);
  assert.equal(s.outcome('A').length,1);
  assert.equal(w.batches.reduce((n,b)=>n+b.staleStamps,0),trace.id.endsWith('/17')?2:1);
});

test('a timed end before the first block resolves its lower origin and keeps the inclusive tail',()=>{
  const w=producer();
  w.p.port.onmessage({data:{frameMark:{markId:'first-end',epoch:'E',sourceEpoch:'S'},end:true,
    endFrames:{markId:'first-end',epoch:'E',sourceEpoch:'S',mappingPending:true,mappingValid:false,frameLow:0,lowerKnown:false}}});
  for(let i=0;i<14;i++)w.process(i*128);
  assert.equal(w.batches.reduce((n,b)=>n+b.pcm.length,0),1792);
  assert.equal(w.messages.find(m=>m.type==='render-source-ended').processedThrough,1792);
});

test('a replacement barrier makes an unrendered old mark impossible',()=>{
  const w=producer();w.mark('old-pending');w.attach(2,'next');w.process(512);
  assert.equal(w.messages.some(m=>m.type==='frame-mark'&&m.markId==='old-pending'),false);
  assert.ok(w.messages.some(m=>m.type==='render-source-opened'&&m.sourceEpoch==='next'));
});
