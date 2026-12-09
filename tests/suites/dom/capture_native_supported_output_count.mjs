import assert from 'node:assert/strict';
import {test} from 'node:test';
import {PcmResampler} from '../../../src/therapy/server/static/capture-v61/mic-capture-pcm.js';
const signal=n=>Int16Array.from({length:n},(_,i)=>Math.trunc(20000*Math.sin(i*0.19)+5000*Math.cos(i*0.37)));
for(const rate of [16000,44100,48000]){
  test(`supported output count ${rate} Hz is pure at the real push boundary`,()=>{
    const input=signal(10000),r=new PcmResampler(rate),control=new PcmResampler(rate);
    assert.equal(typeof r.supportedOutputCount,'function');
    let consumed=0;
    for(const size of [0,1,37,113,7,441,128,19,997]){
      assert.deepEqual(r.push(input.subarray(consumed,consumed+size)),control.push(input.subarray(consumed,consumed+size)));
      consumed+=size;
      const reference=new PcmResampler(rate);reference.push(input.subarray(0,consumed));
      const before=reference.produced;let need=0;
      while(reference.produced===before&&need<200){reference.push(input.subarray(consumed+need,consumed+need+1));need++;}
      assert.ok(need<200);
      const state={keys:Object.keys(r),produced:r.produced,consumed:r.consumed,history:r.history?.slice(),historyStart:r.historyStart,lastInputRange:r.lastInputRange};
      assert.equal(r.supportedOutputCount(),r.produced,'the live count excludes every flush-only output');
      for(const extra of [Math.max(0,need-1),need,need+1]){
        const ref=new PcmResampler(rate);ref.push(input.subarray(0,consumed+extra));
        assert.equal(r.supportedOutputCount(extra),ref.produced,'prediction matches actual unflushed conversion');
        assert.equal(r.supportedOutputCount(extra),ref.produced,'repeated reads are identical');
      }
      assert.deepEqual({keys:Object.keys(r),produced:r.produced,consumed:r.consumed,history:r.history?.slice(),historyStart:r.historyStart,lastInputRange:r.lastInputRange},state);
    }
    assert.deepEqual(r.push(input.subarray(consumed)),control.push(input.subarray(consumed)),'future live PCM is unchanged');
    assert.deepEqual(r.flush(),control.flush(),'the eventual final flush is unchanged');
  });
}
