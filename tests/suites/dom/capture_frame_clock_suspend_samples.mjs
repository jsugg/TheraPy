import assert from 'node:assert/strict';
import test from 'node:test';
import {PhysicalInput} from './capture_frame_clock_input.mjs';

test('epoch closure and idle timeout keep the same delivered composer audio',()=>{
  const drafts=[];
  for(const terminal of ['epoch-close','idle-timeout']){
    const input=new PhysicalInput({kind:'worklet'});
    input.arm('A',0);
    input.feed(800);
    const delivered=Int16Array.from(input.audio);
    input.send('draft',{id:'A',atUs:800000});
    assert.equal(input.outcome('A').length,0,'the composer still awaits input at its inclusive target');
    if(terminal==='epoch-close')input.eof();
    else input.send('idle-deadline',{id:'A',source:1,atUs:2800000});
    const draft=input.draft('A');
    assert.ok(draft);
    assert.equal(input.outcome('A').length,1);
    assert.equal(draft.disposition,'unsent-partial');
    assert.equal(draft.reason,terminal==='epoch-close'?'source_ended':'idle-timeout');
    assert.deepEqual([draft.first,draft.end],[0,12800]);
    assert.deepEqual(draft.pcm,delivered,'every sample through the last delivered frame is retained');
    assert.equal(input.effects.some(e=>e.type==='publication'||e.type==='sealed'),false);
    drafts.push(draft.pcm);
  }
  assert.deepEqual(drafts[0],drafts[1],'the terminal path cannot change this identical input');
});
