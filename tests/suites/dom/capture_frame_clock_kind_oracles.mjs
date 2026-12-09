import assert from 'node:assert/strict';
import test from 'node:test';
import {readFile} from 'node:fs/promises';
import {TurnLedger} from '../../../src/therapy/server/static/capture-v62/turn-ledger.js';
const run=(0,eval)('('+await readFile(new URL('./capture_frame_clock_kind_inputs.js',import.meta.url),'utf8')+')');
const cases=[
 ['N3 worklet drop on the quantum at release + T','draft'],
 ['R48-7 worklet forward render step before the release','sealed'],
 ['seed 1:9','sealed'], ['seed 3:135','draft'],
 ['seed 3:165','not-recorded'], ['seed 3:262','draft'],
 ['seed 3:271','not-recorded'], ['seed 3:304','not-recorded'],
];
for(const [name,kind]of cases)test(name,()=>{
 const out=run(TurnLedger,name);
 assert.equal(out.terminal.length,out.holds.length,'exactly one outcome per hold');
 const e=out.terminal.find(e=>e.id==='A');assert.equal(e.type,kind);
 if(kind==='not-recorded')assert.equal(e.reason,'unproved_capture','visible capture failure, never no_sound');
 if(kind==='draft'||kind==='sealed')assert.ok(out.effects.find(e=>e.pcm?.length));
 if(name==='seed 1:9'){
  // Amendment 11: B's only sound lies in A's inclusive tail; A sends it once and B captured nothing.
  assert.deepEqual(out.terminal.filter(e=>e.id==='B').map(e=>e.reason),['no_sound']);
  const sent=out.effects.find(e=>e.type==='publication'&&e.id==='A');
  for(let i=0;i<out.input.length;i++)if(out.input[i]&&out.positions[i]>=out.holds[0].p/62.5)
   assert.ok(i>=sent.first&&i<sent.end,`sounded frame ${out.positions[i]} is sent in A`);
 }
});
