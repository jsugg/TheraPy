import assert from 'node:assert/strict';
import {cp,readFile,writeFile,mkdtemp,rm} from 'node:fs/promises';
import {execFileSync} from 'node:child_process';
import {tmpdir} from 'node:os';
import {join} from 'node:path';
import {pathToFileURL} from 'node:url';
import {TurnLedger} from '../../../src/therapy/server/static/capture-v62/turn-ledger.js';
const root=new URL('../../../src/therapy/server/static/',import.meta.url);
const run=(0,eval)('('+await readFile(new URL('./capture_frame_clock_kind_inputs.js',import.meta.url),'utf8')+')');
const cases=[
 ['N3 worklet drop on the quantum at release + T','sealed','draft'],
 ['R48-7 worklet forward render step before the release','draft','sealed'],
 ['seed 1:9','sealed+sealed','overlap'], ['seed 3:135','sealed','draft'],
 ['seed 3:165','draft','not-recorded'], ['seed 3:262','not-recorded','draft'],
 ['seed 3:271','draft','not-recorded'], ['seed 3:304','draft','not-recorded'],
];
const scratch=await mkdtemp(join(tmpdir(),'v62-eight-baseline-'));
try {
 await writeFile(join(scratch,'package.json'),'{"type":"module"}');
 for(const folder of ['capture-v61','capture-v62'])await cp(new URL(folder,root),join(scratch,folder),{recursive:true});
 await writeFile(join(scratch,'capture-v62/turn-ledger.js'),execFileSync('git',['show','5be56e33:src/therapy/server/static/capture-v62/turn-ledger.js']));
 const Before=(await import(pathToFileURL(join(scratch,'capture-v62/turn-ledger.js')))).TurnLedger;
 for(const [name,beforeKind,afterKind] of cases) {
  const a=run(Before,name,{frameClock:false}), b=run(TurnLedger,name);
  assert.deepEqual(a.input,b.input,'same physical PCM on both clocks');
  assert.deepEqual(a.positions,b.positions,'same physical sample positions');
  const kinds=out=>out.terminal.map(e=>e.type).join('+');
  console.log(JSON.stringify({name,before:kinds(a),after:kinds(b),expectedBefore:beforeKind,expectedAfter:afterKind,
    version4OracleIsRedOnBaseline:kinds(a)!==afterKind,physicalSamples:a.input.length}));
  assert.equal(kinds(a),beforeKind);assert.equal(kinds(b),afterKind);assert.notEqual(beforeKind,afterKind);
 }
}finally{await rm(scratch,{recursive:true,force:true});}
