import assert from 'node:assert/strict';
import {cp, mkdtemp, readFile, rm, mkdir, writeFile} from 'node:fs/promises';
import {tmpdir} from 'node:os';
import {join} from 'node:path';
import {spawnSync} from 'node:child_process';
const root = new URL('../../../', import.meta.url);
const mutations = [
  ['inclusive end', 'turn-ledger.js', 'block.firstFrame + block.length + Math.ceil',
    'block.firstFrame + Math.ceil', 'R64 3', 'last physical pre-release|recipient misses physical sample'],
  ['input presence', 'render-batcher.js', 'batch.present[batch.filled] = channel ? 1 : 0;',
    'batch.present[batch.filled] = 1;', 'R64 4', 'missing input cannot prove|no false silence'],
  ['hidden stop count', 'render-worklet.js', 'return block ? block.end + this.tailFrames : null;',
    'return block ? block.end + this.tailFrames - 128 : null;', 'R64 1', 'rather than 13 following quanta'],
  ['hidden stop one block too late', 'render-worklet.js', 'return block ? block.end + this.tailFrames : null;',
    'return block ? block.end + this.tailFrames + 128 : null;', 'a timed source stops', 'exactly thirteen following blocks', 'capture_frame_clock_blocks.mjs'],
  ['missing microphone cutoff', 'turn-ledger.js', 'const endProved = covered && (source.cutoffFrames === undefined',
    'const endProved = covered && (true || source.cutoffFrames === undefined', 'a microphone end cannot prove', 'undefined', 'capture_frame_clock_blocks.mjs'],
  ['old 110ms width limit', 'turn-ledger.js', '> AUTO_LOOKBACK_US;',
    '> MANUAL_MARGIN_US + MARGIN_FRAME_US;', 'a 300ms page stall', 'expected a complete recipient', 'capture_frame_clock_width_oracles.mjs'],
  ['missing 400ms width limit', 'turn-ledger.js', 'return validMapping(source, mapping)\n    && (mapping.frameHigh - mapping.frameLow)',
    'return false && validMapping(source, mapping)\n    && (mapping.frameHigh - mapping.frameLow)', 'a 450ms page stall', 'undefined', 'capture_frame_clock_width_oracles.mjs'],
  ['missing delivery sequence check', 'capture-core.js', 'if (data?.protocolVersion === 4 && data.sequence !== ++sequence)',
    'if (false && data?.protocolVersion === 4 && data.sequence !== ++sequence)', 'a skipped source delivery', 'delivery_sequence', 'capture_frame_clock_delivery.mjs'],
];
const scratch = await mkdtemp(join(tmpdir(), 'v62-frame-mutations-'));
try {
  await writeFile(join(scratch, 'package.json'), '{"type":"module"}');
  await mkdir(join(scratch, 'src/therapy/server/static'), {recursive: true});
  await mkdir(join(scratch, 'tests/suites/dom'), {recursive: true});
  for (const dir of ['capture-v61', 'capture-v62']) await cp(new URL(`src/therapy/server/static/${dir}`, root), join(scratch, 'src/therapy/server/static', dir), {recursive: true});
  for (const file of ['capture_frame_clock_input.mjs', 'capture_frame_clock_oracles.mjs', 'capture_frame_clock_blocks.mjs', 'capture_frame_clock_width_oracles.mjs', 'capture_frame_clock_delivery.mjs']) await cp(new URL(file, import.meta.url), join(scratch, 'tests/suites/dom', file));
  for (const [name, file, before, after, pattern, evidence, testFile = 'capture_frame_clock_oracles.mjs'] of mutations) {
    const target = join(scratch, 'src/therapy/server/static/capture-v62', file);
    const original = await readFile(target, 'utf8');
    assert.equal(original.split(before).length, 2, name);
    try {
      await writeFile(target, original.replace(before, after));
      const result = spawnSync(process.execPath, ['--test', '--test-reporter=tap', `--test-name-pattern=${pattern}`, join(scratch, 'tests/suites/dom', testFile)], {encoding:'utf8'});
      console.log(JSON.stringify({mutation:name,status:result.status,output:result.stdout,stderr:result.stderr}));
      assert.equal(result.status, 1, `${name}: must fail`);
      assert.match(result.stdout, new RegExp(evidence), `${name}: must fail the audio assertion`);
    } finally {await writeFile(target, original);}
  }
} finally {await rm(scratch, {recursive:true,force:true});}
