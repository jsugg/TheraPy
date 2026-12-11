import assert from 'node:assert/strict';
import {readFile} from 'node:fs/promises';
import {frameSuiteSource, physicalLedgerBridge} from './capture_frame_clock_legacy.js';

const source = await readFile(new URL('./capture_turn_ledger_invariants.js', import.meta.url), 'utf8');
const audits = [], labelOnly = [];
const Bridge = physicalLedgerBridge({auditRows: audits, labelOnly});
const suite = new Function('PhysicalLedgerBridge', `return (${frameSuiteSource(source)});`)(Bridge);
class InputSink {accept() { return []; }}
// This run audits fixture translation, not recorder outcomes or assertions.
const result = suite(InputSink, {seeds: [1, 2, 3], named: true, extensions: true});
assert.equal(result.schedules, 1472);
assert.equal(audits.length, 1472);
assert.equal(new Set(audits.map(row => row.id)).size, 1472);
const kinds = {};
for (const row of labelOnly) for (const kind of row.kinds) kinds[kind] = (kinds[kind] ?? 0) + 1;
console.log(JSON.stringify({kind: 'physical-input-bridge-audit', schedules: audits.length,
  worklet: audits.filter(row => row.kind === 'worklet').length,
  processor: audits.filter(row => row.kind === 'processor').length, exact: true,
  recorderOutcomesChecked: false, labelOnlyByKind: kinds, labelOnlyFaults: labelOnly, audits}));
