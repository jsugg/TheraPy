import assert from "node:assert/strict";
import {cp, mkdtemp, readFile, rm, writeFile} from "node:fs/promises";
import {tmpdir} from "node:os";
import {join} from "node:path";
import {performance} from "node:perf_hooks";
import {pathToFileURL} from "node:url";

import {frameSuiteSource, physicalLedgerBridge, frameLifecycleSource} from './capture_frame_clock_legacy.js';
const inputAudits = [], labelOnly = [];
const PhysicalLedgerBridge = physicalLedgerBridge({auditRows: inputAudits, labelOnly});
const suite = new Function('PhysicalLedgerBridge', `return (${frameSuiteSource(await readFile(new URL("./capture_turn_ledger_invariants.js", import.meta.url), "utf8"))});`)(PhysicalLedgerBridge);
const lifecycle = (0, eval)(frameLifecycleSource(await readFile(new URL("./capture_turn_ledger_lifecycle_cases.js", import.meta.url), "utf8")));
const product = new URL("../../../src/therapy/server/static/", import.meta.url);
const options = {seeds: [1, 2, 3], named: true, extensions: true};
const mutations = [
  ["drop first publication sample", "...a.proposal, pcm: readRange(source, first, end)});",
    "...a.proposal, pcm: readRange(source, first + 1, end)});", 1, "pcmLength"],
  ["omit checkpoints", "#checkpoint(row, atUs, effects) {",
    "#checkpoint(row, atUs, effects) { return;", 8, "missingCheckpoint"],
  ["double draft bound", "overrunBoundUs: clock.width + PROCESSOR_END_LATENCY_US",
    "overrunBoundUs: 2 * (clock.width + PROCESSOR_END_LATENCY_US)", 6, "boundUs"],
  ["swap overlap candidate IDs", ".map(([id]) => id);",
    ".map(([id]) => id === a.id ? b.id : a.id);", 2, "candidates"],
];

function run(TurnLedger, createCaptureCore) {
  const start = performance.now();
  const result = suite(TurnLedger, {...options, deadlineReceipt: render => lifecycle.deadlineReceipt(createCaptureCore, render)});
  const counts = {};
  for (const {violations} of result.failing) {
    for (const n of new Set(violations.map(v => v.invariant))) counts[n] = (counts[n] ?? 0) + 1;
  }
  return {...result, ms: Math.round(performance.now() - start), counts};
}

const {TurnLedger} = await import(new URL("capture-v62/turn-ledger.js", product));
const {createCaptureCore} = await import(new URL("capture-v62/capture-core.js", product));
const stock = run(TurnLedger, createCaptureCore);
console.log(JSON.stringify({run: "stock", ...stock}));
console.log(JSON.stringify({run: "physical-input-audit", schedules: inputAudits.length, labelOnlyFaults: labelOnly}));
if (process.argv.includes("--mutations")) {
  const scratch = await mkdtemp(join(tmpdir(), "v62-suite-"));
  try {
    const base = await readFile(new URL("capture-v62/turn-ledger.js", product), "utf8");
    await writeFile(join(scratch, "package.json"), '{"type":"module"}');
    await cp(new URL("capture-v61", product), join(scratch, "capture-v61"), {recursive: true});
    const stockFailures = new Set(stock.failing.map(result => result.name));
    for (const [i, [name, before, after, invariant, evidence]] of mutations.entries()) {
      const target = join(scratch, `capture-v62-${i}`);
      await cp(new URL("capture-v62", product), target, {recursive: true});
      assert(base.includes(before), `missing mutation target: ${name}`);
      const file = join(target, "turn-ledger.js");
      await writeFile(file, base.replace(before, after));
      const mutated = run((await import(pathToFileURL(file))).TurnLedger,
        (await import(pathToFileURL(join(target, "capture-core.js")))).createCaptureCore);
      const additional = mutated.failing.filter(r => !stockFailures.has(r.name)
        && r.violations.some(v => v.invariant === invariant && evidence in v.detail));
      console.log(JSON.stringify({run: name, counts: mutated.counts, total: mutated.failing.length,
        additional: additional.length, example: additional[0], ms: mutated.ms}));
      assert(additional.length, `no previously green schedule failed for: ${name}`);
    }
  } finally {
    await rm(scratch, {recursive: true, force: true});
  }
} else if (stock.failing.length) process.exitCode = 1;
