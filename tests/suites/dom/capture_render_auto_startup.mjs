import assert from "node:assert/strict";
import test from "node:test";
import {TurnLedger} from "../../../src/therapy/server/static/capture-v62/turn-ledger.js";

const BLOCK_SIZE = 128;
const RATE = 16_000;
const STARTUP_BLOCKS = 3;
const SILENCE_BLOCKS = 2;
const SOUND_BLOCKS = 5;

function automaticTurn({loseBlock = null} = {}) {
  const ledger = new TurnLedger();
  const effects = [];
  const input = event => effects.push(...ledger.accept(event));
  input({type: "attach", source: 1, timeKind: "render", frameEpoch: "page",
    sourceEpoch: "microphone", epoch: "owner", rate: RATE, tailUs: 100_000, atUs: 0});
  const onset = (STARTUP_BLOCKS + SILENCE_BLOCKS) * BLOCK_SIZE;
  const stop = (STARTUP_BLOCKS + SILENCE_BLOCKS + SOUND_BLOCKS) * BLOCK_SIZE;
  const expected = [];
  for (let first = 0; first < stop; first += BLOCK_SIZE) {
    const present = first >= STARTUP_BLOCKS * BLOCK_SIZE && first !== loseBlock;
    const pcm = Int16Array.from({length: BLOCK_SIZE}, (_, offset) =>
      present && first >= onset ? -(first - onset + offset + 1) : 0);
    input({type: "read", source: 1, rate: RATE, pcm, frameEpoch: "page",
      sourceEpoch: "microphone", frameBlocks: [{firstFrame: first, rawFirstFrame: first,
        length: BLOCK_SIZE, present}]});
    if (first >= STARTUP_BLOCKS * BLOCK_SIZE) expected.push(...pcm);
  }
  input({type: "arm", id: "voice", owner: "owner", session: "session", mode: "auto",
    pressUs: 40_000, deliveredUs: 48_000, pressSample: onset});
  input({type: "promote", id: "voice"});
  input({type: "policy", id: "voice", granted: true});
  input({type: "release", id: "voice", atUs: 80_000, releaseSample: stop});
  const terminal = effects.filter(effect => ["publication", "draft", "not-recorded"].includes(effect.type));
  assert.equal(terminal.length, 1);
  return {outcome: terminal[0], expected};
}

test("auto lookback starts at the first present block, including present silence", () => {
  const {outcome, expected} = automaticTurn();
  assert.equal(outcome.type, "publication", outcome.reason);
  assert.equal(outcome.first, STARTUP_BLOCKS * BLOCK_SIZE);
  assert.deepEqual(Array.from(outcome.pcm), expected);
  assert.ok(outcome.pcm.subarray(0, SILENCE_BLOCKS * BLOCK_SIZE).every(sample => sample === 0));
});

test("an absent block after first live PCM still drafts the automatic turn", () => {
  const lost = (STARTUP_BLOCKS + SILENCE_BLOCKS + 1) * BLOCK_SIZE;
  const {outcome} = automaticTurn({loseBlock: lost});
  assert.equal(outcome.type, "draft");
  assert.equal(outcome.reason, "producer_drop");
  assert.ok(outcome.missingPcm.some(({first, end}) =>
    outcome.first + first === lost && outcome.first + end === lost + BLOCK_SIZE));
});
