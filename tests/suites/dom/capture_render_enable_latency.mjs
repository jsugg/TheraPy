import assert from "node:assert/strict";
import {TurnLedger} from "../../../src/therapy/server/static/capture-v62/turn-ledger.js";

const rate = 16000;
const frameUs = 1_000_000 / rate;
const first = 128;
const pressUs = 500_000;
const endFrame = 7168;
const frameEpoch = "worklet";
const sourceEpoch = "microphone";
const inputValue = frame => -(frame + 1);

function capture({missingFrames = 384, silentFrames = 0, late = false, midTurn = false,
  enabledAtPress = true}) {
  const ledger = new TurnLedger();
  const effects = [];
  const send = (type, fields) => effects.push(...ledger.accept({type, ...fields}));
  const map = frame => ({epoch:frameEpoch, sourceEpoch, mappingValid:true, lowerKnown:true,
    frameLow:frame, frameHigh:frame, openingObserved:true});
  const attach = atUs => send("attach", {source:1, timeKind:"render", atUs, tailUs:100_000,
    frameEpoch, sourceEpoch, rate});
  let offset = 0;
  const read = (length, present = true, silent = false) => {
    const start = offset;
    offset += length;
    send("read", {source:1, rate, frameEpoch, sourceEpoch,
      frameBlocks:[{firstFrame:start, rawFirstFrame:start, length, present}],
      pcm:Int16Array.from({length}, (_, i) => present && !silent ? inputValue(start+i) : 0)});
  };
  if (!late) attach(pressUs - 8000);
  if (!late) read(first, true, true);
  send("arm", {id:"A", owner:"owner", session:"session", mode:"manual",
    pressUs, deliveredUs:pressUs, frameMapping:map(first), renderEnabledAtPress:enabledAtPress});
  send("promote", {id:"A"});
  send("policy", {id:"A", granted:true});
  if (late) { attach(pressUs + 1000); offset = first; }
  if (!late && enabledAtPress && missingFrames > 0 && missingFrames <= 800) {
    send("render-enable-receipt", {id:"A", source:1, frameEpoch, sourceEpoch,
      first:first+missingFrames, elapsedMs:missingFrames*1000/rate});
  }
  const until = (end, present, silent) => {
    while (offset < end) read(Math.min(128, end-offset), present, silent);
  };
  until(first+missingFrames, false);
  until(first+missingFrames+silentFrames, true, true);
  if (midTurn) {
    until(2048, true);
    read(128, false);
  }
  until(endFrame, true);
  const releaseUs = pressUs + (endFrame - first)*frameUs;
  send("release", {id:"A", atUs:releaseUs, frameMapping:map(endFrame)});
  const exclusiveEnd = endFrame + 128 + Math.ceil(.1*rate/128)*128;
  until(exclusiveEnd, true);
  send("input-barrier", {atUs:releaseUs + 101_000});
  send("eof", {source:1, frameEpoch, processedThrough:offset});
  return {effects, exclusiveEnd};
}

function expectSent(options) {
  const {effects,exclusiveEnd} = capture(options);
  const turn = effects.find(effect => effect.type === "publication");
  assert.ok(turn, JSON.stringify(effects.filter(e => ["draft", "fault", "not-recorded"].includes(e.type))
    .map(({type,reason,first,end}) => ({type,reason,first,end}))));
  const {missingFrames = 384,silentFrames = 0} = options;
  const from = first + missingFrames;
  const expected = Array.from({length:exclusiveEnd-from}, (_,i) => i < silentFrames ? 0 : inputValue(from+i));
  assert.deepEqual(Array.from(turn.pcm), expected);
  assert.equal(turn.enableLatencyFrames ?? 0, missingFrames);
}

function expectDraft(options, reason) {
  const {effects} = capture(options);
  assert.equal(effects.some(e => e.type === "publication"), false);
  const draft = effects.find(e => e.type === "draft");
  assert.ok(draft);
  if (reason) assert.equal(draft.reason, reason);
  assert.ok(draft.pcm.some(value => value < 0));
}

function replayEnable(rate, {beforeEnable, upperMs, presentMs, receiptMs, composer = false, beforeReceipt = false}) {
  const ledger = new TurnLedger();
  const effects = [];
  const send = (type, fields) => effects.push(...ledger.accept({type, ...fields}));
  const frame = ms => Math.round(ms * rate / 1000);
  const low = 128;
  const firstPresent = low + frame(beforeEnable + presentMs);
  const pressHigh = low + frame(beforeEnable + upperMs);
  const end = low + frame(500);
  const timestamp = position => pressUs + (position - low - frame(beforeEnable)) * 1_000_000 / rate;
  const map = (frameLow, frameHigh = frameLow) => ({
    epoch:frameEpoch, sourceEpoch, mappingValid:true, lowerKnown:true,
    frameLow, frameHigh, openingObserved:true,
  });
  send("attach", {source:1, timeKind:"render", atUs:timestamp(0) - 1, tailUs:100_000,
    frameEpoch, sourceEpoch, rate});
  let start = 0;
  const input = position => -1000 - position % 317;
  const until = (limit, present) => {
    while (start < limit) {
      const length = Math.min(128, limit - start);
      const pcm = Int16Array.from({length}, (_,i) => present && !composer ? input(start+i) : 0);
      send("read", {source:1, rate, frameEpoch, sourceEpoch,
        frameBlocks:[{firstFrame:start, rawFirstFrame:start, length, present}], pcm});
      start += length;
    }
  };
  until(low, false);
  send("arm", {id:"A", owner:"owner", session:"session", mode:"manual",
    pressUs, deliveredUs:pressUs, frameMapping:map(low, pressHigh), renderEnabledAtPress:true});
  send("promote", {id:"A"});
  send("policy", {id:"A", granted:true});
  if (receiptMs !== undefined && !beforeReceipt) {
    send("render-enable-receipt", {id:"A", source:1, sourceEpoch, frameEpoch,
      first: firstPresent, elapsedMs: receiptMs});
  }
  until(firstPresent, false);
  until(end, true);
  send(composer ? "draft" : "release", {id:"A", atUs:timestamp(end), frameMapping:map(end)});
  const final = end + 128 + Math.ceil(.1 * rate / 128) * 128;
  until(final, true);
  send("input-barrier", {atUs:timestamp(end) + 101_000});
  send("eof", {source:1, frameEpoch, processedThrough:start});
  return {effects, expected: Array.from({length:final-firstPresent}, (_,i) => input(firstPresent+i))};
}

function expectSilentComposer(rate, late) {
  const {effects} = replayEnable(rate, {beforeEnable:0, upperMs:0, presentMs:late ? 52 : 24,
    composer:true, receiptMs:late ? undefined : 24});
  const notice = effects.find(e => e.type === "not-recorded");
  assert.ok(notice);
  assert.equal(notice.reason, late ? "unproved_capture" : "no_sound");
  assert.equal(effects.some(e => ["publication", "draft"].includes(e.type)), false);
}

function expectEnableProof(caseName, rate, beforeReceipt) {
  const {parameters, reason, clockConflict} = {
    "wide": {parameters:{beforeEnable:56, upperMs:6, presentMs:8, receiptMs:14}},
    "49ms-receipt": {parameters:{beforeEnable:56, upperMs:8, presentMs:45, receiptMs:49}},
    "receipt-before-render-distance": {parameters:{beforeEnable:56, upperMs:8, presentMs:35, receiptMs:16}, clockConflict:true},
    "51ms-after-upper": {parameters:{beforeEnable:56, upperMs:8, presentMs:59.1}, reason:"late_source"},
    "ambiguous": {parameters:{beforeEnable:56, upperMs:8, presentMs:55}, reason:"unproved_capture"},
    "short-with-receipt": {parameters:{beforeEnable:0, upperMs:0, presentMs:24, receiptMs:24}},
    "short-without-receipt": {parameters:{beforeEnable:0, upperMs:0, presentMs:24}, reason:"unproved_capture"},
    "short-with-late-receipt": {parameters:{beforeEnable:0, upperMs:0, presentMs:24, receiptMs:51}, reason:"unproved_capture"},
  }[caseName];
  const {effects, expected} = replayEnable(rate, {...parameters, beforeReceipt});
  const final = effects.find(e => ["publication", "draft", "not-recorded"].includes(e.type));
  assert.ok(final);
  assert.equal(final.type, reason ? "draft" : "publication");
  assert.equal(final.enableLatencyFrames,
    clockConflict ? 0 : Math.max(0, Math.round((parameters.beforeEnable + parameters.presentMs) * rate / 1000)
      - Math.round((parameters.beforeEnable + parameters.upperMs) * rate / 1000)));
  if (reason) assert.equal(final.reason, reason);
  else {
    assert.equal(final.enableLatencyMaxFrames, Math.floor(parameters.receiptMs * rate / 1000));
    assert.deepEqual(Array.from(final.pcm), expected);
  }
}

switch (process.argv[2]) {
  case "49ms": expectSent({missingFrames:784}); break;
  case "51ms": expectDraft({missingFrames:816}, "late_source"); break;
  case "opening-then-silence": expectSent({silentFrames:4800}); break;
  case "late-attach": expectDraft({late:true}); break;
  case "mid-turn": expectDraft({midTurn:true, missingFrames:0}, "producer_drop"); break;
  case "not-enabled-at-press": expectDraft({enabledAtPress:false}, "producer_drop"); break;
  case "present-zero-opening": expectSent({missingFrames:0,silentFrames:4800}); break;
  default: {
    const [caseName, rate, beforeReceipt] = process.argv[2].split(":");
    if (caseName.startsWith("composer-")) expectSilentComposer(Number(rate), caseName === "composer-late");
    else expectEnableProof(caseName, Number(rate), beforeReceipt);
  }
}
