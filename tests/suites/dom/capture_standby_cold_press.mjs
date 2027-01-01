import assert from "node:assert/strict";
import {readFileSync} from "node:fs";
import {test} from "node:test";
import vm from "node:vm";

const source = readFileSync(
  new URL("../../../src/therapy/server/static/capture-v62/app.js", import.meta.url),
  "utf8",
);
const blocks = [
  source.match(/^const coldLedgerMicrophone = \{[^]*?^\};/m),
  source.match(/^function mountGraphDockOnceNothingIsHeld\([^]*?^\}/m),
  source.match(/^function abandonHeldPress\([^]*?^\}/m),
  source.match(/^function endHeldPress\([^]*?^\}/m),
  source.match(/^function captureIsQuiet\([^]*?^\}/m),
  source.match(/^function captureEngineStopped\([^]*?^\}/m),
  source.match(/^function replaceStoppedCaptureEngine\([^]*?^\}/m),
  source.match(/^function prepareStandbyWhenQuiet\([^]*?^\}/m),
  source.match(/^function prepareStandbyCaptureGraph\([^]*?^\}/m),
];
for (const [idx, match] of blocks.entries()) assert.ok(match, `block ${idx}`);
const code = blocks.map(m => m[0]).join("\n") + "\nglobalThis.coldLedgerMicrophone = coldLedgerMicrophone;";

function fixture(state) {
  const tasks = [], graphs = [];
  const env = {
    nativeRows: new Map(), bufferedTurnMode: null, captureActive: false,
    captureRequested: false, failedVoiceGesturePending: false,
    captureStreamMode: "idle", pushToTalk: true, captureArmRequested: false,
    captureActiveGraphRecoveryPending: false, captureGraph: {ledger: {waitingForMicrophone: false}},
    pendingLedgerPress: null, standbyPreparationPending: false, captureGraphGeneration: 1,
    captureStandbyGraph: null, captureGraphPromise: null, captureUnavailable: false,
    captureWorkletPinned: false, micTrack: null, captureRefusedTrack: null,
    externalNativeId: null, rebuildDock: null, audioTurnCaptureFailedBubble: null,
    voiceCaptureWasLive: false,
    window: {Companion: {setMicrophoneNotice() {}}},
    Turn: {captureFailed() {}, reserveCaptureFailure() {}},
    hangUpInProgress: () => false,
    reconcileMicInputPolicy: () => Promise.resolve(),
    startVoiceInput: () => Promise.resolve(),
    showAudioTurnCaptureFailedNotice() {},
    ledgerCapture: () => false,
    mountNativeDock() {},
    setTimeout: callback => tasks.push(callback),
    console,
    createCaptureGraph: async () => {
      const graph = {kind: "worklet"};
      graphs.push(graph);
      return graph;
    },
    noteCaptureGraphRecovered() {},
    ...state,
  };
  vm.runInNewContext(code, env);
  return {
    env,
    graphs,
    flush: async () => {
      for (const task of tasks.splice(0)) task();
      await Promise.resolve();
    },
  };
}

for (const [name, state, endCallback] of [
  [
    "cold microphone cancel",
    {captureGraph: {ledger: {waitingForMicrophone: true}}},
    env => {
      env.captureGraph.ledger.waitingForMicrophone = false;
      env.coldLedgerMicrophone.end("discarded", "cold-1", false);
    },
  ],
  [
    "cold microphone release",
    {captureGraph: {ledger: {waitingForMicrophone: true}}},
    env => {
      env.captureGraph.ledger.waitingForMicrophone = false;
      env.coldLedgerMicrophone.end("not-recorded", "cold-2", true);
    },
  ],
  [
    "cold microphone interrupt",
    {captureGraph: {ledger: {waitingForMicrophone: true}}},
    env => {
      env.captureGraph.ledger.waitingForMicrophone = false;
      env.coldLedgerMicrophone.end("not-recorded", "cold-3", false, "interrupt");
    },
  ],
  [
    "pending rebuild press cancel",
    {captureGraph: null, pendingLedgerPress: {pressUs: 1000, mode: "hold", end: null, dockId: "d1"}},
    env => {
      env.endHeldPress(true);
    },
  ],
  [
    "pending rebuild press release",
    {captureGraph: null, pendingLedgerPress: {pressUs: 1000, mode: "hold", end: null, dockId: "d2"}},
    env => {
      env.endHeldPress(false);
    },
  ],
  [
    "pending rebuild arm cleared before promote",
    {captureGraph: null, pendingLedgerPress: {pressUs: 1000, mode: null, end: null, dockId: "d3"}},
    env => {
      env.pendingLedgerPress = null;
      env.mountGraphDockOnceNothingIsHeld();
    },
  ],
]) {
  test(`${name} is not quiet`, () => {
    const {env} = fixture(state);
    assert.equal(env.captureIsQuiet(false), false);
  });
  test(`${name} defers standby and resumes automatically on lifecycle end`, async () => {
    const {env, graphs, flush} = fixture(structuredClone(state));
    env.prepareStandbyWhenQuiet();
    await flush();
    assert.equal(graphs.length, 0, "standby opened another capture graph during the hold");
    assert.equal(env.standbyPreparationPending, true);
    endCallback(env);
    await flush();
    assert.equal(graphs.length, 1, "standby must resume automatically once lifecycle ends");
    assert.equal(env.standbyPreparationPending, false);
    assert.equal(env.captureStandbyGraph, graphs[0]);
  });
}

test("idle push-to-talk still prepares a standby graph", async () => {
  const {env, graphs, flush} = fixture({});
  assert.equal(env.captureIsQuiet(false), true);
  env.prepareStandbyWhenQuiet();
  await flush();
  assert.equal(graphs.length, 1);
});
