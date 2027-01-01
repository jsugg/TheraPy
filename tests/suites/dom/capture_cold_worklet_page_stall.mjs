import assert from "node:assert/strict";
import {test} from "node:test";
import {CaptureGraph} from "../../../src/therapy/server/static/capture-v62/capture-graph.js";
import {createCaptureCore} from "../../../src/therapy/server/static/capture-v62/capture-core.js";
import {OrderedDispatch} from "../../../src/therapy/server/static/capture-v62/ordered-dispatch.js";

const rate = 16000;
const quantum = 128;
const tailMs = 100;
const stallMs = 120;
const firstFrame = 16000;
const quantaInStall = stallMs * rate / (1000 * quantum);
const nextTask = () => new Promise(setImmediate);
let Processor;

class Port extends EventTarget {
  emit(data) { this.dispatchEvent(new MessageEvent("message", {data})); }
  start() {}
  close() {}
  terminate() {}
}

class Track extends EventTarget {
  readyState = "live";
  enabled = true;
  clone() { return new Track(); }
  stop() { this.readyState = "ended"; }
}

async function take(t, {lateSource = false, pauseAt, clockStep = 0} = {}) {
  const keys = ["document", "window", "MediaStream", "AudioWorkletNode",
    "AudioWorkletProcessor", "registerProcessor", "currentFrame"];
  const saved = Object.fromEntries(keys.map(key => [key, Object.getOwnPropertyDescriptor(globalThis, key)]));
  t.after(() => {
    for (const [key, descriptor] of Object.entries(saved)) {
      if (descriptor) Object.defineProperty(globalThis, key, descriptor);
      else delete globalThis[key];
    }
  });

  let elapsed = 100;
  let frame = firstFrame;
  const pageMessages = [];
  const workletCommands = [];
  const workerCommands = [];
  const pageFrames = [];
  globalThis.document = new EventTarget();
  globalThis.window = new EventTarget();
  globalThis.MediaStream = class {
    constructor(tracks) { this.tracks = tracks; }
    getAudioTracks() { return this.tracks; }
  };
  globalThis.AudioWorkletProcessor = class { port = {}; };
  globalThis.registerProcessor = (_name, constructor) => { Processor = constructor; };
  await import("../../../src/therapy/server/static/capture-v62/render-worklet.js");
  globalThis.AudioWorkletNode = class extends EventTarget {
    port = new Port();
    constructor(_context, _name, options) {
      super();
      this.processor = new Processor(options);
      this.processor.port.postMessage = data => pageMessages.push(() => this.port.emit(data));
      this.port.postMessage = data => workletCommands.push(data);
    }
    connect() {}
    disconnect() {}
  };
  t.mock.method(performance, "now", () => elapsed);
  let phase, paused = false, wallShift = 0;
  t.mock.method(Date, "now", () => {
    const wall = 1_000_000 + elapsed + wallShift;
    if (pauseAt && phase === pauseAt && !paused) {
      paused = true;
      elapsed += 6;
    }
    return wall;
  });
  const nowUs = () => (performance.timeOrigin + elapsed) * 1000;

  const wire = [], effects = [];
  const route = {owner: "owner", session: "conversation"};
  const id = "cold-hold";
  const dispatch = new OrderedDispatch();
  dispatch.join({v62: [], legacy: []});
  dispatch.reserve({id, ...route, live: false});
  dispatch.setPeer({...route, lease: 1, channel: {readyState: "open", send: value => wire.push(JSON.parse(value))}});

  const worker = new Port();
  const core = createCaptureCore({host: "worker", post: data => pageMessages.push(() => worker.emit(data))});
  worker.postMessage = data => workerCommands.push(data);
  const context = Object.assign(new EventTarget(), {
    state: "running", sampleRate: rate,
    audioWorklet: {addModule: async () => {}},
    createMediaStreamSource: () => ({connect() {}, disconnect() {}}),
    close: async () => {},
  });
  Object.defineProperty(context, "currentTime", {get: () => frame / rate});
  let live = false;
  const graph = new CaptureGraph({producer: "render", tailMs, worker,
    createContext: () => context, workletSource: async () => "",
    coldMicrophone: {shouldWait: () => !live, start: async () => true, end() {}},
    requestFrame: callback => pageFrames.push(callback),
    route: () => route, admit: () => true,
    publish: effect => dispatch.publish({...effect, digest: "test-pcm"}),
    onEffect: effect => {
      effects.push(effect);
      if (effect.type === "render-first-pcm") live = true;
    },
    timers: {start: () => 0, clear() {}},
  });
  await graph.renderReady;

  const servicePage = async () => {
    // Worker PCM transfer and the page/worklet messages use independent queues.
    for (let turn = 0; turn < 4; turn += 1) {
      await nextTask();
      for (const deliver of pageMessages.splice(0)) deliver();
      for (const command of workerCommands.splice(0)) core.receive(command);
      for (const callback of pageFrames.splice(0)) callback(elapsed);
    }
  };
  const node = graph.renderNode;
  const pumpWorklet = () => {
    for (const data of workletCommands.splice(0)) node.processor.port.onmessage({data});
  };
  const voicedPcm = Int16Array.from({length: 8192}, (_, index) => -4000 - index);
  const render = ({voiced = true} = {}) => {
    globalThis.currentFrame = frame;
    const offset = frame - firstFrame;
    const pcm = voicedPcm.subarray(offset, offset + quantum);
    node.processor.process(voiced ? [[Float32Array.from(pcm, sample => sample / 32768)]] : [[]]);
    frame += quantum;
    elapsed += quantum * 1000 / rate;
  };

  try {
    graph.input({type: "arm", id, mode: "manual", pressUs: nowUs(), deliveredUs: nowUs()});
    graph.input({type: "promote", id, mode: "hold"});
    elapsed += 4;
    phase = "attach";
    graph.attach(new MediaStream([new Track()]), {microphoneDeliveredUs: nowUs()});
    for (const command of workerCommands.splice(0)) core.receive(command);
    phase = "render";
    if (!lateSource) pumpWorklet();
    const attachedAt = elapsed;
    for (let i = 0; i < quantaInStall; i += 1) render({voiced: !lateSource});
    assert.equal(elapsed - attachedAt, stallMs);
    assert.equal(graph.waitingForMicrophone, true);
    if (lateSource) pumpWorklet();

    phase = "receipt";
    wallShift = clockStep;
    await servicePage();
    if (pauseAt) assert.ok(paused);
    for (let i = 0; i < 20; i += 1) {
      pumpWorklet();
      render();
      await servicePage();
    }
    assert.equal(graph.waitingForMicrophone, false, JSON.stringify(effects.filter(effect => effect.type !== "level")));
    const releaseOffset = frame - firstFrame;
    graph.input({type: "release", id, atUs: nowUs()});
    for (let i = 0; i < 22; i += 1) {
      pumpWorklet();
      render();
      await servicePage();
    }
    const end = releaseOffset + quantum + Math.ceil(tailMs * rate / (1000 * quantum)) * quantum;
    const samples = wire.filter(message => message.phase === "chunk").flatMap(message => {
      const bytes = Buffer.from(message.pcm, "base64");
      return Array.from({length: bytes.length / 2}, (_, index) => bytes.readInt16LE(index * 2));
    });
    const terminal = effects.find(effect => ["draft", "publication", "not-recorded"].includes(effect.type));
    return {samples, terminal, wire, expected: Array.from(voicedPcm.subarray(0, end))};
  } finally {
    graph.detach();
    graph.close();
    pumpWorklet();
    await servicePage();
  }
}

test("a 120 ms page stall at attachment sends every buffered sample of the cold hold", async t => {
  const {samples, terminal, wire, expected} = await take(t);
  assert.ok(expected.slice(0, quantum).every(sample => sample !== 0));
  assert.equal(samples.length, expected.length,
    `sent ${samples.length} samples, ended as ${terminal?.type}:${terminal?.reason}`);
  assert.deepEqual(samples, expected);
  assert.deepEqual(wire.map(message => message.phase), ["begin", "chunk", "chunk", "end"]);
});

test("a cold hold whose worklet actually starts 120 ms late is kept as late_source", async t => {
  const {samples, terminal} = await take(t, {lateSource: true});
  assert.deepEqual(samples, []);
  assert.equal(terminal?.type, "draft");
  assert.equal(terminal.reason, "late_source");
});

for (const pauseAt of ["attach", "receipt"]) {
  test(`a scheduling pause during the ${pauseAt} clock read keeps the complete cold hold`, async t => {
    const {samples, terminal, expected} = await take(t, {pauseAt});
    assert.equal(terminal?.type, "publication", terminal?.reason);
    assert.deepEqual(samples, expected);
  });
}

test("a wall clock step during the stall invalidates the opening proof", async t => {
  const {samples, terminal} = await take(t, {clockStep: 6});
  assert.deepEqual(samples, []);
  assert.equal(terminal?.type, "draft");
  assert.equal(terminal.reason, "late_source");
});
