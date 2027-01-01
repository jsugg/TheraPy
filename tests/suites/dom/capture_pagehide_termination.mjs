import assert from "node:assert/strict";
import {test} from "node:test";
import {CaptureRuntime} from "../../../src/therapy/server/static/capture-v62/capture-runtime.js";
import {RecoveryStore} from "../../../src/therapy/server/static/capture-v62/recovery-store.js";

const turn = "original-turn";
const route = () => ({owner: "owner", session: "conversation"});
const pcm = () => new Int16Array(1600).fill(1000);
const nextTask = () => new Promise(setImmediate);

// Let startup compact revocations. Later write requests succeed before
// their transaction completes, so the test controls the durability boundary.
function recoveryDatabase() {
  const tables = new Map();
  const writes = [];
  let writeQueued;
  let opening = true;
  const request = result => {
    const req = {result};
    queueMicrotask(() => req.onsuccess());
    return req;
  };
  return {
    writes,
    finishOpening() { opening = false; },
    waitForWrite: () => writes.length ? Promise.resolve() : new Promise(resolve => { writeQueued = resolve; }),
    close() {},
    transaction(_stores, mode) {
      const changes = new Map();
      const tx = {
        objectStore(name) {
          if (!changes.has(name)) changes.set(name, new Map(tables.get(name)));
          const table = changes.get(name);
          return {
            add: row => table.set(name === "checkpoint-pcm" ? [row.id, row.first] : row.id, row),
            put: row => table.set(row.id, row),
            delete: key => table.delete(key),
            get: key => request(table.get(key)),
            getKey: key => request(table.has(key) ? key : undefined),
            getAll: () => request([...table.values()]),
            getAllKeys: () => request([...table.keys()]),
            index: index => ({
              getKey: id => request([...table.values()].find(row => row.ids.includes(id))?.id),
              getAll: id => request([...table.values()].filter(row => row.id === id)),
              getAllKeys: id => request([...table.keys()].filter(key => index === "turn" && key[0] === id)),
            }),
          };
        },
        abort() { this.onabort(); },
      };
      if (mode === "readonly") setImmediate(() => tx.oncomplete());
      else {
        const commit = () => {
          for (const [name, table] of changes) tables.set(name, table);
          tx.oncomplete();
        };
        if (opening) setImmediate(commit);
        else {
          writes.push(commit);
          writeQueued?.();
          writeQueued = undefined;
        }
      }
      return tx;
    },
  };
}

// A native-marked render graph: an AudioContext and worklet that record their own closes.
function renderFakes(t) {
  const saved = {document: globalThis.document, window: globalThis.window, AudioWorkletNode: globalThis.AudioWorkletNode,
    MediaStream: globalThis.MediaStream, MediaStreamAudioDestinationNode: globalThis.MediaStreamAudioDestinationNode};
  class Port extends EventTarget {
    messages = [];
    postMessage(data) { this.messages.push(data); }
    start() {}
    close() {}
    emit(data) { this.dispatchEvent(new MessageEvent("message", {data})); }
  }
  const clones = [];
  class Track extends EventTarget {
    readyState = "live"; enabled = true;
    clone() { const clone = new Track(); clones.push(clone); return clone; }
    stop() { this.readyState = "ended"; }
    getSettings() { return {}; }
  }
  globalThis.document = new EventTarget();
  globalThis.window = new EventTarget();
  globalThis.MediaStream = class { constructor(tracks) { this.tracks = tracks; } getAudioTracks() { return this.tracks; } };
  globalThis.AudioWorkletNode = class extends EventTarget {
    port = new Port();
    constructor(_context, _name, {processorOptions}) { super(); this.frameEpoch = processorOptions.frameEpoch; }
    connect() {}
    disconnect() {}
  };
  globalThis.MediaStreamAudioDestinationNode = class { stream = new MediaStream([new Track()]); };
  const contexts = [];
  const createContext = () => {
    const context = Object.assign(new EventTarget(), {state: "running", sampleRate: 16000, currentTime: 1, baseLatency: .01,
      closeCalls: 0, audioWorklet: {addModule: async () => {}}, destination: {},
      createMediaStreamSource: () => ({connect() {}, disconnect() {}}),
      close() { this.closeCalls += 1; return Promise.resolve(); }});
    contexts.push(context);
    return context;
  };
  return {contexts, clones, restore: () => Object.assign(globalThis, saved), get stream() { return new MediaStream([new Track()]); }, options: {producer: "native-marked", tailMs: 100,
    createContext, workletSource: async () => "", createProcessor: () => ({readable: {}}),
    timers: {start: (callback, delay) => setTimeout(callback, delay).unref(), clear: id => clearTimeout(id)}}};
}

async function capture(t, mode, render = null) {
  const database = recoveryDatabase();
  const store = new RecoveryStore({open: () => database});
  const effects = [];
  const runtime = new CaptureRuntime({store, legacy: [], route, onEffect: effect => effects.push(effect)});
  t.after(() => { runtime.close(); store.close(); render?.restore(); });
  assert.equal(await runtime.ready, true);
  database.finishOpening();

  const events = [];
  function makeGraph() {
    const worker = new EventTarget();
    worker.postMessage = () => {};
    worker.terminate = () => events.push("terminate");
    const graph = runtime.graph({
      worker, admit: () => true, requestFrame() {},
      createProcessor: () => ({}),
      acquireClock: () => ({promise: Promise.resolve({lowerUs: 0, upperUs: 0}), release() {}}),
      ...render?.options,
    });
    const clone = {stop: () => events.push("stop")};
    graph.attach(render?.stream ?? {getAudioTracks: () => [{readyState: "live", clone: () => clone}]});
    return {graph, effect: effect => worker.dispatchEvent(new MessageEvent("message", {data: {type: "effect", effect}}))};
  }

  const {graph, effect} = makeGraph();
  if (render) await graph.renderReady;
  function arm(id = turn, mode = "hold") {
    graph.input({type: "arm", id, mode: "manual", pressUs: 0, deliveredUs: 0});
    graph.input({type: "promote", id, mode});
  }
  arm(turn, mode);

  return {
    database, store, runtime, graph, get events() { return [...events]; }, effects, effect, makeGraph, arm,
    checkpoint(fields = {}, deliver = effect) {
      const raw = {first: 0, end: 1600, pcm: pcm()};
      deliver({type: "checkpoint", id: turn, ...route(), epoch: "capture-epoch", revision: 1,
        granted: true, releaseUs: null, retryProved: true,
        safe: {first: raw.first, end: raw.end}, raw, rate: 16000, ...fields});
    },
    retainDraft() {
      assert.equal(store.retain({type: "draft", id: turn, ...route(), pcm: pcm(), rate: 16000,
        granted: true, disposition: "unsent-partial"}), true);
    },
    park: () => graph.park(100_000, null, {drain: true}),
    async commit() {
      await database.waitForWrite();
      await nextTask();
      assert.equal(database.writes.length, 1);
      database.writes.shift()();
      await nextTask();
    },
  };
}

test("pagehide terminates a parked hold with a committed resendable checkpoint synchronously", async t => {
  const c = await capture(t);
  c.checkpoint();
  await c.commit();
  assert.deepEqual((await c.store.recoverCheckpoint(turn))?.pcm, pcm());
  c.park();
  assert.deepEqual(c.events, []);
  c.runtime.cutoff({pagehide: true});
  assert.deepEqual(c.events, ["stop", "terminate"]);
  c.runtime.cutoff({pagehide: true});
  assert.deepEqual(c.events, ["stop", "terminate"]);
  await c.commit(); // Recovery on the still-live page promotes the checkpoint to a draft.
  assert.ok(c.store.items().some(({record, durable}) => record.id === turn && durable));

  const resumed = c.makeGraph();
  resumed.graph.input({type: "arm", id: "resumed-turn", mode: "hold", pressUs: 0, deliveredUs: 0});
  c.checkpoint({id: "resumed-turn"}, resumed.effect);
  await c.commit();
  resumed.graph.park(100_000, null, {drain: true});
  assert.deepEqual(c.events, ["stop", "terminate"]);
});

for (const recovery of ["draft", "checkpoint"]) {
  test(`pagehide keeps worker-only PCM while a ${recovery} is uncommitted, then terminates once`, async t => {
    const c = await capture(t);
    if (recovery === "draft") c.retainDraft();
    else c.checkpoint();
    c.park();
    await c.database.waitForWrite();
    await nextTask();
    assert.equal(c.database.writes.length, 1);
    c.runtime.cutoff({pagehide: true});
    assert.deepEqual(c.events, ["stop"]);
    await c.commit();
    assert.deepEqual(c.events, ["stop", "terminate"]);
    await nextTask();
    assert.ok(!c.effects.some(effect => effect.id === turn && effect.type === "not-recorded"));
    c.runtime.cutoff({pagehide: true});
    assert.deepEqual(c.events, ["stop", "terminate"]);
  });
}

test("ordinary hiding preserves the drain even with a committed resendable checkpoint", async t => {
  const c = await capture(t);
  c.checkpoint();
  await c.commit();
  c.park();
  assert.deepEqual(c.events, []);
  c.runtime.cutoff();
  assert.deepEqual(c.events, ["stop"]);
  c.effect({type: "not-recorded", id: turn, reason: "interrupted"});
  assert.deepEqual(c.events, ["stop", "terminate"]);
});

test("pagehide keeps a released turn with committed proof until worker settlement", async t => {
  const c = await capture(t);
  c.checkpoint();
  await c.commit();
  c.graph.input({type: "release", id: turn, atUs: 90_000});
  c.park();
  c.runtime.cutoff({pagehide: true});
  assert.deepEqual(c.events, ["stop"]);
  c.effect({type: "sealed", id: turn});
  assert.deepEqual(c.events, ["stop", "terminate"]);
});

test("pagehide waits for proof for every pending turn and rechecks on settlement", async t => {
  const c = await capture(t);
  c.checkpoint();
  await c.commit();
  c.arm("second-turn");
  c.park();
  c.runtime.cutoff({pagehide: true});
  assert.deepEqual(c.events, ["stop"]);
  c.effect({type: "not-recorded", id: "second-turn", reason: "interrupted"});
  assert.deepEqual(c.events, ["stop", "terminate"]);
});

test("a checkpoint with silent safe PCM does not qualify as resendable", async t => {
  const c = await capture(t);
  c.checkpoint({safe: {first: 0, end: 800},
    raw: {first: 0, end: 1600, pcm: pcm().fill(0, 0, 800)}});
  await c.commit();
  assert.equal((await c.store.recoverCheckpoint(turn))?.pcm, undefined);
  c.park();
  c.runtime.cutoff({pagehide: true});
  assert.deepEqual(c.events, ["stop"]);
});

test("pagehide preserves a tap recording even when its checkpoint can be resent", async t => {
  const c = await capture(t, "tap");
  c.checkpoint();
  await c.commit();
  c.park();
  c.runtime.cutoff({pagehide: true});
  assert.deepEqual(c.events, ["stop"]);
});

test("a later checkpoint that removes retry proof supersedes the earlier proof", async t => {
  const c = await capture(t);
  c.checkpoint();
  await c.commit();
  c.checkpoint({revision: 2, retryProved: false, safe: null,
    raw: {first: 1600, end: 3200, pcm: pcm()}});
  await c.commit();
  assert.equal((await c.store.recoverCheckpoint(turn))?.pcm, undefined);
  c.park();
  c.runtime.cutoff({pagehide: true});
  assert.deepEqual(c.events, ["stop"]);
});

test("a growing 48 kHz checkpoint can keep its earlier sound", async t => {
  const c = await capture(t);
  c.checkpoint({rate: 48000});
  await c.commit();
  c.checkpoint({revision: 2, rate: 48000, safe: {first: 0, end: 3200},
    raw: {first: 1600, end: 3200, pcm: new Int16Array(1600)}});
  await c.commit();
  c.park();
  c.runtime.cutoff({pagehide: true});
  assert.deepEqual(c.events, ["stop", "terminate"]);
});

test("pagehide closes a parked render graph's AudioContext synchronously and only once", async t => {
  const render = renderFakes(t);
  const c = await capture(t, "hold", render);
  c.checkpoint();
  await c.commit();
  c.park();
  assert.equal(render.contexts[0].closeCalls, 0);
  c.runtime.cutoff({pagehide: true});
  assert.ok(c.events.includes("terminate"));
  const port = c.graph.renderNode.port;
  assert.ok(port.messages.some(message => message.close === true));
  assert.equal(render.contexts[0].closeCalls, 1, "navigation cannot wait for the worklet's render-graph-closed reply");
  c.runtime.cutoff({pagehide: true});
  port.emit({type: "render-graph-closed", frameEpoch: c.graph.renderNode.frameEpoch});
  await nextTask();
  assert.equal(render.contexts[0].closeCalls, 1);
});

test("a close that is not a pagehide still waits for the worklet's render-graph-closed reply", async t => {
  const render = renderFakes(t);
  const c = await capture(t, "hold", render);
  c.checkpoint();
  await c.commit();
  c.park();
  c.runtime.cutoff();
  c.effect({type: "not-recorded", id: turn, reason: "interrupted"});
  assert.ok(c.events.includes("terminate"));
  const port = c.graph.renderNode.port;
  assert.ok(port.messages.some(message => message.close === true));
  assert.equal(render.contexts[0].closeCalls, 0);
  port.emit({type: "render-graph-closed", frameEpoch: c.graph.renderNode.frameEpoch});
  assert.equal(render.contexts[0].closeCalls, 1);
});

test("a render graph closed earlier in the same pagehide closes its AudioContext when pagehide reaches it", async t => {
  const render = renderFakes(t);
  const c = await capture(t, "hold", render);
  let standby;
  // The app's own pagehide handler is registered before any graph and parks every graph first.
  window.addEventListener("pagehide", () => { standby.graph.park(); c.runtime.cutoff({pagehide: true}); });
  standby = c.makeGraph();
  await standby.graph.renderReady;
  const [, context] = render.contexts;
  window.dispatchEvent(new Event("pagehide"));
  assert.equal(context.closeCalls, 1);
  standby.graph.renderNode.port.emit({type: "render-graph-closed", frameEpoch: standby.graph.renderNode.frameEpoch});
  window.dispatchEvent(new Event("pagehide"));
  assert.equal(context.closeCalls, 1);
});

function pageHidden(t, hidden) {
  const saved = globalThis.document;
  globalThis.document = Object.assign(saved ?? {}, {hidden});
  t.after(() => { globalThis.document = saved; });
}

for (const producer of ["track", "render"]) {
  const setup = async t => {
    const render = producer === "render" ? renderFakes(t) : null;
    const c = await capture(t, "hold", render);
    const clone = render?.clones.at(-1);
    return {c, stopped: () => clone ? clone.readyState === "ended" : c.events.includes("stop")};
  };

  test(`a conversation switch on a visible page leaves a parked ${producer} graph's released turn to finish`, async t => {
    const {c, stopped} = await setup(t);
    c.graph.input({type: "release", id: turn, atUs: 90_000});
    c.park();
    pageHidden(t, false);
    c.runtime.cutoffParked();
    assert.equal(stopped(), false, "the switch cut the released turn's tail");
    assert.ok(!c.events.includes("terminate"));
    c.effect({type: "sealed", id: turn});
    assert.equal(stopped(), true);
    assert.ok(c.events.includes("terminate"));
  });

  test(`a conversation switch on a hidden page still cuts a parked ${producer} graph's released turn`, async t => {
    const {c, stopped} = await setup(t);
    c.graph.input({type: "release", id: turn, atUs: 90_000});
    c.park();
    pageHidden(t, true);
    assert.equal(stopped(), false);
    c.runtime.cutoffParked();
    assert.equal(stopped(), true);
  });

  test(`a conversation switch cuts a parked ${producer} graph that holds no released turn`, async t => {
    const {c, stopped} = await setup(t);
    c.park();
    pageHidden(t, false);
    assert.equal(stopped(), false);
    c.runtime.cutoffParked();
    assert.equal(stopped(), true);
  });
}
