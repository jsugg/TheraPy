import assert from "node:assert/strict";
import {test} from "node:test";
import {CaptureRuntime} from "../../../src/therapy/server/static/capture-v62/capture-runtime.js";
import {RecoveryStore} from "../../../src/therapy/server/static/capture-v62/recovery-store.js";

const nextTask = () => new Promise(setImmediate);

// Transactions touching the same stores run in creation order, even across connections.
function recoveryDatabase(failTail) {
  const tables = new Map();
  let previous = Promise.resolve();
  const revisions = [];
  return {
    revisions,
    open: () => ({
      name: "pagehide-tail",
      close() {},
      transaction(stores, mode) {
        const changes = new Map();
        const ready = previous.then(() => {
          for (const name of stores) changes.set(name, new Map(tables.get(name)));
        });
        let aborted = false;
        const tx = {
          abort() { aborted = true; },
          objectStore(name) {
            const table = () => changes.get(name);
            const request = read => {
              const req = {};
              ready.then(() => {
                req.result = read();
                req.onsuccess();
              });
              return req;
            };
            return {
              add: row => table().set(name === "checkpoint-pcm" ? [row.id, row.first] : row.id, row),
              put(row) {
                if (name === "checkpoints") {
                  revisions.push(row.revision);
                  if (failTail && row.revision === 2) throw new Error("checkpoint write failed");
                }
                table().set(row.id, row);
              },
              delete: key => table().delete(key),
              get: key => request(() => table().get(key)),
              getKey: key => request(() => table().has(key) ? key : undefined),
              getAll: () => request(() => [...table().values()]),
              getAllKeys: () => request(() => [...table().keys()]),
              index: () => ({
                getKey: id => request(() => [...table().values()].find(row => row.ids.includes(id))?.id),
                getAll: id => request(() => [...table().values()].filter(row => row.id === id)),
                getAllKeys: id => request(() => [...table().keys()].filter(key => key[0] === id)),
              }),
            };
          },
        };
        previous = ready.then(nextTask).then(() => {
          if (aborted) {
            tx.onabort();
          } else {
            if (mode === "readwrite") {
              for (const [name, table] of changes) tables.set(name, table);
            }
            tx.oncomplete();
          }
        });
        return tx;
      },
    }),
  };
}

const id = "held-turn";
const route = () => ({owner: "owner", session: "conversation"});

async function checkResend(t, {nextTaskCutoff = false, failTail = false} = {}) {
  const database = recoveryDatabase(failTail);
  const store = new RecoveryStore({open: database.open});
  const runtime = new CaptureRuntime({store, legacy: [], route, onEffect() {}});
  t.after(() => { runtime.close(); store.close(); });
  assert.equal(await runtime.ready, true);

  const worker = new EventTarget();
  const events = [];
  worker.terminate = () => events.push("terminate");
  let acknowledge;
  worker.postMessage = message => {
    if (message.type === "checkpoint-ack") acknowledge(message);
  };
  const graph = runtime.graph({worker, admit: () => true, requestFrame() {},
    createProcessor: () => ({}),
    acquireClock: () => ({promise: Promise.resolve({lowerUs: 0, upperUs: 0}), release() {}})});
  const clone = {stop: () => events.push("stop")};
  graph.attach({getAudioTracks: () => [{readyState: "live", clone: () => clone}]});
  graph.input({type: "arm", id, mode: "manual", pressUs: 0, deliveredUs: 0});
  graph.input({type: "promote", id, mode: "hold"});

  function checkpoint(revision, first, value) {
    const pcm = new Int16Array(1600).fill(value);
    const end = first + pcm.length;
    worker.dispatchEvent(new MessageEvent("message", {data: {type: "effect", effect: {
      type: "checkpoint", id, ...route(), epoch: "held-epoch", revision, granted: true,
      retryProved: true, releaseUs: null, rate: 16000, safe: {first: 0, end}, raw: {first, end, pcm},
    }}}));
  }

  const firstAck = new Promise(resolve => { acknowledge = resolve; });
  checkpoint(1, 0, 1000);
  assert.equal((await firstAck).committed, true);
  graph.park(100_000, null, {drain: true});
  checkpoint(2, 1600, 2000);
  if (nextTaskCutoff) await nextTask();
  else assert.deepEqual(database.revisions, [1], "revision 2 is outstanding at cutoff");
  runtime.cutoff({pagehide: true});
  assert.deepEqual(events, ["stop", "terminate"]);

  const promoted = () => store.items().some(({record, durable}) => record.id === id && durable);
  for (let i = 0; i < 30 && !promoted(); i++) await nextTask();
  assert.ok(promoted(), "abandoned recovery durably promotes a draft");
  assert.deepEqual(database.revisions, [1, 2]);
  runtime.close();
  store.close();

  const reopened = new RecoveryStore({open: database.open});
  t.after(() => reopened.close());
  assert.equal(await reopened.ready, true);
  const retry = await reopened.prepareRetry(id, route().session);
  assert.ok(retry, "the recovered hold offers explicit resend");
  assert.equal(retry.pcm.length, failTail ? 1600 : 3200, "explicit resend includes all committed samples");
  assert.deepEqual(retry.pcm.subarray(0, 1600), new Int16Array(1600).fill(1000));
  if (!failTail) assert.deepEqual(retry.pcm.subarray(1600), new Int16Array(1600).fill(2000));
}

test("same-task pagehide resends both checkpoint revisions", t => checkResend(t));
test("same-task pagehide resends revision 1 when revision 2 fails", t => checkResend(t, {failTail: true}));
test("next-task pagehide resends both checkpoint revisions", t => checkResend(t, {nextTaskCutoff: true}));
