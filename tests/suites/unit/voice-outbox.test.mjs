import assert from "node:assert/strict";
import {setImmediate as tick} from "node:timers/promises";
import test from "node:test";

import {RecoveryStore} from "../../../src/therapy/server/static/capture-v62/recovery-store.js";
import {VoiceOutbox} from "../../../src/therapy/server/static/capture-v62/voice-outbox.js";

const pcm = new Int16Array([200, 0, -200]);
const onset = {client_session_epoch_id: "epoch-a", onset_mono_ms: 125};
const draft = ({id = "turn-a", accountId = "acct_a", persona = "nico"} = {}) => ({
  id, owner: "page-a", session: "conversation-a", accountId, persona, onset,
  type: "draft", disposition: "unsent-complete", rate: 16_000, pcm,
});

test("a kept Nico recording retries with its original persona and onset after the picker switches to Luna", async () => {
  const store = new RecoveryStore({open: async () => { throw new Error("offline"); }});
  await store.ready;
  let picked = "nico";
  const uploads = [];
  const first = Promise.withResolvers();
  const second = Promise.withResolvers();
  const outbox = new VoiceOutbox({
    store, accountId: () => "acct_a",
    route: () => ({owner: "page-a", session: "conversation-a", persona: picked}),
    post: async ({persona, accountId, pcm, onset}) => {
      uploads.push({persona, accountId, onset, samples: [...pcm]});
      (uploads.length === 1 ? first : second).resolve();
      return uploads.length === 1 ? "retry" : "accepted";
    },
  });
  try {
    store.retain(draft({persona: picked}));
    await first.promise;
    await tick();
    picked = "luna";
    outbox.retryNow();
    await second.promise;
    await tick();
    const recorded = {persona: "nico", accountId: "acct_a", onset, samples: [...pcm]};
    assert.deepEqual(uploads, [recorded, recorded]);
  } finally {
    outbox.close();
    store.close();
  }
});

test("only the recording's account can deliver a kept recording or publication", async () => {
  const recordA = {...draft(), effect: draft()};
  const legacy = {...recordA, id: "legacy", accountId: undefined};
  const publication = {...recordA, id: "published-a", settle: async () => {}};
  const uploaded = [];
  const discarded = [];
  let active;
  const start = () => new VoiceOutbox({
    accountId: () => active,
    store: {
      storageState: "durable",
      subscribe: () => () => {},
      items: () => [recordA, legacy].map(record => ({record, durable: true})),
      prepareDelivery: async (id) => ({...(id === recordA.id ? recordA : legacy), turnId: id}),
      discard: id => discarded.push(id),
    },
    publications: async () => [publication],
    post: async ({id, persona, accountId}) => {
      uploaded.push({id, persona, accountId});
      return "accepted";
    },
  });
  const next = start();
  try {
    await tick();
    assert.deepEqual(uploaded, [], "while the active account is unknown");
    active = "acct_b";
    next.retryNow();
    await tick();
    assert.deepEqual(uploaded, [], "while B is signed in");
    assert.deepEqual(discarded, []);
  } finally {
    next.close();
  }

  active = "acct_a";
  const owner = start();
  try {
    await tick();
    assert.deepEqual(uploaded.sort((a, b) => a.id.localeCompare(b.id)), [
      {id: "published-a", persona: "nico", accountId: "acct_a"},
      {id: "turn-a", persona: "nico", accountId: "acct_a"},
    ]);
    assert.deepEqual(discarded, ["turn-a"]);
  } finally {
    owner.close();
  }
});

test("suspending the outbox aborts an in-flight upload and keeps its publication", async () => {
  let signal;
  let finish;
  let settled = 0;
  let active = "acct_a";
  const outbox = new VoiceOutbox({
    accountId: () => active,
    store: {items: () => [], subscribe: () => () => {}},
    publications: async () => [{...draft(), settle: async () => { settled += 1; }}],
    post: (intent) => new Promise(resolve => { signal = intent.signal; finish = resolve; }),
  });
  try {
    await tick();
    active = undefined;
    outbox.pause();
    assert.equal(signal.aborted, true);
    finish("accepted");
    await tick();
    assert.equal(settled, 0);
  } finally {
    outbox.close();
  }
});

function kept(post, messages) {
  const listeners = new Set();
  const records = messages.map(({id, session = "conversation-a", createdAt}) => ({
    record: {...draft({id}), session, createdAt, ids: [id], effect: draft({id})}, durable: true,
  }));
  const store = {
    storageState: "durable",
    subscribe: listener => { listeners.add(listener); return () => listeners.delete(listener); },
    items: () => records,
    prepareDelivery: async (id, session) => ({...draft({id}), session, turnId: id}),
    discard: id => {
      records.splice(records.findIndex(({record}) => record.id === id), 1);
      for (const listener of listeners) listener();
    },
  };
  return new VoiceOutbox({store, route: () => ({}), accountId: () => "acct_a", post});
}

test("two messages kept through an outage arrive in the order they were spoken", async () => {
  // Uploaded together, the shorter second one overtook the first and was answered before it.
  let away = true;
  const arrived = [];
  let uploading = 0;
  const outbox = kept(async ({id}) => {
    if (away) return "retry";
    assert.equal(++uploading, 1, "two messages of one conversation were on their way at once");
    for (let turn = 0; turn < (id === "first" ? 5 : 1); turn++) await tick();
    uploading--;
    arrived.push(id);
    return "accepted";
  }, [{id: "second", createdAt: 2}, {id: "first", createdAt: 1}]);
  try {
    await tick();
    away = false;
    outbox.retryNow();
    for (let turn = 0; turn < 20; turn++) await tick();
    assert.deepEqual(arrived, ["first", "second"]);
  } finally {
    outbox.close();
  }
});

test("a message the server will not have now holds up neither the next one nor another conversation", async () => {
  const arrived = [];
  const outbox = kept(async ({id}) => {
    if (id === "refused") return "refused";
    if (id === "unreached") return "retry";
    arrived.push(id);
    return "accepted";
  }, [
    {id: "refused", createdAt: 1}, {id: "after", createdAt: 2},
    {id: "unreached", session: "conversation-b", createdAt: 1}, {id: "behind", session: "conversation-b", createdAt: 2},
    {id: "elsewhere", session: "conversation-c", createdAt: 3},
  ]);
  try {
    for (let turn = 0; turn < 10; turn++) await tick();
    assert.deepEqual(arrived.sort(), ["after", "elsewhere"]);
  } finally {
    outbox.close();
  }
});
