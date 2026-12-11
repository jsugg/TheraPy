import assert from "node:assert/strict";
import {setImmediate as tick} from "node:timers/promises";
import test from "node:test";

import {RecoveryStore} from "../../../src/therapy/server/static/capture-v62/recovery-store.js";
import {VoiceOutbox} from "../../../src/therapy/server/static/capture-v62/voice-outbox.js";

const pcm = new Int16Array([200, 0, -200]);
const onset = {client_session_epoch_id: "epoch-a", onset_mono_ms: 125};
const draft = ({id = "turn-a", accountId = "acct_a", persona = "alder"} = {}) => ({
  id, owner: "page-a", session: "conversation-a", accountId, persona, onset,
  type: "draft", disposition: "unsent-complete", rate: 16_000, pcm,
});

test("a kept Alder recording retries with its original persona and onset after the picker switches to Luna", async () => {
  const store = new RecoveryStore({open: async () => { throw new Error("offline"); }});
  await store.ready;
  let picked = "alder";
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
    const recorded = {persona: "alder", accountId: "acct_a", onset, samples: [...pcm]};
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
      {id: "published-a", persona: "alder", accountId: "acct_a"},
      {id: "turn-a", persona: "alder", accountId: "acct_a"},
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
