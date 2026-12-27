import assert from "node:assert/strict";
import {readFileSync} from "node:fs";
import test from "node:test";
import {setImmediate as tick} from "node:timers/promises";
import {runInNewContext} from "node:vm";

import {OrderedDispatch} from "../../../src/therapy/server/static/capture-v62/ordered-dispatch.js";
import {VoiceOutbox} from "../../../src/therapy/server/static/capture-v62/voice-outbox.js";

const app = readFileSync(new URL("../../../src/therapy/server/static/capture-v62/app.js", import.meta.url), "utf8");
const uploadFunctions = app.match(/^(?:async )?function (?:postKeptRecording|postReleasedTurn|uploadVoiceTurn)\([\s\S]*?^\}/gm);
const route = {owner: "page", session: "session"};

function appUploads(requests) {
  // Run the shipped upload functions with just the page and network dependencies they use.
  return runInNewContext(`${uploadFunctions.join("\n")}\n({postKeptRecording, postReleasedTurn});`, {
    navigator: {onLine: true},
    voiceAccountId: () => null,
    URLSearchParams,
    inFlightVoiceUploads: new Set(),
    fetch: async (url, {method}) => {
      requests.push({url: new URL(url, "https://therapy.test"), method});
      return {ok: true};
    },
  });
}

function peer(lease) {
  const sent = [];
  return {lease, ...route, sent, channel: {readyState: "open", send: text => sent.push(JSON.parse(text))}};
}

function intent(captureMode) {
  return {id: "turn", ...route, digest: "sealed", rate: 16000, pcm: new Int16Array([1, 2, 3]),
    ...(captureMode === undefined ? {} : {captureMode})};
}

for (const [label, reservedMode, intentMode, expected] of [
  ["hands-free", "hands_free", "manual", "hands_free"],
  ["manual", undefined, "manual", "manual"],
  ["legacy", undefined, undefined, undefined],
  ["invalid mode", undefined, "other", undefined],
]) {
  test(`${label} live release sends the expected capture_mode on its voice POST`, () => {
    const requests = [];
    const callbacks = [];
    const {postReleasedTurn} = appUploads(requests);
    const dispatch = new OrderedDispatch({post: turn => {
      callbacks.push(turn);
      return postReleasedTurn(turn);
    }});
    dispatch.join({v62: [], legacy: []});
    dispatch.setPeer(peer("live"));
    dispatch.allowPosts("live");
    assert.equal(dispatch.reserve({id: "turn", ...route, captureMode: reservedMode}), true);
    dispatch.released("turn");
    assert.equal(dispatch.publish(intent(intentMode)), true);

    assert.equal(callbacks.length, 1);
    assert.equal(requests.length, 1);
    const [{url, method}] = requests;
    assert.equal(method, "POST");
    assert.equal(url.pathname, "/api/sessions/session/voice-turns/turn");
    assert.equal(url.searchParams.get("existing"), "1");
    assert.equal(callbacks[0].captureMode, expected);
    assert.equal(Object.hasOwn(callbacks[0], "captureMode"), expected !== undefined);
    assert.equal(url.searchParams.get("capture_mode"), expected ?? null);
  });
}

for (const captureMode of ["hands_free", "manual", undefined]) {
  const label = captureMode ?? "legacy";
  test(`${label} restored intent keeps its capture mode on channel replay after reconnect`, () => {
    const dispatch = new OrderedDispatch();
    const first = peer("first");
    dispatch.setPeer(first);
    assert.equal(dispatch.join({v62: [{...intent(captureMode), ordinal: 1, attempted: true}], legacy: []}), true);
    const replacement = peer("replacement");
    dispatch.setPeer(replacement);
    dispatch.allowPosts(replacement.lease);

    for (const {sent} of [first, replacement]) {
      assert.deepEqual(sent.map(frame => frame.phase), ["begin", "chunk", "end"]);
      assert.equal(sent[0].capture_mode, captureMode);
      assert.equal(Object.hasOwn(sent[0], "capture_mode"), captureMode !== undefined);
    }
  });

  test(`${label} recovered publication keeps its capture mode on the outbox POST`, async () => {
    const requests = [];
    const settled = [];
    const {postKeptRecording} = appUploads(requests);
    const publication = {...intent(captureMode), settle: outcome => settled.push(outcome)};
    const outbox = new VoiceOutbox({
      store: {items: () => [], subscribe: () => () => {}},
      route: () => route,
      publications: async () => [publication],
      post: postKeptRecording,
    });
    try {
      await tick();
      assert.deepEqual(settled, ["accepted"]);
      assert.equal(requests.length, 1);
      assert.equal(requests[0].url.searchParams.get("capture_mode"), captureMode ?? null);
    } finally {
      outbox.close();
    }
  });
}
