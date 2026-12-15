"""Exercise the shipped transcript receiver with actual pre/post-restore rows."""

from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path

import pytest

from therapy.data import DataSovereignty
from therapy.memory.store import MemoryStore, track_display_delivery


def test_receiver_retracts_retired_answer_and_reloads_the_replacement(tmp_path: Path) -> None:
    node = shutil.which("node")
    if node is None:
        pytest.skip("requires the host Node runtime")
    service = DataSovereignty(tmp_path)
    store = service.store
    session = store.create_session()
    question = store.add_turn(session, "user", "text", "en", "Question")
    archive = service.export_snapshot()
    old_generation = store.transcript_generation()
    retired = store.commit_answer(session, question, "text", "en", "Retired A")
    before = store.session_transcript(session)
    service.restore_snapshot(archive)
    new_generation = store.transcript_generation()
    with track_display_delivery():
        replacement = store.commit_answer(session, question, "text", "en", "Replacement B")
    unqueued = store.add_turn(session, "user", "text", "en", "Unqueued question")
    store.commit_answer(session, unqueued, "text", "en", "Unqueued answer")
    other = MemoryStore(tmp_path)
    with store.read_snapshot():
        after = store.session_transcript(session)
        with track_display_delivery():
            next_question = other.add_turn(session, "user", "text", "en", "After the snapshot")
            later = other.commit_answer(session, next_question, "text", "en", "A newer answer")
        watermark = store.publication_watermark(session)
    assert watermark == replacement.turn_id
    latest_watermark = store.publication_watermark(session)
    assert latest_watermark == later.turn_id
    latest = store.session_transcript(session)
    assert retired.turn_id != replacement.turn_id
    assert old_generation != new_generation
    source = Path(__file__).resolve().parents[3] / "src/therapy/server/static/ui/answer-ownership.js"
    subprocess.run(
        [node, "-e", _RECEIVER, str(source)],
        input=json.dumps({
            "session": session, "before": before, "after": after,
            "oldGeneration": old_generation, "newGeneration": new_generation, "watermark": watermark,
            "latest": latest, "latestWatermark": latest_watermark,
        }),
        text=True, check=True,
    )


_RECEIVER = r"""
const assert = require("node:assert/strict");
const fs = require("node:fs");
const vm = require("node:vm");
const { session, before, after, oldGeneration, newGeneration, watermark, latest, latestWatermark } = JSON.parse(fs.readFileSync(0, "utf8"));
const app = fs.readFileSync(process.argv[1], "utf8");
const storage = new Map();
const key = "transcript:" + session;
storage.set(key, JSON.stringify({sessionId: session, generation: oldGeneration, rows: before}));
const answer = {session_id: session, owner_generation: newGeneration};
const detail = {owner_generation: newGeneration, publication_watermark: watermark, turns: after};
const afterText = after.map(row => row.text);
function client(opened, initial) {
  const visible = [...initial];
  const env = {
    openSessionId: opened, historyLoaded: false, renderedLanguage: "",
    chat: {querySelectorAll: () => [], replaceChildren: () => { visible.length = 0; }},
    localStorage: {getItem: key => storage.get(key), setItem: (key, value) => storage.set(key, value)},
    setOpenSession: id => { env.openSessionId = id; },
    addMessage: (_role, text) => visible.push(text),
    clearTranscriptSkeleton: () => {}, scrollTranscriptToLatest: () => {},
    readingPlace: () => null, returnToReadingPlace: () => {},
    drawQueuedMessagesForOpenSession: () => {},
    reconcileDurableVoiceIntakeHistory: () => {}, ensureUnsentAudioTurnDraftBubbles: () => {},
    ensureAudioTurnAdmissionNotice: () => {}, audioTurnOutbox: new Map(),
    api: async path => { assert.equal(path, "/api/sessions/" + session); return detail; },
  };
  vm.createContext(env);
  vm.runInContext(app, env);
  return {env, visible};
}
(async () => {
  const {env, visible} = client(session, before.map(row => row.text));
  vm.runInContext("activeTranscriptGeneration = " + JSON.stringify(oldGeneration), env);
  const snapshot = await env.transcriptForOffer(answer);
  env.replaceAuthoritativeTranscript(session, snapshot.turns, newGeneration, null, [], snapshot.publication_watermark);
  assert.deepEqual(visible, afterText);
  assert.equal(env.acceptsTranscriptEvent({...before.at(-1), owner_generation: oldGeneration}), false);
  const fresh = {...after.find(row => row.id === watermark), owner_generation: newGeneration, display_token: "live-token"};
  assert.equal(env.acceptsTranscriptEvent(fresh), true);
  assert.equal(env.transcriptEventInSnapshot(fresh), true);
  assert.equal(env.transcriptEventInSnapshot({...fresh, type: "transcript_audio", has_audio: true}), false);
  assert.equal(env.transcriptEventInSnapshot({...after.at(-1), owner_generation: newGeneration}), false);
  assert.equal(env.transcriptEventInSnapshot({...fresh, text: "different revision"}), false);
  assert.equal(env.persistTranscriptEvent(fresh), true);
  assert.equal(env.persistTranscriptEvent(fresh), true);
  const saved = JSON.parse(storage.get(key));
  assert.equal(saved.generation, newGeneration);
  assert.equal(saved.publicationWatermark, detail.publication_watermark);
  assert.deepEqual(saved.rows.map(row => row.text), afterText);
  assert.equal(saved.rows.find(row => row.id === watermark).display_token, undefined);
  const reloaded = client(null, []);
  const reloadSnapshot = await reloaded.env.transcriptForOffer(answer);
  reloaded.env.replaceAuthoritativeTranscript(session, reloadSnapshot.turns, newGeneration, null, []);
  assert.deepEqual(reloaded.visible, afterText);
  assert.equal(reloaded.env.acceptsTranscriptEvent({...before.at(-1), owner_generation: oldGeneration}), false);
  env.api = async () => ({
    owner_generation: newGeneration, turns: latest, publication_watermark: latestWatermark,
  });
  const current = await env.transcriptForOffer({...answer, turns: []});
  assert.ok(current, "same-generation reconnect skipped the full transcript");
  env.replaceAuthoritativeTranscript(session, current.turns, newGeneration, null, [], current.publication_watermark);
  assert.deepEqual(visible, latest.map(row => row.text));
  assert.equal(JSON.parse(storage.get(key)).publicationWatermark, latestWatermark);
})().catch(error => { console.error(error); process.exitCode = 1; });
"""


def test_retired_generation_cannot_reserve_or_acknowledge_a_restored_answer(tmp_path: Path) -> None:
    service = DataSovereignty(tmp_path)
    store = service.store
    session = store.create_session()
    question = store.add_turn(session, "user", "text", "en", "Question")
    with track_display_delivery():
        answer = store.commit_answer(session, question, "text", "en", "Answer")
    assert answer.turn_id is not None
    old_generation = store.transcript_generation()
    service.restore_snapshot(service.export_snapshot())
    generation = store.transcript_generation()
    assert generation != old_generation
    token = "a" * 32
    assert store.reserve_answer_display(session, answer.turn_id, token, old_generation) == "deferred"
    assert store.reserve_answer_display(session, answer.turn_id, token, generation) == "reserved"
    assert not store.acknowledge_answer_display(session, answer.turn_id, token, old_generation)
    assert store.acknowledge_answer_display(session, answer.turn_id, token, generation)


@pytest.mark.parametrize("case", ["storage-refused", "attachment-first"])
def test_receiver_persists_assistant_before_render_and_ack(case: str) -> None:
    node = shutil.which("node")
    if node is None:
        pytest.skip("requires the host Node runtime")
    source = Path(__file__).resolve().parents[3] / "src/therapy/server/static/ui/answer-ownership.js"
    subprocess.run([node, "-e", _DISPLAY_RECEIVER, str(source), case], text=True, check=True)


_DISPLAY_RECEIVER = r"""
const assert = require("node:assert/strict");
const fs = require("node:fs");
const vm = require("node:vm");
const app = fs.readFileSync(process.argv[1], "utf8");
const mode = process.argv[2];
const visible = new Map(), storage = new Map(), receipts = [];
let refused = mode === "storage-refused";
let rendered = 0;
const transcriptKey = "transcript:case-session";
const channel = {
  readyState: "open",
  send: json => {
    const receipt = JSON.parse(json);
    const saved = JSON.parse(storage.get(transcriptKey));
    assert.ok(saved.rows.some(row => row.id === receipt.answer_id));
    receipts.push(receipt);
  },
};
const env = {
  openSessionId: "case-session",
  localStorage: {
    getItem: key => storage.get(key),
    setItem: (key, value) => {
      if (refused) throw Error("storage is unavailable");
      storage.set(key, value);
    },
  },
  upgradePersistedMessage: (_role, _text, msg) => {
    if (!visible.has(msg.id)) return false;
    visible.set(msg.id, {...visible.get(msg.id), ...msg});
    return true;
  },
  addMessage: (_role, _text, _language, msg) => {
    const saved = JSON.parse(storage.get(transcriptKey) || "null");
    assert.ok(saved?.rows.some(row => row.id === msg.id), "assistant reached the renderer before persistence");
    rendered += 1;
    visible.set(msg.id, msg);
  },
  Turn: {complete: () => {}},
};
vm.createContext(env);
vm.runInContext(app, env);
const receive = msg => env.handleDurableAssistantMessage(msg, channel);
vm.runInContext('activeTranscriptGeneration = "case-generation"', env);
const words = {
  type: "transcript", role: "assistant", id: 2, session_id: "case-session",
  owner_generation: "case-generation", text: "Canonical answer", language: "en", display_token: "receipt",
};
if (mode === "storage-refused") {
  receive(words);
  assert.equal(visible.size, 0, "assistant reached the renderer before persistence");
  assert.equal(receipts.length, 0);
  refused = false;
} else {
  receive({...words, type: "transcript_audio", has_audio: true, peaks: "0.4"});
  assert.equal(visible.size, 0, "the attachment rendered the head before its ordered text");
  assert.equal(receipts.length, 0);
}
receive(words);
assert.equal(visible.size, 1);
assert.deepEqual(receipts.map(receipt => receipt.answer_id), [2]);
assert.equal(visible.get(2).text, words.text);
if (mode === "attachment-first") {
  assert.ok(visible.get(2).has_audio, "the early attachment was lost when its text arrived");
  assert.equal(JSON.parse(storage.get(transcriptKey)).rows[0].peaks, "0.4");
}
receive(words);
assert.equal(visible.size, 1);
assert.deepEqual(receipts.map(receipt => receipt.answer_id), [2, 2]);
assert.equal(rendered, 1, "replay rendered the same answer twice");
"""
