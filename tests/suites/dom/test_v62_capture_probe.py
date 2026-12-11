"""The e2e lane's `V62_CAPTURE_PROBE`, against the real capture-v62 worker.

The e2e drivers read every v62 press and release through this probe, so a gap in
it is a gap in each of them. These drive the gesture inputs the dock posts and
check the records the probe hands its listeners.
"""

from __future__ import annotations

import pytest
from playwright.sync_api import Page

from tests.suites.e2e.test_a_transcribed_utterance_is_never_answered_with_a_failure_reply import (
    _REAL_AUDIO_AND_WIRE_PROBE,  # pyright: ignore[reportPrivateUsage]
)
from tests.suites.e2e.test_backgrounding_unmounting_and_switching_conversations_leave_no_voice_resources_behind import (
    _v62_durably_queued,  # pyright: ignore[reportPrivateUsage]
)
from tests.suites.e2e.voice_helpers import (
    V62_CAPTURE_PROBE,
    assert_v62_capture_probe_clean,
    capture_turn_ids,
    press_held_utterance,
)
from tests.utils.mic_keep_alive import MIC_KEEP_ALIVE_JS

pytestmark = pytest.mark.dom

_GESTURE = """async (end) => {
  window.__records = [];
  (window.__v62CaptureListeners ||= []).push((record) => {
    if (record.kind !== "pcm") window.__records.push(record);
  });
  const worker = new Worker("/capture-v62/mic-capture-worker.js", {type: "module"});
  const id = crypto.randomUUID();
  const now = () => (performance.timeOrigin + performance.now()) * 1000;
  worker.postMessage({type: "arm", id, mode: "manual", pressUs: now(), deliveredUs: now(),
    owner: "owner", session: "session", revision: 1});
  worker.postMessage({type: "promote", id, mode: "hold", revision: 2});
  const started = () => window.__records.some((record) => record.kind === "start");
  for (let i = 0; i < 100 && !started(); i += 1) {
    await new Promise((resolve) => setTimeout(resolve, 20));
  }
  worker.postMessage({type: end, id, atUs: now(), revision: 3});
  return {records: window.__records.map(({kind, cancelled}) => ({kind, cancelled})),
    held: window.__v62CaptureProbe.held()};
}"""


def _install(page: Page) -> None:
    page.evaluate(V62_CAPTURE_PROBE)


def test_a_released_gesture_ends_as_a_release(static_page: Page) -> None:
    _install(static_page)
    result = static_page.evaluate(_GESTURE, "release")
    assert result["records"] == [
        {"kind": "start", "cancelled": None},
        {"kind": "end", "cancelled": False},
    ], result
    assert result["held"] == [], result


def test_a_gesture_the_dock_ends_as_a_draft_ends_as_a_draft(static_page: Page) -> None:
    """A draft ends the gesture, and is never read as a release."""
    _install(static_page)
    result = static_page.evaluate(_GESTURE, "draft")
    assert result["records"] == [
        {"kind": "start", "cancelled": None},
        {"kind": "draft", "cancelled": None},
    ], result
    assert result["held"] == [], result


def test_a_listener_that_throws_fails_the_probe_check(static_page: Page) -> None:
    _install(static_page)
    static_page.evaluate(
        """() => window.__v62CaptureListeners.push(() => { throw new Error("broken"); })"""
    )
    static_page.evaluate(_GESTURE, "release")
    with pytest.raises(AssertionError, match="v62 capture probe failed"):
        assert_v62_capture_probe_clean(static_page)


def test_only_turns_with_a_resend_path_count_as_durably_queued(
    static_page: Page,
) -> None:
    """A draft that cannot be retried and an unsafe checkpoint are not durably queued."""
    static_page.evaluate(
        """async () => {
          const {openRecoveryDatabase} = await import("/capture-v62/recovery-store.js");
          const database = await openRecoveryDatabase();
          const now = Date.now();
          const draft = (id, granted) => ({id, ids: [id], owner: "owner", session: "session",
            createdAt: now, draftPcmVersion: 1,
            effect: {type: "draft", disposition: "unsent-partial", granted,
              rate: 16000, pcm: new Int16Array(8).fill(100)}});
          const stamp = (id, safe) => ({id, owner: "owner", epoch: "epoch", session: "session",
            granted: true, rate: 16000, checkpointProofVersion: 1,
            releaseUs: null, createdAt: now, revision: 1, first: 0, end: 100,
            ...(safe ? {safe: {first: 0, end: 50}} : {})});
          const {pcmDigest} = await import("/capture-v62/capture-pcm.js");
          const pcm = new Int16Array(100).fill(100);
          const publication = {id: "staged-publication", owner: "owner", session: "session",
            ordinal: 1, revision: 0, rate: 16000, pcm, digest: await pcmDigest(pcm)};
          const tx = database.transaction(["records", "checkpoints", "checkpoint-pcm", "publications"], "readwrite");
          tx.objectStore("records").put(draft("retryable-draft", true));
          tx.objectStore("records").put(draft("ungranted-draft", false));
          tx.objectStore("records").put({...draft("unversioned-draft", true), draftPcmVersion: undefined});
          tx.objectStore("checkpoints").put(stamp("safe-checkpoint", true));
          tx.objectStore("checkpoint-pcm").put({id: "safe-checkpoint", first: 0, pcm});
          tx.objectStore("checkpoints").put(stamp("unsafe-checkpoint", false));
          tx.objectStore("checkpoints").put({...stamp("unproved-checkpoint", true), checkpointProofVersion: undefined});
          tx.objectStore("checkpoints").put(stamp("missing-audio-checkpoint", true));
          tx.objectStore("publications").put(publication);
          tx.objectStore("publications").put({id: "id-only-publication"});
          await new Promise((resolve, reject) => {
            tx.oncomplete = resolve;
            tx.onerror = () => reject(tx.error);
          });
          database.close();
        }"""
    )
    assert sorted(_v62_durably_queued(static_page)) == [
        "retryable-draft",
        "safe-checkpoint",
        "staged-publication",
    ]
    recovered = static_page.evaluate("""async () => {
      const {RecoveryStore} = await import('/capture-v62/recovery-store.js');
      const store = new RecoveryStore();
      await store.ready;
      const result = [];
      for (const id of ['retryable-draft', 'safe-checkpoint']) {
        const intent = await store.prepareRetry(id);
        result.push({id, usable: Boolean(intent?.pcm?.length && intent.session && intent.digest)});
      }
      store.close();
      return result;
    }""")
    assert recovered == [
        {"id": "retryable-draft", "usable": True},
        {"id": "safe-checkpoint", "usable": True},
    ]


def test_a_hold_opens_its_ledger_turn_before_it_publishes(static_page: Page) -> None:
    _install(static_page)
    static_page.evaluate(
        """async () => {
          document.body.innerHTML = '<button id="mic"></button>';
          window.__voiceSent = [];
          const worker = new Worker("/capture-v62/mic-capture-worker.js", {type: "module"});
          const {mountVoiceDock} = await import("/capture-v62/voice-dock.js");
          let revision = 0;
          window.__dock = mountVoiceDock({input: event => worker.postMessage({
            ...event, owner: "owner", session: "session", revision: ++revision,
          })});
        }"""
    )
    press_held_utterance(static_page)
    assert len(capture_turn_ids(static_page)) == 1
    assert static_page.evaluate("() => window.__voiceSent") == []
    assert_v62_capture_probe_clean(static_page)


def test_unheard_stimulus_is_nonzero_and_below_the_no_signal_ceiling(
    static_page: Page,
) -> None:
    static_page.evaluate(MIC_KEEP_ALIVE_JS + _REAL_AUDIO_AND_WIRE_PROBE)
    result = static_page.evaluate(
        """async () => {
          const start = AudioBufferSourceNode.prototype.start;
          let peak = 0, nonzero = 0;
          AudioBufferSourceNode.prototype.start = function (...args) {
            for (const sample of this.buffer.getChannelData(0)) {
              const pcm = Math.trunc(sample * (sample < 0 ? 32768 : 32767));
              peak = Math.max(peak, Math.abs(pcm));
              if (pcm) nonzero += 1;
            }
            return start.apply(this, args);
          };
          await window.__playVoiceSilence(0.05);
          return {peak, nonzero};
        }"""
    )
    assert result["nonzero"] > 0, result
    assert 0 < result["peak"] <= 4, result


_FAKE_WORKERS = """() => {
  window.Worker = class extends EventTarget {
    postMessage() {}
    emit(data) { this.dispatchEvent(new MessageEvent('message', {data})); }
  };
}"""


def test_a_draft_stays_pending_until_all_manifest_audio_arrives(static_page: Page) -> None:
    static_page.evaluate(_FAKE_WORKERS)
    _install(static_page)
    static_page.evaluate(
        """() => {
          const w = window.__worker = new Worker('/capture-v62/mic-capture-worker.js');
          w.emit({type: 'effect', effect: {type: 'armed', id: 'a'}});
          w.emit({type: 'effect-start', id: 'transfer', effect: {type: 'draft', id: 'a', pcm: {length: 1000}}});
        }"""
    )
    assert static_page.evaluate("() => window.__v62CaptureProbe.ledgerPending()") == ["a"]
    static_page.evaluate("() => window.__worker.emit({type: 'pcm', id: 'transfer', part: 0, offset: 0, pcm: new Int16Array(500)})")
    assert static_page.evaluate("() => window.__v62CaptureProbe.ledgerPending()") == ["a"]
    static_page.evaluate("() => window.__worker.emit({type: 'pcm', id: 'transfer', part: 0, offset: 500, pcm: new Int16Array(500)})")
    assert static_page.evaluate("() => window.__v62CaptureProbe.ledgerPending()") == ["a"]
    static_page.evaluate("() => window.__worker.emit({type: 'effect-end', id: 'transfer'})")
    assert static_page.evaluate("() => window.__v62CaptureProbe.ledgerPending()") == []
    assert_v62_capture_probe_clean(static_page)


def test_an_interrupt_only_ends_its_own_workers_gestures(static_page: Page) -> None:
    static_page.evaluate(_FAKE_WORKERS)
    _install(static_page)
    result = static_page.evaluate(
        """() => {
          window.__records = [];
          window.__v62CaptureListeners.push(record => window.__records.push(record));
          const a = new Worker('/capture-v62/mic-capture-worker.js');
          const b = new Worker('/capture-v62/mic-capture-worker.js');
          for (const [w, id] of [[a, 'a'], [b, 'b']]) {
            w.emit({type: 'effect', effect: {type: 'armed', id}});
            w.postMessage({type: 'promote', id, mode: 'hold'});
          }
          a.postMessage({type: 'interrupt'});
          return {held: window.__v62CaptureProbe.held(), ends: window.__records.filter(r => r.kind === 'end')};
        }"""
    )
    assert result["held"] == ["b"], result
    assert len(result["ends"]) == 1, result
    assert result["ends"][0]["id"] == "a", result


def test_an_incomplete_terminal_transfer_cannot_clear_the_ledger(static_page: Page) -> None:
    static_page.evaluate(_FAKE_WORKERS)
    _install(static_page)
    static_page.evaluate(
        """() => {
          const worker = new Worker('/capture-v62/mic-capture-worker.js');
          worker.emit({type: 'effect', effect: {type: 'armed', id: 'a'}});
          worker.emit({type: 'effect-start', id: 'transfer', effect: {type: 'draft', id: 'a', pcm: {length: 1000}}});
          worker.emit({type: 'effect-end', id: 'transfer'});
        }"""
    )
    assert static_page.evaluate("() => window.__v62CaptureProbe.ledgerPending()") == ["a"]
    with pytest.raises(AssertionError, match="incomplete capture transfer"):
        assert_v62_capture_probe_clean(static_page)


@pytest.mark.parametrize("scenario", ["missing-ids", "conflicting-digest", "pinned-checkpoint"])
def test_the_read_only_recovery_witness_matches_a_reopened_shipped_store(
    static_page: Page, scenario: str,
) -> None:
    static_page.evaluate(
        """async scenario => {
          const {openRecoveryDatabase} = await import('/capture-v62/recovery-store.js');
          const db = await openRecoveryDatabase();
          const tx = db.transaction(['records', 'checkpoints', 'checkpoint-pcm'], 'readwrite');
          const id = 'original', owner = 'owner', session = 'session', createdAt = Date.now();
          const pcm = new Int16Array(8).fill(100);
          if (scenario === 'pinned-checkpoint') {
            tx.objectStore('checkpoints').put({id, owner, session, createdAt, granted: true,
              epoch: 'e', revision: 1, rate: 16000, checkpointProofVersion: 1,
              releaseUs: null, first: 0, end: 8, safe: {first: 0, end: 8}});
            tx.objectStore('checkpoint-pcm').put({id, first: 0, pcm});
          } else {
            const row = {id, owner, session, createdAt, draftPcmVersion: 1,
              effect: {type: 'draft', disposition: 'unsent-partial', granted: true, rate: 16000, pcm}};
            if (scenario === 'conflicting-digest') Object.assign(row, {ids: [id],
              intent: {turnId: 'retry', recoveryId: id, owner, session, createdAt, explicit: true,
                rate: 16000, pcm, digest: 'conflicting-digest'}});
            tx.objectStore('records').put(row);
          }
          await new Promise((resolve, reject) => {tx.oncomplete = resolve; tx.onabort = reject;});
          db.close();
        }""", scenario,
    )
    expected = ["original"] if scenario == "pinned-checkpoint" else []
    assert _v62_durably_queued(static_page) == expected
    retry = """async () => {
      const {RecoveryStore} = await import('/capture-v62/recovery-store.js');
      const store = new RecoveryStore();
      try {
        await store.ready;
        const intent = await store.prepareRetry('original');
        return intent ? {turnId: intent.turnId, pcm: [...intent.pcm], digest: intent.digest} : null;
      } finally {store.close();}
    }"""
    first = static_page.evaluate(retry)
    assert bool(first) == bool(expected), first
    assert _v62_durably_queued(static_page) == expected
    second = static_page.evaluate(retry)
    assert second == first
    if expected:
        assert second["pcm"] == [100] * 8, second


@pytest.mark.parametrize("span", ["raw", "part", "valid"])
def test_probe_and_shipped_session_agree_on_required_manifest_spans(static_page: Page, span: str) -> None:
    static_page.evaluate(_FAKE_WORKERS)
    _install(static_page)
    result = static_page.evaluate(
        """async span => {
          const {CaptureSession} = await import('/capture-v62/capture-session.js');
          const worker = new Worker('/capture-v62/mic-capture-worker.js'), effects = [];
          new CaptureSession({worker, route: () => ({}), onEffect: effect => effects.push(effect)});
          worker.emit({type: 'effect', effect: {type: 'armed', id: 'a'}});
          const effect = {type: 'draft', id: 'a', pcm: {length: 2}};
          if (span === 'raw') effect.raw = {first: 0, end: 2};
          if (span === 'part') effect.parts = [{first: 0, end: 2}];
          worker.emit({type: 'effect-start', id: 'x', effect});
          worker.emit({type: 'pcm', id: 'x', part: 0, offset: 0, pcm: new Int16Array([12, 13])});
          const beforeEnd = window.__v62CaptureProbe.ledgerPending();
          worker.emit({type: 'effect-end', id: 'x'});
          return {beforeEnd, pending: window.__v62CaptureProbe.ledgerPending(),
            applied: effects.some(effect => effect.type === 'draft'),
            rejected: effects.some(effect => effect.reason === 'invalid_worker_effect')};
        }""", span,
    )
    valid = span == "valid"
    assert result["beforeEnd"] == ["a"], result
    assert result["pending"] == ([] if valid else ["a"]), result
    assert result["applied"] is valid, result
    assert result["rejected"] is not valid, result
    if valid:
        assert_v62_capture_probe_clean(static_page)
    else:
        with pytest.raises(AssertionError, match="invalid PCM manifest"):
            assert_v62_capture_probe_clean(static_page)
