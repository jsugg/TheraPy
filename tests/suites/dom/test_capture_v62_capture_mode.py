"""Verify capture-v62 carries capture_mode across live begin, reconnect, reload, and recovery.

Under THERAPY_REPLY_STREAMING=ptt, the server streams replies only when the client's
audio_turn begin frame names capture_mode: "manual" (and withholds streaming for
"hands_free" or unknown turns).
"""

from __future__ import annotations

from typing import Any, cast

import pytest
from playwright.sync_api import Page, Route

from tests.suites.dom.harness import CAPTURE_KIND_PARAMS, AppHarness
from tests.suites.dom.ramp_microphone import (
    go_live,
    open_ramp_microphone,
    play,
    wait_for_phase,
)
from tests.suites.dom.test_mobile_settings_and_crisis import dom_browser as dom_browser
from therapy.integrations.pipecat import pipeline

pytestmark = pytest.mark.dom


def _extract_begin_frames(
    static_page: Page,
    *,
    db_name: str,
) -> dict[str, Any]:
    """Run real CaptureRuntime, CaptureGraph, OrderedDispatch, RecoveryStore, and mountVoiceDock."""
    return cast(
        dict[str, Any],
        static_page.evaluate(
            """async (dbName) => {
  const {CaptureRuntime} = await import('/capture-v62/capture-runtime.js');
  const {OrderedDispatch} = await import('/capture-v62/ordered-dispatch.js');
  const {RecoveryStore, openRecoveryDatabase} = await import('/capture-v62/recovery-store.js');
  const {mountVoiceDock} = await import('/capture-v62/voice-dock.js');

  document.body.innerHTML = `<section id="composer"><button id="mic"></button>
    <button id="hands-free"></button><button id="text-toggle"></button>
    <textarea id="text"></textarea><button id="send"></button></section>`;

  const deleteDb = () => new Promise(resolve => {
    const req = indexedDB.deleteDatabase(dbName);
    req.onsuccess = req.onerror = req.onblocked = () => resolve();
  });
  await deleteDb();

  class StubWorker extends EventTarget {
    commands = [];
    postMessage(msg) { this.commands.push(msg); }
    terminate() {}
    emit(effect) { this.dispatchEvent(new MessageEvent('message', {data: {type: 'effect', effect}})); }
  }

  const makePeer = (lease, session = 'sess-v62', owner = 'owner-v62') => {
    const sent = [];
    const channel = {
      readyState: 'open',
      bufferedAmount: 0,
      send(text) { sent.push(JSON.parse(text)); },
    };
    return {lease, session, owner, channel, sent};
  };

  const makePointer = (type, pointerId, atMs) => {
    const ev = new PointerEvent(type, {pointerId, pointerType: 'touch', isPrimary: true, button: 0});
    Object.defineProperty(ev, 'timeStamp', {value: atMs});
    return ev;
  };

  const flush = async (n = 4) => {
    for (let i = 0; i < n; i++) await new Promise(resolve => setTimeout(resolve, 10));
  };

  const waitFor = async (predicate, label) => {
    const deadline = performance.now() + 5000;
    while (!predicate()) {
      if (performance.now() > deadline) throw new Error(`timed out waiting for ${label}`);
      await new Promise(resolve => setTimeout(resolve, 10));
    }
  };

  const pcm = Int16Array.from([300, -300, 600, -600, 900, -900, 300, -300]);
  const results = {};

  try {
    // 1. PTT hold: live begin -> stage publication -> reconnect replay -> reload replay.
    const store1 = new RecoveryStore({open: () => openRecoveryDatabase(dbName)});
    const effects1 = [];
    const runtime1 = new CaptureRuntime({
      store: store1,
      legacy: Promise.resolve([]),
      route: () => ({owner: 'owner-v62', session: 'sess-v62', persona: 'luna', accountId: null}),
      onEffect: effect => effects1.push(effect),
    });
    await runtime1.ready;
    const worker1 = new StubWorker();
    const graph1 = runtime1.graph({
      worker: worker1,
      admit: async () => true,
      requestFrame: cb => cb(performance.now()),
      createProcessor: () => null,
      acquireClock: () => ({promise: new Promise(() => {}), release() {}}),
    });
    worker1.emit({type: 'ready', host: 'stub'});
    const holds1 = [];
    const dock1 = mountVoiceDock({
      input: event => graph1.input(event),
      holdTimer: fn => { holds1.push(fn); return holds1.length; },
      clearHoldTimer: () => {},
    });
    const peer1 = makePeer('lease-1');
    runtime1.setPeer(peer1);

    const mic = document.getElementById('mic');
    mic.dispatchEvent(makePointer('pointerdown', 1, 100));
    holds1.shift()();
    await waitFor(() => peer1.sent.some(m => m.phase === 'begin'), 'ptt hold live begin');
    const pttHoldBegin = peer1.sent.find(m => m.phase === 'begin');
    const pttHoldId = pttHoldBegin.turn_id;
    results.pttHoldLive = pttHoldBegin;

    // Release and stage a durable publication in IndexedDB, then reconnect before ack.
    mic.dispatchEvent(makePointer('pointerup', 1, 400));
    const pubRevision = worker1.commands.at(-1)?.revision ?? 0;
    worker1.emit({
      type: 'publication',
      id: pttHoldId,
      owner: 'owner-v62',
      session: 'sess-v62',
      persona: 'luna',
      accountId: null,
      revision: pubRevision,
      rate: 16000,
      pcm,
    });
    await waitFor(() => peer1.sent.some(m => m.turn_id === pttHoldId && m.phase === 'end'), 'ptt hold end');
    await waitFor(
      () => effects1.some(e => e.type === 'publication-attempt-recorded' && e.id === pttHoldId && e.saved),
      'ptt hold attempt persisted',
    );

    // Same-page peer replacement (reconnect replay).
    const peer2 = makePeer('lease-2');
    runtime1.setPeer(peer2);
    await waitFor(() => peer2.sent.some(m => m.turn_id === pttHoldId && m.phase === 'begin'), 'ptt reconnect begin');
    results.pttHoldReconnect = peer2.sent.find(m => m.turn_id === pttHoldId && m.phase === 'begin');

    // Simulate full page reload by closing runtime1/store1 and reopening against the same IndexedDB.
    dock1.close();
    runtime1.close();
    store1.close();

    const store2 = new RecoveryStore({open: () => openRecoveryDatabase(dbName)});
    const runtime2 = new CaptureRuntime({
      store: store2,
      legacy: Promise.resolve([]),
      route: () => ({owner: 'owner-v62', session: 'sess-v62', persona: 'luna', accountId: null}),
      onEffect: () => {},
    });
    await runtime2.ready;
    const peer3 = makePeer('lease-3');
    runtime2.setPeer(peer3);
    await waitFor(() => peer3.sent.some(m => m.turn_id === pttHoldId && m.phase === 'begin'), 'ptt reload begin');
    results.pttHoldReload = peer3.sent.find(m => m.turn_id === pttHoldId && m.phase === 'begin');
    // Settle the replayed turn so later turns are not blocked by it.
    runtime2.ack({
      type: 'audio_turn_ack', turn_id: pttHoldId, session_id: 'sess-v62',
      status: 'accepted', acceptance: 'durable_audio',
    }, peer3.lease);
    await flush();

    // 2. Quick < 200 ms tap cancels cleanly (no begin frame), and keyboard hold emits manual.
    const worker2 = new StubWorker();
    const graph2 = runtime2.graph({
      worker: worker2,
      admit: async () => true,
      requestFrame: cb => cb(performance.now()),
      createProcessor: () => null,
      acquireClock: () => ({promise: new Promise(() => {}), release() {}}),
    });
    worker2.emit({type: 'ready', host: 'stub'});
    const holds2 = [];
    let quickTaps2 = 0;
    const dock2 = mountVoiceDock({
      input: event => graph2.input(event),
      onQuickTap: () => { quickTaps2 += 1; },
      holdTimer: fn => { holds2.push(fn); return holds2.length; },
      clearHoldTimer: () => {},
    });
    const beforeTap = peer3.sent.length;
    mic.dispatchEvent(makePointer('pointerdown', 2, 500));
    mic.dispatchEvent(makePointer('pointerup', 2, 560));
    await flush();
    results.quickTapCancelled = {
      begins: peer3.sent.slice(beforeTap).filter(m => m.phase === 'begin').length,
      quickTaps: quickTaps2,
      pressed: mic.getAttribute('aria-pressed'),
    };
    holds2.length = 0;
    const beforeKeyHold = peer3.sent.length;
    const makeKey = (type, key, atMs) => {
      const ev = new KeyboardEvent(type, {key, bubbles: true, cancelable: true});
      Object.defineProperty(ev, 'timeStamp', {value: atMs});
      return ev;
    };
    mic.dispatchEvent(makeKey('keydown', 'Enter', 600));
    holds2.shift()();
    await waitFor(() => peer3.sent.slice(beforeKeyHold).some(m => m.phase === 'begin'), 'ptt key hold live begin');
    const pttKeyHoldBegin = peer3.sent.slice(beforeKeyHold).find(m => m.phase === 'begin');
    results.pttKeyHoldLive = pttKeyHoldBegin;
    // Cancel the key-hold gesture so both the dispatcher slot and the dock gesture clear cleanly.
    const keyHoldId = pttKeyHoldBegin.turn_id;
    runtime2.closeOpening(keyHoldId);
    runtime2.ack({type: 'audio_turn_ack', turn_id: keyHoldId, status: 'rejected', reason: 'empty'}, peer3.lease);
    graph2.input({type: 'cancel', id: keyHoldId, atUs: (performance.timeOrigin + 650) * 1000});
    dock2.effect({type: 'discarded', id: keyHoldId});
    await flush();

    // 3. Hands-free: live begin -> reconnect replay -> reload replay.
    const hfEffects = [];
    dock2.setHandsFree(true);
    const beforeHf = peer3.sent.length;
    dock2.effect({type: 'detector', edge: 'onset', nativeUs: 1_000_000, source: 1, sample: 160});
    await waitFor(() => peer3.sent.slice(beforeHf).some(m => m.phase === 'begin'), 'hands-free live begin');
    const hfBegin = peer3.sent.slice(beforeHf).find(m => m.phase === 'begin');
    const hfId = hfBegin.turn_id;
    results.handsFreeLive = hfBegin;

    dock2.effect({type: 'detector', edge: 'endpoint', nativeUs: 1_400_000, source: 1, sample: 6400});
    const hfPubRevision = worker2.commands.at(-1)?.revision ?? 0;
    worker2.emit({
      type: 'publication',
      id: hfId,
      owner: 'owner-v62',
      session: 'sess-v62',
      persona: 'luna',
      accountId: null,
      revision: hfPubRevision,
      rate: 16000,
      pcm,
    });
    await waitFor(() => peer3.sent.some(m => m.turn_id === hfId && m.phase === 'end'), 'hands-free end');
    await flush(6);

    const peer4 = makePeer('lease-4');
    runtime2.setPeer(peer4);
    await waitFor(() => peer4.sent.some(m => m.turn_id === hfId && m.phase === 'begin'), 'hands-free reconnect begin');
    results.handsFreeReconnect = peer4.sent.find(m => m.turn_id === hfId && m.phase === 'begin');

    dock2.close();
    runtime2.close();
    store2.close();

    const store3 = new RecoveryStore({open: () => openRecoveryDatabase(dbName)});
    const runtime3 = new CaptureRuntime({
      store: store3,
      legacy: Promise.resolve([]),
      route: () => ({owner: 'owner-v62', session: 'sess-v62', persona: 'luna', accountId: null}),
      onEffect: effect => hfEffects.push(effect),
    });
    await runtime3.ready;
    const peer5 = makePeer('lease-5');
    runtime3.setPeer(peer5);
    await waitFor(() => peer5.sent.some(m => m.turn_id === hfId && m.phase === 'begin'), 'hands-free reload begin');
    results.handsFreeReload = peer5.sent.find(m => m.turn_id === hfId && m.phase === 'begin');
    runtime3.ack({
      type: 'audio_turn_ack', turn_id: hfId, session_id: 'sess-v62',
      status: 'accepted', acceptance: 'durable_audio',
    }, peer5.lease);
    await flush();

    // 4. Draft recovery (PTT draft retained in RecoveryStore -> sendRecovery).
    const worker3 = new StubWorker();
    const graph3 = runtime3.graph({
      worker: worker3,
      admit: async () => true,
      requestFrame: cb => cb(performance.now()),
      createProcessor: () => null,
      acquireClock: () => ({promise: new Promise(() => {}), release() {}}),
    });
    worker3.emit({type: 'ready', host: 'stub'});
    graph3.input({
      type: 'arm', id: 'ptt-draft-1', mode: 'manual',
      pressUs: performance.timeOrigin * 1000, deliveredUs: performance.timeOrigin * 1000,
    });
    worker3.emit({
      type: 'draft',
      id: 'ptt-draft-1',
      owner: 'owner-v62',
      session: 'sess-v62',
      persona: 'luna',
      accountId: null,
      disposition: 'unsent-partial',
      granted: true,
      rate: 16000,
      pcm,
    });
    await store3.flush();
    const selection = await store3.prepareRetry('ptt-draft-1', 'sess-v62');
    const beforeRecovery = peer5.sent.length;
    await runtime3.sendRecovery(selection);
    await waitFor(
      () => peer5.sent.slice(beforeRecovery).some(m => m.phase === 'begin'),
      'ptt draft recovery begin',
    );
    results.pttDraftRecovery = peer5.sent.slice(beforeRecovery).find(m => m.phase === 'begin');

    runtime3.close();
    store3.close();

    // 5. Pre-fix IDB publication without captureMode stays fail-closed (omits capture_mode).
    const legacyDispatch = new OrderedDispatch();
    const peerLegacy = makePeer('lease-legacy');
    legacyDispatch.join({
      v62: [{
        id: 'legacy-no-mode', owner: 'owner-v62', session: 'sess-v62', ordinal: 1,
        rate: 16000, pcm, digest: 'digest-legacy', createdAt: Date.now(), attempted: true,
      }],
      legacy: [],
    });
    legacyDispatch.setPeer(peerLegacy);
    results.legacyWithoutMode = peerLegacy.sent.find(m => m.phase === 'begin');

    return results;
  } finally {
    await deleteDb();
  }
}""",
            db_name,
        ),
    )


@pytest.mark.parametrize("dom_browser", ["chromium", "webkit"], indirect=True)
def test_capture_v62_runtime_emits_capture_mode_across_live_reconnect_and_reload(
    static_page: Page,
) -> None:
    """Real capture-v62 runtime + IndexedDB store emits capture_mode on every begin frame
    and activates server PTT reply streaming for manual turns only."""
    frames = _extract_begin_frames(static_page, db_name="therapy-capture-mode-test-db")

    assert frames["quickTapCancelled"] == {"begins": 0, "quickTaps": 1, "pressed": "false"}
    for key in ("pttHoldLive", "pttHoldReconnect", "pttHoldReload", "pttKeyHoldLive", "pttDraftRecovery"):
        begin = frames[key]
        assert begin["type"] == "audio_turn", (key, begin)
        assert begin["phase"] == "begin", (key, begin)
        assert begin.get("capture_mode") == "manual", (key, begin)
        assert begin["live"] is (key in ("pttHoldLive", "pttKeyHoldLive")), (key, begin)
        assert pipeline.reply_streams_for("ptt", begin.get("capture_mode")) is True, (key, begin)
        assert pipeline.reply_streams_for("on", begin.get("capture_mode")) is True, (key, begin)

    for key in ("handsFreeLive", "handsFreeReconnect", "handsFreeReload"):
        begin = frames[key]
        assert begin["type"] == "audio_turn", (key, begin)
        assert begin["phase"] == "begin", (key, begin)
        assert begin.get("capture_mode") == "hands_free", (key, begin)
        assert pipeline.reply_streams_for("ptt", begin.get("capture_mode")) is False, (key, begin)
        assert pipeline.reply_streams_for("on", begin.get("capture_mode")) is True, (key, begin)

    legacy = frames["legacyWithoutMode"]
    assert legacy["type"] == "audio_turn"
    assert legacy["phase"] == "begin"
    assert "capture_mode" not in legacy
    assert pipeline.reply_streams_for("ptt", legacy.get("capture_mode")) is False
    assert pipeline.reply_streams_for("on", legacy.get("capture_mode")) is False


@pytest.mark.parametrize("dom_browser", ["chromium"], indirect=True)
@pytest.mark.parametrize("kind", CAPTURE_KIND_PARAMS)
def test_capture_v62_page_shell_sends_capture_mode_for_ptt_and_hands_free(
    app: AppHarness,
    kind: str,
) -> None:
    """Full capture-v62/app.js page shell with voice_turn_upload_v1 emits capture_mode
    on real PTT hold, PTT tap, and hands-free turns on both mstp and worklet producers."""
    open_ramp_microphone(app, kind)
    go_live(app, kind)
    app.receive({
        "type": "session",
        "session_id": "test-session",
        "turns": [],
        "resumed": False,
        "voice_intakes": [],
        "capabilities": ["voice_turn_upload_v1"],
    })

    # 1. Push-to-talk hold via real mic button pointerdown -> hold -> pointerup.
    box = app.page.locator("#mic").bounding_box()
    assert box is not None
    cx, cy = box["x"] + box["width"] / 2, box["y"] + box["height"] / 2
    app.page.mouse.move(cx, cy)
    app.page.mouse.down()
    app.page.wait_for_function(
        "() => window.__rtc.channel().sent.some((raw) => JSON.parse(raw).phase === 'begin')",
        timeout=8_000,
    )
    app.page.mouse.up()
    ptt_hold_begin = cast(
        dict[str, Any],
        app.page.evaluate(
            "() => window.__rtc.channel().sent.map((raw) => JSON.parse(raw)).find((m) => m.phase === 'begin')"
        ),
    )
    assert ptt_hold_begin.get("capture_mode") == "manual", ptt_hold_begin
    assert pipeline.reply_streams_for("ptt", ptt_hold_begin.get("capture_mode")) is True

    # Cancel/settle first turn cleanly before starting PTT tap.
    app.page.evaluate(
        """(turnId) => {
          captureRuntime.closeOpening(turnId);
          captureRuntime.ack({type: 'audio_turn_ack', turn_id: turnId, status: 'rejected', reason: 'empty'},
            window.__rtc.channel());
        }""",
        ptt_hold_begin["turn_id"],
    )
    app.page.wait_for_timeout(150)

    # 2. Quick < 200 ms touch tap cancels cleanly with no begin frame, and keyboard hold emits manual.
    before_tap = cast(int, app.page.evaluate("() => window.__rtc.channel().sent.length"))
    app.page.evaluate(
        """() => {
            const mic = document.getElementById('mic');
            for (const [type, buttons] of [['pointerdown', 1], ['pointerup', 0]]) {
                mic.dispatchEvent(new PointerEvent(type, {
                    pointerId: 1, pointerType: 'touch', isPrimary: true, button: 0, buttons,
                    clientY: 200, bubbles: true, cancelable: true,
                }));
            }
        }"""
    )
    app.page.wait_for_timeout(300)
    assert not app.page.evaluate(
        """(offset) => window.__rtc.channel().sent.slice(offset)
            .some((raw) => JSON.parse(raw).phase === 'begin')""",
        before_tap,
    )
    app.page.locator("#mic").focus()
    app.page.keyboard.down("Enter")
    try:
        app.page.wait_for_function(
            """(offset) => window.__rtc.channel().sent.slice(offset)
                .some((raw) => JSON.parse(raw).phase === 'begin')""",
            arg=before_tap,
            timeout=8_000,
        )
    finally:
        app.page.keyboard.up("Enter")
    ptt_key_begin = cast(
        dict[str, Any],
        app.page.evaluate(
            """(offset) => window.__rtc.channel().sent.slice(offset)
                .map((raw) => JSON.parse(raw)).find((m) => m.phase === 'begin')""",
            before_tap,
        ),
    )
    assert ptt_key_begin.get("capture_mode") == "manual", ptt_key_begin
    assert pipeline.reply_streams_for("ptt", ptt_key_begin.get("capture_mode")) is True

    app.page.evaluate(
        """(turnId) => {
          captureRuntime.closeOpening(turnId);
          captureRuntime.ack({type: 'audio_turn_ack', turn_id: turnId, status: 'rejected', reason: 'empty'},
            window.__rtc.channel());
        }""",
        ptt_key_begin["turn_id"],
    )
    app.page.wait_for_timeout(150)

    # 3. Hands-free turn via real detector onset on the mounted dock.
    before_hf = cast(int, app.page.evaluate("() => window.__rtc.channel().sent.length"))
    app.page.evaluate(
        """() => {
          document.dispatchEvent(new CustomEvent('therapy:hands-free', {detail: {enabled: true}}));
        }"""
    )
    app.page.wait_for_function("() => !pushToTalk && !!captureGraph?.source", timeout=8_000)
    app.page.evaluate(
        """() => {
          window.VoiceDock.effect({type: 'detector', edge: 'onset', nativeUs: 1_000_000, source: 1, sample: 160});
        }"""
    )
    app.page.wait_for_function(
        """(offset) => window.__rtc.channel().sent.slice(offset)
            .some((raw) => JSON.parse(raw).phase === 'begin')""",
        arg=before_hf,
        timeout=8_000,
    )
    hf_begin = cast(
        dict[str, Any],
        app.page.evaluate(
            """(offset) => window.__rtc.channel().sent.slice(offset)
                .map((raw) => JSON.parse(raw)).find((m) => m.phase === 'begin')""",
            before_hf,
        ),
    )
    assert hf_begin.get("capture_mode") == "hands_free", hf_begin
    assert pipeline.reply_streams_for("ptt", hf_begin.get("capture_mode")) is False
    assert pipeline.reply_streams_for("on", hf_begin.get("capture_mode")) is True


@pytest.mark.parametrize("dom_browser", ["chromium"], indirect=True)
def test_manual_ptt_hold_renews_user_speaking_floor_with_manual_capture_mode(
    app: AppHarness,
) -> None:
    """Field 2026-12-24: a manual PTT recording longer than USER_FLOOR_TTL_S (5 s) over
    HTTP upload (`voice_turn_upload_v1`) sends no intermediate data-channel chunks, so
    without `user_speaking` heartbeats the server's floor lease lapsed at 5 s and split
    replies out of order. Manual hold must renew `user_speaking` with
    `capture_mode: 'manual'` and release it on pointerup.
    """
    open_ramp_microphone(app, "worklet")
    go_live(app, "worklet")
    app.receive({
        "type": "session",
        "session_id": "test-session",
        "turns": [],
        "resumed": False,
        "voice_intakes": [],
        "capabilities": ["voice_turn_upload_v1"],
    })
    box = app.page.locator("#mic").bounding_box()
    assert box is not None
    cx, cy = box["x"] + box["width"] / 2, box["y"] + box["height"] / 2
    app.page.mouse.move(cx, cy)
    app.page.mouse.down()
    app.page.wait_for_function(
        "() => window.__rtc.channel().sent.some((raw) => JSON.parse(raw).phase === 'begin')",
        timeout=8_000,
    )
    # A repeated push-mode notification must not cancel a press already in that mode.
    app.page.evaluate("() => Companion.onMicMode('push')")
    # Hold past one heartbeat interval (2000 ms) so renewal is observed on the wire.
    app.page.wait_for_timeout(2500)
    app.page.mouse.up()
    app.page.wait_for_function(
        "() => window.__rtc.channel().sent.some((raw) => {"
        "  const m = JSON.parse(raw);"
        "  return m.type === 'user_speaking' && m.active === false;"
        "})",
        timeout=5_000,
    )
    sent = cast(
        list[dict[str, Any]],
        app.page.evaluate("() => window.__rtc.channel().sent.map((raw) => JSON.parse(raw))"),
    )
    begin = next(m for m in sent if m.get("type") == "audio_turn" and m.get("phase") == "begin")
    turn_id = begin["turn_id"]
    speaking = [m for m in sent if m.get("type") == "user_speaking" and m.get("turn_id") == turn_id]
    assert begin.get("capture_mode") == "manual", begin
    assert speaking, f"no user_speaking floor messages sent for manual hold: {sent}"
    assert speaking[0]["active"] is True
    assert speaking[0]["reason"] == "onset"
    assert speaking[0].get("capture_mode") == "manual"
    assert any(m["active"] is True and m["reason"] == "heartbeat" and m.get("capture_mode") == "manual" for m in speaking), speaking
    assert speaking[-1]["active"] is False
    assert speaking[-1]["reason"] == "endpoint"


@pytest.mark.parametrize("dom_browser", ["chromium"], indirect=True)
@pytest.mark.parametrize("kind", CAPTURE_KIND_PARAMS)
def test_released_manual_recording_renews_only_until_http_acceptance(app: AppHarness, kind: str) -> None:
    open_ramp_microphone(app, kind)
    go_live(app, kind)
    app.receive({
        "type": "session", "session_id": "test-session", "turns": [], "resumed": False,
        "voice_intakes": [], "capabilities": ["voice_turn_upload_v1"],
    })
    uploads: list[Route] = []
    app.page.route("**/api/sessions/*/voice-turns/*", lambda route: uploads.append(route))
    app.page.locator("#mic").hover()
    app.page.mouse.down()
    wait_for_phase(app, "begin")
    play(app, 8_000, 0)
    app.page.mouse.up()
    for _ in range(80):
        if uploads:
            break
        app.page.wait_for_timeout(100)
    assert len(uploads) == 1
    upload = uploads[0]
    assert any(upload.request.post_data_buffer or b"")
    turn_id = upload.request.url.split("?")[0].split("/")[-1]

    def messages() -> list[dict[str, object]]:
        return [
            m for m in app.sent_on_every_peer()
            if m.get("type") == "user_speaking" and m.get("turn_id") == turn_id
        ]

    app.page.wait_for_timeout(5_200)
    after_release = [m for m in messages() if m["active"] is False]
    assert after_release[0]["reason"] == "endpoint"
    assert len(after_release) >= 3, after_release
    assert all(m["reason"] == "sending" and m["capture_mode"] == "manual" for m in after_release[1:])
    assert [m["seq"] for m in messages()] == list(range(1, len(messages()) + 1))
    upload.fulfill(status=202, json={})
    app.page.wait_for_function("id => pendingDurableAudioTurns.has(id)", arg=turn_id, timeout=5_000)
    settled = messages()
    app.page.wait_for_timeout(2_300)
    assert messages() == settled
