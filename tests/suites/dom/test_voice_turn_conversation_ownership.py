"""Reliable voice turns retain the conversation where recording began."""

from __future__ import annotations

from typing import cast

import pytest

from tests.suites.dom.harness import AppHarness, as_replayed
from tests.suites.dom.ramp_microphone import open_ramp_microphone, play
from tests.suites.dom.voice_storage_observer import wait_for_storage_count
from tests.utils.page_waits import wait_for_async_predicate

pytestmark = pytest.mark.dom

SESSION_A = "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa"
SESSION_B = "bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb"


def _record_turn(app: AppHarness) -> tuple[str, list[dict[str, object]]]:
    """Record one complete turn and return its id and wire messages."""
    open_ramp_microphone(app)
    app.api["/api/offer"] = {**app.api["/api/offer"], "session_id": SESSION_A}
    app.start_conversation()
    app.open_channel()
    app.drive("connected")
    app.page.wait_for_function("(sessionId) => openSessionId === sessionId", arg=SESSION_A)
    app.page.evaluate(
        """() => document.dispatchEvent(
            new CustomEvent("therapy:voice-start", { detail: { mode: "tap" } }),
        )"""
    )
    play(app, 4_800, 0)
    app.page.evaluate(
        """() => document.dispatchEvent(
            new CustomEvent("therapy:voice-end", { detail: { cancelled: false } }),
        )"""
    )
    app.page.wait_for_function(
        """() => (window.__rtc.channel()?.sent || [])
            .map((raw) => JSON.parse(raw))
            .some((message) => message.type === "audio_turn"
                && message.phase === "end")""",
        timeout=8000,
    )
    messages = [
        message for message in app.sent() if message.get("type") == "audio_turn"
    ]
    turn_id = messages[0].get("turn_id")
    assert isinstance(turn_id, str)
    return turn_id, messages


def _wait_for_audio_turn_storage(app: AppHarness) -> None:
    """Wait until all queued IndexedDB writes have completed."""
    wait_for_async_predicate(
        app.page,
        """async () => {
            await audioTurnOutboxHydration;
            await Promise.all([...audioTurnStorageOperations.values()]);
            return audioTurnStorageOperations.size === 0;
        }""",
        timeout=3000,
    )


def _reconnect(app: AppHarness) -> None:
    """Replace the channel so every unacknowledged turn is resent."""
    peers_before = app.page.evaluate("() => window.__rtc.peers.length")
    app.close_channel()
    app.page.evaluate(
        "() => { startConversation().catch(observeConnectionRejection); }",
    )
    app.page.wait_for_function(
        "(count) => window.__rtc.peers.length > count",
        arg=peers_before,
        timeout=8_000,
    )
    app.await_connection_attempt()
    app.drive("connected")
    app.open_channel()


def _seed_session_backfill_controls(app: AppHarness) -> None:
    app.page.evaluate(
        """(sessionB) => {
          for (const [turnId, owner, session] of [
            ["foreign-turn", "another-conversation", null],
            ["already-bound-turn", conversationOwnershipToken, sessionB],
          ]) {
            const begin = {type:"audio_turn", phase:"begin", seq:0, rate:AUDIO_TURN_RATE, turn_id:turnId};
            if (session) begin.session_id = session;
            audioTurnOutbox.set(turnId, {
              turnId, ownershipToken:owner, sessionId:session, messages:[begin],
              pendingBubble:null, ackTimer:null, deliveryTimer:null, resolutionTimer:null,
              createdAt:Date.now(),
            });
          }
          rememberUnsentAudioTurnDraft({
            turn_id:"owned-draft", createdAt:Date.now(), rate:AUDIO_TURN_RATE,
            ownership_token:conversationOwnershipToken, session_id:null, pcm:new Int16Array([1]),
          });
        }""",
        SESSION_B,
    )


def _verify_session_backfill_controls(app: AppHarness) -> None:
    _wait_for_audio_turn_storage(app)
    observed = app.page.evaluate("""async () => {
      const foreign = audioTurnOutbox.get("foreign-turn");
      const bound = audioTurnOutbox.get("already-bound-turn");
      const draft = unsentAudioTurnDrafts.get("owned-draft").record;
      const db = await audioTurnStorageDatabase;
      const stored = await new Promise((resolve, reject) => {
        const request = db.transaction(AUDIO_TURN_DRAFT_STORE, "readonly")
          .objectStore(AUDIO_TURN_DRAFT_STORE).get("owned-draft");
        request.onsuccess = () => resolve(request.result);
        request.onerror = () => reject(request.error);
      });
      for (const id of ["foreign-turn","already-bound-turn"]) {
        const control = audioTurnOutbox.get(id);
        control.pendingBubble?.remove();
        clearAudioTurnTimers(control);
        audioTurnOutbox.delete(id);
      }
      forgetUnsentAudioTurnDraft("owned-draft");
      void deletePersistedAudioTurn("owned-draft");
      return {foreignSession:foreign.sessionId,
        foreignBeginSession:foreign.messages[0].session_id ?? null,
        boundSession:bound.sessionId, boundBeginSession:bound.messages[0].session_id,
        draftSession:draft.session_id, storedDraftSession:stored.session_id};
    }""")
    assert observed == {
        "foreignSession": None,
        "foreignBeginSession": None,
        "boundSession": SESSION_B,
        "boundBeginSession": SESSION_B,
        "draftSession": SESSION_A,
        "storedDraftSession": SESSION_A,
    }


def test_a_recorded_turn_begin_names_its_open_conversation(
    app: AppHarness,
) -> None:
    """The begin frame carries the server identity visible at record time."""
    _, messages = _record_turn(app)

    begin = messages[0]
    assert begin.get("phase") == "begin"
    assert begin.get("session_id") == SESSION_A
    assert all("session_id" not in message for message in messages[1:]), (
        "only the begin frame should carry conversation ownership"
    )


def test_a_rehydrated_turn_keeps_its_recording_conversation_after_switch(
    app: AppHarness,
) -> None:
    """A durable resend names A even after the screen has switched to B."""
    turn_id, original = _record_turn(app)
    if app.page.evaluate("() => !!captureGraph?.ledger"):
        wait_for_storage_count(app, 1)
        # Open B on a real replacement peer after a page restart, then return
        # to A. Rehydration must retain exact PCM and route without sending to B.
        app.reopen()
        app.api["/api/offer"] = {**app.api["/api/offer"], "session_id": SESSION_B}
        app.start_conversation()
        app.open_channel()
        app.drive("connected")
        app.page.evaluate("() => captureRuntime.ready")
        assert not any(m.get("turn_id") == turn_id for m in app.sent())
        wait_for_storage_count(app, 1)
        app.api["/api/offer"] = {**app.api["/api/offer"], "session_id": SESSION_A}
        _reconnect(app)
        app.page.wait_for_function("""id => (window.__rtc.channel()?.sent || []).map(JSON.parse)
            .some(m=>m.type==='audio_turn' && m.turn_id===id && m.phase==='end')""",
            arg=turn_id, timeout=8000)
        assert [m for m in app.sent() if m.get("turn_id") == turn_id] == as_replayed(original)
        return
    _wait_for_audio_turn_storage(app)

    resent = app.page.evaluate(
        """async ({ turnId, sessionB }) => {
            setOpenSession(sessionB);
            window.__rtc.channel().sent.length = 0;
            queuedAudioTurns.length = 0;
            audioTurnOutbox.clear();
            await rehydrateAudioTurnOutbox();
            return (window.__rtc.channel().sent || [])
                .map((raw) => JSON.parse(raw))
                .filter((message) => message.type === "audio_turn"
                    && message.turn_id === turnId);
        }""",
        {"turnId": turn_id, "sessionB": SESSION_B},
    )
    messages = cast("list[dict[str, object]]", resent)

    assert messages
    assert messages[0].get("phase") == "begin"
    assert messages[0].get("session_id") == SESSION_A
    assert messages[0].get("session_id") != SESSION_B


def test_a_turn_recorded_before_the_greeting_is_resent_to_that_conversation(
    app: AppHarness,
) -> None:
    """Learning a new session id binds its already-recorded turn before resend."""
    open_ramp_microphone(app)
    app.hang("/api/offer")
    app.begin_conversation()
    app.page.evaluate("() => { void startVoiceInput(); }")
    app.page.wait_for_function(
        """() => captureGraph?.kind === "mstp" && captureSource !== null""",
        timeout=8_000,
    )
    native = app.page.evaluate("() => !!captureGraph.ledger")
    if native:
        app.page.evaluate("""() => {
          const pending = new Map();
          captureGraph.worker.addEventListener('message',({data})=>{
            if(data.type==='effect-start' && data.effect.type==='publication'){
              pending.set(data.id,data.effect);
            } else if(data.type==='effect-end' && pending.has(data.id)){
              window.__coldTurn = pending.get(data.id);
              pending.delete(data.id);
            }
          });
        }""")
    app.page.evaluate(
        """() => document.dispatchEvent(
            new CustomEvent("therapy:voice-start", { detail: { mode: "tap" } }),
        )"""
    )
    play(app, 4_800, 0)
    app.page.evaluate(
        """() => document.dispatchEvent(
            new CustomEvent("therapy:voice-end", { detail: { cancelled: false } }),
        )"""
    )
    if native:
        app.page.wait_for_function("() => window.__coldTurn?.pcm.length > 0", timeout=5000)
        proved = app.page.evaluate("""() => ({
          id:__coldTurn.id, session:__coldTurn.session, owner:__coldTurn.owner,
          activeOwner:conversationOwnershipToken
        })""")
        assert proved["session"] is None
        assert proved["owner"] == proved["activeOwner"]
        assert all(m.get("type") != "audio_turn" for m in app.sent_on_every_peer())
        _seed_session_backfill_controls(app)
        app.api["/api/offer"] = {**app.api["/api/offer"], "session_id": SESSION_A}
        app.answer_held("/api/offer", app.api["/api/offer"])
        app.await_connection_attempt()
        _verify_session_backfill_controls(app)
        app.drive("connected")
        app.open_channel()
        app.page.wait_for_function("""id => (window.__rtc.channel()?.sent || []).map(JSON.parse)
          .some(m=>m.type==='audio_turn' && m.turn_id===id && m.phase==='end')""",
          arg=proved["id"], timeout=8000)
        original = [m for m in app.sent() if m.get("type") == "audio_turn" and m.get("turn_id") == proved["id"]]
        assert original[0]["phase"] == "begin"
        assert original[0]["session_id"] == SESSION_A
        assert any(m["phase"] == "chunk" and m.get("pcm") for m in original)
        wait_for_storage_count(app, 1)
        assert app.page.evaluate("""async id => (await captureRecoveryStore.publications())
          .find(row=>row.id===id)?.session""", proved["id"]) == SESSION_A
        _reconnect(app)
        app.page.wait_for_function("""id => (window.__rtc.channel()?.sent || []).map(JSON.parse)
          .some(m=>m.type==='audio_turn' && m.turn_id===id && m.phase==='end')""",
          arg=proved["id"], timeout=8000)
        assert [m for m in app.sent() if m.get("turn_id") == proved["id"]] == original
        return
    app.page.wait_for_function(
        """() => [...audioTurnOutbox.values()].some(
            (entry) => entry.messages.at(-1)?.phase === "end",
        )""",
        timeout=30_000,
    )
    pending = cast(
        "dict[str, object]",
        app.page.evaluate(
            """() => {
                const entry = [...audioTurnOutbox.values()].find(
                    (candidate) => candidate.messages.at(-1)?.phase === "end",
                );
                return { turnId: entry.turnId, begin: entry.messages[0] };
            }"""
        ),
    )
    turn_id = pending["turnId"]
    begin = cast("dict[str, object]", pending["begin"])
    assert begin.get("session_id") is None
    app.page.evaluate(
        """(sessionB) => {
            const template = [...audioTurnOutbox.values()][0];
            audioTurnOutbox.set("foreign-turn", {
                ...template,
                turnId: "foreign-turn",
                ownershipToken: "another-conversation",
                sessionId: null,
                messages: [{
                    type: "audio_turn", phase: "begin", seq: 0,
                    rate: AUDIO_TURN_RATE, turn_id: "foreign-turn",
                }],
            });
            audioTurnOutbox.set("already-bound-turn", {
                ...template,
                turnId: "already-bound-turn",
                sessionId: sessionB,
                messages: [{
                    type: "audio_turn", phase: "begin", seq: 0,
                    rate: AUDIO_TURN_RATE, turn_id: "already-bound-turn",
                    session_id: sessionB,
                }],
            });
            rememberUnsentAudioTurnDraft({
                turn_id: "owned-draft",
                createdAt: Date.now(),
                rate: AUDIO_TURN_RATE,
                ownership_token: conversationOwnershipToken,
                session_id: null,
                pcm: new Int16Array([1]),
            });
        }""",
        SESSION_B,
    )

    answer: dict[str, object] = {
        "pc_id": "test-pc",
        "sdp": "v=0\r\no=- 0 0 IN IP4 127.0.0.1\r\ns=-\r\n",
        "type": "answer",
        "session_id": SESSION_A,
        "turns": [],
        "resumed": False,
    }
    app.api["/api/offer"] = answer
    app.answer_held("/api/offer", answer)
    app.await_connection_attempt()
    _wait_for_audio_turn_storage(app)
    ownership = cast(
        "dict[str, object]",
        app.page.evaluate(
            """async (turnId) => {
                const foreign = audioTurnOutbox.get("foreign-turn");
                const bound = audioTurnOutbox.get("already-bound-turn");
                const draft = unsentAudioTurnDrafts.get("owned-draft").record;
                const database = await audioTurnStorageDatabase;
                const readStored = (storeName, id) => new Promise((resolve) => {
                    const request = database
                        .transaction(storeName, "readonly")
                        .objectStore(storeName)
                        .get(id);
                    request.onsuccess = () => resolve(request.result);
                });
                const storedTurn = await readStored(AUDIO_TURN_OUTBOX_STORE, turnId);
                const storedDraft = await readStored(
                    AUDIO_TURN_DRAFT_STORE,
                    "owned-draft",
                );
                audioTurnOutbox.delete("foreign-turn");
                audioTurnOutbox.delete("already-bound-turn");
                forgetUnsentAudioTurnDraft("owned-draft");
                void deletePersistedAudioTurn("owned-draft");
                return {
                    foreignSession: foreign.sessionId,
                    foreignBeginSession: foreign.messages[0].session_id ?? null,
                    boundSession: bound.sessionId,
                    boundBeginSession: bound.messages[0].session_id,
                    draftSession: draft.session_id,
                    storedDraftSession: storedDraft.session_id,
                    storedTurnSession: storedTurn.session_id,
                    storedBeginSession: storedTurn.messages[0].session_id,
                };
            }""",
            turn_id,
        ),
    )
    assert ownership == {
        "foreignSession": None,
        "foreignBeginSession": None,
        "boundSession": SESSION_B,
        "boundBeginSession": SESSION_B,
        "draftSession": SESSION_A,
        "storedDraftSession": SESSION_A,
        "storedTurnSession": SESSION_A,
        "storedBeginSession": SESSION_A,
    }
    app.drive("connected")
    app.open_channel()
    app.page.wait_for_function(
        """() => (window.__rtc.channel()?.sent || [])
            .map((raw) => JSON.parse(raw))
            .some((message) => message.type === "audio_turn"
                && message.phase === "end")""",
        timeout=8_000,
    )
    app.receive(
        {
            "type": "session",
            "session_id": SESSION_A,
            "turns": [],
            "resumed": False,
        }
    )
    app.page.wait_for_function("(sessionId) => openSessionId === sessionId", arg=SESSION_A)
    _reconnect(app)

    resent = [
        message
        for message in app.sent()
        if message.get("type") == "audio_turn" and message.get("turn_id") == turn_id
    ]
    assert resent
    assert resent[0].get("phase") == "begin"
    assert resent[0].get("session_id") == SESSION_A
