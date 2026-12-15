"""DOM regressions for Wave 0 waiting subline layout and v62 upload barrier."""

from __future__ import annotations

import os
from typing import cast

import pytest

from tests.suites.dom.harness import AppHarness

pytestmark = pytest.mark.dom


def _connect_live(app: AppHarness) -> None:
    app.start_conversation()
    app.drive("connected")
    app.open_channel()
    app.page.wait_for_function("() => isActiveChannel()")


def test_waiting_subline_renders_visibly_inside_chat_across_widths_and_locales(
    app: AppHarness,
) -> None:
    """W0-4 UI: waiting subline is visible inside #chat at 320-414px and 1024px in EN/ES/PT."""
    _connect_live(app)
    app.page.evaluate("() => sendText('My typed question')")
    for width in (320, 360, 375, 390, 414, 1024):
        app.page.set_viewport_size({"width": width, "height": 844})
        for lang in ("en", "pt", "es"):
            app.page.evaluate("(l) => I18n.setLocale(l)", lang)
            app.receive(
                {"type": "turn_waiting", "turn_id": 2, "reason": "voice_transcribing"}
            )
            metrics = cast(
                dict[str, object],
                app.page.evaluate(
                    """() => {
                        const sub = document.querySelector('.msg-waiting-subline[data-turn-waiting="true"]');
                        const chat = document.getElementById('chat');
                        if (!sub || !chat) return { found: false };
                        const sb = sub.getBoundingClientRect();
                        const cb = chat.getBoundingClientRect();
                        return {
                            found: true,
                            text: sub.textContent,
                            width: sb.width,
                            height: sb.height,
                            insideX: sb.left >= cb.left - 1 && sb.right <= cb.right + 1,
                            insideViewport: sb.right <= window.innerWidth + 1,
                            turnState: Turn.state,
                        };
                    }"""
                ),
            )
            assert metrics["found"] is True
            assert isinstance(metrics["text"], str)
            assert len(metrics["text"]) > 5
            assert cast(float, metrics["width"]) > 40
            assert cast(float, metrics["height"]) > 10
            assert metrics["insideX"] is True
            assert metrics["insideViewport"] is True
            assert metrics["turnState"] == "transcribing"

    # Clearing turn 2 must keep the indicator visible while turn 3 is still waiting.
    app.receive({"type": "turn_waiting", "turn_id": 3, "reason": "voice_transcribing"})
    app.receive({"type": "turn_waiting", "turn_id": 2, "reason": None})
    assert (
        app.page.locator(".msg-waiting-subline[data-turn-waiting='true']").count() == 1
    )
    app.receive({"type": "turn_waiting", "turn_id": 3, "reason": None})
    assert (
        app.page.locator(".msg-waiting-subline[data-turn-waiting='true']").count() == 0
    )


def test_v62_upload_barrier_preserves_draft_fifo_session_naming_and_rejections(
    app: AppHarness,
) -> None:
    """W0-4 v62 UI: upload barrier keeps next draft, preserves FIFO on drop, binds session name, no unhandled rejection."""
    if os.environ.get("THERAPY_DOM_CAPTURE_V61") == "1":
        pytest.skip("v62 HTTP voice upload barrier does not exist in legacy v61 bundle")
    _connect_live(app)
    page = app.page

    # 1. Next unfinished draft survives delayed send after upload resolves.
    page.evaluate(
        """() => {
            window.originalFetch = window.fetch;
            window.fetch = (url, opts) => String(url).includes('/voice-turns/')
                ? new Promise((ok) => { window.finishUpload = () => ok(new Response(null, { status: 202 })); })
                : window.originalFetch(url, opts);
            void postReleasedTurn({
                id: 'w0-earlier',
                session: openSessionId || 'test-sess',
                pcm: new Uint8Array(100),
                accountId: voiceAccountId(),
            });
        }"""
    )
    app.type_message("First held question")
    assert not any(m.get("type") == "user_text" for m in app.sent())
    page.locator("#text").evaluate(
        "(e) => { e.value = 'Next unfinished draft'; e.dispatchEvent(new Event('input', { bubbles: true })); }"
    )
    page.evaluate("() => finishUpload()")
    page.wait_for_function("() => !inFlightVoiceUploads.size")
    assert page.locator("#text").input_value() == "Next unfinished draft"
    assert any(
        m.get("type") == "user_text" and m.get("text") == "First held question"
        for m in app.sent()
    )

    # 2. Failed voice upload causes zero unhandled promise rejections.
    page.evaluate(
        """() => {
            window.rejectionEvents = [];
            window.addEventListener('unhandledrejection', (e) => {
                window.rejectionEvents.push(String(e.reason));
                e.preventDefault();
            });
            window.fetch = (url, opts) => String(url).includes('/voice-turns/')
                ? Promise.reject(new TypeError('offline upload'))
                : window.originalFetch(url, opts);
            return postReleasedTurn({
                id: 'w0-fail',
                session: openSessionId || 'test-sess',
                pcm: new Uint8Array(100),
                accountId: voiceAccountId(),
            });
        }"""
    )
    page.wait_for_timeout(50)
    assert page.evaluate("() => rejectionEvents.length") == 0

    # 3. Disconnect during upload barrier keeps strict FIFO queue order.
    page.evaluate(
        """() => {
            window.fetch = (url, opts) => String(url).includes('/voice-turns/')
                ? new Promise((ok) => { window.finishFifo = () => ok(new Response(null, { status: 202 })); })
                : window.originalFetch(url, opts);
            void postReleasedTurn({
                id: 'w0-fifo',
                session: openSessionId,
                pcm: new Uint8Array(100),
                accountId: voiceAccountId(),
            });
            sendText('First typed');
        }"""
    )
    app.close_channel()
    page.evaluate(
        "() => document.dispatchEvent(new CustomEvent('therapy:text-submit', { detail: { text: 'Second typed' } }))"
    )
    page.evaluate("() => finishFifo()")
    page.wait_for_function("() => !inFlightVoiceUploads.size")
    assert page.evaluate("() => queuedMessages.map((x) => x.text)") == [
        "First typed",
        "Second typed",
    ]


def test_waiting_subline_binds_per_turn_and_clears_on_session_switch(
    app: AppHarness,
) -> None:
    """R2 P1 UI: waiting subline attaches to the addressed turn bubble and clears on conversation switch."""
    _connect_live(app)
    prev_session = app.page.evaluate("() => openSessionId")
    app.type_message("Q2 earlier")
    app.type_message("Q3 later")
    app.receive(
        {"type": "transcript", "role": "user", "modality": "text", "text": "Q2 earlier", "language": "en", "row_id": 2}
    )
    app.receive(
        {"type": "transcript", "role": "user", "modality": "text", "text": "Q3 later", "language": "en", "row_id": 3}
    )
    app.receive(
        {"type": "turn_waiting", "session_id": prev_session, "turn_id": 2, "reason": "voice_transcribing"}
    )
    first_anchor = app.page.locator(".msg-waiting-subline").evaluate(
        "(e) => e.previousElementSibling.textContent"
    )
    assert "Q2 earlier" in str(first_anchor)
    app.receive(
        {"type": "turn_waiting", "session_id": prev_session, "turn_id": 3, "reason": "voice_transcribing"}
    )
    app.receive(
        {"type": "turn_waiting", "session_id": prev_session, "turn_id": 3, "reason": None}
    )
    after_clear = app.page.locator(".msg-waiting-subline").evaluate(
        "(e) => e.previousElementSibling.textContent"
    )
    assert "Q2 earlier" in str(after_clear)

    # Switching to a new conversation must drop prior session's waiting turn state.
    prior_peers = app.page.evaluate("() => window.__rtc.peers.length")
    app.api["/api/voice/disconnect"] = {"ok": True}
    app.api["/api/offer"] = {**app.api["/api/offer"], "session_id": None}
    app.page.evaluate("async () => { await switchConversation({ newSession: true }); }")
    app.page.wait_for_function(
        "(count) => window.__rtc.peers.length > count && connectionAttempt === null",
        arg=prior_peers,
    )
    app.drive("connected")
    app.open_channel()
    app.page.wait_for_function("() => isActiveChannel()")
    app.receive(
        {"type": "session", "session_id": "next-session", "pc_id": app.peer_id(), "resumed": False, "turns": []}
    )
    app.type_message("fresh-Q")
    app.receive(
        {"type": "turn_waiting", "session_id": "next-session", "turn_id": 82, "reason": "voice_transcribing"}
    )
    app.receive(
        {"type": "turn_waiting", "session_id": "next-session", "turn_id": 82, "reason": None}
    )
    assert app.page.locator(".msg-waiting-subline").count() == 0


def test_v62_foreign_upload_does_not_block_unnamed_conversation(
    app: AppHarness,
) -> None:
    """R2 P2 UI: an upload for a prior named session never blocks text on a fresh unnamed v62 channel."""
    if os.environ.get("THERAPY_DOM_CAPTURE_V61") == "1":
        pytest.skip("v62 HTTP voice upload barrier does not exist in legacy v61 bundle")
    from tests.suites.dom.test_a_message_finished_as_its_channel_opens_stays_in_its_conversation import (
        _a_fresh_conversation,  # pyright: ignore[reportPrivateUsage]
    )

    _a_fresh_conversation(app)
    app.drive("connected")
    app.open_channel()
    app.page.wait_for_function("() => isActiveChannel()")
    app.page.evaluate(
        """() => {
            const orig = window.fetch;
            window.fetch = (url, opts) => String(url).includes('/voice-turns/')
                ? new Promise((ok) => { window.finishForeign = () => ok(new Response(null, { status: 202 })); })
                : orig(url, opts);
            void postKeptRecording({
                id: 'older-foreign',
                session: 'previous-session',
                pcm: new Uint8Array(100),
                accountId: voiceAccountId(),
            });
            sendText('sent on fresh unnamed channel');
        }"""
    )
    assert any(m.get("type") == "user_text" and m.get("text") == "sent on fresh unnamed channel" for m in app.sent())
    app.page.evaluate("() => finishForeign()")


def test_waiting_subline_anchors_to_unanswered_bubble_after_production_typed_echo(
    app: AppHarness,
) -> None:
    """R3 P1 UI: production-shaped typed echoes (without row id) still anchor waiting subline to the unanswered question."""
    _connect_live(app)
    sid = app.page.evaluate("() => openSessionId")
    for text in ("Can we talk about yesterday?", "What should I do next?"):
        app.type_message(text)
        app.receive(
            {"type": "transcript", "role": "user", "text": text, "language": "en", "modality": "text"}
        )
        if text.startswith("Can"):
            app.receive(
                {
                    "type": "transcript",
                    "role": "assistant",
                    "text": "What part would you like to start with?",
                    "language": "en",
                    "modality": "text",
                }
            )
    app.receive(
        {"type": "turn_waiting", "session_id": sid, "turn_id": 3, "reason": "voice_transcribing"}
    )
    anchor_text = app.page.locator(".msg-waiting-subline").evaluate(
        "(e) => e.previousElementSibling.textContent"
    )
    assert anchor_text == "What should I do next?"
    app.receive({"type": "turn_waiting", "session_id": sid, "turn_id": 3, "reason": None})
    assert app.page.locator(".msg-waiting-subline").count() == 0


def test_waiting_subline_skips_voice_placeholder_and_keeps_fifo_across_rapid_sends(
    app: AppHarness,
) -> None:
    """R4 P1 UI: waiting subline never attaches to a pending recording bubble and keeps FIFO order across two rapid typed sends."""
    from tests.suites.dom.test_the_app_stops_asking_once_the_server_has_my_message import (
        _i_speak_one_message,  # pyright: ignore[reportPrivateUsage]
        _the_server_says_it_has_it,  # pyright: ignore[reportPrivateUsage]
    )

    # 1. Pending voice recording placeholder must not capture the typed question's waiting subline.
    voice_turn_id = _i_speak_one_message(app)
    _the_server_says_it_has_it(app, voice_turn_id)
    sid = app.page.evaluate("() => openSessionId")
    words = "What should I do next?"
    app.type_message(words)
    app.receive(
        {"type": "transcript", "role": "user", "modality": "text", "text": words, "language": "en"}
    )
    app.receive(
        {"type": "turn_waiting", "session_id": sid, "turn_id": 2, "reason": "voice_transcribing"}
    )
    anchored = app.page.locator(".msg-waiting-subline").evaluate(
        "(el) => el.previousElementSibling.textContent"
    )
    assert anchored == words
    app.receive({"type": "turn_waiting", "session_id": sid, "turn_id": 2, "reason": None})

    # 2. Two rapid typed sends before first echo still attach turn 11 to the first typed question.
    app.receive(
        {"type": "transcript", "role": "assistant", "modality": "text", "text": "Done.", "language": "en"}
    )
    app.type_message("First typed question")
    app.type_message("Second typed question")
    for turn_num, text in ((11, "First typed question"), (12, "Second typed question")):
        app.receive(
            {"type": "transcript", "role": "user", "modality": "text", "text": text, "language": "en"}
        )
        app.receive(
            {"type": "turn_waiting", "session_id": sid, "turn_id": turn_num, "reason": "voice_transcribing"}
        )
    app.receive({"type": "turn_waiting", "session_id": sid, "turn_id": 12, "reason": None})
    remaining_anchor = app.page.locator(".msg-waiting-subline").evaluate(
        "(el) => el.previousElementSibling.textContent"
    )
    assert remaining_anchor == "First typed question"
    app.receive({"type": "turn_waiting", "session_id": sid, "turn_id": 11, "reason": None})

    # 3. R5 P2 #7: waiting notice overtaking echoes never labels the wrong bubble while ambiguous,
    #    then binds to the exact bubble once row_id echoes arrive (both Q2 and Q1 orderings).
    app.receive(
        {"type": "transcript", "role": "assistant", "modality": "text", "text": "Next.", "language": "en"}
    )
    app.type_message("Question one")
    app.type_message("Question two")
    app.receive(
        {"type": "turn_waiting", "session_id": sid, "turn_id": 22, "reason": "voice_transcribing"}
    )
    assert app.page.locator(".msg-waiting-subline").count() == 0
    assert app.page.locator("#status").text_content()
    app.receive(
        {"type": "transcript", "role": "user", "modality": "text", "text": "Question one", "language": "en", "row_id": 21}
    )
    app.receive(
        {"type": "transcript", "role": "user", "modality": "text", "text": "Question two", "language": "en", "row_id": 22}
    )
    after = app.page.locator(".msg-waiting-subline").evaluate(
        "(el) => el.previousElementSibling.textContent"
    )
    assert after == "Question two"
    app.receive({"type": "turn_waiting", "session_id": sid, "turn_id": 22, "reason": None})

    # Production turn_waiting carrying unique text binds immediately even before echoes.
    app.receive(
        {"type": "transcript", "role": "assistant", "modality": "text", "text": "Another.", "language": "en"}
    )
    app.type_message("Alpha question")
    app.type_message("Beta question")
    app.receive(
        {
            "type": "turn_waiting",
            "session_id": sid,
            "turn_id": 32,
            "text": "Beta question",
            "reason": "voice_transcribing",
        }
    )
    before_text_matched = app.page.locator(".msg-waiting-subline").evaluate(
        "(el) => el.previousElementSibling.textContent"
    )
    assert before_text_matched == "Beta question"
    app.receive({"type": "turn_waiting", "session_id": sid, "turn_id": 32, "reason": None})

    # 4. R6 P2 #6: voice transcript with identical words never consumes the optimistic typed echo.
    app.receive(
        {"type": "transcript", "role": "assistant", "modality": "text", "text": "Ready.", "language": "en"}
    )
    same_words = "Are you there?"
    app.type_message(same_words)
    app.page.locator(".msg.user[data-typed-turn]").last.evaluate(
        "(el) => { el.dataset.optimisticMarker = 'typed'; }"
    )
    peer_id = app.page.evaluate("() => peerConnectionId")
    app.receive(
        {
            "type": "transcript",
            "role": "user",
            "modality": "voice",
            "turn_id": "voice-same-words",
            "has_audio": True,
            "id": 41,
            "language": "en",
            "text": same_words,
            "session_id": sid,
            "pc_id": peer_id,
        }
    )
    app.receive(
        {
            "type": "transcript",
            "role": "user",
            "modality": "text",
            "row_id": 42,
            "language": "en",
            "text": same_words,
        }
    )
    rows_state = app.page.locator(".msg.user").evaluate_all(
        "(els) => els.map((e) => [e.dataset.turnId || null, e.dataset.optimisticMarker || null, Boolean(e.dataset.audioUrl)])"
    )
    assert ["41", None, True] in rows_state
    assert ["42", "typed", False] in rows_state

    # 5. R6 P2 #7: expired 30-second echo timer on Q1 never causes Q2 duplicate notice to label Q1.
    app.receive(
        {"type": "transcript", "role": "assistant", "modality": "text", "text": "Next.", "language": "en"}
    )
    app.type_message("Which one?")
    app.page.locator(".msg.user[data-typed-turn]").last.evaluate(
        "(el) => el.removeAttribute('data-awaiting-echo')"
    )
    app.type_message("Which one?")
    app.receive(
        {
            "type": "turn_waiting",
            "session_id": sid,
            "turn_id": 52,
            "text": "Which one?",
            "reason": "voice_transcribing",
        }
    )
    assert app.page.locator(".msg-waiting-subline").count() == 0
    app.receive({"type": "turn_waiting", "session_id": sid, "turn_id": 52, "reason": None})

    # 6. R7 P2 #8: legacy row-ID-less echo on Q1 never lets Q2 duplicate waiting notice label Q1.
    app.receive(
        {"type": "transcript", "role": "assistant", "modality": "text", "text": "Legacy.", "language": "en"}
    )
    app.type_message("Can we go back?")
    app.receive(
        {"type": "transcript", "role": "user", "modality": "text", "text": "Can we go back?", "language": "en"}
    )
    app.type_message("Can we go back?")
    app.receive(
        {
            "type": "turn_waiting",
            "session_id": sid,
            "turn_id": 62,
            "text": "Can we go back?",
            "reason": "voice_transcribing",
        }
    )
    assert app.page.locator(".msg-waiting-subline").count() == 0
    app.receive({"type": "turn_waiting", "session_id": sid, "turn_id": 62, "reason": None})

    # 7. R7 P2 #5: voice transcript with production presentation_seq still settles above later typed bubble.
    app.receive(
        {"type": "transcript", "role": "assistant", "modality": "text", "text": "Order.", "language": "en"}
    )
    app.page.evaluate(
        """() => {
            const entry = {
                turnId: "voice-order-1",
                sessionId: openSessionId,
                pendingSince: performance.now(),
                ackTimer: null,
                resolutionTimer: null,
            };
            audioTurnOutbox.set(entry.turnId, entry);
            ensurePendingAudioTurnBubble(entry);
        }"""
    )
    app.receive({"type": "audio_turn_received", "turn_id": "voice-order-1"})
    app.type_message("Did you hear me?")
    app.receive(
        {
            "type": "transcript",
            "role": "user",
            "modality": "text",
            "row_id": 72,
            "language": "en",
            "text": "Did you hear me?",
        }
    )
    app.receive(
        {
            "type": "transcript",
            "role": "user",
            "modality": "voice",
            "turn_id": "voice-order-1",
            "has_audio": True,
            "id": 73,
            "presentation_seq": 1,
            "language": "en",
            "text": "I named him Thor.",
            "session_id": sid,
            "pc_id": peer_id,
        }
    )
    order_ids = app.page.locator(".msg.user").evaluate_all(
        "(els) => els.slice(-2).map((e) => e.dataset.turnId || null)"
    )
    assert order_ids == ["73", "72"]

    # 8. R8 P2 #5: recording placeholder + typed question + intervening assistant reply (pseq=3)
    #    followed by voice transcript (pseq=1) renders [voice, typed, assistant].
    app.page.evaluate(
        """() => {
            const entry = {
                turnId: "voice-order-2",
                sessionId: openSessionId,
                pendingSince: performance.now(),
                ackTimer: null,
                resolutionTimer: null,
            };
            audioTurnOutbox.set(entry.turnId, entry);
            ensurePendingAudioTurnBubble(entry);
        }"""
    )
    app.receive({"type": "audio_turn_received", "turn_id": "voice-order-2"})
    app.type_message("Did you hear that one?")
    app.receive(
        {
            "type": "transcript",
            "role": "user",
            "modality": "text",
            "row_id": 82,
            "language": "en",
            "text": "Did you hear that one?",
        }
    )
    app.receive(
        {
            "type": "transcript",
            "role": "assistant",
            "modality": "text",
            "id": 83,
            "presentation_seq": 3,
            "language": "en",
            "text": "Your recording is still being transcribed.",
            "session_id": sid,
            "pc_id": peer_id,
        }
    )
    app.receive(
        {
            "type": "transcript",
            "role": "user",
            "modality": "voice",
            "turn_id": "voice-order-2",
            "has_audio": True,
            "id": 84,
            "presentation_seq": 1,
            "language": "en",
            "text": "Here is the second recording.",
            "session_id": sid,
            "pc_id": peer_id,
        }
    )
    tail_ids = app.page.locator("#chat .msg[data-turn-id]").evaluate_all(
        "(els) => els.slice(-3).map((e) => e.dataset.turnId)"
    )
    assert tail_ids == ["84", "82", "83"]

    # 9. R8 P2 #6: switching conversations before an old typed echo arrives never lets that
    #    obsolete pending echo steal a row ID in the new conversation.
    dup_words = "Could we talk?"
    app.type_message(dup_words)
    prev_peers = app.page.evaluate("() => window.__rtc.peers.length")
    app.api["/api/voice/disconnect"] = {"ok": True}
    app.api["/api/offer"] = {**app.api["/api/offer"], "session_id": None}
    app.page.evaluate("async () => { await switchConversation({newSession: true}); }")
    app.page.wait_for_function(
        "(n) => window.__rtc.peers.length > n && connectionAttempt === null",
        arg=prev_peers,
    )
    app.drive("connected")
    app.open_channel()
    app.page.wait_for_function("() => isActiveChannel()")
    app.receive(
        {
            "type": "session",
            "session_id": "next-session-r8",
            "pc_id": app.peer_id(),
            "resumed": False,
            "turns": [],
        }
    )
    for row_num in (91, 92):
        app.type_message(dup_words)
        app.receive(
            {
                "type": "transcript",
                "role": "user",
                "modality": "text",
                "row_id": row_num,
                "language": "en",
                "text": dup_words,
                "session_id": "next-session-r8",
                "pc_id": app.peer_id(),
            }
        )
    app.receive(
        {
            "type": "turn_waiting",
            "session_id": "next-session-r8",
            "turn_id": 92,
            "reason": "voice_transcribing",
            "text": dup_words,
        }
    )
    switched_ids = app.page.locator(".msg.user[data-typed-turn]").evaluate_all(
        "(els) => els.map((e) => e.dataset.turnId || null)"
    )
    switched_anchor = app.page.locator(".msg-waiting-subline").evaluate_all(
        "(els) => els.map((e) => Array.from(document.querySelectorAll('.msg.user[data-typed-turn]')).indexOf(e.previousElementSibling) + 1)"
    )
    assert switched_ids == ["91", "92"]
    assert switched_anchor == [2]

    # 10. R9 P2 #3 (a): restored processing voice intake at position 1 after durable Q(2) & A(3)
    #     places the arriving voice transcript(4, pseq=1) ahead of Q(2) and A(3), matching reopen.
    restored_sid = "resume-r9-processing"
    app.page.evaluate("() => { resetTranscript(true); historyLoaded = false; }")
    q_r9 = {
        "id": 2, "session_id": restored_sid, "role": "user", "text": "Did you hear my recording?",
        "modality": "text", "language": "en", "presentation_seq": 2,
    }
    a_r9 = {
        "id": 3, "session_id": restored_sid, "role": "assistant", "text": "I will answer what you typed.",
        "modality": "text", "language": "en", "presentation_seq": 3,
    }
    v_r9 = {
        "id": 4, "session_id": restored_sid, "role": "user", "text": "I named him Thor.",
        "modality": "voice", "language": "en", "presentation_seq": 1,
        "turn_id": "waiting-r9", "has_audio": True,
    }
    app.receive({
        "type": "session", "session_id": restored_sid, "resumed": True,
        "turns": [q_r9, a_r9],
        "voice_intakes": [{"turn_id": "waiting-r9", "session_id": restored_sid, "ordinal": 1, "status": "processing", "outcome": None, "revision": 1}],
    })
    assert app.page.locator("[data-client-turn-id='waiting-r9'][data-voice-pending]").count() == 1
    app.receive({"type": "transcript", **v_r9})
    live_restored_ids = app.page.locator("#chat .msg[data-turn-id]").evaluate_all(
        "(els) => els.map((e) => e.dataset.turnId)"
    )
    assert live_restored_ids == ["4", "2", "3"]

    # 11. R9 P2 #3 (b): mixed live order: pending recording + earlier reply(11, pseq=1) +
    #     optimistic typed Q(13) + arriving voice(12, pseq=2) renders ["11", "12", "13"].
    app.page.evaluate("() => { resetTranscript(true); historyLoaded = false; }")
    app.receive({"type": "session", "session_id": "mixed-r9", "resumed": False, "turns": []})
    app.page.evaluate(
        """() => {
            const entry = {
                turnId: "voice-mixed-r9",
                sessionId: openSessionId,
                pendingSince: performance.now(),
                ackTimer: null,
                resolutionTimer: null,
            };
            audioTurnOutbox.set(entry.turnId, entry);
            ensurePendingAudioTurnBubble(entry);
        }"""
    )
    app.receive({"type": "audio_turn_received", "turn_id": "voice-mixed-r9"})
    cur_peer = app.peer_id()
    app.receive({
        "type": "transcript", "role": "assistant", "modality": "text", "language": "en",
        "session_id": "mixed-r9", "pc_id": cur_peer, "id": 11, "presentation_seq": 1,
        "text": "An earlier answer.",
    })
    app.type_message("Did you get that?")
    app.receive({
        "type": "transcript", "role": "user", "modality": "text", "language": "en",
        "session_id": "mixed-r9", "pc_id": cur_peer, "row_id": 13, "text": "Did you get that?",
    })
    app.receive({
        "type": "transcript", "role": "user", "modality": "voice", "language": "en",
        "session_id": "mixed-r9", "pc_id": cur_peer, "id": 12, "presentation_seq": 2,
        "turn_id": "voice-mixed-r9", "has_audio": True, "text": "Here is my recording.",
    })
    mixed_ids = app.page.locator("#chat .msg[data-turn-id]").evaluate_all(
        "(els) => els.map((e) => e.dataset.turnId)"
    )
    assert mixed_ids == ["11", "12", "13"]

    # 12. R9 P2 #5: lost typed echo + same-session reconnect reconciles against offer history
    #     instead of duplicating the optimistic bubble.
    reconn_sid = "reconnect-r9"
    reconn_words = "Can I ask you the same question?"
    app.page.evaluate("() => { resetTranscript(true); historyLoaded = false; }")
    initial_turn = {
        "id": 1, "session_id": reconn_sid, "role": "assistant", "modality": "text",
        "text": "Welcome back.", "language": "en", "presentation_seq": 1,
    }
    app.receive({"type": "session", "session_id": reconn_sid, "resumed": True, "turns": [initial_turn]})
    app.type_message(reconn_words)
    app.page.evaluate("() => { historyLoaded = false; }")
    app.receive({
        "type": "session", "session_id": reconn_sid, "resumed": True,
        "turns": [
            initial_turn,
            {
                "id": 41, "session_id": reconn_sid, "role": "user", "modality": "text",
                "text": reconn_words, "language": "en", "presentation_seq": 2,
            },
        ],
    })
    app.type_message(reconn_words)
    app.receive({
        "type": "transcript", "role": "user", "modality": "text", "language": "en",
        "session_id": reconn_sid, "pc_id": cur_peer, "row_id": 42, "text": reconn_words,
    })
    app.receive({
        "type": "turn_waiting", "session_id": reconn_sid, "turn_id": 42,
        "reason": "voice_transcribing", "text": reconn_words,
    })
    reconn_ids = app.page.locator(".msg.user[data-typed-turn]").evaluate_all(
        "(els) => els.map((e) => e.dataset.turnId || null)"
    )
    assert reconn_ids == ["41", "42"]

    # 13. R10 P2 #4: generation-bearing authoritative reconnect reconciles lost typed echo
    #     instead of duplicating the optimistic bubble.
    auth_sid = "auth-reconnect-r10"
    auth_words = "Did you get my message?"
    app.page.evaluate("() => { resetTranscript(true); historyLoaded = false; }")
    app.receive({
        "type": "session", "session_id": auth_sid, "resumed": True,
        "turns": [{"id": 1, "session_id": auth_sid, "role": "assistant", "modality": "text", "text": "Welcome.", "language": "en", "presentation_seq": 1}],
    })
    app.type_message(auth_words)
    app.page.evaluate(
        """([sid, words]) => {
            replaceAuthoritativeTranscript(
                sid,
                [
                    { id: 1, session_id: sid, role: "assistant", modality: "text", text: "Welcome.", language: "en", presentation_seq: 1 },
                    { id: 2, session_id: sid, role: "user", modality: "text", text: words, language: "en", presentation_seq: 2 },
                ],
                "gen-r10-auth",
                null,
                [],
                2,
            );
        }""",
        [auth_sid, auth_words],
    )
    auth_rendered = app.page.locator("#chat .msg.user[data-typed-turn]").evaluate_all(
        "(els) => els.map((e) => [e.dataset.turnId || null, e.textContent])"
    )
    assert auth_rendered == [["2", auth_words]]
    app.page.evaluate("() => { activeTranscriptGeneration = null; authoritativeTranscript = null; }")

    # 14. R10 P2 #5: voice recovery via session replay AND status read keeps [21, 22]
    #     without moving the earlier recording or duplicating the echoed typed question.
    for channel_kind in ("session", "status"):
        rec_sid = f"voice-recovery-{channel_kind}"
        app.page.evaluate("() => { resetTranscript(true); historyLoaded = false; }")
        app.receive({
            "type": "session", "session_id": rec_sid, "resumed": True, "turns": [],
            "voice_intakes": [{"turn_id": "rec-r10", "session_id": rec_sid, "ordinal": 1, "status": "processing", "revision": 1}],
        })
        rec_txt = "Did you hear that?"
        app.type_message(rec_txt)
        app.receive({
            "type": "transcript", "role": "user", "modality": "text", "language": "en",
            "session_id": rec_sid, "pc_id": cur_peer, "row_id": 22, "text": rec_txt,
        })
        v_turn = {
            "id": 21, "session_id": rec_sid, "role": "user", "text": "The recording.",
            "modality": "voice", "language": "en", "presentation_seq": 1,
            "client_turn_id": "rec-r10", "has_audio": True,
        }
        q_turn = {
            "id": 22, "session_id": rec_sid, "role": "user", "text": rec_txt,
            "modality": "text", "language": "en", "presentation_seq": 2,
            "client_turn_id": "webrtc-text:12345678123456781234567812345678",
        }
        if channel_kind == "session":
            app.receive({"type": "session", "session_id": rec_sid, "resumed": True, "turns": [v_turn, q_turn], "voice_intakes": []})
        else:
            app.api[f"/api/sessions/{rec_sid}"] = {"session": {"id": rec_sid}, "turns": [v_turn, q_turn], "voice_intakes": []}
            app.page.evaluate("async () => await refreshDurableVoiceStatus('rec-r10', { requested: true })")
        rec_ids = app.page.locator("#chat .msg[data-turn-id]").evaluate_all(
            "(els) => els.map((e) => e.dataset.turnId)"
        )
        assert rec_ids == ["21", "22"], (channel_kind, rec_ids)

    # 15. R10 P2 #6: expired echo timer still reconciles two identical questions on
    #     fallback reconnect and binds the waiting label to row 42.
    exp_sid = "expired-echo-r10"
    exp_words = "Can you repeat that?"
    app.page.evaluate("() => { resetTranscript(true); historyLoaded = false; }")
    exp_greeting = {"id": 1, "session_id": exp_sid, "role": "assistant", "modality": "text", "text": "Welcome.", "language": "en", "presentation_seq": 1}
    app.receive({"type": "session", "session_id": exp_sid, "resumed": True, "turns": [exp_greeting]})
    app.page.evaluate("() => { window.__origSetTimeoutR10 = window.setTimeout; window.setTimeout = (f, n, ...a) => window.__origSetTimeoutR10(f, n === 30000 ? 40 : n, ...a); }")
    try:
        app.type_message(exp_words)
        app.type_message(exp_words)
        app.page.wait_for_function("() => document.querySelectorAll('#chat [data-awaiting-echo]').length === 0", timeout=5000)
    finally:
        app.page.evaluate("() => { if (window.__origSetTimeoutR10) { window.setTimeout = window.__origSetTimeoutR10; delete window.__origSetTimeoutR10; } }")
    app.page.evaluate("() => { historyLoaded = false; }")
    app.receive({
        "type": "session", "session_id": exp_sid, "resumed": True,
        "turns": [
            exp_greeting,
            {"id": 41, "session_id": exp_sid, "role": "user", "modality": "text", "text": exp_words, "language": "en", "presentation_seq": 2},
            {"id": 42, "session_id": exp_sid, "role": "user", "modality": "text", "text": exp_words, "language": "en", "presentation_seq": 3},
        ],
    })
    app.receive({"type": "turn_waiting", "session_id": exp_sid, "turn_id": 42, "reason": "voice_transcribing", "text": exp_words})
    exp_ids = app.page.locator("#chat .msg.user[data-typed-turn]").evaluate_all("(els) => els.map((e) => e.dataset.turnId || null)")
    exp_labels = app.page.locator(".msg-waiting-subline").evaluate_all("(els) => els.map((e) => e.previousElementSibling.dataset.turnId || null)")
    assert exp_ids == ["41", "42"]
    assert exp_labels == ["42"]

    # 16. R10 P2 #8: language dividers after echoed typed turn + late recording match reopen.
    lang_sid = "lang-r10"
    app.page.evaluate("() => { resetTranscript(true); historyLoaded = false; }")
    app.receive({
        "type": "session", "session_id": lang_sid, "resumed": True, "turns": [],
        "voice_intakes": [{"turn_id": "v-lang-r10", "session_id": lang_sid, "ordinal": 2, "status": "processing", "revision": 1}],
    })
    t_a = {"role": "assistant", "modality": "text", "id": 11, "presentation_seq": 1, "text": "Estou aqui.", "language": "pt", "session_id": lang_sid}
    t_v = {"role": "user", "modality": "voice", "id": 12, "presentation_seq": 2, "text": "Escucha esto.", "language": "es", "turn_id": "v-lang-r10", "has_audio": True, "session_id": lang_sid}
    t_q = {"role": "user", "modality": "text", "id": 13, "presentation_seq": 3, "text": "Did you hear me?", "language": "en", "session_id": lang_sid}
    app.receive({"type": "transcript", "pc_id": cur_peer, **t_a})
    app.type_message(str(t_q["text"]))
    app.receive({"type": "transcript", "role": "user", "modality": "text", "language": "en", "session_id": lang_sid, "pc_id": cur_peer, "row_id": 13, "text": t_q["text"]})
    app.receive({"type": "transcript", "pc_id": cur_peer, **t_v})
    live_dividers = app.page.locator("#chat .lang-divider, #chat .msg[data-turn-id]").evaluate_all(
        "(els) => els.map((e) => e.dataset.turnId || e.textContent)"
    )
    app.page.evaluate("() => { resetTranscript(true); historyLoaded = false; }")
    app.receive({"type": "session", "session_id": lang_sid, "resumed": True, "turns": [t_a, t_v, t_q]})
    reopen_dividers = app.page.locator("#chat .lang-divider, #chat .msg[data-turn-id]").evaluate_all(
        "(els) => els.map((e) => e.dataset.turnId || e.textContent)"
    )
    assert live_dividers == reopen_dividers

    # 17. R10 P2 #9: orphan connected pending voice bubble (e.g. from native waitingAudioTurnBubbles)
    #     is reconciled and replaced in send order when its playable transcript arrives.
    cap_sid = "cap-pending-r10"
    app.page.evaluate("() => { resetTranscript(true); historyLoaded = false; }")
    app.receive({"type": "session", "session_id": cap_sid, "resumed": True, "turns": []})
    app.page.evaluate(
        """() => {
            const b = addMessage("user", I18n.t("voiceMessageSending"), null);
            b.dataset.voicePending = "true";
            b.dataset.clientTurnId = "orphan-cap-r10";
        }"""
    )
    app.type_message("Did you hear me?")
    app.receive({"type": "transcript", "role": "user", "modality": "text", "language": "en", "session_id": cap_sid, "pc_id": cur_peer, "row_id": 12, "text": "Did you hear me?"})
    app.receive({
        "type": "transcript", "role": "user", "modality": "voice", "language": "en",
        "session_id": cap_sid, "pc_id": cur_peer, "id": 13, "presentation_seq": 1,
        "turn_id": "orphan-cap-r10", "has_audio": True, "text": "I named him Thor.",
    })
    cap_rows = app.page.locator(
        "#chat .msg.user[data-turn-id], #chat .msg.user[data-client-turn-id='orphan-cap-r10']"
    ).evaluate_all(
        "(els) => els.map((e) => [e.dataset.turnId || null, Boolean(e.dataset.voicePending)])"
    )
    assert cap_rows == [["13", False], ["12", False]]

    # 18. R11 P2 #3: an independent HTTP submission (client_turn_id='http/...') with
    #     identical text must NOT discard an unacknowledged RTC send on reconnect.
    http_sid = "http-vs-rtc-r11"
    shared_words = "Can you repeat that?"
    app.page.evaluate("() => { resetTranscript(true); historyLoaded = false; }")
    app.receive({
        "type": "session", "session_id": http_sid, "resumed": True,
        "turns": [{"id": 1, "session_id": http_sid, "role": "assistant", "modality": "text", "text": "Welcome.", "language": "en", "presentation_seq": 1}],
    })
    app.type_message(shared_words)
    app.page.evaluate(
        """([sid, words]) => {
            replaceAuthoritativeTranscript(
                sid,
                [
                    { id: 1, session_id: sid, role: "assistant", modality: "text", text: "Welcome.", language: "en", presentation_seq: 1 },
                    { id: 2, session_id: sid, role: "user", modality: "text", text: words, language: "en", presentation_seq: 2, client_turn_id: "http/http-only" },
                ],
                "gen-r11-http",
                null,
                [],
                2,
            );
        }""",
        [http_sid, shared_words],
    )
    indep_rows = app.page.locator("#chat .msg.user[data-typed-turn]").evaluate_all(
        "(els) => els.map((e) => [e.dataset.turnId || null, e.textContent])"
    )
    assert indep_rows == [["2", shared_words], [None, shared_words]]
    app.page.evaluate("() => { activeTranscriptGeneration = null; authoritativeTranscript = null; }")

    # 19. R12 P2 #2: status/session voice recovery arriving BEFORE the separate RTC echo
    #     must NOT leave duplicate bubbles once the late RTC echo arrives.
    for late_channel in ("session", "status"):
        late_sid = f"late-echo-r12-{late_channel}"
        app.page.evaluate("() => { resetTranscript(true); historyLoaded = false; }")
        app.receive({
            "type": "session", "session_id": late_sid, "resumed": True, "turns": [],
            "voice_intakes": [{"turn_id": "rec-late-r12", "session_id": late_sid, "ordinal": 1, "status": "processing", "revision": 1}],
        })
        late_txt = "Did you hear that?"
        app.type_message(late_txt)
        v_late = {
            "id": 2, "session_id": late_sid, "role": "user", "text": "The recording.",
            "modality": "voice", "language": "en", "presentation_seq": 1,
            "client_turn_id": "rec-late-r12", "has_audio": True,
        }
        q_late = {
            "id": 1, "session_id": late_sid, "role": "user", "text": late_txt,
            "modality": "text", "language": "en", "presentation_seq": 2,
            "client_turn_id": "webrtc-text:servergenerated9999999999999999",
        }
        if late_channel == "session":
            app.receive({"type": "session", "session_id": late_sid, "resumed": True, "turns": [v_late, q_late], "voice_intakes": []})
        else:
            app.api[f"/api/sessions/{late_sid}"] = {"session": {"id": late_sid}, "turns": [v_late, q_late], "voice_intakes": []}
            app.page.evaluate("async () => await refreshDurableVoiceStatus('rec-late-r12', { requested: true })")
        app.receive({
            "type": "transcript", "role": "user", "modality": "text", "language": "en",
            "session_id": late_sid, "pc_id": cur_peer, "row_id": 1, "text": late_txt,
        })
        late_ids = app.page.locator("#chat .msg.user[data-turn-id]").evaluate_all(
            "(els) => els.map((e) => e.dataset.turnId)"
        )
        assert late_ids == ["2", "1"], (late_channel, late_ids)

    # 20. R12 P2 #4: another RTC peer's webrtc-text:* row with identical words must NOT
    #     discard the local unacknowledged RTC bubble, while our own submission ID reconciles.
    peer2_sid = "peer2-vs-local-r12"
    peer2_words = "Can you repeat that?"
    app.page.evaluate("() => { resetTranscript(true); historyLoaded = false; }")
    app.receive({
        "type": "session", "session_id": peer2_sid, "resumed": True,
        "turns": [{"id": 1, "session_id": peer2_sid, "role": "assistant", "modality": "text", "text": "Welcome.", "language": "en", "presentation_seq": 1}],
    })
    app.type_message(peer2_words)
    local_sub_id = app.page.locator("#chat .msg.user[data-typed-turn]").last.evaluate(
        "(el) => el.dataset.rtcSubmissionId"
    )
    assert isinstance(local_sub_id, str)
    assert local_sub_id.startswith("webrtc-text:")
    app.page.evaluate(
        """([sid, words]) => {
            replaceAuthoritativeTranscript(
                sid,
                [
                    { id: 1, session_id: sid, role: "assistant", modality: "text", text: "Welcome.", language: "en", presentation_seq: 1 },
                    { id: 2, session_id: sid, role: "user", modality: "text", text: words, language: "en", presentation_seq: 2, client_turn_id: "webrtc-text:otherpeer0000000000000000000000" },
                ],
                "gen-r12-peer2",
                null,
                [],
                2,
            );
        }""",
        [peer2_sid, peer2_words],
    )
    peer2_rows = app.page.locator("#chat .msg.user[data-typed-turn]").evaluate_all(
        "(els) => els.map((e) => [e.dataset.turnId || null, e.textContent])"
    )
    assert peer2_rows == [["2", peer2_words], [None, peer2_words]]
    # When our own local_sub_id lands, it reconciles cleanly to [2, 3] with no pending duplicate.
    app.page.evaluate(
        """([sid, words, subId]) => {
            replaceAuthoritativeTranscript(
                sid,
                [
                    { id: 1, session_id: sid, role: "assistant", modality: "text", text: "Welcome.", language: "en", presentation_seq: 1 },
                    { id: 2, session_id: sid, role: "user", modality: "text", text: words, language: "en", presentation_seq: 2, client_turn_id: "webrtc-text:otherpeer0000000000000000000000" },
                    { id: 3, session_id: sid, role: "user", modality: "text", text: words, language: "en", presentation_seq: 3, client_turn_id: subId },
                ],
                "gen-r12-peer2",
                null,
                [],
                3,
            );
        }""",
        [peer2_sid, peer2_words, local_sub_id],
    )
    reconciled_rows = app.page.locator("#chat .msg.user[data-typed-turn]").evaluate_all(
        "(els) => els.map((e) => [e.dataset.turnId || null, e.textContent])"
    )
    assert reconciled_rows == [["2", peer2_words], ["3", peer2_words]]
    app.page.evaluate("() => { activeTranscriptGeneration = null; authoritativeTranscript = null; }")

    # 21. R13 P2 #3: late keyed RTC echo matching the browser's own outgoing submission ID
    #     must NOT duplicate a recovered single send ([1] stays [1]) and must NOT remove a
    #     second identical still-pending send ([1, None] stays [1, None]) across session,
    #     full status, and cursor delta recovery.
    for delivery_mode in ("session", "status", "delta"):
        for pending_copies in (1, 2):
            keyed_sid = f"keyed-late-{delivery_mode}-{pending_copies}"
            keyed_words = "Can you repeat that?"
            app.page.evaluate("() => { resetTranscript(true); historyLoaded = false; }")
            init_payload = {
                "session": {"id": keyed_sid},
                "turns": [],
                "voice_intakes": [
                    {
                        "turn_id": "rec-keyed-r13",
                        "session_id": keyed_sid,
                        "ordinal": 1,
                        "status": "processing",
                        "revision": 1,
                    }
                ],
                "cursor": 0,
            }
            app.receive(
                {
                    "type": "session",
                    "session_id": keyed_sid,
                    "resumed": True,
                    "owner_generation": "gen-r13-keyed",
                    "turns": [],
                    "voice_intakes": init_payload["voice_intakes"],
                }
            )
            if delivery_mode == "delta":
                app.page.evaluate(
                    "([sid, detail]) => noteConversationRead(sid, detail)",
                    [keyed_sid, init_payload],
                )
            sent_before = len(app.sent())
            for _ in range(pending_copies):
                app.type_message(keyed_words)
            new_sends = [
                m
                for m in app.sent()[sent_before:]
                if m.get("type") == "user_text" and m.get("text") == keyed_words
            ]
            assert len(new_sends) == pending_copies
            own_key = new_sends[0]["client_turn_id"]
            assert isinstance(own_key, str)
            assert own_key.startswith("webrtc-text:")
            v_rec = {
                "id": 2,
                "session_id": keyed_sid,
                "role": "user",
                "text": "My recording.",
                "modality": "voice",
                "language": "en",
                "presentation_seq": 1,
                "client_turn_id": "rec-keyed-r13",
                "has_audio": True,
            }
            q_rec = {
                "id": 1,
                "session_id": keyed_sid,
                "role": "user",
                "text": keyed_words,
                "modality": "text",
                "language": "en",
                "presentation_seq": 2,
                "client_turn_id": own_key,
            }
            if delivery_mode == "session":
                app.receive(
                    {
                        "type": "session",
                        "session_id": keyed_sid,
                        "resumed": True,
                        "owner_generation": "gen-r13-keyed",
                        "turns": [v_rec, q_rec],
                        "voice_intakes": [],
                    }
                )
            elif delivery_mode == "status":
                app.api[f"/api/sessions/{keyed_sid}"] = {
                    "session": {"id": keyed_sid},
                    "turns": [v_rec, q_rec],
                    "voice_intakes": [],
                    "cursor": 2,
                }
                app.page.evaluate(
                    "async () => await refreshDurableVoiceStatus('rec-keyed-r13', { requested: true })"
                )
            else:
                app.api[f"/api/sessions/{keyed_sid}"] = {
                    "session": {"id": keyed_sid},
                    "turns": [v_rec, q_rec],
                    "voice_intakes": [],
                    "delta": True,
                    "cursor": 2,
                }
                app.page.evaluate(
                    "async () => await refreshDurableVoiceStatus('rec-keyed-r13', { requested: true })"
                )
            expected_typed = [["1", keyed_words]] + [[None, keyed_words]] * (pending_copies - 1)
            before_typed = app.page.locator("#chat .msg.user[data-typed-turn]").evaluate_all(
                "(els) => els.map((e) => [e.dataset.turnId || null, e.textContent])"
            )
            assert before_typed == expected_typed, (delivery_mode, pending_copies, before_typed)
            app.receive(
                {
                    "type": "transcript",
                    "role": "user",
                    "modality": "text",
                    "language": "en",
                    "session_id": keyed_sid,
                    "pc_id": cur_peer,
                    "row_id": 1,
                    "text": keyed_words,
                    "client_turn_id": own_key,
                    "presentation_seq": 2,
                    "owner_generation": "gen-r13-keyed",
                }
            )
            after_typed = app.page.locator("#chat .msg.user[data-typed-turn]").evaluate_all(
                "(els) => els.map((e) => [e.dataset.turnId || null, e.textContent])"
            )
            assert after_typed == expected_typed, (delivery_mode, pending_copies, after_typed)
    app.page.evaluate("() => { activeTranscriptGeneration = null; authoritativeTranscript = null; }")

    # 22. R14 P2 #5: With 21 unacknowledged typed messages (past the 20-entry timer queue cap),
    #     delivering the first message's keyed echo reconciles its visible bubble by submission ID
    #     rather than appending a 22nd duplicate bubble.
    burst_sid = "burst-21-r14"
    app.page.evaluate("() => { resetTranscript(true); historyLoaded = false; }")
    app.receive({"type": "session", "session_id": burst_sid, "resumed": True, "turns": []})
    burst_words = [f"Follow-up number {i + 1}." for i in range(21)]
    burst_start = len(app.sent())
    for line in burst_words:
        app.type_message(line)
    burst_sends = [
        m for m in app.sent()[burst_start:] if m.get("type") == "user_text"
    ]
    assert [m["text"] for m in burst_sends] == burst_words
    first_burst_key = burst_sends[0]["client_turn_id"]
    assert isinstance(first_burst_key, str)
    assert first_burst_key.startswith("webrtc-text:")
    app.receive(
        {
            "type": "transcript",
            "role": "user",
            "modality": "text",
            "language": "en",
            "session_id": burst_sid,
            "pc_id": cur_peer,
            "row_id": 101,
            "text": burst_words[0],
            "client_turn_id": first_burst_key,
            "presentation_seq": 1,
        }
    )
    burst_rendered = app.page.locator("#chat .msg.user[data-typed-turn]").evaluate_all(
        "(els) => els.map((e) => [e.dataset.turnId || null, e.textContent])"
    )
    assert [row[1] for row in burst_rendered] == burst_words
    assert burst_rendered[0][0] == "101"
    app.page.evaluate("() => { activeTranscriptGeneration = null; authoritativeTranscript = null; }")

    # 23. R15 mutation guard: an unkeyed typed echo repeating an already rendered
    #     durable row_id never draws a second bubble, while a new row_id with the
    #     same words is a different question and does.
    echo_sid = "row-echo-r15"
    app.page.evaluate("() => { resetTranscript(true); historyLoaded = false; }")
    app.receive({"type": "session", "session_id": echo_sid, "resumed": True, "turns": []})
    app.type_message("One question.")
    row_echo: dict[str, object] = {
        "type": "transcript",
        "role": "user",
        "modality": "text",
        "language": "en",
        "text": "One question.",
        "session_id": echo_sid,
        "row_id": 11,
    }
    app.receive(row_echo)
    app.receive(row_echo)
    echo_rows = app.page.locator("#chat .msg.user[data-typed-turn]").evaluate_all(
        "(els) => els.map((e) => [e.dataset.turnId || null, e.textContent])"
    )
    assert echo_rows == [["11", "One question."]]
    app.receive({**row_echo, "row_id": 12})
    echo_rows = app.page.locator("#chat .msg.user[data-typed-turn]").evaluate_all(
        "(els) => els.map((e) => [e.dataset.turnId || null, e.textContent])"
    )
    assert echo_rows == [["11", "One question."], ["12", "One question."]]
