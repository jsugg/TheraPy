"""Queued typed text belongs to the conversation where it was written."""

from __future__ import annotations

from typing import cast

import pytest

from tests.suites.dom.harness import AppHarness

pytestmark = pytest.mark.dom

SESSION_A = "session-a-queued-text"
SESSION_B = "session-b-queued-text"


def _session_detail(session_id: str, greeting: str) -> dict[str, object]:
    return {
        "session": {"id": session_id, "title": session_id},
        "turns": [
            {
                "role": "assistant",
                "text": greeting,
                "language": "en",
                "modality": "voice",
            }
        ],
        "voice_intakes": [],
    }


def _open_from_list(app: AppHarness, session_id: str) -> None:
    app.page.evaluate(
        """(sessionId) => document.dispatchEvent(
            new CustomEvent("therapy:session-open", { detail: { sessionId } }),
        )""",
        session_id,
    )
    app.page.wait_for_function(
        "(sessionId) => openSessionId === sessionId",
        arg=session_id,
        timeout=8000,
    )


def _live_conversation(app: AppHarness, session_id: str, greeting: str) -> None:
    detail = _session_detail(session_id, greeting)
    app.api["/api/voice/disconnect"] = {"ok": True}
    app.api[f"/api/sessions/{session_id}"] = detail
    app.api["/api/offer"] = {
        **app.api["/api/offer"],
        "pc_id": f"pc-{session_id}",
        "session_id": session_id,
        "resumed": True,
        "turns": detail["turns"],
    }
    app.start_conversation()
    app.open_channel()
    app.drive("connected")
    app.page.wait_for_function(
        "(sessionId) => openSessionId === sessionId",
        arg=session_id,
        timeout=8000,
    )


@pytest.mark.fake_clock
def test_text_queued_in_conversation_a_is_not_shown_or_sent_in_conversation_b(
    app: AppHarness,
) -> None:
    """Text typed while A's connection is down must never appear or send in B."""
    detail_b = _session_detail(SESSION_B, "Welcome back to B")
    app.api[f"/api/sessions/{SESSION_B}"] = detail_b

    _live_conversation(app, SESSION_A, "Welcome to A")

    # Connection goes down in A; typing queues the message as waiting.
    app.break_endpoint("/api/offer")
    app.drive("failed")
    app.exhaust_recovery()

    secret_for_a = "Only meant for conversation A"
    app.type_message(secret_for_a)
    assert app.page.evaluate(
        "() => document.querySelectorAll('#chat .msg.user[data-queued]').length"
    ) == 1, "typed message in A was not drawn as waiting"

    # Open conversation B from the list and connect B.
    app.repair_endpoint("/api/offer")
    app.api["/api/offer"] = {
        **app.api["/api/offer"],
        "pc_id": f"pc-{SESSION_B}",
        "session_id": SESSION_B,
        "resumed": True,
        "turns": detail_b["turns"],
    }
    _open_from_list(app, SESSION_B)
    transcript_on_read = app.page.evaluate(
        "() => document.getElementById('chat').textContent"
    )

    app.start_conversation()
    app.open_channel()
    app.drive("connected")

    sent_on_b = [
        message for message in app.sent() if message.get("type") == "user_text"
    ]
    transcript_after_connect = app.page.evaluate(
        "() => document.getElementById('chat').textContent"
    )
    assert sent_on_b == [], (
        f"B's channel carried queued user_text from A: {sent_on_b}"
    )
    assert secret_for_a not in transcript_on_read, (
        "queued text from A leaked into B's transcript on read"
    )
    assert secret_for_a not in transcript_after_connect, (
        "queued text from A appeared in B's transcript after B connected"
    )


@pytest.mark.fake_clock
def test_returning_to_conversation_a_restores_and_delivers_its_queued_text_in_order_reusing_bubbles(
    app: AppHarness,
) -> None:
    """Held text for A stays hidden in B, reappears waiting in A, and delivers in order."""
    detail_a = _session_detail(SESSION_A, "Welcome to A")
    detail_b = _session_detail(SESSION_B, "Welcome back to B")
    app.api[f"/api/sessions/{SESSION_A}"] = detail_a
    app.api[f"/api/sessions/{SESSION_B}"] = detail_b

    _live_conversation(app, SESSION_A, "Welcome to A")

    app.break_endpoint("/api/offer")
    app.drive("failed")
    app.exhaust_recovery()

    app.type_message("first for A")
    app.type_message("second for A")

    # Visit B and connect there; B must neither show nor send A's messages.
    app.repair_endpoint("/api/offer")
    app.api["/api/offer"] = {
        **app.api["/api/offer"],
        "pc_id": f"pc-{SESSION_B}",
        "session_id": SESSION_B,
        "resumed": True,
        "turns": detail_b["turns"],
    }
    _open_from_list(app, SESSION_B)
    app.start_conversation()
    app.open_channel()
    app.drive("connected")
    assert [m for m in app.sent() if m.get("type") == "user_text"] == []

    # Return to A from the list: both queued bubbles reappear as waiting in order.
    app.api["/api/offer"] = {
        **app.api["/api/offer"],
        "pc_id": f"pc-{SESSION_A}-2",
        "session_id": SESSION_A,
        "resumed": True,
        "turns": detail_a["turns"],
    }
    _open_from_list(app, SESSION_A)
    waiting_texts = app.page.evaluate(
        """() => [...document.querySelectorAll('#chat .msg.user[data-queued]')]
            .map((el) => el.textContent)"""
    )
    assert waiting_texts == ["first for A", "second for A"]

    # Tag the two waiting bubble DOM nodes so we can prove flush reuses them in place.
    app.page.evaluate(
        """() => {
            window.__waitingBubbles = [
                ...document.querySelectorAll('#chat .msg.user[data-queued]')
            ];
        }"""
    )

    app.start_conversation()
    app.open_channel()
    app.drive("connected")

    sent_on_a = [
        message["text"]
        for message in app.sent()
        if message.get("type") == "user_text"
    ]
    assert sent_on_a == ["first for A", "second for A"]
    reused = app.page.evaluate(
        """() => {
            const current = [...document.querySelectorAll('#chat .msg.user[data-awaiting-echo]')];
            return current.length === 2
                && current[0] === window.__waitingBubbles[0]
                && current[1] === window.__waitingBubbles[1]
                && document.querySelectorAll('#chat .msg.user[data-queued]').length === 0;
        }"""
    )
    assert reused, "flushing queued text did not reuse the existing waiting bubbles"


def test_text_typed_with_no_conversation_open_delivers_to_the_first_conversation_that_starts(
    app: AppHarness,
) -> None:
    """Typing on the home screen queues with no owner and delivers into the first conversation."""
    app.api["/api/offer"] = {
        **app.api["/api/offer"],
        "pc_id": "pc-fresh",
        "session_id": "fresh-session-1",
        "resumed": False,
        "turns": [],
    }
    assert app.page.evaluate("() => openSessionId") is None

    app.type_message("opening thought")
    app.await_connection_attempt()

    app.page.evaluate(
        """() => {
            window.__homeWaitingBubble = document.querySelector('#chat .msg.user[data-queued]');
        }"""
    )
    assert app.page.evaluate("() => window.__homeWaitingBubble !== null")

    app.open_channel()
    app.drive("connected")

    sent = [
        message["text"]
        for message in app.sent()
        if message.get("type") == "user_text"
    ]
    assert sent == ["opening thought"]
    reused = app.page.evaluate(
        """() => {
            const bubble = document.querySelector('#chat .msg.user[data-awaiting-echo]');
            return bubble !== null
                && bubble === window.__homeWaitingBubble
                && document.querySelectorAll('#chat .msg.user[data-queued]').length === 0;
        }"""
    )
    assert reused, "home-screen waiting bubble was not reused on delivery"


@pytest.mark.fake_clock
def test_end_conversation_still_clears_queued_messages(app: AppHarness) -> None:
    """Ending a conversation clears waiting text so it never reappears or delivers."""
    detail_a = _session_detail(SESSION_A, "Welcome to A")
    app.api[f"/api/sessions/{SESSION_A}"] = detail_a

    _live_conversation(app, SESSION_A, "Welcome to A")

    app.break_endpoint("/api/offer")
    app.drive("failed")
    app.exhaust_recovery()

    app.type_message("discard on end")
    assert app.page.evaluate("() => queuedMessages.length") == 1

    app.repair_endpoint("/api/offer")
    app.page.evaluate(
        "() => document.dispatchEvent(new CustomEvent('therapy:session-end-live'))"
    )
    app.page.wait_for_function("() => queuedMessages.length === 0", timeout=8000)
    assert app.page.evaluate(
        "() => document.querySelectorAll('#chat .msg.user[data-queued]').length"
    ) == 0

    # Reopening A and connecting must not resurrect or send the cleared message.
    _open_from_list(app, SESSION_A)
    app.start_conversation()
    app.open_channel()
    app.drive("connected")
    assert [m for m in app.sent() if m.get("type") == "user_text"] == []


@pytest.mark.fake_clock
def test_ending_conversation_b_clears_b_and_unassigned_but_keeps_text_held_for_a(
    app: AppHarness,
) -> None:
    """Ending B drops B's and unassigned waiting text, but preserves text held for A."""
    detail_a = _session_detail(SESSION_A, "Welcome to A")
    detail_b = _session_detail(SESSION_B, "Welcome back to B")
    app.api[f"/api/sessions/{SESSION_A}"] = detail_a
    app.api[f"/api/sessions/{SESSION_B}"] = detail_b

    _live_conversation(app, SESSION_A, "Welcome to A")

    app.break_endpoint("/api/offer")
    app.drive("failed")
    app.exhaust_recovery()

    app.type_message("keep this for A")

    app.repair_endpoint("/api/offer")
    app.api["/api/offer"] = {
        **app.api["/api/offer"],
        "pc_id": f"pc-{SESSION_B}",
        "session_id": SESSION_B,
        "resumed": True,
        "turns": detail_b["turns"],
    }
    _open_from_list(app, SESSION_B)
    app.page.evaluate(
        "() => document.dispatchEvent(new CustomEvent('therapy:session-end-live'))"
    )
    app.page.wait_for_function("() => openSessionId === null", timeout=8000)

    # Return to A: its waiting text must still be held, reappear, and deliver on connect.
    app.api["/api/offer"] = {
        **app.api["/api/offer"],
        "pc_id": f"pc-{SESSION_A}-2",
        "session_id": SESSION_A,
        "resumed": True,
        "turns": detail_a["turns"],
    }
    _open_from_list(app, SESSION_A)
    waiting = app.page.evaluate(
        """() => [...document.querySelectorAll('#chat .msg.user[data-queued]')]
            .map((el) => el.textContent)"""
    )
    assert waiting == ["keep this for A"], f"A's held text was lost when B ended: {waiting}"

    app.start_conversation()
    app.open_channel()
    app.drive("connected")
    sent_on_a = [
        message["text"]
        for message in app.sent()
        if message.get("type") == "user_text"
    ]
    assert sent_on_a == ["keep this for A"]


@pytest.mark.fake_clock
def test_unassigned_text_typed_at_home_appears_waiting_in_b_and_reuses_its_bubble(
    app: AppHarness,
) -> None:
    """Text typed with nothing open belongs to its own token: opening B restores it to #text, no notice."""
    detail_b = _session_detail(SESSION_B, "Welcome back to B")
    detail_b["owner_generation"] = "gen-b-1"
    app.api[f"/api/sessions/{SESSION_B}"] = detail_b
    _count_notices(app)
    app.break_endpoint("/api/offer")

    app.type_message("typed before opening B")
    app.exhaust_recovery()

    app.repair_endpoint("/api/offer")
    app.api["/api/offer"] = {
        **app.api["/api/offer"],
        "pc_id": f"pc-{SESSION_B}",
        "session_id": SESSION_B,
        "owner_generation": "gen-b-1",
        "resumed": True,
        "turns": detail_b["turns"],
    }
    _open_from_list(app, SESSION_B)

    app.start_conversation()
    waiting = app.page.evaluate(
        """() => [...document.querySelectorAll('#chat .msg.user[data-queued]')]
            .map((el) => el.textContent)"""
    )
    assert waiting == [], f"id-less home text leaked into B: {waiting}"

    app.open_channel()
    app.drive("connected")

    sent = [
        message["text"]
        for message in app.sent()
        if message.get("type") == "user_text"
    ]
    assert sent == [], f"id-less home text was sent in B: {sent}"
    assert _not_sent_notices(app, "typed before opening B") == []
    state = _composer_state(app)
    assert state["value"] == "typed before opening B", f"not restored to #text: {state}"
    assert state["open"] is True, f"composer did not open for restored text: {state}"
    assert state["focused"] is False, f"restoring text stole focus: {state}"


@pytest.mark.fake_clock
def test_mixed_unassigned_and_session_b_queued_texts_keep_order_and_own_bubbles(
    app: AppHarness,
) -> None:
    """Opening B restores home text into #text; text typed in B keeps its own bubble and delivers."""
    detail_b = _session_detail(SESSION_B, "Welcome back to B")
    detail_b["owner_generation"] = "gen-b-mixed"
    app.api[f"/api/sessions/{SESSION_B}"] = detail_b
    _count_notices(app)
    app.break_endpoint("/api/offer")

    app.type_message("from home")
    app.exhaust_recovery()

    _open_from_list(app, SESSION_B)
    assert _composer_state(app)["value"] == "from home"
    assert _not_sent_notices(app, "from home") == []

    _submit(app, "from B")
    app.await_connection_attempt()

    app.repair_endpoint("/api/offer")
    app.api["/api/offer"] = {
        **app.api["/api/offer"],
        "pc_id": f"pc-{SESSION_B}",
        "session_id": SESSION_B,
        "owner_generation": "gen-b-mixed",
        "resumed": True,
        "turns": detail_b["turns"],
    }
    app.start_conversation()

    waiting = app.page.evaluate(
        """() => [...document.querySelectorAll('#chat .msg.user[data-queued]')]
            .map((el) => el.textContent)"""
    )
    assert waiting == ["from B"], f"expected only B's waiting bubble, got {waiting}"
    app.page.evaluate(
        """() => {
            window.__mixedBubbles = [
                ...document.querySelectorAll('#chat .msg.user[data-queued]')
            ];
        }"""
    )

    app.open_channel()
    app.drive("connected")

    sent = [
        message["text"]
        for message in app.sent()
        if message.get("type") == "user_text"
    ]
    assert sent == ["from B"]
    reused = app.page.evaluate(
        """() => {
            const bubbles = [...document.querySelectorAll('#chat .msg.user[data-awaiting-echo]')];
            return bubbles.length === 1
                && bubbles[0] === window.__mixedBubbles[0]
                && bubbles[0].textContent === 'from B'
                && document.querySelectorAll('#chat .msg.user[data-queued]').length === 0;
        }"""
    )
    assert reused, "session-B queued text did not reuse its own bubble"
    assert _not_sent_notices(app, "from home") == []


@pytest.mark.fake_clock
def test_queued_bubble_is_not_duplicated_across_reset_transcript_and_history_render(
    app: AppHarness,
) -> None:
    """resetTranscript followed by readConversation or renderHistoryOnce draws each waiting bubble once."""
    detail_b = _session_detail(SESSION_B, "Welcome back to B")
    app.api[f"/api/sessions/{SESSION_B}"] = detail_b
    _live_conversation(app, SESSION_B, "Welcome back to B")

    app.break_endpoint("/api/offer")
    app.drive("failed")
    app.exhaust_recovery()
    _submit(app, "once only")
    app.await_connection_attempt()

    # Step 1: readConversation calls resetTranscript() then renders history for B.
    _open_from_list(app, SESSION_B)
    after_read = app.page.evaluate(
        """() => [...document.querySelectorAll('#chat .msg.user[data-queued]')]
            .map((el) => el.textContent)"""
    )
    assert after_read == ["once only"], (
        f"expected 1 queued bubble after readConversation, got {after_read}"
    )

    # Step 2: renderHistoryOnce rebuilding B draws the waiting bubble once.
    app.repair_endpoint("/api/offer")
    app.api["/api/offer"] = {
        **app.api["/api/offer"],
        "pc_id": "pc-b-dedup",
        "session_id": SESSION_B,
        "resumed": True,
        "turns": [
            {"role": "assistant", "text": "Welcome back to B", "language": "en", "modality": "voice"},
            {"role": "assistant", "text": "Second turn in B", "language": "en", "modality": "voice"},
        ],
    }
    app.start_conversation()
    after_history = app.page.evaluate(
        """() => [...document.querySelectorAll('#chat .msg.user[data-queued]')]
            .map((el) => el.textContent)"""
    )
    assert after_history == ["once only"], (
        f"expected 1 queued bubble after resetTranscript + renderHistoryOnce, got {after_history}"
    )


@pytest.mark.fake_clock
def test_reconnect_with_queued_text_rebuilds_when_server_has_more_settled_turns(
    app: AppHarness,
) -> None:
    """Waiting bubbles must not inflate settledCount and block a server-lead rebuild."""
    _live_conversation(app, SESSION_A, "Turn 1 from A")

    app.break_endpoint("/api/offer")
    app.drive("failed")
    app.exhaust_recovery()

    app.type_message("waiting during reconnect")
    app.await_connection_attempt()

    # Reconnect to A with 1 new server turn (2 settled turns total). Without
    # excluding [data-queued] from settledCount, 1 settled + 1 queued == 2, so
    # turns.length > settledCount (2 > 2) is false and Turn 2 is never drawn.
    app.repair_endpoint("/api/offer")
    app.api["/api/offer"] = {
        **app.api["/api/offer"],
        "pc_id": f"pc-{SESSION_A}-rebuild",
        "session_id": SESSION_A,
        "resumed": True,
        "turns": [
            {"role": "assistant", "text": "Turn 1 from A", "language": "en", "modality": "voice"},
            {"role": "assistant", "text": "Turn 2 missed while offline", "language": "en", "modality": "voice"},
        ],
    }
    app.start_conversation()

    transcript = app.page.evaluate("() => document.getElementById('chat').textContent")
    assert "Turn 2 missed while offline" in transcript, (
        f"server-lead turn was skipped because queued bubble inflated settledCount: {transcript}"
    )
    waiting = app.page.evaluate(
        """() => [...document.querySelectorAll('#chat .msg.user[data-queued]')]
            .map((el) => el.textContent)"""
    )
    assert waiting == ["waiting during reconnect"]


def _submit(app: AppHarness, text: str) -> None:
    app.page.evaluate(
        """(text) => document.dispatchEvent(
            new CustomEvent("therapy:text-submit", { detail: { text } }))""",
        text,
    )


def _waiting_texts(app: AppHarness) -> list[str]:
    return app.page.evaluate(
        """() => [...document.querySelectorAll('#chat .msg.user[data-queued]')]
            .map((el) => el.textContent)"""
    )


def _all_user_texts(app: AppHarness) -> list[str]:
    return [
        cast("str", m["text"]) for m in app.sent_on_every_peer() if m.get("type") == "user_text"
    ]


@pytest.mark.fake_clock
def test_text_typed_in_an_unsaved_conversation_is_delivered_when_reconnect_returns_fresh(
    app: AppHarness,
) -> None:
    """F1: when reconnect asks for X and the server answers fresh (session_id: null), X's text follows."""
    session_x = "session-x-unsaved"
    _live_conversation(app, session_x, "Hello")

    app.break_endpoint("/api/offer")
    app.drive("failed")
    app.exhaust_recovery()
    _submit(app, "hello after the drop")
    app.await_connection_attempt()
    assert _waiting_texts(app) == ["hello after the drop"]

    app.repair_endpoint("/api/offer")
    app.api["/api/offer"] = {
        **app.api["/api/offer"],
        "pc_id": "pc-fresh-replacement",
        "session_id": None,
        "resumed": False,
        "turns": [],
    }
    app.start_conversation()
    app.open_channel()
    app.drive("connected")

    assert _all_user_texts(app) == ["hello after the drop"]
    assert _waiting_texts(app) == []


@pytest.mark.fake_clock
def test_an_unassigned_text_is_not_sent_inside_another_texts_bubble(
    app: AppHarness,
) -> None:
    """F2: each flushed entry marks its own bubble, never another entry's bubble by position."""
    session_x = "session-x-pairing"
    _live_conversation(app, session_x, "Hello")

    app.break_endpoint("/api/offer")
    app.drive("failed")
    app.exhaust_recovery()
    _submit(app, "first, typed for X")
    app.await_connection_attempt()

    app.repair_endpoint("/api/offer")
    app.api["/api/offer"] = {
        **app.api["/api/offer"],
        "pc_id": "pc-fresh-replacement",
        "session_id": None,
        "resumed": False,
        "turns": [],
    }
    app.start_conversation()
    _submit(app, "second, typed while opening")
    app.page.evaluate(
        """() => { window.__bubbles = [...document.querySelectorAll('#chat .msg.user')]
            .map((el) => [el, el.textContent]); }"""
    )
    app.open_channel()
    app.drive("connected")

    sent = _all_user_texts(app)
    pairing = app.page.evaluate(
        """() => window.__bubbles.map(([el, text]) => ({
            text,
            waiting: el.hasAttribute('data-queued'),
            awaitingEcho: el.hasAttribute('data-awaiting-echo'),
        }))"""
    )
    marked_sent = [b["text"] for b in pairing if b["awaitingEcho"]]
    assert sent == ["first, typed for X", "second, typed while opening"]
    assert marked_sent == sent, (
        f"bubbles marked sent {marked_sent} differ from the wire {sent}; bubbles={pairing}"
    )


@pytest.mark.fake_clock
def test_flush_pairs_each_entry_with_its_own_bubble_even_if_another_bubble_is_missing(
    app: AppHarness,
) -> None:
    """F2 invariant: removing entry 0's bubble does not cause entry 0 to hijack entry 1's bubble."""
    _live_conversation(app, SESSION_A, "Hello")

    app.break_endpoint("/api/offer")
    app.drive("failed")
    app.exhaust_recovery()
    _submit(app, "first queued")
    app.await_connection_attempt()
    _submit(app, "second queued")
    app.await_connection_attempt()

    # Remove the first waiting bubble from DOM before flushing; keep a ref to the second.
    app.page.evaluate(
        """() => {
            const bubbles = [...document.querySelectorAll('#chat .msg.user[data-queued]')];
            bubbles[0].remove();
            window.__secondBubble = bubbles[1];
        }"""
    )

    app.repair_endpoint("/api/offer")
    app.start_conversation()
    app.open_channel()
    app.drive("connected")

    sent = _all_user_texts(app)
    assert sent == ["first queued", "second queued"]
    result = app.page.evaluate(
        """() => ({
            secondBubbleText: window.__secondBubble.textContent,
            secondBubbleAwaiting: window.__secondBubble.hasAttribute('data-awaiting-echo'),
            secondBubbleQueued: window.__secondBubble.hasAttribute('data-queued'),
            awaitingTexts: [...document.querySelectorAll('#chat .msg.user[data-awaiting-echo]')]
                .map((el) => el.textContent),
            queuedCount: document.querySelectorAll('#chat .msg.user[data-queued]').length,
        })"""
    )
    assert result["secondBubbleText"] == "second queued"
    assert result["secondBubbleAwaiting"] is True
    assert result["secondBubbleQueued"] is False
    assert sorted(result["awaitingTexts"]) == ["first queued", "second queued"]
    assert result["queuedCount"] == 0


@pytest.mark.fake_clock
def test_ending_the_resumable_conversation_from_home_clears_its_waiting_text(
    app: AppHarness,
) -> None:
    """F3: End from home (no peer, openSessionId === null) finalizes resumable A and clears A's text."""
    _live_conversation(app, SESSION_A, "Hello")

    app.break_endpoint("/api/offer")
    app.drive("failed")
    app.exhaust_recovery()
    _submit(app, "typed in A before ending it")
    app.await_connection_attempt()

    app.page.evaluate(
        "() => document.dispatchEvent(new CustomEvent('therapy:session-new'))"
    )
    app.page.wait_for_function(
        "() => openSessionId === null && connectionAttempt === null", timeout=8000,
    )
    app.api["/api/resumable"] = {"session_id": SESSION_A}
    app.api[f"/api/sessions/{SESSION_A}/finalize"] = {"ok": True}
    app.page.evaluate("() => refreshConnectLabel()")
    app.page.wait_for_function(
        "(id) => resumableSessionId === id", arg=SESSION_A, timeout=8000,
    )
    app.api["/api/resumable"] = {"session_id": None}
    app.page.evaluate(
        "() => document.dispatchEvent(new CustomEvent('therapy:session-end-live'))"
    )
    app.page.wait_for_function("() => resumableSessionId === null", timeout=8000)

    left = app.page.evaluate("() => queuedMessages.map((e) => e.text ?? e)")
    assert left == [], f"text typed for the conversation just ended survived: {left}"


@pytest.mark.fake_clock
def test_ending_resumable_a_while_reading_b_clears_a_but_keeps_b(
    app: AppHarness,
) -> None:
    """Rule 7: when no peer is live, End clears both screen (B) and finalized resumable (A), keeping third C."""
    session_c = "session-c-untouched"
    detail_b = _session_detail(SESSION_B, "Welcome back to B")
    detail_c = _session_detail(session_c, "Welcome to C")
    app.api[f"/api/sessions/{SESSION_B}"] = detail_b
    app.api[f"/api/sessions/{session_c}"] = detail_c
    _live_conversation(app, SESSION_A, "Hello A")

    app.break_endpoint("/api/offer")
    app.drive("failed")
    app.exhaust_recovery()
    _submit(app, "for A")
    app.await_connection_attempt()

    _open_from_list(app, session_c)
    _submit(app, "for C")
    app.await_connection_attempt()

    _open_from_list(app, SESSION_B)
    _submit(app, "for B")
    app.await_connection_attempt()

    app.api["/api/resumable"] = {"session_id": SESSION_A}
    app.api[f"/api/sessions/{SESSION_A}/finalize"] = {"ok": True}
    app.page.evaluate("() => refreshConnectLabel()")
    app.page.wait_for_function(
        "(id) => resumableSessionId === id", arg=SESSION_A, timeout=8000,
    )
    app.api["/api/resumable"] = {"session_id": None}
    app.page.evaluate(
        "() => document.dispatchEvent(new CustomEvent('therapy:session-end-live'))"
    )
    app.page.wait_for_function("() => resumableSessionId === null", timeout=8000)

    left = app.page.evaluate(
        "() => queuedMessages.map((e) => ({ text: e.text, sessionId: e.sessionId }))"
    )
    assert left == [{"text": "for C", "sessionId": session_c}], (
        f"expected only third conversation C to survive ending B+A, got {left}"
    )


def test_text_refused_by_an_unnamed_leaving_conversation_is_not_sent_in_next_and_restores_to_composer(
    app: AppHarness,
) -> None:
    """F4: refused text from an unnamed leaving conversation is restored into #text without a notice."""
    app.api["/api/voice/disconnect"] = {"ok": True}
    app.api[f"/api/sessions/{SESSION_B}"] = _session_detail(SESSION_B, "This is B")
    app.api["/api/offer"] = {
        **app.api["/api/offer"],
        "session_id": None,
        "resumed": False,
        "turns": [],
    }
    _count_notices(app)
    app.start_conversation()
    app.open_channel()
    app.drive("connected")
    _submit(app, "said in the fresh one")
    assert app.page.evaluate("() => openSessionId") is None

    # Leave for B from the list; the hang-up is in flight when the refusal lands.
    app.hang("/api/voice/disconnect")
    app.page.evaluate(
        """(sessionId) => document.dispatchEvent(
            new CustomEvent("therapy:session-open", { detail: { sessionId } }))""",
        SESSION_B,
    )
    app.receive({"type": "user_text_refused", "text": "said in the fresh one"})
    app.answer_held("/api/voice/disconnect", {"ok": True})
    app.page.wait_for_function(
        "(id) => openSessionId === id", arg=SESSION_B, timeout=8000,
    )

    shown_in_b = _waiting_texts(app)
    remaining_queue = app.page.evaluate("() => queuedMessages.length")
    app.api["/api/offer"] = {
        **app.api["/api/offer"],
        "session_id": SESSION_B,
        "resumed": True,
        "turns": [],
    }
    app.start_conversation()
    app.open_channel()
    app.drive("connected")
    sent_on_b = [m["text"] for m in app.sent() if m.get("type") == "user_text"]

    assert shown_in_b == [], f"text from the fresh conversation shown in B: {shown_in_b}"
    assert sent_on_b == [], f"text from the fresh conversation sent in B: {sent_on_b}"
    assert remaining_queue == 0, f"undeliverable refused text stayed queued: {remaining_queue}"
    assert _not_sent_notices(app, "said in the fresh one") == []
    state = _composer_state(app)
    assert state["value"] == "said in the fresh one", f"not restored to #text: {state}"
    assert state["open"] is True
    assert state["focused"] is False


def _count_notices(app: AppHarness) -> None:
    app.page.evaluate(
        """() => {
            window.__notices = [];
            const original = window.Toast;
            window.Toast = { ...original, show: (options) => {
                window.__notices.push(options?.message || ''); return original.show(options);
            } };
        }"""
    )


def _not_sent_notices(app: AppHarness, text: str) -> list[str]:
    return app.page.evaluate(
        "(text) => window.__notices.filter((m) => m.includes(text))", text,
    )


def _composer_state(app: AppHarness) -> dict[str, object]:
    return app.page.evaluate(
        """() => {
            const input = document.getElementById('text');
            const composer = document.getElementById('composer');
            return {
                value: input?.value ?? '',
                open: composer?.classList.contains('typing') ?? false,
                focused: document.activeElement === input,
            };
        }"""
    )


@pytest.mark.fake_clock
def test_text_rehomed_to_a_fresh_replacement_does_not_follow_an_explicit_switch(
    app: AppHarness,
) -> None:
    """R15 N1a: text re-homed to an unnamed replacement does not follow an explicit switch to B."""
    session_x = "session-x-rehome-switch"
    _live_conversation(app, session_x, "Hello X")
    app.api[f"/api/sessions/{SESSION_B}"] = _session_detail(SESSION_B, "Hello B")
    _count_notices(app)

    app.break_endpoint("/api/offer")
    app.drive("failed")
    app.exhaust_recovery()
    _submit(app, "typed for X")
    app.await_connection_attempt()

    # Reconnect for X is answered with a fresh unnamed conversation.
    app.repair_endpoint("/api/offer")
    app.api["/api/offer"] = {
        **app.api["/api/offer"],
        "pc_id": "pc-fresh-replacement",
        "session_id": None,
        "resumed": False,
        "turns": [],
    }
    app.start_conversation()
    app.page.wait_for_function("() => openSessionId === null", timeout=8000)

    # Before that channel opens, the owner opens B from the list and talks in B.
    _open_from_list(app, SESSION_B)
    shown_in_b = _waiting_texts(app)
    app.api["/api/offer"] = {
        **app.api["/api/offer"],
        "pc_id": "pc-b",
        "session_id": SESSION_B,
        "resumed": True,
        "turns": [],
    }
    app.start_conversation()
    app.open_channel()
    app.drive("connected")
    sent_in_b = [m["text"] for m in app.sent() if m.get("type") == "user_text"]
    assert shown_in_b == [], f"X's text shown in B: {shown_in_b}"
    assert sent_in_b == [], f"X's text sent in B: {sent_in_b}"
    assert _not_sent_notices(app, "typed for X") == []
    state = _composer_state(app)
    assert state["value"] == "typed for X", f"expected restored text in #text, got {state}"
    assert state["open"] is True
    assert state["focused"] is False


@pytest.mark.fake_clock
def test_text_rehomed_to_a_replacement_that_never_opened_does_not_go_to_the_resumable(
    app: AppHarness,
) -> None:
    """R15 N1b: text re-homed to a fresh replacement that fails does not go into older resumable R."""
    session_x = "session-x-rehome-resumable"
    session_r = "session-r-older"
    _live_conversation(app, session_x, "Hello X")
    app.api[f"/api/sessions/{session_r}"] = _session_detail(session_r, "Hello R")
    app.api["/api/resumable"] = {"session_id": session_r}
    app.page.evaluate("() => refreshConnectLabel()")
    app.page.wait_for_function(
        "(id) => resumableSessionId === id", arg=session_r, timeout=8000,
    )

    app.break_endpoint("/api/offer")
    app.drive("failed")
    app.exhaust_recovery()
    _submit(app, "typed for X")
    app.await_connection_attempt()

    # Answered fresh, then that peer fails before its channel opens.
    app.repair_endpoint("/api/offer")
    app.api["/api/offer"] = {
        **app.api["/api/offer"],
        "pc_id": "pc-fresh-replacement",
        "session_id": None,
        "resumed": False,
        "turns": [],
    }
    app.start_conversation()
    app.page.wait_for_function("() => openSessionId === null", timeout=8000)
    app.break_endpoint("/api/offer")
    app.drive("failed")
    app.exhaust_recovery()

    # Owner taps Connect on home screen -> falls back to resumable R.
    app.repair_endpoint("/api/offer")
    app.api["/api/offer"] = {
        **app.api["/api/offer"],
        "pc_id": "pc-r",
        "session_id": session_r,
        "resumed": True,
        "turns": [],
    }
    app.start_conversation()
    app.open_channel()
    app.drive("connected")
    sent_in_r = [m["text"] for m in app.sent() if m.get("type") == "user_text"]
    assert "typed for X" not in sent_in_r, f"X's text was sent into resumable R: {sent_in_r}"


@pytest.mark.fake_clock
def test_end_pressed_in_x_during_an_outage_does_not_keep_x_text_for_later(
    app: AppHarness,
) -> None:
    """R15 N2: End pressed in X during an outage clears both X's text and resumable R's text."""
    session_x = "session-x-end-outage"
    session_r = "session-r-end-outage"
    _live_conversation(app, session_x, "Hello X")
    app.api[f"/api/sessions/{session_r}"] = _session_detail(session_r, "Hello R")
    app.api["/api/resumable"] = {"session_id": session_r}
    app.page.evaluate("() => refreshConnectLabel()")
    app.page.wait_for_function(
        "(id) => resumableSessionId === id", arg=session_r, timeout=8000,
    )

    app.break_endpoint("/api/offer")
    app.drive("failed")
    app.exhaust_recovery()
    _submit(app, "typed in X, then End")
    app.await_connection_attempt()

    app.api[f"/api/sessions/{session_r}/finalize"] = {"ok": True}
    app.api["/api/resumable"] = {"session_id": None}
    app.page.evaluate(
        "() => document.dispatchEvent(new CustomEvent('therapy:session-end-live'))"
    )
    app.page.wait_for_function("() => resumableSessionId === null", timeout=8000)

    left = app.page.evaluate("() => queuedMessages.map((e) => [e.text, e.sessionId])")
    _open_from_list(app, session_x)
    shown = _waiting_texts(app)
    assert left == [], f"End in X kept X's text: {left}"
    assert shown == [], f"Reopening X showed ended text: {shown}"


def test_a_refusal_in_b_requeues_bs_text_even_when_a_left_the_same_words_unechoed(
    app: AppHarness,
) -> None:
    """R15 N3: user_text_refused matches only a pending echo sent on the same channel."""
    app.api["/api/voice/disconnect"] = {"ok": True}
    app.api[f"/api/sessions/{SESSION_B}"] = _session_detail(SESSION_B, "This is B")
    _count_notices(app)
    app.api["/api/offer"] = {
        **app.api["/api/offer"],
        "pc_id": "pc-a-fresh",
        "session_id": None,
        "resumed": False,
        "turns": [],
    }
    app.start_conversation()
    app.open_channel()
    app.drive("connected")
    _submit(app, "ok")
    _open_from_list(app, SESSION_B)

    app.api["/api/offer"] = {
        **app.api["/api/offer"],
        "pc_id": "pc-b-refused",
        "session_id": SESSION_B,
        "resumed": True,
        "turns": [],
    }
    app.start_conversation()
    app.open_channel()
    app.drive("connected")
    _submit(app, "ok")
    assert [m["text"] for m in app.sent() if m.get("type") == "user_text"] == ["ok"]

    app.receive({"type": "user_text_refused", "text": "ok"})
    held = app.page.evaluate("() => queuedMessages.map((e) => [e.text, e.sessionId])")
    notices = _not_sent_notices(app, "ok")
    assert held == [["ok", SESSION_B]], f"B's refused text was not requeued under B: {held}"
    assert _waiting_texts(app) == ["ok"], f"B's refused bubble not marked waiting: {_waiting_texts(app)}"
    assert notices == [], f"unexpected not-sent notice for B's refusal: {notices}"


def test_text_refused_while_still_in_an_unnamed_conversation_does_not_follow_a_switch_to_b(
    app: AppHarness,
) -> None:
    """R15 N4: refused text from an unnamed conversation stays token-owned and notifies on switch to B."""
    app.api["/api/voice/disconnect"] = {"ok": True}
    app.api[f"/api/sessions/{SESSION_B}"] = _session_detail(SESSION_B, "This is B")
    _count_notices(app)
    app.api["/api/offer"] = {
        **app.api["/api/offer"],
        "pc_id": "pc-fresh-refused",
        "session_id": None,
        "resumed": False,
        "turns": [],
    }
    app.start_conversation()
    app.open_channel()
    app.drive("connected")
    _submit(app, "said in the fresh one")
    app.receive({"type": "user_text_refused", "text": "said in the fresh one"})
    assert _waiting_texts(app) == ["said in the fresh one"]

    _open_from_list(app, SESSION_B)
    shown_in_b = _waiting_texts(app)
    app.api["/api/offer"] = {
        **app.api["/api/offer"],
        "pc_id": "pc-b-after-refusal",
        "session_id": SESSION_B,
        "resumed": True,
        "turns": [],
    }
    app.start_conversation()
    app.open_channel()
    app.drive("connected")
    sent_on_b = [m["text"] for m in app.sent() if m.get("type") == "user_text"]
    assert shown_in_b == [], f"refused unnamed text shown in B: {shown_in_b}"
    assert sent_on_b == [], f"refused unnamed text sent in B: {sent_on_b}"
    assert _not_sent_notices(app, "said in the fresh one") == []
    state = _composer_state(app)
    assert state["value"] == "said in the fresh one", f"not restored to #text: {state}"
    assert state["open"] is True
    assert state["focused"] is False


@pytest.mark.fake_clock
def test_idless_text_typed_at_home_is_restored_to_composer_when_owner_starts_new_conversation(
    app: AppHarness,
) -> None:
    """Rule 6: leaving an unnamed conversation (e.g. starting New) restores id-less text to #text, no notice."""
    _count_notices(app)
    app.break_endpoint("/api/offer")
    app.type_message("typed at home before new")
    app.exhaust_recovery()

    app.repair_endpoint("/api/offer")
    app.api["/api/offer"] = {
        **app.api["/api/offer"],
        "pc_id": "pc-brand-new",
        "session_id": "session-brand-new",
        "resumed": False,
        "turns": [],
    }
    app.page.evaluate(
        "() => document.dispatchEvent(new CustomEvent('therapy:session-new'))"
    )
    app.page.wait_for_function(
        "() => openSessionId === 'session-brand-new' && connectionAttempt === null",
        timeout=8000,
    )
    app.open_channel()
    app.drive("connected")

    sent = [m["text"] for m in app.sent() if m.get("type") == "user_text"]
    assert sent == [], f"id-less text leaked into new conversation: {sent}"
    assert _waiting_texts(app) == []
    assert _not_sent_notices(app, "typed at home before new") == []
    state = _composer_state(app)
    assert state["value"] == "typed at home before new", f"not restored to #text: {state}"
    assert state["open"] is True
    assert state["focused"] is False


@pytest.mark.fake_clock
def test_idless_text_gets_session_id_when_its_conversation_is_named_and_survives_switch(
    app: AppHarness,
) -> None:
    """Rule 3: when a conversation under the current token gets its id, its id-less text takes that id."""
    app.api["/api/voice/disconnect"] = {"ok": True}
    app.api[f"/api/sessions/{SESSION_A}"] = _session_detail(SESSION_A, "Named A")
    app.api[f"/api/sessions/{SESSION_B}"] = _session_detail(SESSION_B, "Hello B")
    app.api["/api/offer"] = {
        **app.api["/api/offer"],
        "pc_id": "pc-named-a",
        "session_id": SESSION_A,
        "resumed": False,
        "turns": [],
    }
    _submit(app, "typed before naming")
    app.await_connection_attempt()
    app.page.wait_for_function(
        "(id) => openSessionId === id", arg=SESSION_A, timeout=8000,
    )

    # Before the channel opens, switch to B and then return to A.
    _open_from_list(app, SESSION_B)
    assert _waiting_texts(app) == [], "named text leaked into B"

    _open_from_list(app, SESSION_A)
    assert _waiting_texts(app) == ["typed before naming"], (
        "id-less text did not acquire SESSION_A on naming and survive switch to B"
    )


@pytest.mark.fake_clock
def test_render_history_once_with_null_session_id_redraws_and_removes_stale_bubble(
    app: AppHarness,
) -> None:
    """R15 N5: first branch of renderHistoryOnce redraws unconditionally even when sessionId is null."""
    _live_conversation(app, SESSION_A, "Hello A")
    app.break_endpoint("/api/offer")
    app.drive("failed")
    app.exhaust_recovery()
    _submit(app, "belongs to A only")
    app.await_connection_attempt()
    assert _waiting_texts(app) == ["belongs to A only"]

    # Render a fresh unnamed history (sessionId = null) without rehoming A's entry:
    # openSessionId becomes null, so A's bubble must be removed by the unconditional redraw.
    app.page.evaluate(
        """() => {
            historyLoaded = false;
            renderHistoryOnce(null, [], false);
        }"""
    )
    assert _waiting_texts(app) == [], (
        "stale bubble from A remained in DOM when renderHistoryOnce ran with sessionId=null"
    )


@pytest.mark.fake_clock
def test_text_typed_on_home_screen_with_resumable_r_delivers_into_r_in_its_own_bubble(
    app: AppHarness,
) -> None:
    """Round 4b (a): typing on home with resumable R delivers once into R, reusing its bubble, no notice."""
    session_r = "session-r-home-resume"
    app.api[f"/api/sessions/{session_r}"] = _session_detail(session_r, "Welcome back to R")
    app.api["/api/resumable"] = {"session_id": session_r}
    app.api["/api/offer"] = {
        **app.api["/api/offer"],
        "pc_id": "pc-home-resume-r",
        "session_id": session_r,
        "resumed": True,
        "turns": [],
    }
    _count_notices(app)
    app.page.evaluate("() => refreshConnectLabel()")
    app.page.wait_for_function(
        "(id) => resumableSessionId === id", arg=session_r, timeout=8000,
    )
    assert app.page.evaluate("() => openSessionId") is None

    _submit(app, "hello into R")
    app.await_connection_attempt()
    app.page.evaluate(
        "() => { window.__homeRBubble = document.querySelector('#chat .msg.user[data-queued]'); }"
    )
    assert app.page.evaluate("() => window.__homeRBubble !== null"), (
        "waiting bubble disappeared when resuming R from home"
    )

    app.open_channel()
    app.drive("connected")

    sent = [m["text"] for m in app.sent() if m.get("type") == "user_text"]
    notices = _not_sent_notices(app, "hello into R")
    reused = app.page.evaluate(
        """() => {
            const bubbles = [...document.querySelectorAll('#chat .msg.user[data-awaiting-echo]')];
            return bubbles.length === 1
                && bubbles[0] === window.__homeRBubble
                && bubbles[0].textContent === 'hello into R'
                && document.querySelectorAll('#chat .msg.user[data-queued]').length === 0;
        }"""
    )
    assert sent == ["hello into R"], f"expected hello into R, got {sent}"
    assert notices == [], f"unexpected not-sent notice: {notices}"
    assert reused, "home-screen text resuming R did not reuse its own bubble"


@pytest.mark.fake_clock
def test_text_typed_on_home_screen_with_resumable_r_is_notified_when_owner_opens_b_before_connect(
    app: AppHarness,
) -> None:
    """Round 4b (d): typing on home with R then opening B before connect settles text with a notice."""
    session_r = "session-r-abandoned"
    app.api[f"/api/sessions/{session_r}"] = _session_detail(session_r, "Welcome back to R")
    app.api[f"/api/sessions/{SESSION_B}"] = _session_detail(SESSION_B, "Welcome back to B")
    app.api["/api/resumable"] = {"session_id": session_r}
    _count_notices(app)
    app.page.evaluate("() => refreshConnectLabel()")
    app.page.wait_for_function(
        "(id) => resumableSessionId === id", arg=session_r, timeout=8000,
    )

    app.hang("/api/offer")
    _submit(app, "abandoned home text")
    app.page.wait_for_function("() => connectionAttempt !== null", timeout=8000)

    _open_from_list(app, SESSION_B)
    shown_in_b = _waiting_texts(app)
    app.api["/api/offer"] = {
        **app.api["/api/offer"],
        "pc_id": "pc-b-after-home",
        "session_id": SESSION_B,
        "resumed": True,
        "turns": [],
    }
    app.hung.discard("/api/offer")
    app.start_conversation()
    app.open_channel()
    app.drive("connected")

    sent_in_b = [m["text"] for m in app.sent() if m.get("type") == "user_text"]
    assert shown_in_b == [], f"abandoned home text shown in B: {shown_in_b}"
    assert sent_in_b == [], f"abandoned home text sent in B: {sent_in_b}"
    assert _not_sent_notices(app, "abandoned home text") == []
    state = _composer_state(app)
    assert state["value"] == "abandoned home text", f"not restored to #text: {state}"
    assert state["open"] is True
    assert state["focused"] is False


@pytest.mark.fake_clock
def test_d5_text_typed_in_the_unnamed_replacement_is_treated_like_xs_text(
    app: AppHarness,
) -> None:
    """R16 M1: text typed in an unnamed replacement before it opens must not land in resumable R."""
    session_x = "session-x-r16-m1"
    session_r = "session-r-r16-m1"
    _live_conversation(app, session_x, "Hello X")
    app.api[f"/api/sessions/{session_r}"] = _session_detail(session_r, "Hello R")
    app.api["/api/resumable"] = {"session_id": session_r}
    app.page.evaluate("() => refreshConnectLabel()")
    app.page.wait_for_function(
        "(id) => resumableSessionId === id", arg=session_r, timeout=8000,
    )
    _count_notices(app)

    app.break_endpoint("/api/offer")
    app.drive("failed")
    app.exhaust_recovery()
    _submit(app, "typed for X")
    app.await_connection_attempt()

    app.repair_endpoint("/api/offer")
    app.api["/api/offer"] = {
        **app.api["/api/offer"],
        "pc_id": "pc-fresh-m1",
        "session_id": None,
        "resumed": False,
        "turns": [],
    }
    app.start_conversation()
    app.page.wait_for_function("() => openSessionId === null", timeout=8000)
    _submit(app, "typed in the replacement")
    assert _waiting_texts(app) == ["typed for X", "typed in the replacement"]

    app.break_endpoint("/api/offer")
    app.drive("failed")
    app.exhaust_recovery()

    app.repair_endpoint("/api/offer")
    app.api["/api/offer"] = {
        **app.api["/api/offer"],
        "pc_id": "pc-r-m1",
        "session_id": session_r,
        "resumed": True,
        "turns": [],
    }
    app.start_conversation()
    app.open_channel()
    app.drive("connected")

    sent_in_r = [m["text"] for m in app.sent() if m.get("type") == "user_text"]
    assert sent_in_r == [], f"text typed in the replacement was delivered into R: {sent_in_r}"
    assert _waiting_texts(app) == []
    assert _not_sent_notices(app, "typed for X") == []
    assert _not_sent_notices(app, "typed in the replacement") == []
    state = _composer_state(app)
    assert state["value"] == "typed for X typed in the replacement", f"wrong #text: {state}"
    assert state["open"] is True
    assert state["focused"] is False


@pytest.mark.fake_clock
def test_text_in_failed_unnamed_replacement_is_notified_when_plain_offer_resolves_to_z(
    app: AppHarness,
) -> None:
    """R16 M1 twin: no resumable; replacement fails; plain connect answered with Z settles both with notices."""
    session_x = "session-x-r16-twin"
    session_z = "session-z-r16-twin"
    _live_conversation(app, session_x, "Hello X")
    app.api[f"/api/sessions/{session_z}"] = _session_detail(session_z, "Hello Z")
    assert app.page.evaluate("() => resumableSessionId") is None
    _count_notices(app)

    app.break_endpoint("/api/offer")
    app.drive("failed")
    app.exhaust_recovery()
    _submit(app, "typed for X")
    app.await_connection_attempt()

    app.repair_endpoint("/api/offer")
    app.api["/api/offer"] = {
        **app.api["/api/offer"],
        "pc_id": "pc-fresh-twin",
        "session_id": None,
        "resumed": False,
        "turns": [],
    }
    app.start_conversation()
    app.page.wait_for_function("() => openSessionId === null", timeout=8000)
    _submit(app, "typed in the replacement")
    assert _waiting_texts(app) == ["typed for X", "typed in the replacement"]

    app.break_endpoint("/api/offer")
    app.drive("failed")
    app.exhaust_recovery()

    # Plain connect (no resumableSessionId); server resolves to another named conversation Z.
    app.repair_endpoint("/api/offer")
    app.api["/api/offer"] = {
        **app.api["/api/offer"],
        "pc_id": "pc-z-twin",
        "session_id": session_z,
        "resumed": True,
        "turns": [],
    }
    app.start_conversation()
    app.open_channel()
    app.drive("connected")

    sent_in_z = [m["text"] for m in app.sent() if m.get("type") == "user_text"]
    assert sent_in_z == [], f"failed replacement text leaked into Z: {sent_in_z}"
    assert _waiting_texts(app) == []
    assert _not_sent_notices(app, "typed for X") == []
    assert _not_sent_notices(app, "typed in the replacement") == []
    state = _composer_state(app)
    assert state["value"] == "typed for X typed in the replacement", f"wrong #text: {state}"
    assert state["open"] is True
    assert state["focused"] is False


@pytest.mark.fake_clock
def test_unnamed_replacement_opening_and_being_named_sends_both_texts_in_order_in_own_bubbles(
    app: AppHarness,
) -> None:
    """When the unnamed replacement itself opens and is named, both texts deliver once in their own bubbles."""
    session_x = "session-x-r16-ok"
    session_named = "session-named-replacement"
    _live_conversation(app, session_x, "Hello X")
    _count_notices(app)

    app.break_endpoint("/api/offer")
    app.drive("failed")
    app.exhaust_recovery()
    _submit(app, "typed for X")
    app.await_connection_attempt()

    app.repair_endpoint("/api/offer")
    app.api["/api/offer"] = {
        **app.api["/api/offer"],
        "pc_id": "pc-fresh-ok",
        "session_id": None,
        "resumed": False,
        "turns": [],
    }
    app.start_conversation()
    app.page.wait_for_function("() => openSessionId === null", timeout=8000)
    _submit(app, "typed in the replacement")
    assert _waiting_texts(app) == ["typed for X", "typed in the replacement"]
    app.page.evaluate(
        """() => {
            window.__repBubbles = [
                ...document.querySelectorAll('#chat .msg.user[data-queued]')
            ];
        }"""
    )

    app.open_channel()
    app.receive({"type": "session", "session_id": session_named, "turns": [], "resumed": False})
    app.drive("connected")

    sent = [m["text"] for m in app.sent() if m.get("type") == "user_text"]
    assert sent == ["typed for X", "typed in the replacement"]
    assert _not_sent_notices(app, "typed for X") == []
    assert _not_sent_notices(app, "typed in the replacement") == []
    reused = app.page.evaluate(
        """() => {
            const bubbles = [...document.querySelectorAll('#chat .msg.user[data-awaiting-echo]')];
            return bubbles.length === 2
                && bubbles[0] === window.__repBubbles[0]
                && bubbles[0].textContent === 'typed for X'
                && bubbles[1] === window.__repBubbles[1]
                && bubbles[1].textContent === 'typed in the replacement'
                && document.querySelectorAll('#chat .msg.user[data-queued]').length === 0;
        }"""
    )
    assert reused, "replacement texts did not reuse their own bubbles in order"


@pytest.mark.fake_clock
def test_predicate_token_branch_rejects_stale_idless_entry_even_without_helper_rotation(
    app: AppHarness,
) -> None:
    """R16 L1: rotating conversationOwnershipToken directly still keeps a stale id-less entry out."""
    app.break_endpoint("/api/offer")
    _submit(app, "stale token text")
    app.exhaust_recovery()
    assert _waiting_texts(app) == ["stale token text"]

    # Rotate conversationOwnershipToken directly (bypassing setConversationOwnershipToken).
    app.page.evaluate(
        """() => {
            conversationOwnershipToken = "rotated-directly-for-l1-test";
            drawQueuedMessagesForOpenSession();
        }"""
    )
    assert _waiting_texts(app) == [], "predicate drew stale id-less entry after direct token rotation"

    app.repair_endpoint("/api/offer")
    app.api["/api/offer"] = {
        **app.api["/api/offer"],
        "pc_id": "pc-l1-next",
        "session_id": None,
        "resumed": False,
        "turns": [],
    }
    app.start_conversation()
    app.open_channel()
    app.drive("connected")

    sent = [m["text"] for m in app.sent() if m.get("type") == "user_text"]
    assert sent == [], f"predicate flushed stale id-less entry after direct token rotation: {sent}"


@pytest.mark.fake_clock
def test_restored_text_appends_after_existing_composer_draft_with_newline(
    app: AppHarness,
) -> None:
    """Round 4d (a): mid-typing 'abc' when text is restored yields 'abc\\n<restored>' without overwriting."""
    app.api[f"/api/sessions/{SESSION_B}"] = _session_detail(SESSION_B, "Hello B")
    _count_notices(app)
    app.break_endpoint("/api/offer")
    _submit(app, "undelivered home thought")
    app.exhaust_recovery()

    # Owner is mid-typing "abc" in the composer when opening B.
    app.page.evaluate(
        """() => {
            const input = document.getElementById('text');
            input.value = 'abc';
        }"""
    )
    _open_from_list(app, SESSION_B)

    state = _composer_state(app)
    assert state["value"] == "abc undelivered home thought", f"draft overwritten or wrong separator: {state}"
    assert state["open"] is True
    assert state["focused"] is False
    assert _waiting_texts(app) == []
    assert _not_sent_notices(app, "undelivered home thought") == []


@pytest.mark.fake_clock
def test_multiple_restored_texts_keep_typing_order_in_composer(
    app: AppHarness,
) -> None:
    """Round 4d (b): two restored texts appear in #text in typing order separated by newline."""
    app.api[f"/api/sessions/{SESSION_B}"] = _session_detail(SESSION_B, "Hello B")
    _count_notices(app)
    app.break_endpoint("/api/offer")
    _submit(app, "first home line")
    _submit(app, "second home line")
    app.exhaust_recovery()

    _open_from_list(app, SESSION_B)

    state = _composer_state(app)
    assert state["value"] == "first home line second home line", f"order lost: {state}"
    assert state["open"] is True
    assert state["focused"] is False
    assert _waiting_texts(app) == []
    assert _not_sent_notices(app, "first home line") == []
    assert _not_sent_notices(app, "second home line") == []


@pytest.mark.fake_clock
def test_pressing_send_after_restore_sends_restored_text_once_in_current_conversation(
    app: AppHarness,
) -> None:
    """Round 4d (c): pressing #send after text is restored sends it once in the open conversation."""
    app.api[f"/api/sessions/{SESSION_B}"] = _session_detail(SESSION_B, "Hello B")
    _count_notices(app)
    app.break_endpoint("/api/offer")
    _submit(app, "send me in B manually")
    app.exhaust_recovery()

    app.repair_endpoint("/api/offer")
    app.api["/api/offer"] = {
        **app.api["/api/offer"],
        "pc_id": "pc-b-manual-send",
        "session_id": SESSION_B,
        "resumed": True,
        "turns": [],
    }
    _open_from_list(app, SESSION_B)
    app.start_conversation()
    app.open_channel()
    app.drive("connected")

    # Not sent automatically; sits in #text waiting for the owner.
    assert [m["text"] for m in app.sent() if m.get("type") == "user_text"] == []
    assert _composer_state(app)["value"] == "send me in B manually"

    # Owner presses send -> sent once in B, box clears.
    app.page.locator("#send").click()
    assert [m["text"] for m in app.sent() if m.get("type") == "user_text"] == [
        "send me in B manually"
    ]
    assert _composer_state(app)["value"] == ""
    assert _not_sent_notices(app, "send me in B manually") == []
