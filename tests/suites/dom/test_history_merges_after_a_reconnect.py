"""A reconnect fills server-known holes without erasing newer visible words.

The server owns the stored transcript, but the screen can briefly be either
behind it or ahead of it. These tests replay the server's real session-state
message through the replacement data channel and require the client to repaint
only when the stored turn count proves that something is missing.

Optimistic typed text and unconfirmed voice remain client-owned while they are
in flight. They must survive a needed repaint without becoming settled turns,
and an ordinary equal or shorter replay must leave the existing DOM untouched.
"""

from __future__ import annotations

from urllib.parse import urljoin

import pytest
from playwright.sync_api import ElementHandle

from tests.suites.dom.harness import AppHarness
from therapy.voice.protocol import session_state_message

pytestmark = pytest.mark.dom

SESSION = "test-session"


def _turn(role: str, text: str, modality: str = "text") -> dict[str, str]:
    """Build the exact turn shape carried by a server session-state message."""
    return {
        "role": role,
        "text": text,
        "language": "en",
        "modality": modality,
    }


def _session_state(turns: list[dict[str, str]]) -> dict[str, object]:
    """Build the pipeline's complete session-state payload."""
    return dict(session_state_message(SESSION, True, turns, persona="luna"))


def _live(app: AppHarness) -> None:
    """Take the current peer to an open channel that can receive server state."""
    app.start_conversation()
    app.open_channel()
    app.drive("connected")


def _open_replacement_channel_for_session_replay(app: AppHarness) -> None:
    """Reach the replacement channel after reconnect reset its history guard.

    The real session state follows ``client_ready`` on the data channel. Holding
    the HTTP offer lets the harness open that replacement channel at the same
    boundary, before the offer's duplicate transcript fallback can consume the
    one-render guard.
    """
    previous_peers = app.page.evaluate("() => window.__rtc.peers.length")
    app.hang("/api/offer")
    app.close_channel()
    app.page.evaluate(
        "() => { startConversation().catch(observeConnectionRejection); }",
    )
    app.page.wait_for_function(
        """(count) => window.__rtc.peers.length > count
            && historyLoaded === false
            && window.__rtc.channel()?.onmessage""",
        arg=previous_peers,
        timeout=8000,
    )
    app.open_channel()


def _messages(app: AppHarness) -> list[str]:
    """Return rendered message text in transcript order."""
    return app.page.locator("#chat .msg").all_text_contents()


def _is_current_message(app: AppHarness, element: ElementHandle, index: int) -> bool:
    """Report whether the same message node remains connected at its position."""
    return app.page.evaluate(
        """([node, index]) => node.isConnected
            && node.parentElement?.id === "chat"
            && document.querySelectorAll("#chat .msg")[index] === node""",
        [element, index],
    )


def test_server_turns_missing_from_the_screen_are_painted_once(
    app: AppHarness,
) -> None:
    """The point: a reconnect reveals the stored turn and reply exactly once."""
    _live(app)
    app.type_message("What I am saying now")
    awaiting_echo = app.page.query_selector("#chat .msg[data-awaiting-echo]")
    assert awaiting_echo is not None, (
        "the owner's newest words were not visible while awaiting the server"
    )

    _open_replacement_channel_for_session_replay(app)
    state = _session_state(
        [
            _turn("user", "What the server stored", "voice"),
            _turn("assistant", "The reply the server owed"),
        ],
    )
    app.receive(state)
    app.receive(state)

    rendered = _messages(app)
    assert len(rendered) == 3, (
        f"the reconnect hid or duplicated stored messages (rendered={rendered})"
    )
    assert sum("What the server stored" in text for text in rendered) == 1, (
        "the reconnect hid or duplicated the owner's stored voice turn"
    )
    assert sum("The reply the server owed" in text for text in rendered) == 1, (
        "the reconnect hid or duplicated the reply the server had already stored"
    )
    assert rendered[-1] == "What I am saying now", (
        "the reconnect moved the owner's newer unconfirmed words out of order"
    )
    assert _is_current_message(app, awaiting_echo, 2), (
        "repainting stored history erased the owner's newer unconfirmed words"
    )


def test_a_spoken_reply_upgrades_its_existing_text_bubble(
    app: AppHarness,
) -> None:
    """Audio completion upgrades one stable assistant turn instead of duplicating it."""
    _live(app)
    turn_id = 17
    transcript: dict[str, object] = {
        "type": "transcript",
        "role": "assistant",
        "text": "A reply that becomes playable.",
        "language": "en",
        "id": turn_id,
        "session_id": SESSION,
    }

    app.receive(transcript)
    preview = app.page.query_selector("#chat .msg.assistant")
    assert preview is not None
    # Server truth: the durable audio arrives as its own message, not as a
    # second `transcript`, so one reply stays one reply on the wire.
    app.receive({
        **transcript,
        "type": "transcript_audio",
        "has_audio": True,
        "peaks": [0.2, 0.8],
    })

    messages = app.page.locator("#chat .msg.assistant")
    assert messages.count() == 1
    message = messages.first
    assert message.get_attribute("data-turn-id") == str(turn_id)
    assert _is_current_message(app, preview, 0)
    assert message.locator(".voice-wave, .message-playback").count() == 1
    expected_audio_url = urljoin(
        app.page.url, f"/api/sessions/{SESSION}/turns/{turn_id}/audio"
    )
    assert message.locator(".play-button").get_attribute("data-audio-url") == (
        expected_audio_url
    )


def test_equal_history_replay_restores_a_missed_audio_upgrade(
    app: AppHarness,
) -> None:
    """Durable history upgrades a stable preview even when no turn is missing."""
    _live(app)
    turn_id = 23
    turn: dict[str, object] = {
        "role": "assistant",
        "text": "A durable reply whose audio update was missed.",
        "language": "en",
        "modality": "voice",
        "id": turn_id,
        "session_id": SESSION,
        "audio_path": "/archive/test-session/23.wav",
        "peaks": "0.3,0.7",
    }
    preview = {**turn, "type": "transcript", "has_audio": False}

    app.receive(preview)
    original = app.page.query_selector("#chat .msg.assistant")
    assert original is not None
    app.receive(dict(session_state_message(SESSION, True, [turn], persona="luna")))

    assert _is_current_message(app, original, 0)
    message = app.page.locator("#chat .msg.assistant")
    assert message.count() == 1
    expected_audio_url = urljoin(
        app.page.url, f"/api/sessions/{SESSION}/turns/{turn_id}/audio"
    )
    assert message.locator(".play-button").get_attribute("data-audio-url") == (
        expected_audio_url
    )


def test_equal_server_history_keeps_the_existing_message_node(
    app: AppHarness,
) -> None:
    """The point: an ordinary reconnect does not repaint an equal transcript."""
    _live(app)
    app.receive(
        {
            "type": "transcript",
            "role": "assistant",
            "text": "I am still here",
            "language": "en",
        },
    )
    existing = app.page.query_selector("#chat .msg")
    assert existing is not None, "the message to preserve never reached the screen"

    _open_replacement_channel_for_session_replay(app)
    app.receive(_session_state([_turn("assistant", "I am still here")]))

    assert _is_current_message(app, existing, 0), (
        "an equal server history needlessly replaced the conversation on screen"
    )


def test_an_unconfirmed_voice_bubble_survives_a_needed_repaint(
    app: AppHarness,
) -> None:
    """The point: repainting stored turns keeps one pending voice message newest."""
    _live(app)
    app.page.evaluate(
        """() => document.dispatchEvent(
            new CustomEvent("therapy:voice-start", { detail: { mode: "tap" } }),
        )""",
    )
    app.page.wait_for_function(
        """() => (window.__rtc.channel()?.sent || [])
            .map((raw) => JSON.parse(raw))
            .some((message) => message.type === "audio_turn"
                && message.phase === "begin")""",
        timeout=3000,
    )
    app.page.wait_for_timeout(400)
    app.page.evaluate(
        """() => document.dispatchEvent(
            new CustomEvent(
                "therapy:voice-end",
                { detail: { cancelled: false } },
            ),
        )""",
    )
    app.page.wait_for_function(
        """() => (window.__rtc.channel()?.sent || [])
            .map((raw) => JSON.parse(raw))
            .some((message) => message.type === "audio_turn"
                && message.phase === "end")
            && document.querySelectorAll("#chat .msg[data-voice-pending]").length === 1""",
        timeout=3000,
    )

    _open_replacement_channel_for_session_replay(app)
    app.receive(_session_state([_turn("assistant", "A stored reply")]))

    settled = app.page.locator(
        "#chat .msg:not([data-voice-pending]):not([data-awaiting-echo])",
    ).all_text_contents()
    pending = app.page.locator("#chat .msg[data-voice-pending]")
    assert len(settled) == 1, (
        f"the pending voice message became a duplicate settled turn (settled={settled})"
    )
    assert "A stored reply" in settled[0], (
        "the reconnect failed to paint the server's stored reply"
    )
    assert pending.count() == 1, (
        "the reconnect erased or duplicated the unconfirmed voice message"
    )
    assert app.page.locator("#chat .msg").last.get_attribute("data-voice-pending") == (
        "true"
    ), "the unconfirmed voice message no longer appears after stored history"


def test_shorter_server_history_does_not_erase_live_transcript_text(
    app: AppHarness,
) -> None:
    """The point: a server replay behind the live relay cannot erase visible words."""
    _live(app)
    app.receive(
        {
            "type": "transcript",
            "role": "user",
            "text": "The stored beginning",
            "language": "en",
        },
    )
    app.receive(
        {
            "type": "transcript",
            "role": "assistant",
            "text": "The live reply not stored yet",
            "language": "en",
        },
    )
    live_reply = app.page.query_selector("#chat .msg:last-child")
    assert live_reply is not None, (
        "the live reply to preserve never reached the owner's screen"
    )

    _open_replacement_channel_for_session_replay(app)
    app.receive(_session_state([_turn("user", "The stored beginning")]))

    assert _is_current_message(app, live_reply, 1), (
        "the shorter server history repainted words the owner had already seen"
    )
    rendered = _messages(app)
    assert len(rendered) == 2, (
        f"the shorter server history changed the visible turn count (rendered={rendered})"
    )
    assert rendered[0] == "The stored beginning", (
        "the shorter server history changed the stored beginning already on screen"
    )
    assert "The live reply not stored yet" in rendered[1], (
        "the shorter server history erased words the owner had already seen"
    )
