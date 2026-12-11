"""A sent voice turn stays visible and live until durable confirmation arrives.

Handing ``audio_turn`` messages to a locally open data channel is not delivery:
the server confirms delivery only after it has durably stored the complete turn
or found that no words arrived. These tests hold that boundary. Until the
matching terminal ACK arrives, the owner keeps seeing the pending turn and the
client keeps the whole turn ready to resend. A missing ACK gets two bounded
retries on the same channel; after that, reconnect remains the durable fallback
and a late ACK can still settle it.
"""

from __future__ import annotations

from typing import cast

import pytest

from tests.suites.dom.harness import AppHarness, as_replayed
from tests.suites.dom.ramp_microphone import open_ramp_microphone, play

pytestmark = [pytest.mark.dom, pytest.mark.fake_clock]

PENDING_BUBBLES = ".msg.user[data-voice-pending]:not([data-voice-transcribing])"


def _press(app: AppHarness) -> None:
    app.page.evaluate(
        """() => document.getElementById("mic").dispatchEvent(
            new PointerEvent("pointerdown", {
                pointerId: 1, isPrimary: true, button: 0, buttons: 1,
                clientY: 200, bubbles: true,
            }),
        )""",
    )


def _lift(app: AppHarness) -> None:
    app.page.evaluate(
        """() => document.getElementById("mic").dispatchEvent(
            new PointerEvent("pointerup", {
                pointerId: 1, isPrimary: true, button: 0, bubbles: true,
            }),
        )""",
    )


def _audio_turns(app: AppHarness) -> list[dict[str, object]]:
    """Return every audio-turn message sent on the current channel."""
    return [message for message in app.sent() if message.get("type") == "audio_turn"]


def _pending_bubbles(app: AppHarness) -> int:
    """Return the number of turns still waiting for durable confirmation."""
    return int(
        app.page.evaluate(
            f"() => document.querySelectorAll('{PENDING_BUBBLES}').length",
        )
    )


def _send_a_turn(app: AppHarness) -> tuple[str, list[dict[str, object]]]:
    """Send one complete PCM turn on a live channel and return its wire image."""
    open_ramp_microphone(app)
    app.start_conversation()
    app.open_channel()
    app.drive("connected")
    _press(app)
    play(app, 4_800, 0)
    _lift(app)
    app.page.wait_for_function(
        """() => (window.__rtc.channel()?.sent || [])
            .map((raw) => JSON.parse(raw))
            .some((message) => message.type === "audio_turn"
                && message.phase === "end")""",
        timeout=30000,
    )
    sent = _audio_turns(app)
    turn_ids = {message.get("turn_id") for message in sent}
    assert len(turn_ids) == 1
    (turn_id,) = turn_ids
    assert isinstance(turn_id, str)
    assert turn_id
    assert sent[0].get("phase") == "begin"
    assert sent[-1].get("phase") == "end"
    assert any(
        message.get("phase") == "chunk" and message.get("pcm") for message in sent
    )
    return turn_id, sent


def _advance_past_ack_deadline(app: AppHarness) -> None:
    """Cross one ACK budget in steps, settling page work between each step."""
    deadline_ms = int(app.page.evaluate("() => AUDIO_TURN_ACK_DEADLINE_MS"))
    remaining_ms = deadline_ms + 1
    while remaining_ms:
        step_ms = min(1000, remaining_ms)
        app.fast_forward(step_ms / 1000)
        app.page.evaluate("() => new Promise((resolve) => queueMicrotask(resolve))")
        remaining_ms -= step_ms


def _replace_channel(app: AppHarness) -> None:
    """Close the current channel and open the replacement recovery built."""
    peer_count = app.page.evaluate("() => window.__rtc.peers.length")
    app.close_channel()
    # close_channel arms the app's autonomous retry (~400ms), which can build a
    # stale peer after our manual reconnect below and orphan the waits over it.
    # Stop the autonomous retry so the replacement's channel is the only peer.
    app.page.evaluate("() => window.Reconnect.stop()")
    app.page.evaluate(
        "() => { startConversation().catch(observeConnectionRejection); }",
    )
    app.page.wait_for_function(
        "(count) => window.__rtc.peers.length > count",
        arg=peer_count,
        timeout=8000,
    )
    app.await_connection_attempt()
    app.drive("connected")
    app.open_channel()


def test_a_sent_turn_stays_pending_until_the_server_confirms_it(
    app: AppHarness,
) -> None:
    """A drained local send queue cannot claim a turn is durably delivered."""
    turn_id, _ = _send_a_turn(app)

    assert _pending_bubbles(app) == 1, (
        "the pending mark cleared when local sends drained, before any server ACK"
    )

    app.receive(
        {"type": "audio_turn_ack", "turn_id": turn_id, "status": "accepted",
         "acceptance": "durable_audio", "session_id": "test-session"},
    )

    assert _pending_bubbles(app) == 0


def test_a_native_turn_ignores_durable_confirmation_for_another_conversation(
    request: pytest.FixtureRequest,
) -> None:
    app = cast("AppHarness", request.getfixturevalue("app"))
    turn_id, first_transmission = _send_a_turn(app)
    receipt = {"type": "audio_turn_ack", "turn_id": turn_id, "status": "accepted",
               "acceptance": "durable_audio"}
    app.receive({**receipt, "session_id": "different-session"})
    assert _pending_bubbles(app) == 1
    _advance_past_ack_deadline(app)
    assert _audio_turns(app) == first_transmission + as_replayed(first_transmission)
    app.receive({**receipt, "session_id": "test-session"})
    assert app.page.locator("[data-voice-transcribing]").count() == 1


def test_an_unconfirmed_turn_is_resent_on_the_same_channel_after_the_deadline(
    app: AppHarness,
) -> None:
    """A missing ACK resends the complete PCM turn on its still-open channel."""
    turn_id, first_transmission = _send_a_turn(app)
    channel_index = app.page.evaluate(
        "() => window.__rtc.peers.at(-1).channels.indexOf(window.__rtc.channel())"
    )

    _advance_past_ack_deadline(app)

    assert (
        app.page.evaluate(
            "() => window.__rtc.peers.at(-1).channels.indexOf(window.__rtc.channel())"
        )
        == channel_index
    )
    sent = _audio_turns(app)
    assert sent == first_transmission + as_replayed(first_transmission)
    assert {message.get("turn_id") for message in sent} == {turn_id}
    assert any(
        message.get("phase") == "chunk" and message.get("pcm")
        for message in sent[len(first_transmission) :]
    ), "the same-channel resend omitted the captured PCM"


def test_the_ack_deadline_starts_only_after_end_reaches_channel_send(
    app: AppHarness,
) -> None:
    """Backpressure cannot consume the durable-confirmation budget."""
    open_ramp_microphone(app)
    app.start_conversation()
    app.open_channel()
    app.drive("connected")
    app.page.evaluate(
        "() => { window.__rtc.channel().bufferedAmount = 5 * 1024 * 1024; }"
    )
    _press(app)
    play(app, 4_800, 0)
    _lift(app)
    app.page.wait_for_function(
        """() => captureGraph?.ledger
            ? [...audioTurnOutbox.values()].some(entry => entry.ledger && entry.ackChannel === null)
            : queuedAudioTurns.some(message => message.type === "audio_turn" && message.phase === "end")""",
        timeout=30000,
    )

    _advance_past_ack_deadline(app)

    assert _audio_turns(app) == [], (
        "the ACK deadline fired while the complete turn was still backpressured"
    )

    app.page.evaluate("() => { window.__rtc.channel().bufferedAmount = 0; }")
    app.fast_forward(0.05)
    app.page.wait_for_function(
        """() => (window.__rtc.channel()?.sent || [])
            .map((raw) => JSON.parse(raw))
            .some((message) => message.type === "audio_turn"
                && message.phase === "end")""",
        timeout=30000,
    )
    first_transmission = _audio_turns(app)

    _advance_past_ack_deadline(app)

    assert _audio_turns(app) == first_transmission * 2


def test_automatic_resends_stop_at_the_bound_but_the_turn_is_not_dropped(
    app: AppHarness,
) -> None:
    """The channel's one retry runs out without discarding the turn."""
    turn_id, first_transmission = _send_a_turn(app)

    for _ in range(5):
        _advance_past_ack_deadline(app)

    # The first send and the one resend the channel policy allows, and no more:
    # the deadline after that is what gives up on this channel rather than
    # spending the recording a third time over it.
    assert _audio_turns(app) == first_transmission + as_replayed(first_transmission)
    assert app.page.evaluate(
        "(pendingId) => audioTurnOutbox.has(pendingId)",
        turn_id,
    ), "the retry bound discarded a turn that reconnect still owes"
    # Out of automatic attempts, so the bubble stops promising: it says the turn
    # is undelivered and offers the retry that asks for a connection now. It used
    # to sit here still reading "sending…" over a channel that had demonstrably
    # stopped answering for it.
    assert _pending_bubbles(app) == 0, (
        "the bubble kept claiming to be in flight after the last attempt ran out"
    )
    assert app.page.evaluate(
        """() => {
            const bubbles = [...document.querySelectorAll('.msg.user')]
                .filter((el) => el.dataset.voiceUndelivered === 'true');
            return bubbles.length === 1
                && bubbles[0].querySelector('[data-voice-undelivered-retry]') !== null;
        }"""
    ), "the settled turn offers no way to ask for it to go again"
    app.page.evaluate("() => telemetry.flush()")
    delivery_outcomes = [
        event.get("outcome")
        for event in app.telemetry_events
        if event.get("name") == "audio_turn_undelivered"
    ]
    assert delivery_outcomes == ["timeout", "failed"]

    app.receive(
        {"type": "audio_turn_ack", "turn_id": turn_id, "status": "accepted",
         "acceptance": "durable_audio", "session_id": "test-session"},
    )

    # A late ACK is still an ACK: the turn the app had given up on arrived after
    # all, so the note about it goes away rather than staying on screen next to a
    # message the server plainly has.
    assert _pending_bubbles(app) == 0
    assert app.page.evaluate(
        """() => [...document.querySelectorAll('.msg.user')]
            .every((el) => el.dataset.voiceUndelivered !== 'true')"""
    ), "the settled note outlived the ACK that answered it"
    assert not app.page.evaluate(
        "(pendingId) => audioTurnOutbox.has(pendingId)",
        turn_id,
    )


def test_an_ack_for_a_different_turn_does_not_settle_the_pending_one(
    app: AppHarness,
) -> None:
    """An accepted ACK settles only the outbox entry it names."""
    turn_id, _ = _send_a_turn(app)

    app.receive(
        {
            "type": "audio_turn_ack",
            "turn_id": "a-different-turn",
            "status": "accepted",
            "acceptance": "durable_audio",
            "session_id": "test-session",
        },
    )

    assert _pending_bubbles(app) == 1
    assert app.page.evaluate(
        "(pendingId) => audioTurnOutbox.has(pendingId)",
        turn_id,
    )


def test_replacing_the_channel_cancels_its_stale_ack_deadline(
    app: AppHarness,
) -> None:
    """Only the replacement channel's timer may resend an unconfirmed turn."""
    _, first_transmission = _send_a_turn(app)

    _replace_channel(app)
    app.page.wait_for_function(
        """() => (window.__rtc.channel()?.sent || [])
            .map((raw) => JSON.parse(raw))
            .some((message) => message.type === "audio_turn"
                && message.phase === "end")""",
        timeout=30000,
    )
    assert _audio_turns(app) == as_replayed(first_transmission)

    _advance_past_ack_deadline(app)

    assert _audio_turns(app) == as_replayed(first_transmission) * 2, (
        "the replaced channel's stale timer raced the replacement's one"
    )


def test_an_unknown_ack_status_does_not_settle_the_pending_turn(
    app: AppHarness,
) -> None:
    """Only a closed terminal status can release the recording I still hold."""
    turn_id, _ = _send_a_turn(app)

    app.receive(
        {"type": "audio_turn_ack", "turn_id": turn_id, "status": "pending"},
    )

    assert _pending_bubbles(app) == 1
    assert app.page.evaluate(
        "(pendingId) => audioTurnOutbox.has(pendingId)",
        turn_id,
    )
