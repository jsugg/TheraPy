"""A voice turn is held until the server confirms it, and resent on reconnect.

The server now confirms a voice turn only once it is durably stored, and stores
a resent turn exactly once — it dedupes by turn id. This is the client's half of
that contract: it keeps every turn it has sent until the matching
``audio_turn_ack`` arrives, and when a dropped connection is replaced it resends
— whole, under the same turn id — every turn not yet confirmed. So a turn sent
into a connection that died before the turn was stored is not lost: the next
channel carries it again, and the server stores it once.

Against the current client these fail: it sends no ``turn_id``, drops each
audio_turn message the instant it reaches the channel, and ignores
``audio_turn_ack`` — so a turn the server never confirmed is gone the moment its
channel is.
"""

from __future__ import annotations

import pytest

from tests.suites.dom.harness import AppHarness
from tests.suites.dom.ramp_microphone import open_ramp_microphone, play

pytestmark = pytest.mark.dom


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
    """The audio_turn messages on the channel the client is using now, in order."""
    return [message for message in app.sent() if message.get("type") == "audio_turn"]


def _wait_for_end(app: AppHarness) -> None:
    """Block until an audio_turn ``end`` has reached the current channel."""
    app.page.wait_for_function(
        """() => (window.__rtc.channel()?.sent || [])
            .map((raw) => JSON.parse(raw))
            .some((m) => m.type === "audio_turn" && m.phase === "end")""",
    )


def _send_a_turn_on_a_live_channel(app: AppHarness) -> None:
    """Speak a whole turn into a peer that is up, so it goes out on the wire."""
    open_ramp_microphone(app)
    app.start_conversation()
    app.open_channel()
    app.drive("connected")
    _press(app)
    play(app, 4_800, 0)  # the message the owner is entrusting to us
    _lift(app)
    _wait_for_end(app)


def _reconnect(app: AppHarness) -> None:
    """Replace the connection the way the app's own recovery does.

    The channel dies mid-flight and a fresh one is built in its place. Waiting
    for the attempt to settle addresses the peer that actually opens, not one it
    already superseded.
    """
    before = app.page.evaluate("() => window.__rtc.peers.length")
    app.close_channel()
    app.page.evaluate(
        "() => { startConversation().catch(observeConnectionRejection); }",
    )
    app.page.wait_for_function(
        "(n) => window.__rtc.peers.length > n",
        arg=before,
        timeout=8000,
    )
    app.await_connection_attempt()
    app.drive("connected")
    app.open_channel()


def test_a_turn_sent_before_any_ack_is_resent_whole_on_reconnect(
    app: AppHarness,
) -> None:
    """The point: a turn the server never confirmed survives a dropped channel.

    It went out once on a live channel, under a turn id. The server never
    acknowledged it, and the channel it rode dies. The replacement channel has
    to carry the whole turn again — one begin, its audio, one end — under the
    same id, so the server can store it once and the message is never lost.
    """
    _send_a_turn_on_a_live_channel(app)

    turn_ids = {message.get("turn_id") for message in _audio_turns(app)}
    assert turn_ids, "no audio_turn reached the channel at all"
    assert None not in turn_ids, (
        "the client sent an audio_turn with no turn_id; a turn the server cannot "
        "name is one it can neither confirm nor dedupe on resend"
    )
    assert len(turn_ids) == 1, "one held turn went out under more than one id"
    (turn_id,) = turn_ids

    _reconnect(app)  # the server never confirmed it; the channel it rode is gone

    resent = _audio_turns(app)  # the fresh channel's messages
    phases = [message.get("phase") for message in resent]
    assert phases.count("begin") == 1, (
        "the unconfirmed turn was not resent whole on the new channel; a message "
        f"spoken into a dropped connection was lost (phases={phases})"
    )
    assert phases.count("end") == 1, (
        "the resent turn never finished on the new channel; a message spoken "
        f"into a dropped connection was cut short (phases={phases})"
    )
    assert {message.get("turn_id") for message in resent} == {turn_id}, (
        "the turn was resent under a different id; the server would store it twice"
    )
    assert any(
        message.get("phase") == "chunk" and message.get("pcm") for message in resent
    ), "the turn was resent without its audio; only its framing came back whole"


def test_a_confirmed_turn_is_not_resent_on_reconnect(app: AppHarness) -> None:
    """The inverse: once confirmed, the client lets go and does not resend.

    A turn the server has durably stored must not ride the next channel too —
    that would be the client holding forever what it was told is safe, and the
    server storing (and replying to) the same utterance again.
    """
    _send_a_turn_on_a_live_channel(app)
    (turn_id,) = {message.get("turn_id") for message in _audio_turns(app)}

    app.receive(
        {
            "type": "audio_turn_ack",
            "turn_id": turn_id,
            "status": "accepted",
            "acceptance": "durable_audio",
            "session_id": "test-session",
        },
    )

    _reconnect(app)

    assert _audio_turns(app) == [], (
        "a turn the server already confirmed was resent on reconnect; the client "
        "is still holding what it was told is safe to let go"
    )
