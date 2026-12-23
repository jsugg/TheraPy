"""A held voice turn with nowhere to go must be seen, retried, and delivered.

The 2026-07-24 field incident: the owner held the halo and spoke for minutes
into a conversation whose data channel had silently died. The captured turn
went into ``queuedAudioTurns`` — which drains only on an open channel — and
sat there forever: no bubble, no pending mark, no timeout, no failure copy,
and nothing asked for a new connection. The typed path already does all of
this (a queued bubble, a reconnection kick, an echo timer); the voice path,
the one the app leads with, did none of it.

What these tests pin, in the owner's terms:
- a finished held turn that could not reach the wire is *visible* as waiting;
- it *asks for a connection* the way a queued typed message does;
- if it still cannot be delivered within a bounded time, the turn machine
  says so out loud instead of staying "sending" forever;
- and when a connection carries again, the turn arrives whole while its waiting
  mark remains until the server confirms durable storage.
"""

from __future__ import annotations

import pytest

from tests.suites.dom.harness import AppHarness
from tests.suites.dom.ramp_microphone import open_ramp_microphone, play
from tests.suites.dom.test_capture_graph_failure_recovery import (
    _retained_drafts,  # pyright: ignore[reportPrivateUsage]
    _spy_on_retained_drafts,  # pyright: ignore[reportPrivateUsage]
)
from tests.suites.dom.voice_capture_observer import wait_until_heard

pytestmark = [pytest.mark.dom, pytest.mark.usefixtures("speaking_microphone")]

PENDING_BUBBLES = ".msg.user[data-voice-pending]:not([data-voice-transcribing])"


def _connected_without_a_channel(app: AppHarness) -> None:
    """A negotiated peer whose data channel never opened — the field shape."""
    app.start_conversation()
    app.drive("connected")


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


def _wait_queued_phase(app: AppHarness, phase: str) -> None:
    """Block until an audio_turn of this phase is waiting for a channel."""
    app.page.wait_for_function(
        """want => {
            if (captureGraph?.ledger) {
              return want === 'begin'
                ? !!nativeRows.get(nativeGesture)?.policyAdmitted
                : [...audioTurnOutbox.values()].some(entry=>entry.ledger);
            }
            return queuedAudioTurns.some(
              message=>message.type==='audio_turn' && message.phase===want);
        }""",
        arg=phase,
        timeout=8000,
    )


def _hold_a_turn_into_the_void(app: AppHarness) -> None:
    """Hold, speak, lift — against a channel that never opened."""
    _press(app)
    _wait_queued_phase(app, "begin")
    wait_until_heard(app)
    app.page.wait_for_timeout(300)  # the message the owner is entrusting to us
    _lift(app)
    _wait_queued_phase(app, "end")


def _pending_bubbles(app: AppHarness) -> int:
    return app.page.evaluate(
        f"() => document.querySelectorAll('{PENDING_BUBBLES}').length",
    )


def test_a_held_turn_with_no_channel_is_visibly_waiting(app: AppHarness) -> None:
    """The turn joins the transcript marked as waiting, like a typed one would.

    This is the silent black hole: the owner spoke, lifted, and the app showed
    nothing at all — no bubble, no mark, no difference between "sent" and
    "swallowed". A message that vanishes on submit reads as one that was lost.
    """
    _connected_without_a_channel(app)

    _hold_a_turn_into_the_void(app)

    assert _pending_bubbles(app) >= 1, "the undelivered turn is invisible"


@pytest.mark.fake_clock
def test_a_held_turn_that_cannot_drain_asks_for_a_connection(
    app: AppHarness,
) -> None:
    """An undeliverable turn kicks a new connection, as a queued typed one does.

    In the field the peer was negotiated-but-dead and the owner's hold was the
    clearest possible signal to reconnect; nothing acted on it, because only
    ``!micTrack`` ever started a conversation and the dead peer's track was
    still alive.
    """
    _connected_without_a_channel(app)

    _hold_a_turn_into_the_void(app)
    # The channel's 3000 ms grace, then the recovery's first slot of at most 500 ms.
    app.fast_forward(3.5)

    app.page.wait_for_function(
        "() => window.__rtc.peers.length >= 2",
        timeout=4000,
    )


def test_a_held_turn_rides_a_peer_that_is_still_connecting(app: AppHarness) -> None:
    """A turn completed while its peer is still connecting waits for that channel.

    Kicking a new connection here tore down the peer about to open, and the
    microphone with it. A capture producer whose `done` follows the release by
    its boundary margin finishes turns in exactly this window.
    """
    app.start_conversation()
    app.drive("connecting")

    _hold_a_turn_into_the_void(app)
    app.drive("connected")
    app.open_channel()
    app.page.wait_for_function(
        """() => (window.__rtc.channel()?.sent || [])
            .map((raw) => JSON.parse(raw))
            .some((message) => message.type === "audio_turn"
                && message.phase === "end")""",
        timeout=4000,
    )

    assert app.page.evaluate("() => window.__rtc.peers.length") == 1, (
        "a turn finishing on a connecting peer replaced that peer"
    )


@pytest.mark.fake_clock
def test_a_turn_no_channel_takes_waits_in_dots_until_the_outage_is_told(
    app: AppHarness,
) -> None:
    """A turn that never reached the wire is not limbo, and not a failure of its own either.

    The turn machine sat in "sending" for four minutes in the field, with no word.
    The app keeps trying meanwhile; the message shows its dots, nothing beside it
    asks me to say it again, and what is wrong is told once, by the banner.
    """
    _connected_without_a_channel(app)

    _hold_a_turn_into_the_void(app)

    app.let_attempts_run(60)
    assert _pending_bubbles(app) >= 1, "the waiting message lost its place on screen"
    assert not app.banner_visible, "a minute of trying was told as an outage"
    assert app.page.evaluate("() => document.getElementById('turn-status').textContent") == ""

    app.exhaust_recovery()

    assert app.banner_visible, "nobody ever said what was wrong"
    assert _pending_bubbles(app) >= 1
    assert app.page.evaluate("() => document.getElementById('turn-status').textContent") == ""


@pytest.mark.fake_clock
def test_a_live_channel_delivers_with_nothing_left_waiting(app: AppHarness) -> None:
    """The inverse: a confirmed live-channel turn leaves nothing waiting.

    Local queue drain still waits visibly because only the server can confirm
    durable delivery. Its accepted ACK removes that mark and, well past the
    delivery budget, no failure appears for the confirmed turn.
    """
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
    )
    (turn_id,) = {
        message.get("turn_id")
        for message in app.sent()
        if message.get("type") == "audio_turn"
    }

    assert _pending_bubbles(app) == 1, "local queue drain falsely claimed delivery"
    app.receive(
        {"type": "audio_turn_ack", "turn_id": turn_id, "status": "accepted",
         "acceptance": "durable_audio", "session_id": "test-session"},
    )
    assert _pending_bubbles(app) == 0, "a confirmed turn left its waiting mark"
    assert app.page.locator(".msg.user[data-voice-transcribing]").count() == 1
    for _ in range(25):
        app.fast_forward(1)
    assert app.turn["state"] != "failed", "a confirmed turn was reported lost"


def test_the_waiting_turn_arrives_whole_once_a_connection_returns(
    app: AppHarness,
) -> None:
    """Delivery is the point: the queued turn survives the reconnect and lands.

    The kicked connection comes up, its channel opens, and the whole held turn
    — one begin, its audio, one end — drains onto the new channel in order. The
    waiting mark stays until the server confirms durable storage, then comes off.
    """
    _connected_without_a_channel(app)

    _hold_a_turn_into_the_void(app)

    app.page.wait_for_function(
        "() => window.__rtc.peers.length >= 2",
        timeout=4000,
    )
    app.await_connection_attempt()
    app.drive("connected")
    app.open_channel()

    app.page.wait_for_function(
        """() => (window.__rtc.channel()?.sent || [])
            .map((raw) => JSON.parse(raw))
            .some((message) => message.type === "audio_turn"
                && message.phase === "end")""",
    )
    phases = [
        str(message["phase"])
        for message in app.sent()
        if message.get("type") == "audio_turn"
    ]
    assert phases[0] == "begin", "the turn arrived without its opening"
    assert phases[-1] == "end", "the turn arrived without its close"
    assert phases.count("begin") == 1, "the turn opened more than once"
    assert phases.count("end") == 1, "the turn closed more than once"
    assert _pending_bubbles(app) == 1, "local queue drain falsely claimed delivery"
    (turn_id,) = {
        message.get("turn_id")
        for message in app.sent()
        if message.get("type") == "audio_turn"
    }
    app.receive(
        {"type": "audio_turn_ack", "turn_id": turn_id, "status": "accepted",
         "acceptance": "durable_audio", "session_id": "test-session"},
    )
    assert _pending_bubbles(app) == 0, "a confirmed turn left its waiting mark"
    assert app.page.locator(".msg.user[data-voice-transcribing]").count() == 1


def test_the_native_recorder_keeps_the_next_turn_after_reconnect(
    app: AppHarness,
) -> None:
    """Retiring the sealed turn's source must leave the next turn on native capture."""
    _connected_without_a_channel(app)
    _hold_a_turn_into_the_void(app)
    assert app.page.evaluate("() => captureGraph?.kind") == "mstp"
    app.page.evaluate("() => { window.__retiringSource = captureSource; }")
    _spy_on_retained_drafts(app)
    app.page.wait_for_function("() => window.__rtc.peers.length >= 2", timeout=4000)
    app.await_connection_attempt()
    app.drive("connected")
    app.open_channel()
    app.page.wait_for_function(
        """() => (window.__rtc.channel()?.sent || []).map(JSON.parse)
            .some(message => message.type === 'audio_turn' && message.phase === 'end')""",
        timeout=8000,
    )
    first = [m for m in app.sent() if m.get("type") == "audio_turn"]
    assert any(m.get("phase") == "chunk" and m.get("pcm") for m in first), first
    (turn_id,) = {m["turn_id"] for m in first}
    app.receive(
        {
            "type": "audio_turn_ack",
            "turn_id": turn_id,
            "status": "accepted",
            "acceptance": "durable_audio",
            "session_id": "test-session",
        },
    )
    app.page.wait_for_function(
        "() => !!captureSource && captureSource !== window.__retiringSource",
        timeout=8000,
    )
    # A press within some 30 ms of the swap finds a block with no sound and is posted later.
    app.page.wait_for_timeout(300)
    _press(app)
    _wait_queued_phase(app, "begin")
    second_producer = app.page.evaluate("() => captureGraph?.kind")
    app.page.wait_for_timeout(300)
    _lift(app)
    app.page.wait_for_function(
        """(prior) => (window.__rtc.channel()?.sent || []).map(JSON.parse).some(message =>
            message.type === 'audio_turn' && message.phase === 'end' && message.turn_id !== prior)""",
        arg=turn_id,
        timeout=8000,
    )
    assert any(
        m.get("type") == "audio_turn"
        and m.get("turn_id") != turn_id
        and m.get("phase") == "chunk"
        and m.get("pcm")
        for m in app.sent()
    ), [(draft["id"], draft["disposition"], draft["reason"]) for draft in _retained_drafts(app)]
    assert second_producer == "mstp", f"the next turn used {second_producer}"
