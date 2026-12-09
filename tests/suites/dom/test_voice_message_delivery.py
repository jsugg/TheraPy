"""A long voice message must arrive entirely, however slow the connection is.

The field failure, twice over: the owner opens a fresh conversation, holds the
halo, speaks a long message, and only the last two or three words arrive. The
client's own telemetry named the cause — the WebRTC connection takes ~3.75 s to
come up (offer to data-channel open), and the mic audio does not reach the
server until it does. Everything said in those seconds is gone, because it was
only ever streamed over a peer that was not carrying yet.

The remedy the owner chose is to buffer the whole held utterance on the client
and deliver it over the data channel — which is ordered and reliable, unlike the
media path — so the message no longer depends on the connection being up at the
instant it is spoken, nor on a hostile network not dropping media packets.

These tests are the client's half of that contract. They hold the halo while the
channel is still connecting, speak into it, and then assert the audio spoken
before the channel opened is delivered once it does. Against the current client
they fail: there is no capture and no `audio_turn`, so nothing spoken before the
peer connects is ever sent anywhere.
"""

from __future__ import annotations

import base64
import time

import pytest

from tests.suites.dom.harness import AppHarness

pytestmark = pytest.mark.dom


def _press(app: AppHarness) -> None:
    """Press and hold the halo, the way the gesture layer sees a real finger."""
    app.page.evaluate(
        """() => document.getElementById("mic").dispatchEvent(
            new PointerEvent("pointerdown", {
                pointerId: 1, isPrimary: true, button: 0, buttons: 1, bubbles: true,
            }),
        )""",
    )


def _lift(app: AppHarness) -> None:
    """Let go, the ordinary way a hold ends."""
    app.page.evaluate(
        """() => document.getElementById("mic").dispatchEvent(
            new PointerEvent("pointerup", {
                pointerId: 1, isPrimary: true, button: 0, bubbles: true,
            }),
        )""",
    )


def _delivered_audio_seconds(app: AppHarness) -> float:
    """How many seconds of PCM the client put on the channel as `audio_turn`.

    The payload is base64 PCM16 mono at 16 kHz, so two bytes a sample and 16 000
    samples a second. Length is enough to tell "the whole message" from "the tail
    that happened to land after the peer came up" without pinning exact samples.
    """
    frames = [
        message
        for message in app.sent()
        if message.get("type") == "audio_turn" and message.get("pcm")
    ]
    samples = sum(len(base64.b64decode(str(frame["pcm"]))) // 2 for frame in frames)
    return samples / 16_000


def test_audio_held_before_the_channel_opens_is_delivered(app: AppHarness) -> None:
    """The whole point: speak while connecting, and none of it is lost.

    The hold starts and the message is spoken with the channel still closed —
    exactly the ~3.75 s window the field failure lives in. Only after it is all
    said does the channel open and the peer connect. What the owner spoke into a
    connection that was not up yet has to arrive anyway.
    """
    app.begin_conversation()
    app.await_connection_attempt()  # a peer and a channel exist; the channel is shut

    _press(app)
    # The dock waits HOLD_MS (200 ms) to tell a hold from a tap, so capture only
    # begins ~200 ms in; hold well past that, all of it before anything carries.
    app.page.wait_for_timeout(700)  # the message, spoken before the peer is up
    app.open_channel()
    app.drive("connected")
    app.page.wait_for_timeout(200)  # a little more, now that it is up
    _lift(app)
    # Wait for delivery to go quiescent instead of trusting one fixed window:
    # under gate co-load the flush ran slower than 200 ms and read as a drop.
    deadline = time.monotonic() + 5.0
    previous: float | None = None
    while True:
        current = _delivered_audio_seconds(app)
        if current > 0 and current == previous:
            break
        assert time.monotonic() < deadline, (
            f"held audio never settled over the channel ({current:.3f}s); "
            "delivery kept growing past the deadline"
        )
        previous = current
        app.page.wait_for_timeout(100)

    assert current >= 0.3, (
        f"held audio was not delivered over the channel ({current:.3f}s); "
        "everything spoken before the peer connected was dropped"
    )


def test_a_held_turn_is_delivered_whole_when_already_connected(
    app: AppHarness,
) -> None:
    """The warm path still has to deliver everything, pauses and all.

    Even with the peer already up, a held message is buffered and sent as one
    `audio_turn` so a mid-sentence pause cannot split it and a dropped media
    packet cannot hole it. A short silence in the middle is part of the message,
    not the end of it.
    """
    app.start_conversation()
    app.open_channel()
    app.drive("connected")

    _press(app)
    # HOLD_MS (200 ms) of the front is the dock telling a hold from a tap; the
    # rest is the message, a pause in the middle and all.
    app.page.wait_for_timeout(450)  # speech
    app.page.wait_for_timeout(300)  # a thinking pause, still holding
    app.page.wait_for_timeout(450)  # more speech
    _lift(app)
    # Poll for settlement instead of one blind wait: under load the turn may
    # land a beat after the lift, and a fixed sleep either wastes time or reds.
    deadline = time.monotonic() + 2.0
    delivered = _delivered_audio_seconds(app)
    while delivered < 0.6 and time.monotonic() < deadline:
        app.page.wait_for_timeout(50)
        delivered = _delivered_audio_seconds(app)
    assert delivered >= 0.6, (
        f"the held turn arrived clipped ({delivered:.3f}s); a pause or a lost "
        "packet truncated a message that was still being spoken"
    )
