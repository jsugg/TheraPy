"""Starting a new conversation right after returning must not resume the old one.

The owner sends a voice message, backgrounds the app before its ACK, comes back
and asks for a new conversation at once. Two things are then waiting: the hidden
page's bounded ACK wait on the old peer, and the owner's switch, which hangs the
old peer up first. The return handler re-opens the conversation on screen once
the hidden teardown settles — but the owner has already chosen another one. A
resume started then posts an offer for the departing conversation, promotes a
peer for it on the server, and is the attempt the switch must supersede before
the new conversation can even start (real-e2e: `.e2e-tmp/hidden-diag-1.log`,
`connection attempt 2 superseded at offer_request`, its offer `?session=<A>`).
"""

from __future__ import annotations

from typing import cast

import pytest

from tests.suites.dom.harness import AppHarness
from tests.suites.dom.ramp_microphone import open_ramp_microphone, play

pytestmark = [pytest.mark.dom, pytest.mark.fake_clock]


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


def _send_an_unacknowledged_turn(app: AppHarness) -> str:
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
    return next(
        cast("str", message["turn_id"])
        for message in app.sent()
        if message.get("type") == "audio_turn" and message.get("phase") == "end"
    )


def _set_visibility(app: AppHarness, *, hidden: bool, depart: bool = False) -> None:
    app.page.evaluate(
        """([hidden, depart]) => {
            Object.defineProperty(document, "hidden", {configurable: true, value: hidden});
            Object.defineProperty(document, "visibilityState", {
                configurable: true, value: hidden ? "hidden" : "visible",
            });
            document.dispatchEvent(new Event("visibilitychange"));
            if (hidden && depart) window.dispatchEvent(new Event("pagehide"));
        }""",
        [hidden, depart],
    )


def test_a_new_conversation_requested_on_return_is_not_preceded_by_a_resume(
    app: AppHarness,
) -> None:
    """Observation window: from the hidden teardown settling (the old channel
    closes under the owner's hang-up) through every continuation queued on it —
    the return handler's included — before any timer can run."""
    _send_an_unacknowledged_turn(app)
    peers_before = int(app.page.evaluate("() => window.__rtc.peers.length"))
    # The owner's hang-up stays in flight, as a busy server's does.
    app.hang("/api/voice/disconnect")

    _set_visibility(app, hidden=True, depart=True)
    assert app.page.evaluate("() => hiddenPageDisconnect !== null"), (
        "backgrounding an unacknowledged turn did not start the bounded ACK wait"
    )
    _set_visibility(app, hidden=False)
    app.page.evaluate(
        """() => {
            window.__hiddenTeardown = hiddenPageDisconnect;
            document.dispatchEvent(new Event("therapy:session-new"));
        }"""
    )
    app.page.wait_for_function("() => conversationSwitchSequence > 0", timeout=8000)

    # The hang-up closes the old channel, which settles the hidden ACK wait.
    app.close_channel()
    after = cast(
        "dict[str, object]",
        app.page.evaluate(
            """async () => {
                await window.__hiddenTeardown;
                return {
                    target: connectionAttempt?.target ?? null,
                    peers: window.__rtc.peers.length,
                };
            }"""
        ),
    )

    assert after == {"target": None, "peers": peers_before}, (
        "returning resumed the old conversation while the owner's switch to a new "
        f"one was in flight: {after!r}"
    )

    # The switch itself still goes through once the hang-up is answered.
    with app.page.expect_request(
        lambda request: "/api/offer" in request.url and "new_session=1" in request.url,
        timeout=8000,
    ):
        app.answer_held("/api/voice/disconnect", {"ok": True})


def test_switch_after_return_keeps_the_released_turn_channel_until_ack(
    app: AppHarness,
) -> None:
    turn_id = _send_an_unacknowledged_turn(app)
    session_id = app.page.evaluate("() => openSessionId")
    app.page.evaluate("() => { window.__oldTrack = micTrack; }")
    _set_visibility(app, hidden=True, depart=True)
    _set_visibility(app, hidden=False)

    # The HTTP hang-up succeeds before the released turn is admitted over SCTP.
    state = app.page.evaluate(
        """async () => {
            const oldChannel = window.__rtc.channel();
            const oldTrack = window.__oldTrack;
            const fetch = window.fetch;
            let hangUpAnswered = false;
            window.fetch = (input, options) => {
                const url = String(input);
                if (!url.startsWith("/api/voice/disconnect?") || url.includes("owner_left")) {
                    return fetch(input, options);
                }
                hangUpAnswered = true;
                return Promise.resolve({ok: true, json: async () => ({disconnected: true})});
            };
            document.dispatchEvent(new Event("therapy:session-new"));
            await new Promise(resolve => setTimeout(resolve, 0));
            return {
                hangUpAnswered,
                channel: oldChannel.readyState,
                micTrack: oldTrack?.readyState ?? null,
            };
        }"""
    )
    assert state == {
        "hangUpAnswered": True,
        "channel": "open",
        "micTrack": "ended",
    }, state

    with app.page.expect_request(
        lambda request: "/api/offer" in request.url and "new_session=1" in request.url,
        timeout=8000,
    ):
        app.receive(
            {
                "type": "audio_turn_ack",
                "turn_id": turn_id,
                "session_id": session_id,
                "status": "accepted",
                "acceptance": "durable_audio",
            }
        )
