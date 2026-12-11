"""Backgrounding a live conversation and coming back must not strand the owner.

The owner had a conversation going, switched to another app, and came back to a
dead screen: no reply, and the conversation never picked back up. On a phone,
switching apps fires `pagehide`, and the client tears the peer down on it — the
right thing, a backgrounded tab cannot hold a WebRTC peer. What has to hold is
the *return*: coming back to the foreground with a conversation still on screen
has to bring it back, not leave the owner looking at the wreck of the one the
background dropped.

The client has a handler for exactly this (a `visibilitychange` back to visible
that re-opens the conversation when no peer is left), but nothing drove it: the
turn-hold suite backgrounds the tab only to prove a *hold releases*, never to
prove the conversation *resumes*. This is that missing half — background a live
conversation, return, and require a fresh connection to start — so the client
side of "it never gets resumed" has somewhere to fail.

It pins the client's return-to-foreground resume only. Whether the server kept a
reply it produced while the channel was gone, and re-delivers it on resume, is a
separate reach (the transcript replay path) and is not what this measures.
"""

from __future__ import annotations

from typing import cast

import pytest

from tests.suites.dom.harness import AppHarness

pytestmark = pytest.mark.dom

SESSION = "sess-live"
SPOKEN = ["I have been meaning to tell you something", "Take your time"]

# The server's own shape, field for field, so the resume drives the endpoints the
# real client reads rather than a convenient stand-in.
DETAIL: dict[str, object] = {
    "session": {
        "id": SESSION,
        "started_at": "2026-07-23T02:00:00+00:00",
        "ended_at": None,
        "summary": None,
        "title": "Something to tell you",
        "recap": None,
        "title_source": "auto",
    },
    "turns": [
        {
            "id": 1,
            "session_id": SESSION,
            "ts": "2026-07-23T02:00:01+00:00",
            "role": "user",
            "modality": "voice",
            "language": "en",
            "text": SPOKEN[0],
            "has_audio": False,
            "peaks": None,
        },
        {
            "id": 2,
            "session_id": SESSION,
            "ts": "2026-07-23T02:00:09+00:00",
            "role": "assistant",
            "modality": "text",
            "language": "en",
            "text": SPOKEN[1],
            "has_audio": False,
            "peaks": None,
        },
    ],
}
TURNS = cast("list[dict[str, object]]", DETAIL["turns"])


def _a_live_conversation(app: AppHarness) -> None:
    """A conversation on screen the owner is having: resumable, rendered, and then
    connected by saying something — a live peer, which is the state a background
    drop acts on."""
    app.api["/api/resumable"] = {"session_id": SESSION}
    app.api[f"/api/sessions/{SESSION}"] = DETAIL
    app.api["/api/offer"] = {
        **app.api["/api/offer"],
        "session_id": SESSION,
        "resumed": True,
        "turns": [
            {key: turn[key] for key in ("role", "text", "language", "modality")}
            for turn in TURNS
        ],
    }
    app.reopen()
    # Say something: reading a conversation does not connect, speaking does.
    app.page.click("#text-toggle")
    app.page.fill("#text", "still here")
    app.page.press("#text", "Enter")
    app.page.wait_for_function("() => peerConnectionId !== null", timeout=8000)


def _background(app: AppHarness) -> None:
    """Switch away from the app the way a phone does: the tab goes hidden and the
    page is told it may be going away, which is what drops the peer."""
    app.page.evaluate(
        """() => {
            Object.defineProperty(document, "hidden", {configurable: true, value: true});
            Object.defineProperty(document, "visibilityState", {
                configurable: true, value: "hidden",
            });
            document.dispatchEvent(new Event("visibilitychange"));
            window.dispatchEvent(new Event("pagehide"));
        }"""
    )


def _return_to_foreground(app: AppHarness) -> None:
    """Come back to the app: the tab is visible again."""
    app.page.evaluate(
        """() => {
            Object.defineProperty(document, "hidden", {configurable: true, value: false});
            Object.defineProperty(document, "visibilityState", {
                configurable: true, value: "visible",
            });
            document.dispatchEvent(new Event("visibilitychange"));
        }"""
    )


def test_returning_from_the_background_resumes_the_dropped_conversation(
    app: AppHarness,
) -> None:
    """A pin: returning from the background resumes the dropped conversation.

    Background drops the peer, and coming back has to start a fresh connection
    rather than sitting on the dead one. This is the client half of "the
    conversation never gets resumed"."""
    _a_live_conversation(app)
    peers_before = app.page.evaluate("() => window.__rtc.peers.length")
    assert app.page.evaluate("() => openSessionId || resumableSessionId"), (
        "the conversation had no session to key a resume on"
    )

    _background(app)
    assert app.page.evaluate("() => peerConnectionId") is None, (
        "backgrounding did not drop the peer, so there is nothing to resume"
    )

    _return_to_foreground(app)

    # The owner is brought back to a live conversation, not the dropped one's
    # corpse: a new peer is started on return.
    app.page.wait_for_function(
        "(before) => window.__rtc.peers.length > before",
        arg=peers_before,
        timeout=8000,
    )


def test_a_still_backgrounded_conversation_does_not_resume_itself(
    app: AppHarness,
) -> None:
    """The inverse that keeps the test above honest: the resume is the *return's*
    doing, not a reconnect timer that would have fired anyway. While the tab stays
    hidden the dropped peer stays dropped — a backgrounded app must not hold a peer
    open, nor spend a reconnection the owner is not there to see. If a new peer
    appeared here, the test above would be passing for a reason that has nothing to
    do with coming back."""
    _a_live_conversation(app)
    peers_before = app.page.evaluate("() => window.__rtc.peers.length")

    _background(app)
    assert app.page.evaluate("() => peerConnectionId") is None, (
        "backgrounding did not drop the peer"
    )
    # Give any reconnect timer the room it would need to (wrongly) fire.
    app.page.wait_for_timeout(1500)

    assert app.page.evaluate("() => window.__rtc.peers.length") == peers_before, (
        "a backgrounded conversation started a new peer with no one there to return to it"
    )
    assert app.page.evaluate("() => peerConnectionId") is None, (
        "a backgrounded conversation reconnected itself while hidden"
    )
