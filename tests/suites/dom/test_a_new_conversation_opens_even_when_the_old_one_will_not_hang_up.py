"""Tapping "New conversation" opens one, even when the old peer will not hang up.

Switching conversations hangs the live peer up first, and rightly so: leaving it
running would keep a second connection alive against a server built for one. But
the hang-up is a request to a voice runtime that is not always there to answer —
it comes up in the seconds after a restart, and it is torn down and rebuilt by
the watchdog — and it answers 503 while it is away. The rest of the app already
knows this: `afterVoiceStops` treats that exact refusal as nothing to do.

The switch did not. One refusal and the whole switch was abandoned in its catch:
the owner was shown "Connection failed" and left sitting in the conversation they
had just asked to leave, with its messages still on screen and nothing retrying.
Seen in the browser lane on 2026-07-27, where the guard that a new conversation
starts blank found last night's two messages in it instead — reproduced here
against a hang-up that refuses.

There is nothing to hang up when the runtime is gone, which is the whole point:
the peer it would have ended is already gone with it. So the switch carries on.
"""

from __future__ import annotations

import json
from itertools import count
from typing import cast
from urllib.parse import parse_qs, urlparse

import pytest
from playwright.sync_api import Route

from tests.suites.dom.harness import DEFAULT_API, AppHarness
from therapy.voice.protocol import session_state_message

pytestmark = [pytest.mark.dom]

LAST_NIGHT = "last-night"
LAST_NIGHT_TURNS: list[dict[str, object]] = [
    {
        "role": "user",
        "text": "I had a long day",
        "language": "en",
        "modality": "voice",
    },
    {
        "role": "assistant",
        "text": "Tell me about it",
        "language": "en",
        "modality": "voice",
    },
]


class _Server:
    """The two endpoints a conversation switch touches, and what they answer.

    `hang_up_status` is the whole subject: 200 is the runtime taking the peer
    down as asked, 503 is the runtime being away — the answer the real one gives
    while it is starting up or being rebuilt.
    """

    def __init__(self) -> None:
        self.hang_up_status = 200
        self.asked: list[str] = []
        """Every offer URL, in order — which conversation was asked for."""
        self.hang_ups = 0
        """How many times the live peer was asked to hang up."""
        self._peers = count(1)
        self._fresh = count(1)
        self._opened = ""
        self._resumed = False
        self._turns: list[dict[str, object]] = []

    def serve(self, app: AppHarness) -> None:
        """Answer offers and hang-ups from here, with last night to come back to."""
        app.api["/api/resumable"] = {"session_id": LAST_NIGHT}
        app.page.route("**/api/offer*", self._answer_offer)
        app.page.route("**/api/voice/disconnect*", self._answer_hang_up)

    def _answer_hang_up(self, route: Route) -> None:
        self.hang_ups += 1
        if self.hang_up_status == 200:
            route.fulfill(
                status=200,
                content_type="application/json",
                body='{"disconnected": true}',
            )
            return
        route.fulfill(
            status=self.hang_up_status,
            content_type="application/json",
            body='{"detail": "voice runtime unavailable"}',
        )

    def _answer_offer(self, route: Route) -> None:
        url = route.request.url
        self.asked.append(url)
        query = parse_qs(urlparse(url).query)
        explicit = query.get("session", [""])[0]
        fresh_requested = query.get("new_session", [""])[0] == "1"
        resolved = None if fresh_requested else (explicit or LAST_NIGHT)
        self._resumed = resolved is not None
        self._turns = LAST_NIGHT_TURNS if resolved == LAST_NIGHT else []
        # A conversation nobody has spoken into yet is not stored, so a fresh
        # one is opened under an id the server keeps to itself for now.
        self._opened = resolved or f"fresh-{next(self._fresh)}"
        route.fulfill(
            status=200,
            content_type="application/json",
            body=json.dumps(
                {
                    **DEFAULT_API["/api/offer"],
                    "pc_id": f"test-pc-{next(self._peers)}",
                    "session_id": resolved,
                    "turns": self._turns,
                    "resumed": self._resumed,
                }
            ),
        )

    def say_which_conversation_this_is(self, app: AppHarness) -> None:
        """What the pipeline sends down the channel once the client reports ready."""
        app.receive(
            dict(
                session_state_message(
                    self._opened, self._resumed, self._turns, persona="luna"
                )
            )
        )


@pytest.fixture
def server() -> _Server:
    return _Server()


def _carrying(app: AppHarness, server: _Server) -> None:
    """Take the newest peer to a channel that is carrying, and hear the server out."""
    app.drive("connected")
    app.open_channel()
    server.say_which_conversation_this_is(app)


def _i_am_back_in_last_nights_conversation(app: AppHarness, server: _Server) -> None:
    """Arrive at the app and let it put me back where I was, messages and all."""
    app.start_conversation()
    _carrying(app, server)
    assert app.page.locator(".msg").count() == len(LAST_NIGHT_TURNS), (
        "the conversation I am coming back to did not come back"
    )


def _i_tap_new_conversation(app: AppHarness, server: _Server) -> None:
    """Through the button, which is the whole of what the owner does.

    Waiting for the next peer to exist, rather than for the client to have
    settled: the switch hangs the live peer up first, and until that answer
    comes back there is no new attempt to settle and the old channel is still
    the current one — so "settled" is true the instant the button is pressed,
    and reading the screen there reads it before anything has happened.
    """
    before = cast(int, app.page.evaluate("() => window.__rtc.peers.length"))
    app.page.evaluate("() => document.getElementById('session-new').click()")
    app.page.wait_for_function(
        "(count) => window.__rtc.peers.length > count", arg=before, timeout=8000
    )
    app.await_connection_attempt()
    _carrying(app, server)


def test_a_hang_up_the_runtime_refuses_does_not_cost_me_the_new_conversation(
    app: AppHarness, server: _Server
) -> None:
    """The point: I asked for a blank conversation and I get one.

    The refusal is about the peer I am leaving, not about the conversation I am
    asking for, and there is nothing in it the owner could act on: the runtime
    being away is the reason the old peer needs no hanging up at all. Reporting
    it as "Connection failed" and stopping there leaves them reading last
    night's messages under a button they just pressed to get away from them.
    """
    server.serve(app)
    server.hang_up_status = 503
    _i_am_back_in_last_nights_conversation(app, server)

    _i_tap_new_conversation(app, server)

    assert "new_session=1" in server.asked[-1], (
        "the hang-up was refused and the app never asked for the new conversation"
    )
    assert app.page.locator(".msg").count() == 0, (
        "I asked for a blank conversation and last night's messages are still in it"
    )


def test_the_live_peer_is_still_hung_up_before_the_new_conversation_opens(
    app: AppHarness, server: _Server
) -> None:
    """The inverse: carrying on past a refusal is not the same as never asking.

    One connection at a time is the shape of this server. A switch that stopped
    hanging the old peer up would pass the test above and leave two live peers
    against a runtime built for one — the owner's next sentence arriving over a
    connection nobody is listening to any more.
    """
    server.serve(app)
    _i_am_back_in_last_nights_conversation(app, server)

    _i_tap_new_conversation(app, server)

    assert server.hang_ups == 1, (
        f"the conversation I left was not hung up ({server.hang_ups} hang-ups)"
    )
    assert app.page.locator(".msg").count() == 0, (
        "I asked for a blank conversation and last night's messages are still in it"
    )
