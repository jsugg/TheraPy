"""In hands-free, the owner's onset tells the server how long the reply it talks over
had played (`client_heard_ms`): the server tells the next reply how much of it was
heard (Phase 2). Nothing playing, it says none; once the server stops that reply, the
renewals say none, and the reply is not left muted.

A page-audio microphone plays real tones into the shipped capture, as in
`test_a_hands_free_continuation_holds_the_reply_it_follows`; the server's side is the
fake peer's.
"""

from __future__ import annotations

import json
from typing import Final, cast

import pytest
from playwright.sync_api import Route

from tests.suites.dom.harness import AppHarness
from tests.suites.dom.ramp_microphone import WAIT_MS, go_live
from tests.suites.dom.test_a_hands_free_continuation_holds_the_reply_it_follows import (
    _STAMP,  # pyright: ignore[reportPrivateUsage]
    _promoted,  # pyright: ignore[reportPrivateUsage]
    _reply_audio,  # pyright: ignore[reportPrivateUsage]
    _speaking,  # pyright: ignore[reportPrivateUsage]
)
from tests.suites.dom.test_a_hands_free_turn_ends_when_the_microphone_stops_delivering import (
    _PAGE_AUDIO_MICROPHONE,  # pyright: ignore[reportPrivateUsage]
)

pytestmark = pytest.mark.dom

SESSION: Final = "test-session"
SECOND_S: Final = 6.0


def _sent_by(app: AppHarness, turn_id: str) -> list[dict[str, object]]:
    return [m for m in _speaking(app) if m["turn_id"] == turn_id]


def test_the_onset_says_how_long_the_reply_it_talks_over_played(app: AppHarness) -> None:
    """Reddening values: an onset over a playing reply whose `client_heard_ms` is not
    the time since that reply started; one with nothing playing that is not 0; a
    renewal after the server stopped the reply that is not 0; the reply left muted
    once the owner stops."""
    stuck: list[Route] = []

    def hold(route: Route) -> None:
        stuck.append(route)

    app.page.route("**/api/sessions/*/voice-turns/*", hold)
    app.page.add_init_script(_PAGE_AUDIO_MICROPHONE)
    app.reopen()
    app.page.set_viewport_size({"width": 360, "height": 800})
    go_live(app)
    app.page.wait_for_function("id => openSessionId === id", arg=SESSION, timeout=WAIT_MS)
    app.page.evaluate("() => VoiceDock.setEndpoint('quick')")
    app.page.click("#hands-free")
    app.page.wait_for_function("() => !pushToTalk && captureSource !== null", timeout=WAIT_MS)
    app.page.evaluate(_STAMP)

    app.page.evaluate("() => window.__playPageTone(0.8)")
    app.page.wait_for_function("() => window.__promoted.length === 1", timeout=WAIT_MS)
    first = str(_promoted(app)[0]["id"])
    app.page.wait_for_function(
        """(id) => window.__sentAt.some(({raw}) => {
          const m = JSON.parse(raw);
          return m.type === "user_speaking" && m.turn_id === id && m.active === false;
        })""",
        arg=first,
        timeout=WAIT_MS,
    )

    app.receive({"type": "presence", "state": "speaking"})
    started = cast(float, app.page.evaluate("() => liveReplyStartedAt"))
    app.page.wait_for_timeout(1500)
    app.page.evaluate("(s) => { void window.__playPageTone(s); }", SECOND_S)
    app.page.wait_for_function("() => window.__promoted.length === 2", timeout=WAIT_MS)
    second = str(_promoted(app)[1]["id"])
    app.page.wait_for_function(
        "(id) => window.__sentAt.some(({raw}) => JSON.parse(raw).turn_id === id)",
        arg=second,
        timeout=WAIT_MS,
    )
    # The server stops the reply the owner talks over: the bot is no longer speaking.
    app.receive({"type": "presence", "state": "listening"})
    stopped = cast(float, app.page.evaluate("() => performance.now()"))
    app.page.wait_for_function(
        """(id) => window.__sentAt.some(({raw}) => {
          const m = JSON.parse(raw);
          return m.type === "user_speaking" && m.turn_id === id && m.active === false;
        })""",
        arg=second,
        timeout=(SECOND_S + 4) * 1000,
    )
    after = _reply_audio(app)
    for route in stuck:
        route.abort()
    over_nothing = _sent_by(app, first)
    over_the_reply = _sent_by(app, second)
    evidence = json.dumps(
        {"started": started, "stopped": stopped, "first": over_nothing,
         "second": over_the_reply, "after": after},
        default=str,
    )
    print(f"CLIENT_HEARD_MS {evidence}", flush=True)

    assert over_nothing[0]["reason"] == "onset", evidence
    assert over_nothing[0]["client_heard_ms"] == 0, evidence
    onset = over_the_reply[0]
    assert onset["reason"] == "onset", evidence
    heard = cast(int, onset["client_heard_ms"])
    assert heard >= 1500, evidence
    assert abs(heard - (cast(float, onset["at"]) - started)) <= 50, evidence
    renewed = [
        m for m in over_the_reply
        if m["reason"] == "heartbeat" and cast(float, m["at"]) > stopped
    ]
    assert renewed, evidence
    assert {m["client_heard_ms"] for m in renewed} == {0}, evidence
    assert after["muted"] is False, evidence
