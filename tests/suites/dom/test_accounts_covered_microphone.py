"""A lock screen never sits over a live microphone.

When the account gate covers the page, the call stays up but the page lets go
of the microphone; after the unlock it takes the microphone again on the same
call.
"""

from __future__ import annotations

from typing import cast

import pytest

from tests.suites.dom.harness import AppHarness
from tests.suites.dom.test_background_resume import (
    _a_live_conversation,  # pyright: ignore[reportPrivateUsage]
)

pytestmark = pytest.mark.dom


def _track_state(app: AppHarness) -> dict[str, object]:
    return app.page.evaluate(
        """() => ({
            track: micTrack ? micTrack.readyState : null,
            peer: peerConnectionId,
            peers: window.__rtc.peers.length,
            asks: window.__micAsks,
        })"""
    )


def test_a_covered_page_lets_go_of_the_microphone_and_takes_it_back_after_the_unlock(
    app: AppHarness,
) -> None:
    _a_live_conversation(app)
    assert app.microphone_requests == 0
    assert app.page.evaluate("() => startVoiceInput()") is True
    app.page.wait_for_function("() => micTrack?.readyState === 'live'", timeout=8000)
    held = app.page.evaluate("() => { window.__heldTrack = micTrack; return true; }")
    assert held
    before = _track_state(app)

    app.page.evaluate("() => document.dispatchEvent(new Event('therapy:covered'))")
    app.page.wait_for_function("() => window.__heldTrack.readyState === 'ended'", timeout=4000)
    covered = _track_state(app)
    assert covered["track"] is None
    assert covered["peer"] == before["peer"]
    assert covered["peers"] == before["peers"]

    app.page.evaluate("() => document.dispatchEvent(new Event('therapy:uncovered'))")
    app.page.wait_for_function("() => micTrack?.readyState === 'live'", timeout=8000)
    after = _track_state(app)
    assert after["asks"] == cast("int", before["asks"]) + 1
    assert after["peer"] == before["peer"]
    assert after["peers"] == before["peers"]
    assert app.page.evaluate("() => micTrack !== window.__heldTrack")


def test_uncovering_a_page_that_kept_its_microphone_asks_for_nothing(
    app: AppHarness,
) -> None:
    _a_live_conversation(app)
    assert app.microphone_requests == 0
    assert app.page.evaluate("() => startVoiceInput()") is True
    app.page.wait_for_function("() => micTrack?.readyState === 'live'", timeout=8000)
    before = _track_state(app)

    app.page.evaluate("() => document.dispatchEvent(new Event('therapy:uncovered'))")
    app.page.wait_for_timeout(300)

    assert _track_state(app) == before


def test_a_connection_begun_behind_the_lock_waits_for_the_unlock_to_ask_for_the_microphone(
    app: AppHarness,
) -> None:
    _a_live_conversation(app)
    asks = cast("int", _track_state(app)["asks"])
    app.page.evaluate(
        """() => {
            document.documentElement.classList.add("therapy-covered");
            document.dispatchEvent(new Event("therapy:covered"));
            void startConversation().catch(() => {});
            void startVoiceInput();
        }"""
    )
    app.page.wait_for_timeout(500)
    assert _track_state(app)["asks"] == asks

    app.page.evaluate(
        """() => {
            document.documentElement.classList.remove("therapy-covered");
            document.dispatchEvent(new Event("therapy:uncovered"));
        }"""
    )
    app.page.wait_for_function("() => micTrack?.readyState === 'live'", timeout=8000)
    assert _track_state(app)["asks"] == asks + 1
