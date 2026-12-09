"""Locking the phone is not an outage, and unlocking it is not the owner's chore.

Caught on a real Android phone on b4c4e85f2: the connection dropped as the
phone locked, the twelve-second recovery budget ran out while Android held the
page's networking, and the owner unlocked straight into "That's on my side — I'm
trying to get back. [Try again]". Nobody was looking while the budget ran, and
the recovery it bounded had nothing to try with. Unlocking has to bring the
conversation back the quiet way first; the banner is for a server that stays
down while the owner is watching.
"""

from __future__ import annotations

import pytest
from playwright.sync_api import TimeoutError as PlaywrightTimeoutError

from tests.suites.dom.harness import AppHarness

pytestmark = pytest.mark.dom

SESSION = "sess-read"


def _live(app: AppHarness) -> None:
    app.start_conversation()
    app.open_channel()
    app.drive("connected")


def _attempts(app: AppHarness) -> int:
    return app.page.evaluate("() => window.__rtc.peers.length")


def _lock(app: AppHarness) -> None:
    """Lock the phone: the page goes hidden. A lock is not a navigation, so no `pagehide`."""
    app.page.evaluate(
        """() => {
            Object.defineProperty(document, "hidden", {configurable: true, value: true});
            Object.defineProperty(document, "visibilityState", {
                configurable: true, value: "hidden",
            });
            document.dispatchEvent(new Event("visibilitychange"));
        }"""
    )


def _unlock(app: AppHarness) -> None:
    app.page.evaluate(
        """() => {
            Object.defineProperty(document, "hidden", {configurable: true, value: false});
            Object.defineProperty(document, "visibilityState", {
                configurable: true, value: "visible",
            });
            document.dispatchEvent(new Event("visibilitychange"));
        }"""
    )


def _sleep_past_the_budget(app: AppHarness) -> None:
    """Let more than the whole recovery budget pass, a second at a time."""
    budget = app.page.evaluate("() => window.Reconnect.BUDGET_MS") / 1000
    for _ in range(int(budget) + 3):
        app.fast_forward(1)
    # Work a timer started settles in real time; give it the chance to.
    app.page.wait_for_timeout(300)


def _dropped_as_the_phone_locked(app: AppHarness) -> None:
    """The peer drops with the network, the phone locks, and the server cannot be reached."""
    _live(app)
    app.break_endpoint("/api/offer")
    app.drive("failed")
    _lock(app)
    _sleep_past_the_budget(app)


def _new_peer(app: AppHarness, after: int) -> bool:
    try:
        app.page.wait_for_function(
            "(n) => window.__rtc.peers.length > n",
            arg=after,
            timeout=4000,
        )
    except PlaywrightTimeoutError:
        return False
    return True


@pytest.mark.fake_clock
def test_a_drop_while_locked_is_not_announced_while_locked_or_on_unlock(
    app: AppHarness,
) -> None:
    _live(app)
    app.break_endpoint("/api/offer")
    app.drive("failed")
    _lock(app)
    tried = _attempts(app)
    _sleep_past_the_budget(app)

    assert app.banner is None, "the outage was announced while the phone was locked"
    assert app.transport != "failed", (
        "the recovery was given up on while nobody was looking"
    )
    assert _attempts(app) == tried, (
        "a locked phone kept building peers nobody was there for"
    )

    _unlock(app)

    assert app.banner is None, (
        "unlocking the phone greeted the owner with the outage banner"
    )
    assert not app.mic_disabled, (
        "unlocking found the halo disabled by a recovery spent while locked"
    )


@pytest.mark.fake_clock
def test_unlocking_reconnects_quietly_without_being_asked(app: AppHarness) -> None:
    _dropped_as_the_phone_locked(app)
    app.repair_endpoint("/api/offer")
    tried = _attempts(app)

    _unlock(app)

    assert _new_peer(app, tried), "unlocking did not try to bring the conversation back"
    assert app.banner is None, "the reconnect on unlock was announced as an outage"
    assert (
        app.page.evaluate(
            "() => document.getElementById('avatar-frame')?.dataset.presence"
        )
        == "reconnecting"
    ), "the reconnect on unlock gave no quiet sign that it was happening"

    app.open_channel()
    app.drive("connected")

    assert app.transport == "connected"
    assert app.banner is None
    assert not app.page.evaluate("() => window.Reconnect.recovering"), (
        "a connection that carries again left the recovery running"
    )


@pytest.mark.fake_clock
def test_a_server_that_stays_down_after_unlock_is_announced(app: AppHarness) -> None:
    _dropped_as_the_phone_locked(app)

    _unlock(app)
    assert app.banner is None, "the banner came before a single retry on unlock"

    app.exhaust_recovery()

    banner = app.banner
    assert banner is not None, (
        "a server down for the whole budget after unlock was never announced"
    )
    assert banner["cause"] == "server_unreachable"
    assert "transport-retry" in app.banner_actions


@pytest.mark.fake_clock
def test_unlocking_does_not_open_a_conversation_that_was_only_being_read(
    app: AppHarness,
) -> None:
    app.api["/api/resumable"] = {"session_id": SESSION}
    app.api[f"/api/sessions/{SESSION}"] = {
        "session": {
            "id": SESSION,
            "started_at": "2026-12-08T02:00:00+00:00",
            "ended_at": None,
            "summary": None,
            "title": "Read only",
            "recap": None,
            "title_source": "auto",
        },
        "turns": [],
    }
    app.reopen()
    tried = _attempts(app)

    _lock(app)
    _sleep_past_the_budget(app)
    _unlock(app)

    assert not _new_peer(app, tried), (
        "unlocking connected a conversation the owner was only reading"
    )
    assert app.banner is None


@pytest.mark.fake_clock
def test_unlocking_does_not_reopen_a_conversation_the_owner_ended(
    app: AppHarness,
) -> None:
    app.api["/api/voice/disconnect"] = {}
    _live(app)
    app.drive("failed")
    app.page.evaluate("() => endConversation()")
    tried = _attempts(app)

    _lock(app)
    _sleep_past_the_budget(app)
    _unlock(app)

    assert not _new_peer(app, tried), (
        "unlocking reopened a conversation the owner had ended"
    )
    assert app.banner is None
