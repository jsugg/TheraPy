"""The app lock is not an outage, and unlocking brings the conversation back.

Caught on netcup on 2026-12-09: the owner backgrounded the app, the server
locked the sign-in, and every reconnect the page tried was answered 423 Locked.
The page took each 423 for a server it could not reach, retried into it for
half a minute, and after a passkey unlock the owner landed on "That's on my
side — I'm trying to get back. [Try again]" with a dimmed mic. The server was
healthy the whole time. A lock is the account gate's to show; the call comes
back quietly once it lifts. A server that really is down still says so.

These run the real account gate over the real app.
"""

from __future__ import annotations

import pytest
from playwright.sync_api import TimeoutError as PlaywrightTimeoutError

from tests.suites.dom.harness import AppHarness

pytestmark = pytest.mark.dom

PIN = "2468"


def _me(*, locked: bool) -> dict[str, object]:
    return {
        "mode": "required",
        "signed_in": True,
        "locked": locked,
        "pin_set": True,
        "passkeys": 0,
        "recently_unlocked": not locked,
        "lock_after_seconds": 300,
    }


def _server_lock(app: AppHarness, *, locked: bool) -> None:
    app.api["/api/auth/me"] = _me(locked=locked)
    app.api["/api/auth/presence"] = _me(locked=locked)
    for endpoint in ("/api/offer", "/api/voice/disconnect"):
        if locked:
            app.break_endpoint(endpoint, 423)
        else:
            app.repair_endpoint(endpoint)


def _gated_live_conversation(app: AppHarness) -> None:
    app.api["/api/voice/disconnect"] = {}
    app.api["/api/auth/unlock/pin"] = {}
    _server_lock(app, locked=False)
    app.page.add_script_tag(url="/ui/account-gate.js")
    app.page.wait_for_function(
        "() => window.TherapyAccountGate?.settled"
        " && !document.documentElement.classList.contains('therapy-covered')",
        timeout=8000,
    )
    app.start_conversation()
    app.open_channel()
    app.drive("connected")
    app.page.wait_for_function("() => micTrack?.readyState === 'live'", timeout=8000)


def _set_hidden(app: AppHarness, hidden: bool) -> None:
    app.page.evaluate(
        """(hidden) => {
            Object.defineProperty(document, "hidden", {configurable: true, value: hidden});
            Object.defineProperty(document, "visibilityState", {
                configurable: true, value: hidden ? "hidden" : "visible",
            });
            document.dispatchEvent(new Event("visibilitychange"));
        }""",
        hidden,
    )


def _sit_on_the_lock_screen(app: AppHarness) -> None:
    budget = app.page.evaluate("() => window.Reconnect.BUDGET_MS") / 1000
    for _ in range(int(budget) + 3):
        app.fast_forward(1)
        app.page.wait_for_timeout(50)
    app.page.wait_for_timeout(300)


def _unlock_with_pin(app: AppHarness) -> None:
    _server_lock(app, locked=False)
    app.page.fill("#therapy-lock-pin input", PIN)
    app.page.click("#therapy-lock-pin button[type=submit]")
    app.page.wait_for_function(
        "() => !document.documentElement.classList.contains('therapy-covered')",
        timeout=8000,
    )


def _new_peer(app: AppHarness, after: int) -> bool:
    try:
        app.page.wait_for_function(
            "(n) => window.__rtc.peers.length > n", arg=after, timeout=4000
        )
    except PlaywrightTimeoutError:
        return False
    return True


def _back_live_with_a_ready_mic(app: AppHarness, peers: int) -> None:
    assert _new_peer(app, peers), "unlocking did not bring the conversation back"
    assert app.banner is None, "the reconnect after unlock was announced as an outage"
    app.open_channel()
    app.drive("connected")
    app.page.wait_for_function("() => micTrack?.readyState === 'live'", timeout=8000)
    assert app.transport == "connected"
    assert app.banner is None
    assert not app.mic_disabled, "unlocking left the mic dimmed"


def _assert_the_lock_is_not_an_outage(app: AppHarness, offers: int) -> None:
    assert app.page.locator("#therapy-lock").count() == 1, "the lock screen is not up"
    assert len(app.offers) - offers <= 1, (
        f"the page posted {len(app.offers) - offers} offers into a locked sign-in"
    )
    assert app.page.evaluate("() => Transport.facts.cause") != "server_unreachable", (
        "a 423 from a locked sign-in was taken for a server it could not reach"
    )
    assert app.banner is None, "the lock was announced as an outage"
    assert app.transport != "failed"


@pytest.mark.fake_clock
def test_returning_to_a_locked_app_waits_for_the_unlock_and_reconnects_quietly(
    app: AppHarness,
) -> None:
    _gated_live_conversation(app)
    _server_lock(app, locked=True)
    _set_hidden(app, True)
    app.page.wait_for_function("() => peerConnectionId === null", timeout=8000)
    offers = len(app.offers)
    peers = app.page.evaluate("() => window.__rtc.peers.length")

    _set_hidden(app, False)
    app.page.wait_for_selector("#therapy-lock", state="attached", timeout=8000)
    _sit_on_the_lock_screen(app)

    _assert_the_lock_is_not_an_outage(app, offers)
    assert len(app.offers) == offers, "the page reached for the server behind the lock"

    _unlock_with_pin(app)
    _back_live_with_a_ready_mic(app, peers)


@pytest.mark.fake_clock
def test_a_423_the_gate_had_not_heard_of_locks_the_app_instead_of_an_outage(
    app: AppHarness,
) -> None:
    _gated_live_conversation(app)
    _server_lock(app, locked=True)
    offers = len(app.offers)
    peers = app.page.evaluate("() => window.__rtc.peers.length")

    app.drive("failed")
    for _ in range(3):
        app.fast_forward(1)
        app.page.wait_for_timeout(100)
    app.page.wait_for_selector("#therapy-lock", state="attached", timeout=8000)
    _sit_on_the_lock_screen(app)

    _assert_the_lock_is_not_an_outage(app, offers)

    peers = max(peers, app.page.evaluate("() => window.__rtc.peers.length"))
    _unlock_with_pin(app)
    _back_live_with_a_ready_mic(app, peers)


@pytest.mark.fake_clock
def test_a_server_down_while_unlocked_is_still_announced(app: AppHarness) -> None:
    _gated_live_conversation(app)
    app.break_endpoint("/api/offer", 503)
    app.drive("failed")

    app.exhaust_recovery()

    banner = app.banner
    assert banner is not None, "a server down while unlocked was never announced"
    assert banner["cause"] == "server_unreachable"
    assert "transport-retry" in app.banner_actions
    assert not app.page.locator("#therapy-lock").count()


@pytest.mark.fake_clock
def test_a_recovery_under_way_when_the_app_locks_waits_for_the_unlock(
    app: AppHarness,
) -> None:
    _gated_live_conversation(app)
    app.break_endpoint("/api/offer", 503)
    app.drive("failed")
    app.fast_forward(1)
    app.page.wait_for_timeout(300)
    _server_lock(app, locked=True)
    offers = len(app.offers)
    peers = app.page.evaluate("() => window.__rtc.peers.length")

    app.page.evaluate("() => document.dispatchEvent(new Event('pointerdown'))")
    app.page.wait_for_selector("#therapy-lock", state="attached", timeout=8000)
    _sit_on_the_lock_screen(app)

    # The cause the 503 left is true; what must not happen is the budget running
    # out behind the lock and greeting the unlock with it.
    assert len(app.offers) - offers <= 1, "recovery kept posting offers behind the lock"
    assert app.transport != "failed", "the recovery was given up on behind the lock"
    assert app.banner is None

    peers = max(peers, app.page.evaluate("() => window.__rtc.peers.length"))
    _unlock_with_pin(app)
    _back_live_with_a_ready_mic(app, peers)
