"""The composer and the halo stay live when capture is retired with nothing to replace it.

Retiring the native capture closes the dock it mounted, and with it every listener on
`#text-toggle`, `#mic` and the text field. A failed graph mounts the rebuild dock in its
place; an offer the server keeps refusing, a refused microphone and an ended conversation
did not, so the owner was left with a toggle that opens nothing at exactly the moment
typing is the only way left to say something.
"""

from __future__ import annotations

from collections.abc import Callable

import pytest

from tests.suites.dom.harness import CAPTURE_KIND_PARAMS, AppHarness, use_capture_kind

pytestmark = pytest.mark.dom


def _server_stays_down(app: AppHarness) -> None:
    app.break_endpoint("/api/offer")
    app.attempt_conversation()
    app.exhaust_recovery()


def _microphone_denied(app: AppHarness) -> None:
    app.refuse_microphone("NotAllowedError")
    app.attempt_conversation()


def _microphone_unavailable(app: AppHarness) -> None:
    app.refuse_microphone("NotReadableError")
    app.attempt_conversation()


def _conversation_ended(app: AppHarness) -> None:
    app.api["/api/voice/disconnect"] = {"ok": True}
    app.start_conversation()
    app.open_channel()
    app.drive("connected")
    app.page.evaluate("() => endConversation()")
    app.page.wait_for_function("() => peerConnectionId === null", timeout=8000)


def _composer_opens(app: AppHarness) -> bool:
    app.page.locator("#text-toggle").click()
    return app.page.evaluate(
        """() => document.getElementById("composer").classList.contains("typing")
            && document.activeElement === document.getElementById("text")"""
    )


def _queued(app: AppHarness) -> list[str]:
    return app.page.evaluate(
        """() => [...document.querySelectorAll("#chat .msg.user[data-queued]")]
            .map((bubble) => bubble.textContent)"""
    )


@pytest.mark.fake_clock
@pytest.mark.parametrize("kind", CAPTURE_KIND_PARAMS)
def test_text_typed_while_the_server_stays_down_waits_and_is_delivered_once(
    app: AppHarness, kind: str
) -> None:
    use_capture_kind(app, kind)
    _server_stays_down(app)

    assert _composer_opens(app), "the text toggle opened nothing after the offer was refused"
    app.page.locator("#text").fill("written while you were away")
    app.page.locator("#text").press("Enter")
    assert _queued(app) == ["written while you were away"]

    app.repair_endpoint("/api/offer")
    app.page.locator("#transport-retry").click()
    app.await_connection_attempt()
    app.open_channel()
    app.page.wait_for_function(
        "() => document.querySelectorAll('#chat .msg.user[data-queued]').length === 0",
        timeout=8000,
    )

    said = [m["text"] for m in app.sent_on_every_peer() if m.get("type") == "user_text"]
    assert said == ["written while you were away"]


def _microphone_allowed_again(app: AppHarness) -> None:
    app.allow_microphone()


def _nothing(app: AppHarness) -> None:
    pass


@pytest.mark.parametrize(
    ("failure", "remedy"),
    [
        (_microphone_denied, _microphone_allowed_again),
        (_microphone_unavailable, _microphone_allowed_again),
        (_conversation_ended, _nothing),
    ],
    ids=["microphone_denied", "microphone_unavailable", "conversation_ended"],
)
def test_text_typed_after_capture_is_retired_waits_and_is_delivered_once(
    app: AppHarness, failure: Callable[[AppHarness], None], remedy: Callable[[AppHarness], None]
) -> None:
    failure(app)
    assert _composer_opens(app), "the text toggle opened nothing"

    remedy(app)
    app.page.locator("#text").fill("written after the capture went")
    app.page.locator("#text").press("Enter")
    assert _queued(app) == ["written after the capture went"]

    app.await_connection_attempt()
    app.open_channel()
    app.page.wait_for_function(
        "() => document.querySelectorAll('#chat .msg.user[data-queued]').length === 0",
        timeout=8000,
    )
    said = [m["text"] for m in app.sent_on_every_peer() if m.get("type") == "user_text"]
    assert said == ["written after the capture went"]


@pytest.mark.parametrize("kind", CAPTURE_KIND_PARAMS)
def test_the_halo_starts_the_next_conversation_after_one_ends(app: AppHarness, kind: str) -> None:
    use_capture_kind(app, kind)
    _conversation_ended(app)
    asked = app.microphone_requests

    app.page.locator("#mic").click()

    app.page.wait_for_function("(n) => (window.__micAsks ?? 0) > n", arg=asked, timeout=8000)
