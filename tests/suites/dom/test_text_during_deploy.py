"""A typed turn survives a deploy between connecting and sending."""

import pytest
from playwright.sync_api import Route

from tests.suites.dom.harness import AppHarness


@pytest.mark.fake_clock
def test_message_waits_through_a_draining_offer_and_sends_once(app: AppHarness) -> None:
    attempts: list[str] = []

    def offer(route: Route) -> None:
        attempts.append(route.request.url)
        if len(attempts) == 1:
            route.fulfill(
                status=503,
                headers={"Retry-After": "5"},
                json={"detail": {"reason": "warming"}},
            )
        else:
            route.fallback()

    app.page.route("**/api/offer*", offer)
    app.type_message("Don't lose my place")
    app.page.wait_for_function("() => connectionAttempt?.stage === 'offer_request'")
    app.let_attempts_run(1)
    assert len(attempts) == 1
    queued = app.page.locator("#chat .msg.user[data-queued]")
    assert queued.count() == 1
    assert "Don't lose my place" in queued.inner_text()
    app.let_attempts_run(6)
    app.await_connection_attempt()
    app.open_channel()
    assert len(attempts) == 2
    assert [m["text"] for m in app.sent() if m.get("type") == "user_text"] == [
        "Don't lose my place"
    ]
    assert queued.count() == 0
