"""Every conversation place is taken, and I am one too many.

Measured 2026-12-23 with every place held: the person past the last one read that the
message could not be answered two seconds before the answer came, then that the app was
"trying to get back", and the page never took the place that came free. The server was
there all along and answers what is posted to it, so nothing here is a failure to tell.
"""

from __future__ import annotations

import json
from typing import cast

import pytest
from playwright.sync_api import Route

from tests.suites.dom.harness import AppHarness

pytestmark = [pytest.mark.dom, pytest.mark.fake_clock]

_NOW = """() => {
    const shown = element => element && !element.closest("[hidden]") && element.checkVisibility();
    return {
        banner: shown(document.getElementById("network-banner")),
        buttons: [...document.querySelectorAll("#chat .msg button, #network-banner button")].filter(shown).length,
        status: document.getElementById("status").textContent,
        starting: I18n.t("serverStarting"),
        failed: I18n.t("connectionFailed"),
    };
}"""


def _refuse_every_offer(app: AppHarness, detail: dict[str, object]) -> list[str]:
    """The server answers each offer as it does while it can seat nobody."""
    refused: list[str] = []

    def answer(route: Route) -> None:
        refused.append(route.request.url)
        route.fulfill(
            status=503, headers={"Retry-After": "1"}, content_type="application/json",
            body=json.dumps({"detail": {"reason": "warming", "message": "", **detail}}),
        )

    app.page.route("**/api/offer*", answer)
    app.page.evaluate("() => { void startConversation().catch(observeConnectionRejection); }")
    app.page.wait_for_function("() => connectionAttempt?.stage === 'offer_request'")
    return refused


def test_a_full_house_is_never_told_and_the_place_that_comes_free_is_taken(app: AppHarness) -> None:
    """Window: ten minutes without a place, then one. Mutation: count a full house among the
    failed tries -> RED, the outage banner after four minutes."""
    refused = _refuse_every_offer(app, {"full": True})

    for _ in range(60):
        app.let_attempts_run(10)
        now = cast("dict[str, object]", app.page.evaluate(_NOW))
        assert (now["banner"], now["buttons"]) == (False, 0), now
        assert now["status"] not in (now["starting"], now["failed"]), now
    assert len(refused) >= 100, "the app stopped asking for a place"

    app.page.unroute("**/api/offer*")
    peers = app.page.evaluate("() => window.__rtc.peers.length")
    app.let_attempts_run(5)
    app.await_connection_attempt()
    app.open_channel()
    app.drive("connected")
    assert app.transport == "connected", f"{peers} peers before the place came free"


def test_a_server_that_never_finishes_starting_is_told_all_the_same(app: AppHarness) -> None:
    """The same refusal without a full house: nobody is there to answer what I say.
    Mutation: excuse every refused offer -> RED, never told."""
    _refuse_every_offer(app, {})
    app.let_attempts_run(120)
    assert not app.banner_visible

    app.exhaust_recovery()

    assert app.banner_visible
