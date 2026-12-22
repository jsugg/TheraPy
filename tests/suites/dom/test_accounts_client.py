"""The client's side of accounts: the gate in the app, and the sign-in page.

The gate leaves for the sign-in page only when the server says the browser
is signed out (401). Offline, or on a server without accounts, it stays, so
the installed app still opens from its cache.
"""

from __future__ import annotations

import json
from urllib.parse import parse_qsl

import pytest
from playwright.sync_api import Page, Request, Route

from tests.suites.dom.harness import ORIGIN, AppHarness

pytestmark = pytest.mark.dom

_GATE = '<!doctype html><title>app</title><script src="/ui/account-gate.js"></script>'


def _answer(page: Page, path: str, status: int, body: object) -> None:
    def fulfill(route: Route) -> None:
        route.fulfill(
            status=status, content_type="application/json", body=json.dumps(body)
        )

    page.route(f"**{path}", fulfill)


def _open_app(page: Page, location: str) -> None:
    page.route(
        f"{ORIGIN}{location.lstrip('/')}",
        lambda route: route.fulfill(status=200, content_type="text/html", body=_GATE),
    )
    page.goto(f"{ORIGIN}{location.lstrip('/')}")


def test_a_signed_out_browser_is_sent_to_sign_in_and_back(static_page: Page) -> None:
    _answer(static_page, "/api/auth/me", 401, {"detail": "signed_out"})

    _open_app(static_page, "/?view=history")

    static_page.wait_for_url("**/signin.html?**")
    assert static_page.url == f"{ORIGIN}signin.html?return_to=%2F%3Fview%3Dhistory"


@pytest.mark.parametrize(
    ("status", "body"),
    [
        (404, {"detail": "Not Found"}),
        (200, {"mode": "legacy", "signed_in": False}),
        (200, {"signed_in": True}),
        (503, {}),
    ],
)
def test_the_gate_stays_unless_the_server_says_signed_out(
    static_page: Page, status: int, body: object
) -> None:
    _answer(static_page, "/api/auth/me", status, body)

    _open_app(static_page, "/")

    static_page.wait_for_function("() => window.TherapyAccountGate?.settled === true")
    assert static_page.url == ORIGIN


def test_the_gate_stays_when_the_server_cannot_be_reached(static_page: Page) -> None:
    static_page.route("**/api/auth/me", lambda route: route.abort())

    _open_app(static_page, "/")

    static_page.wait_for_function("() => window.TherapyAccountGate?.settled === true")
    assert static_page.url == ORIGIN


def _start_request(page: Page) -> dict[str, str]:
    """Press the Google button and return the form the browser posted."""
    started: list[Request] = []

    def fulfill(route: Route) -> None:
        started.append(route.request)
        route.fulfill(
            status=200, content_type="text/html", body="<title>google</title>"
        )

    page.route("**/api/auth/google/start**", fulfill)
    google = page.locator("#google")
    google.wait_for(state="visible")
    google.click()
    page.wait_for_url("**/api/auth/google/start")
    (request,) = started
    assert request.method == "POST"
    assert request.url == f"{ORIGIN}api/auth/google/start"
    return dict(parse_qsl(request.post_data or ""))


def test_an_invitation_link_offers_google_with_its_invitation(
    static_page: Page,
) -> None:
    _answer(static_page, "/api/auth/invitations/inspect", 200, {"state": "pending"})

    static_page.goto(f"{ORIGIN}signin.html?return_to=%2F%3Fview%3Dhistory#invite=tok-1")

    static_page.locator('#status[data-state="invited"]').wait_for(state="visible")
    assert static_page.evaluate("() => location.hash") == ""
    assert _start_request(static_page) == {
        "invite": "tok-1",
        "return_to": "/?view=history",
    }


@pytest.mark.parametrize("state", ["expired", "revoked", "used", "unknown"])
def test_an_unusable_invitation_says_so(static_page: Page, state: str) -> None:
    _answer(static_page, "/api/auth/invitations/inspect", 200, {"state": state})

    static_page.goto(f"{ORIGIN}signin.html#invite=tok-1")

    status = static_page.locator(f'#status[data-state="invitation_{state}"]')
    status.wait_for(state="visible")
    assert _start_request(static_page) == {"return_to": "/"}


@pytest.mark.parametrize("error", ["not_invited", "account_disabled"])
def test_a_failed_sign_in_says_why(static_page: Page, error: str) -> None:
    static_page.goto(f"{ORIGIN}signin.html#error={error}")

    static_page.locator(f'#status[data-state="{error}"]').wait_for(state="visible")
    assert static_page.locator("#status").inner_text().strip() != ""


def test_with_accounts_off_the_app_makes_no_account_request(app: AppHarness) -> None:
    """The shipped page is today's: it neither loads the gate nor asks about accounts."""
    app.api["/api/preferences"] = {"conversation_style": "standard"}
    app.page.wait_for_load_state("networkidle")
    start = len(app.console_messages)
    app.reopen()
    app.page.wait_for_load_state("networkidle")

    loaded = app.page.evaluate(
        """() => performance.getEntriesByType('resource')
            .map((entry) => [new URL(entry.name).pathname, entry.responseStatus])"""
    )

    assert not [
        path for path, _ in loaded if "/api/auth/" in path or "account-gate" in path
    ]
    # The harness answers no `/api/sessions`, so that 404 and its console error
    # are the page's at base too; any other failed load would be new.
    failed = [path for path, status in loaded if status >= 400]
    assert failed == ["/api/sessions"]
    errors = [m for m in app.console_messages[start:] if m["type"] == "error"]
    assert len(errors) == len(failed)
