"""An invitation lasts until the account exists, in its own tab and nowhere else.

The link leaves the address bar as soon as it is read. A reload, a step away and
back, or a return from Google then left only "Sign in with email", and pasting the
link again in that tab changed nothing.
"""

import json
from urllib.parse import urlsplit

import pytest
from playwright.sync_api import Page, Route, expect

from tests.suites.dom.harness import ORIGIN

pytestmark = pytest.mark.dom

PASSWORD = "correct horse battery"
LINK = f"{ORIGIN}signin.html#invite=tok-1"


@pytest.fixture
def invited(static_page: Page) -> Page:
    states: dict[str, str] = {}

    def inspect(route: Route) -> None:
        token = json.loads(route.request.post_data or "{}")["token"]
        route.fulfill(json={"state": states.get(token, "pending")})

    def register(route: Route) -> None:
        states[json.loads(route.request.post_data or "{}")["token"]] = "used"
        route.fulfill(json={"ok": True, "redirect": "/manifest.webmanifest"})

    static_page.route("**/api/auth/invitations/inspect", inspect)
    static_page.route("**/api/auth/register", register)
    static_page.route("**/api/auth/google/start", lambda route: route.fulfill(content_type="text/html", body="Google"))
    static_page.goto(LINK)
    _offers_an_account(static_page, "tok-1")
    return static_page


def _offers_an_account(page: Page, token: str) -> None:
    expect(page.locator('#credentials[data-mode="register"]')).to_be_visible()
    expect(page.locator('form input[name="invite"]')).to_have_value(token)
    _kept_nowhere_else(page, token)


def _kept_nowhere_else(page: Page, token: str) -> None:
    assert token not in page.url
    assert token not in page.evaluate(
        "() => JSON.stringify([{...localStorage}, {...sessionStorage}, document.cookie])"
    )


def _create_account(page: Page) -> str:
    page.fill("#email", "friend@example.test")
    page.fill("#password", PASSWORD)
    page.fill("#confirm", PASSWORD)
    with page.expect_request("**/api/auth/register") as sent:
        page.click("#submit")
    page.wait_for_url("**/manifest.webmanifest")
    return str(json.loads(sent.value.post_data or "")["token"])


def test_a_reload_keeps_the_invitation(invited: Page) -> None:
    for _ in range(2):
        invited.reload()
        _offers_an_account(invited, "tok-1")
    expect(invited.locator('#status[data-state="invited"]')).to_be_visible()

    assert _create_account(invited) == "tok-1"


def test_leaving_and_going_back_keeps_the_invitation(invited: Page) -> None:
    invited.goto(f"{ORIGIN}icon.svg")
    invited.go_back()

    _offers_an_account(invited, "tok-1")


def test_going_back_from_google_keeps_the_invitation(invited: Page) -> None:
    with invited.expect_navigation():
        invited.click("#google")
    assert urlsplit(invited.url).path == "/api/auth/google/start"
    invited.go_back()

    _offers_an_account(invited, "tok-1")


@pytest.mark.parametrize("error", ["cancelled", "sign_in_failed", "not_configured", "provider_unreachable"])
def test_a_refusal_from_google_keeps_the_invitation_and_says_why(invited: Page, error: str) -> None:
    invited.goto(f"{ORIGIN}icon.svg")
    invited.goto(f"{ORIGIN}signin.html#error={error}&invite=tok-1")

    _offers_an_account(invited, "tok-1")
    expect(invited.locator(f'#status[data-state="{error}"]')).to_be_visible()
    assert _create_account(invited) == "tok-1"


@pytest.mark.parametrize("token", ["tok-1", "tok-2"])
@pytest.mark.parametrize("before", ["invited", "signing in"])
def test_a_link_pasted_into_the_same_tab_opens(invited: Page, before: str, token: str) -> None:
    if before == "signing in":
        invited.goto(f"{ORIGIN}icon.svg")
        invited.goto(f"{ORIGIN}signin.html")
        expect(invited.locator('#credentials[data-mode="sign-in"]')).to_be_visible()

    with invited.expect_response("**/api/auth/invitations/inspect"):
        invited.evaluate("link => { location.href = link; }", f"{ORIGIN}signin.html#invite={token}")

    _offers_an_account(invited, token)
    assert _create_account(invited) == token


def test_nothing_of_a_used_invitation_is_left(invited: Page) -> None:
    _create_account(invited)
    invited.go_back()

    expect(invited.locator('#credentials[data-mode="sign-in"]')).to_be_visible()
    expect(invited.locator('form input[name="invite"]')).to_have_count(0)
    expect(invited.locator("#status")).to_have_text("")
    assert invited.evaluate("() => history.state") is None
    _kept_nowhere_else(invited, "tok-1")


def test_opening_the_sign_in_page_afresh_brings_no_invitation(invited: Page) -> None:
    invited.goto(f"{ORIGIN}icon.svg")
    invited.goto(f"{ORIGIN}signin.html")

    expect(invited.locator('#credentials[data-mode="sign-in"]')).to_be_visible()
    expect(invited.locator('form input[name="invite"]')).to_have_count(0)


def test_an_invitation_used_elsewhere_is_told_once(invited: Page) -> None:
    invited.route("**/api/auth/invitations/inspect", lambda route: route.fulfill(json={"state": "used"}))
    invited.reload()
    expect(invited.locator('#status[data-state="invitation_used"]')).to_be_visible()

    invited.reload()
    expect(invited.locator('#credentials[data-mode="sign-in"]')).to_be_visible()
    expect(invited.locator("#status")).to_have_text("")
