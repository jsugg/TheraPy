"""The sign-in page's email and password form, against a mocked server.

Without an invitation it signs in; with a pending invitation (or the owner's
claim link, which is an invitation too) it creates the account. Google stays
offered either way.
"""

from __future__ import annotations

import json

import pytest
from playwright.sync_api import Page, Request, Route

from tests.suites.dom.harness import ORIGIN
from tests.utils.password_policy import SHORTEST_PASSWORD, assert_password_minimum

pytestmark = pytest.mark.dom

PASSWORD = "correct horse battery"


def _answer(page: Page, path: str, status: int, body: object) -> list[Request]:
    seen: list[Request] = []

    def fulfill(route: Route) -> None:
        seen.append(route.request)
        route.fulfill(
            status=status, content_type="application/json", body=json.dumps(body)
        )

    page.route(f"**{path}", fulfill)
    return seen


def _open_invited(page: Page) -> None:
    _answer(page, "/api/auth/invitations/inspect", 200, {"state": "pending"})
    page.goto(f"{ORIGIN}signin.html?return_to=%2F%3Fview%3Dhistory#invite=tok-1")
    page.locator('#credentials[data-mode="register"]').wait_for(state="visible")


def _error(page: Page, state: str) -> str:
    error = page.locator(f'#form-error[data-state="{state}"]')
    error.wait_for(state="visible")
    text = error.inner_text().strip()
    assert text
    return text


def test_signing_in_posts_the_credentials_and_goes_back(static_page: Page) -> None:
    posted = _answer(
        static_page,
        "/api/auth/sign-in",
        200,
        {"ok": True, "redirect": "/?view=history"},
    )
    static_page.goto(f"{ORIGIN}signin.html?return_to=%2F%3Fview%3Dhistory")
    form = static_page.locator('#credentials[data-mode="sign-in"]')
    form.wait_for(state="visible")
    assert static_page.locator("#confirm").is_hidden()
    assert static_page.locator("#email").get_attribute("autocomplete") == "email"
    assert (
        static_page.locator("#password").get_attribute("autocomplete")
        == "current-password"
    )
    assert static_page.locator("#google").is_visible()

    static_page.fill("#email", "Owner@Example.test")
    static_page.fill("#password", PASSWORD)
    static_page.click("#submit")
    static_page.wait_for_url(f"{ORIGIN}?view=history")

    (request,) = posted
    assert request.method == "POST"
    assert request.headers["content-type"] == "application/json"
    assert json.loads(request.post_data or "") == {
        "email": "Owner@Example.test",
        "password": PASSWORD,
        "return_to": "/?view=history",
    }


@pytest.mark.parametrize(
    ("status", "detail", "state"),
    [
        (401, "invalid_credentials", "invalid_credentials"),
        (429, "too_many_attempts", "too_many_attempts"),
    ],
)
def test_a_refused_sign_in_says_why_and_stays(
    static_page: Page, status: int, detail: str, state: str
) -> None:
    _answer(static_page, "/api/auth/sign-in", status, {"detail": detail})
    static_page.goto(f"{ORIGIN}signin.html")
    static_page.locator("#credentials").wait_for(state="visible")

    static_page.fill("#email", "owner@example.test")
    static_page.fill("#password", "wrong password!!")
    static_page.click("#submit")

    _error(static_page, state)
    assert static_page.url == f"{ORIGIN}signin.html"
    assert static_page.locator("#submit").is_enabled()


def test_an_invitation_offers_to_create_an_account(static_page: Page) -> None:
    _open_invited(static_page)

    assert static_page.locator("#confirm").is_visible()
    assert (
        static_page.locator("#password").get_attribute("autocomplete") == "new-password"
    )
    assert (
        static_page.locator("#confirm").get_attribute("autocomplete") == "new-password"
    )
    assert static_page.locator("#google").is_visible()
    for field in ("#email", "#password", "#confirm"):
        label = static_page.locator(f'label[for="{field[1:]}"]')
        assert label.inner_text().strip(), field


def test_creating_an_account_checks_the_password_before_sending(
    static_page: Page,
) -> None:
    posted = _answer(
        static_page, "/api/auth/register", 200, {"ok": True, "redirect": "/"}
    )
    _open_invited(static_page)
    static_page.fill("#email", "friend@example.test")

    static_page.fill("#password", SHORTEST_PASSWORD[:-1])
    static_page.fill("#confirm", SHORTEST_PASSWORD[:-1])
    static_page.click("#submit")
    _error(static_page, "password_too_short")
    assert_password_minimum(static_page.locator('label[for="password"]').inner_text())
    assert_password_minimum(static_page.locator("#form-error").inner_text())

    static_page.fill("#password", SHORTEST_PASSWORD)
    static_page.fill("#confirm", SHORTEST_PASSWORD + "!")
    static_page.click("#submit")
    _error(static_page, "passwords_differ")

    assert posted == []

    static_page.fill("#password", SHORTEST_PASSWORD)
    static_page.fill("#confirm", SHORTEST_PASSWORD)
    static_page.click("#submit")
    static_page.wait_for_url(ORIGIN)
    assert len(posted) == 1


def test_creating_an_account_sends_the_invitation_and_goes_back(
    static_page: Page,
) -> None:
    posted = _answer(
        static_page,
        "/api/auth/register",
        200,
        {"ok": True, "redirect": "/?view=history"},
    )
    _open_invited(static_page)

    static_page.fill("#email", "friend@example.test")
    static_page.fill("#password", PASSWORD)
    static_page.fill("#confirm", PASSWORD)
    static_page.click("#submit")
    static_page.wait_for_url(f"{ORIGIN}?view=history")

    (request,) = posted
    assert json.loads(request.post_data or "") == {
        "email": "friend@example.test",
        "password": PASSWORD,
        "token": "tok-1",
        "return_to": "/?view=history",
    }


@pytest.mark.parametrize(
    ("status", "detail"),
    [(409, "email_unavailable"), (403, "invitation_used"), (400, "invalid_email")],
)
def test_a_refused_registration_says_why(
    static_page: Page, status: int, detail: str
) -> None:
    _answer(static_page, "/api/auth/register", status, {"detail": detail})
    _open_invited(static_page)

    static_page.fill("#email", "friend@example.test")
    static_page.fill("#password", PASSWORD)
    static_page.fill("#confirm", PASSWORD)
    static_page.click("#submit")

    _error(static_page, detail)


def test_an_unusable_invitation_offers_sign_in(static_page: Page) -> None:
    _answer(static_page, "/api/auth/invitations/inspect", 200, {"state": "used"})

    static_page.goto(f"{ORIGIN}signin.html#invite=tok-1")

    static_page.locator('#status[data-state="invitation_used"]').wait_for()
    static_page.locator('#credentials[data-mode="sign-in"]').wait_for(state="visible")


@pytest.mark.parametrize("invited", [False, True])
def test_the_page_fits_a_small_phone(static_page: Page, invited: bool) -> None:
    static_page.set_viewport_size({"width": 360, "height": 800})
    if invited:
        _open_invited(static_page)
    else:
        static_page.goto(f"{ORIGIN}signin.html")
        static_page.locator("#credentials").wait_for(state="visible")

    widths = static_page.evaluate(
        "() => [document.documentElement.scrollWidth, window.innerWidth]"
    )

    assert widths[0] <= widths[1], widths
    for target in ("#email", "#password", "#submit", "#google"):
        box = static_page.locator(target).bounding_box()
        assert box is not None
        assert box["x"] >= 0
        assert box["x"] + box["width"] <= 360, target


@pytest.mark.parametrize("locale", ["es-ES", "pt-BR"])
def test_the_form_speaks_the_browsers_language(static_page: Page, locale: str) -> None:
    static_page.add_init_script(
        f"Object.defineProperty(navigator, 'language', {{ get: () => {locale!r} }});"
    )
    _open_invited(static_page)

    shown = static_page.evaluate(
        """() => [...document.querySelectorAll('label, #submit, #google, #status')]
          .map((node) => node.textContent.trim())"""
    )

    assert static_page.evaluate("() => document.documentElement.lang") == locale[:2]
    assert all(shown), shown
    for english in ("Email", "Password", "Create account", "Continue with Google"):
        assert english not in shown, (locale, shown)


@pytest.mark.parametrize("detail", ["invitation_used", "invitation_expired"])
def test_a_spent_invitation_leaves_google_without_it(
    static_page: Page, detail: str
) -> None:
    _answer(static_page, "/api/auth/register", 403, {"detail": detail})
    _open_invited(static_page)
    assert static_page.locator('#status[data-state="invited"]').is_visible()

    static_page.fill("#email", "friend@example.test")
    static_page.fill("#password", PASSWORD)
    static_page.fill("#confirm", PASSWORD)
    static_page.click("#submit")
    _error(static_page, detail)

    static_page.locator('#credentials[data-mode="sign-in"]').wait_for(state="visible")
    assert static_page.locator('form input[name="invite"]').count() == 0
    assert static_page.locator("#status").get_attribute("data-state") != "invited"
    assert static_page.locator("#status").inner_text().strip() == ""


def test_the_page_keeps_space_above_and_below_on_a_short_screen(
    static_page: Page,
) -> None:
    static_page.set_viewport_size({"width": 360, "height": 800})
    static_page.goto(f"{ORIGIN}signin.html")
    static_page.locator("#credentials").wait_for(state="visible")

    padding = static_page.evaluate(
        """() => { const style = getComputedStyle(document.body);
          return [parseFloat(style.paddingTop), parseFloat(style.paddingBottom)]; }"""
    )
    heights = static_page.evaluate(
        "() => [document.documentElement.scrollHeight, window.innerHeight]"
    )

    assert min(padding) >= 24, padding
    assert heights[0] <= heights[1], heights
