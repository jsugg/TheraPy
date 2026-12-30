"""The sign-in page's forgotten-password flow, against a mocked server.

"Forgot password?" is offered only when the server can send email. Asking
for a link always gets the same calm answer. A ``#reset=`` link leaves the
address bar at once, is checked, and then asks for the new password twice.
"""

from __future__ import annotations

import json

import pytest
from playwright.sync_api import Page, Request, Route

from tests.suites.dom.harness import ORIGIN
from tests.utils.password_policy import SHORTEST_PASSWORD, assert_password_minimum

pytestmark = pytest.mark.dom

NEW_PASSWORD = "a brand new passphrase"


def _answer(page: Page, path: str, status: int, body: object) -> list[Request]:
    seen: list[Request] = []

    def fulfill(route: Route) -> None:
        seen.append(route.request)
        route.fulfill(
            status=status, content_type="application/json", body=json.dumps(body)
        )

    page.route(f"**{path}", fulfill)
    return seen


def _offer_reset(page: Page, available: bool = True) -> None:
    _answer(
        page,
        "/api/auth/signin-options",
        200,
        {"password_reset_available": available},
    )


def _open_sign_in(page: Page) -> None:
    page.goto(f"{ORIGIN}signin.html")
    page.locator('#credentials[data-mode="sign-in"]').wait_for(state="visible")


def _open_reset_link(page: Page, state: str = "valid") -> list[Request]:
    _offer_reset(page)
    inspected = _answer(page, "/api/auth/password-reset/inspect", 200, {"state": state})
    page.goto(f"{ORIGIN}signin.html#reset=tok-reset-1")
    return inspected


def _error(page: Page, state: str) -> str:
    error = page.locator(f'#form-error[data-state="{state}"]')
    error.wait_for(state="visible")
    text = error.inner_text().strip()
    assert text
    return text


def test_forgot_password_is_offered_when_the_server_can_send_email(
    static_page: Page,
) -> None:
    _offer_reset(static_page)
    _open_sign_in(static_page)

    forgot = static_page.locator("#forgot")
    forgot.wait_for(state="visible")
    assert forgot.inner_text().strip()
    box = forgot.bounding_box()
    assert box is not None
    assert box["height"] >= 44


@pytest.mark.parametrize("answer", ["unavailable", "not-json"])
def test_forgot_password_stays_hidden_without_email(
    static_page: Page, answer: str
) -> None:
    if answer == "unavailable":
        _offer_reset(static_page, available=False)
    _open_sign_in(static_page)
    static_page.wait_for_timeout(200)

    assert static_page.locator("#forgot").is_hidden()


def test_asking_for_a_link_shows_the_same_answer_for_any_address(
    static_page: Page,
) -> None:
    posted = _answer(static_page, "/api/auth/password-reset/request", 200, {"ok": True})
    _offer_reset(static_page)
    _open_sign_in(static_page)
    static_page.fill("#email", "typed-before@example.test")
    static_page.click("#forgot")

    static_page.locator('#credentials[data-mode="reset-request"]').wait_for(
        state="visible"
    )
    assert static_page.locator("#password").is_hidden()
    assert static_page.locator("#google").is_hidden()
    assert static_page.locator("#back").is_visible()
    assert static_page.input_value("#email") == "typed-before@example.test"

    static_page.fill("#email", "nobody@example.test")
    static_page.click("#submit")
    sent = static_page.locator('#status[data-state="link_sent"]')
    sent.wait_for(state="visible")

    assert "If an account with that email exists" in sent.inner_text()
    (request,) = posted
    assert json.loads(request.post_data or "") == {
        "email": "nobody@example.test",
        "lang": "en",
    }
    assert static_page.locator("#submit").is_hidden()

    static_page.click("#back")
    static_page.locator('#credentials[data-mode="sign-in"]').wait_for(state="visible")
    assert static_page.locator("#google").is_visible()
    assert static_page.locator("#forgot").is_visible()


def test_asking_with_a_malformed_address_sends_nothing(static_page: Page) -> None:
    posted = _answer(static_page, "/api/auth/password-reset/request", 200, {"ok": True})
    _offer_reset(static_page)
    _open_sign_in(static_page)
    static_page.click("#forgot")

    static_page.fill("#email", "not-an-address")
    static_page.click("#submit")

    _error(static_page, "invalid_email")
    assert posted == []


@pytest.mark.parametrize(
    ("status", "detail", "state"),
    [
        (429, "too_many_attempts", "too_many_attempts"),
        (503, "password_reset_unavailable", "reset_unavailable"),
    ],
)
def test_a_refused_request_says_why(
    static_page: Page, status: int, detail: str, state: str
) -> None:
    _answer(static_page, "/api/auth/password-reset/request", status, {"detail": detail})
    _offer_reset(static_page)
    _open_sign_in(static_page)
    static_page.click("#forgot")
    static_page.fill("#email", "friend@example.test")
    static_page.click("#submit")

    _error(static_page, state)


def test_a_reset_link_leaves_the_address_bar_and_asks_for_a_new_password(
    static_page: Page,
) -> None:
    inspected = _open_reset_link(static_page)

    static_page.locator('#credentials[data-mode="reset"]').wait_for(state="visible")
    assert static_page.url == f"{ORIGIN}signin.html"
    (request,) = inspected
    assert json.loads(request.post_data or "") == {"token": "tok-reset-1"}
    assert static_page.locator("#email").is_hidden()
    assert static_page.locator("#confirm").is_visible()
    assert static_page.locator("#google").is_hidden()
    for field in ("#password", "#confirm"):
        assert (
            static_page.locator(field).get_attribute("autocomplete") == "new-password"
        )


def test_a_new_password_is_checked_before_sending(static_page: Page) -> None:
    posted = _answer(
        static_page,
        "/api/auth/password-reset/confirm",
        200,
        {"ok": True, "redirect": "/"},
    )
    _open_reset_link(static_page)
    static_page.locator('#credentials[data-mode="reset"]').wait_for(state="visible")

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


def test_a_new_password_is_sent_with_the_token_and_signs_in(
    static_page: Page,
) -> None:
    posted = _answer(
        static_page,
        "/api/auth/password-reset/confirm",
        200,
        {"ok": True, "redirect": "/"},
    )
    _open_reset_link(static_page)
    static_page.locator('#credentials[data-mode="reset"]').wait_for(state="visible")

    static_page.fill("#password", NEW_PASSWORD)
    static_page.fill("#confirm", NEW_PASSWORD)
    static_page.click("#submit")
    static_page.wait_for_url(ORIGIN)

    (request,) = posted
    assert json.loads(request.post_data or "") == {
        "token": "tok-reset-1",
        "password": NEW_PASSWORD,
    }


@pytest.mark.parametrize("state", ["expired", "used", "invalid"])
def test_an_unusable_link_says_so_and_offers_a_new_one(
    static_page: Page, state: str
) -> None:
    _open_reset_link(static_page, state)

    message = static_page.locator(f'#status[data-state="reset_{state}"]')
    message.wait_for(state="visible")
    assert message.inner_text().strip()
    static_page.locator('#credentials[data-mode="reset-request"]').wait_for(
        state="visible"
    )
    assert static_page.url == f"{ORIGIN}signin.html"
    assert static_page.locator("#back").is_visible()


def test_a_link_spent_while_the_page_was_open_offers_a_new_one(
    static_page: Page,
) -> None:
    _answer(
        static_page, "/api/auth/password-reset/confirm", 400, {"detail": "reset_used"}
    )
    _open_reset_link(static_page)
    static_page.locator('#credentials[data-mode="reset"]').wait_for(state="visible")

    static_page.fill("#password", NEW_PASSWORD)
    static_page.fill("#confirm", NEW_PASSWORD)
    static_page.click("#submit")

    static_page.locator('#status[data-state="reset_used"]').wait_for(state="visible")
    static_page.locator('#credentials[data-mode="reset-request"]').wait_for(
        state="visible"
    )


@pytest.mark.parametrize("view", ["sign-in", "reset-request", "reset"])
def test_every_view_fits_a_small_phone(static_page: Page, view: str) -> None:
    static_page.set_viewport_size({"width": 360, "height": 800})
    if view == "reset":
        _open_reset_link(static_page)
    else:
        _offer_reset(static_page)
        static_page.goto(f"{ORIGIN}signin.html")
        static_page.locator("#forgot").wait_for(state="visible")
        if view == "reset-request":
            static_page.click("#forgot")
    static_page.locator(f'#credentials[data-mode="{view}"]').wait_for(state="visible")

    widths = static_page.evaluate(
        "() => [document.documentElement.scrollWidth, window.innerWidth]"
    )

    assert widths[0] <= widths[1], widths
    targets = static_page.evaluate(
        """() => [...document.querySelectorAll('main button, main input')]
          .filter((node) => node.type !== 'hidden' && node.offsetParent !== null)
          .map((node) => { const box = node.getBoundingClientRect();
            return [node.id, box.left, box.right, box.height]; })"""
    )
    assert targets
    for name, left, right, height in targets:
        assert left >= 0, name
        assert right <= 360, name
        assert height >= 44, (name, height)


@pytest.mark.parametrize("locale", ["es-ES", "pt-BR"])
def test_the_reset_views_speak_the_browsers_language(
    static_page: Page, locale: str
) -> None:
    static_page.add_init_script(
        f"Object.defineProperty(navigator, 'language', {{ get: () => {locale!r} }});"
    )
    posted = _answer(static_page, "/api/auth/password-reset/request", 200, {"ok": True})
    _offer_reset(static_page)
    _open_sign_in(static_page)
    static_page.locator("#forgot").wait_for(state="visible")
    assert static_page.inner_text("#forgot").strip() != "Forgot password?"
    static_page.click("#forgot")
    static_page.fill("#email", "friend@example.test")
    static_page.click("#submit")
    static_page.locator('#status[data-state="link_sent"]').wait_for(state="visible")

    shown = static_page.evaluate(
        """() => [...document.querySelectorAll('#credentials h2, #back, #status')]
          .map((node) => node.textContent.trim())"""
    )
    assert all(shown), shown
    for english in ("Reset your password", "Back to sign in", "If an account"):
        assert not any(english in text for text in shown), (locale, shown)
    (request,) = posted
    assert json.loads(request.post_data or "")["lang"] == locale[:2]
