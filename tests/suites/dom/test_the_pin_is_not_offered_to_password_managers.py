"""The browser neither offers a saved password for the PIN nor asks to save it, and the digits stay hidden."""

from io import BytesIO

import pytest
from PIL import Image, ImageChops
from playwright.sync_api import Page, expect

from tests.suites.dom.harness import ORIGIN
from tests.suites.dom.test_holiday_portraits import dom_browser as dom_browser
from tests.suites.dom.test_launch_pending import (
    _installed_page,  # pyright: ignore[reportPrivateUsage]
)

pytestmark = pytest.mark.dom


def _locked(page: Page) -> None:
    page.set_viewport_size({"width": 360, "height": 800})
    _installed_page(page)
    page.route("**/api/auth/me", lambda route: route.fulfill(json={
        "mode": "required", "account_id": "qa", "signed_in": True, "pin_set": True, "locked": True}))
    page.goto(ORIGIN)
    expect(page.locator("#therapy-lock-pin input")).to_be_visible()
    page.wait_for_function("() => !document.querySelector('#therapy-lock').getAnimations({subtree: true}).length")


def test_the_pin_screen_has_no_password_field(static_page: Page) -> None:
    _locked(static_page)
    assert static_page.locator("[data-therapy-gate] input").count() == 1
    assert static_page.locator("[data-therapy-gate] input[type=password]").count() == 0
    field = static_page.locator("#therapy-lock-pin input")
    assert field.get_attribute("inputmode") == "numeric"


def test_the_digits_are_never_shown(static_page: Page) -> None:
    _locked(static_page)
    field = static_page.locator("#therapy-lock-pin input")
    pictures: list[Image.Image] = []
    for digits in ("1111", "8888"):
        field.fill(digits)
        field.evaluate("el => el.blur()")
        pictures.append(Image.open(BytesIO(field.screenshot(animations="disabled"))).convert("L"))
    assert ImageChops.difference(pictures[0], pictures[1]).getbbox() is None, "two PINs look different on screen"


def test_an_iphone_can_still_fill_in_a_saved_pin_with_face_id(static_page: Page) -> None:
    static_page.add_init_script("Object.defineProperty(Navigator.prototype, 'standalone', {value: true, configurable: true})")
    _locked(static_page)
    assert static_page.locator("#therapy-lock-pin input[type=password]").count() == 1
