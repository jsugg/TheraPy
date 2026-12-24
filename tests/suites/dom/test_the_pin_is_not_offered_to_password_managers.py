"""The browser neither offers a saved password for the PIN nor asks to save it, and the digits stay hidden."""

from collections.abc import Iterator
from io import BytesIO
from pathlib import Path

import pytest
from PIL import Image, ImageChops
from playwright.sync_api import Browser, Page, expect, sync_playwright

from tests.suites.dom.harness import ORIGIN
from tests.suites.dom.test_launch_pending import (
    _installed_page,  # pyright: ignore[reportPrivateUsage]
)

pytestmark = pytest.mark.dom

_IPHONE = "Object.defineProperty(Navigator.prototype, 'standalone', {value: true, configurable: true})"


@pytest.fixture(scope="module", params=["chromium", "firefox", "webkit"])
def dom_browser(request: pytest.FixtureRequest) -> Iterator[Browser]:
    with sync_playwright() as play:
        engine = {"chromium": play.chromium, "firefox": play.firefox, "webkit": play.webkit}[request.param]
        if not Path(engine.executable_path).is_file():
            pytest.skip(f"{request.param} is not installed")
        browser = engine.launch()
        yield browser
        browser.close()


def _open(page: Page, width: int, **me: object) -> None:
    page.set_viewport_size({"width": width, "height": 800})
    _installed_page(page)
    page.route("**/api/auth/me", lambda route: route.fulfill(json={
        "mode": "required", "account_id": "qa", "signed_in": True, "passkey_ids": [], **me}))
    page.goto(ORIGIN)


@pytest.mark.parametrize("device", ["phone", "iPhone app", "computer"])
@pytest.mark.parametrize("screen", ["lock", "first offer"])
def test_no_pin_box_is_a_password_field(static_page: Page, device: str, screen: str) -> None:
    if device == "iPhone app":
        static_page.add_init_script(_IPHONE)
    _open(static_page, 1280 if device == "computer" else 360, pin_set=screen == "lock", locked=screen == "lock")
    fields = static_page.locator("[data-therapy-gate] input")
    expect(fields.first).to_be_visible()
    assert fields.count() == (1 if screen == "lock" else 2)
    assert static_page.locator("input[type=password]").count() == 0
    for field in fields.all():
        assert (field.get_attribute("type"), field.get_attribute("autocomplete"),
                field.get_attribute("inputmode")) == ("text", "off", "numeric")


@pytest.mark.parametrize("width", [360, 1280])
def test_the_digits_are_never_shown(static_page: Page, width: int) -> None:
    _open(static_page, width, pin_set=True, locked=True)
    field = static_page.locator("#therapy-lock-pin input")
    expect(field).to_be_visible()
    static_page.wait_for_function("() => !document.querySelector('#therapy-lock').getAnimations({subtree: true}).length")
    static_page.evaluate("() => document.fonts.ready")
    # Put the field in the same blurred state before both captures (openSheet
    # focuses it with focusVisible: true) and flush a paint after each blur.
    field.evaluate("el => el.blur()")
    pictures: list[Image.Image] = []
    for digits in ("1111", "8888"):
        field.fill(digits)
        field.evaluate(
            "el => { el.blur(); return new Promise(r => requestAnimationFrame(() => requestAnimationFrame(r))); }"
        )
        pictures.append(Image.open(BytesIO(field.screenshot(animations="disabled"))).convert("L"))
    diff = ImageChops.difference(pictures[0], pictures[1])
    width_px, height_px = pictures[0].size
    # Inside the 12 px rounded border (where every digit renders) the two PINs must be
    # bit-for-bit identical; software Skia anti-aliasing on the outer 12 px border-radius
    # corners can dither by 1/255 across captures.
    interior = diff.crop((12, 2, width_px - 12, height_px - 2))
    assert interior.getbbox() is None, (
        f"two PINs look different inside the field: bbox={interior.getbbox()}, "
        f"extrema={interior.getextrema()}, size={pictures[0].size}"
    )
    _, max_delta = diff.getextrema()
    assert isinstance(max_delta, int)
    assert max_delta <= 1, (
        f"two PINs look different on screen: bbox={diff.getbbox()}, "
        f"max_delta={max_delta}, size={pictures[0].size}"
    )
