"""Every screen of the device's own unlock fits, in three languages, from a small phone to a desktop."""

from __future__ import annotations

import json

import pytest
from playwright.sync_api import Page, Route, expect

from tests.suites.dom.harness import ORIGIN, registered_here
from tests.suites.dom.test_launch_pending import (
    _installed_page,  # pyright: ignore[reportPrivateUsage]
)

pytestmark = pytest.mark.dom

_WIDTHS = (320, 360, 390, 414, 1280, 1440)
_SCREENS: dict[str, tuple[dict[str, object], bool, str]] = {
    "lock, registered": ({"locked": True, "pin_set": True, "passkeys": 1}, True, "#therapy-lock"),
    "lock, nothing here": ({"locked": True, "pin_set": False, "passkeys": 1}, True, "#therapy-lock"),
    "offer beside a PIN": ({"pin_set": True, "passkeys": 0}, True, "#therapy-device-offer"),
    "offer, reader or PIN": ({"pin_set": False, "passkeys": 1}, True, "#therapy-device-offer"),
    "offer, no reader": ({"pin_set": False, "passkeys": 1}, False, "#therapy-device-offer"),
    "PIN first": ({"pin_set": False, "passkeys": 1}, True, "#therapy-pin-first"),
}

_LOOSE = """(selector) => {
  const sheet = document.querySelector(selector);
  const loose = [];
  if (sheet.scrollWidth > sheet.clientWidth) loose.push("the sheet scrolls sideways");
  const box = (el) => el.getBoundingClientRect();
  const frame = box(sheet);
  const all = [...sheet.querySelectorAll("h1, p, label, input, button, a")]
    .filter((el) => el.checkVisibility() && el.textContent + el.tagName !== "P");
  for (const el of all) {
    const name = el.id || el.name || el.textContent.trim().slice(0, 30);
    const own = box(el);
    const parent = box(el.parentElement);
    if (own.left < Math.max(frame.left, parent.left) - 0.5 || own.right > Math.min(frame.right, parent.right) + 0.5) loose.push(name + " leaves its container");
    if (el.scrollWidth > el.clientWidth + 1 && el.tagName !== "INPUT") loose.push(name + " cuts its text");
    if (el.matches("button, input") && own.height < 44) loose.push(name + " is too small to tap");
  }
  const rows = all.filter((el) => !el.closest("label") || el.tagName === "LABEL").map((el) => [el, box(el)]);
  for (let i = 1; i < rows.length; i++)
    if (rows[i][1].top < rows[i - 1][1].bottom - 0.5) loose.push((rows[i][0].id || rows[i][0].tagName) + " overlaps the one above");
  const crisis = sheet.querySelector("#therapy-lock-crisis");
  if (!crisis) loose.push("no crisis button");
  else {
    crisis.scrollIntoView();
    const at = box(crisis);
    if (document.elementFromPoint((at.left + at.right) / 2, (at.top + at.bottom) / 2) !== crisis) loose.push("the crisis button cannot be reached");
    sheet.scrollTop = 0;
  }
  return loose;
}"""


@pytest.mark.parametrize("locale", ["en", "es", "pt"])
@pytest.mark.parametrize("screen", list(_SCREENS))
def test_the_screen_fits(static_page: Page, screen: str, locale: str) -> None:
    page = static_page
    me, reader, selector = _SCREENS[screen]
    if screen in ("lock, registered", "PIN first"):
        registered_here(page, "qa")
    page.add_init_script(f"""
      localStorage.setItem("uiLanguage", {json.dumps(locale)});
      sessionStorage.setItem("therapy.signed.in", "1");
      window.PublicKeyCredential = class {{ static async isUserVerifyingPlatformAuthenticatorAvailable() {{ return {json.dumps(reader)}; }} }};
    """)
    _installed_page(page)

    def auth(route: Route) -> None:
        if route.request.method == "DELETE":
            route.fulfill(status=409, json={"detail": "no_pin"})
        elif route.request.url.endswith("/options"):
            route.fulfill(status=409, json={"detail": "no_passkey"})
        else:
            route.fulfill(json={"mode": "required", "account_id": "qa", "signed_in": True, "locked": False,
                                "recently_unlocked": True, **me})

    page.route("**/api/auth/**", auth)
    page.set_viewport_size({"width": 390, "height": 800})
    page.goto(ORIGIN)
    if screen == "PIN first":
        page.wait_for_function("() => window.TherapyAccountGate?.settled === true")
        page.evaluate("() => void TherapyAccountGate.setDeviceUnlock(false)")
    expect(page.locator(selector)).to_be_visible()
    expect(page.locator("[data-gate-leaving]")).to_have_count(0)
    if screen == "lock, nothing here":
        expect(page.locator("#therapy-lock-passkey")).to_have_count(0)
        expect(page.locator("#therapy-lock-signin")).to_be_focused()

    for width in _WIDTHS:
        page.set_viewport_size({"width": width, "height": 640 if width < 600 else 800})
        page.evaluate("() => document.fonts.ready")
        assert page.evaluate(_LOOSE, selector) == [], f"{screen} at {width} px in {locale}"
