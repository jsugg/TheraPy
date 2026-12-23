"""Tapping a control on a phone feels native: no grey tap box, no rectangular
focus ring, a short press-in, and the control stays inside its container at
320 and 414 px. Measured on the lock sheet alone, the sign-in page and the
app's own stylesheet."""

from __future__ import annotations

import json

import pytest
from playwright.sync_api import Page, Route

from tests.suites.dom.harness import ORIGIN, registered_here

pytestmark = pytest.mark.dom

_LOCKED = {
    "mode": "required",
    "signed_in": True,
    "locked": True,
    "pin_set": True,
    "passkeys": 1,
    "recently_unlocked": False,
}

_GATE_ONLY = (
    '<!doctype html><html lang="en"><head><meta charset="utf-8"></head><body>'
    '<main id="app"><button id="talk">Talk</button></main>'
    '<script src="/ui/account-gate.js"></script></body></html>'
)

_APP_SHELL = (
    '<!doctype html><html lang="en"><head><meta charset="utf-8">'
    '<meta name="viewport" content="width=device-width,initial-scale=1">'
    '<link rel="stylesheet" href="/ui/tokens.css"><link rel="stylesheet" href="/styles.css">'
    '</head><body><main id="app"><div id="box" style="padding:16px">'
    '<button id="talk" class="primary">Talk</button>'
    '<div id="card" role="button" tabindex="0">A conversation</div>'
    '<a id="link" href="#x">Link</a></div>'
    '<div id="chat"><div class="msg"><p id="said">Something said</p></div></div>'
    "</main></body></html>"
)

_STYLE = """(sel) => { const el = document.querySelector(sel); const s = getComputedStyle(el);
  const r = el.getBoundingClientRect(); const p = el.parentElement.getBoundingClientRect();
  return {tap: s.webkitTapHighlightColor, touch: s.touchAction, select: s.userSelect,
    webkitSelect: s.webkitUserSelect, callout: s.webkitTouchCallout,
    transform: s.transform, filter: s.filter, outline: s.outlineStyle,
    inside: r.left >= p.left - 0.5 && r.right <= p.right + 0.5 && r.width > 0,
    overflow: el.parentElement.scrollWidth - el.parentElement.clientWidth}; }"""

_BARE_FOCUS = """() => { const bad = [];
  const walk = (rules) => { for (const r of rules) {
    if (r.cssRules) walk(r.cssRules);
    if (r.selectorText && /:focus(?![-\\w])/.test(r.selectorText)) bad.push(r.selectorText);
  } };
  for (const sheet of document.styleSheets) walk(sheet.cssRules);
  return bad; }"""


def _style(page: Page, sel: str) -> dict[str, object]:
    return page.evaluate(_STYLE, sel)


def _assert_native(page: Page, sel: str) -> None:
    style = _style(page, sel)
    assert style["tap"] == "rgba(0, 0, 0, 0)", (sel, style)
    assert style["touch"] == "manipulation", (sel, style)
    assert style["select"] == "none", (sel, style)
    assert style["webkitSelect"] == "none", (sel, style)
    assert style["inside"], (sel, style)
    assert style["overflow"] == 0, (sel, style)


def _assert_press_and_focus(page: Page, sel: str) -> None:
    box = page.locator(sel).bounding_box()
    assert box is not None
    page.mouse.move(box["x"] + box["width"] / 2, box["y"] + box["height"] / 2)
    page.mouse.down()
    page.wait_for_timeout(500)
    pressed = _style(page, sel)
    page.mouse.up()
    transform = pressed["transform"]
    assert isinstance(transform, str), (sel, pressed)
    assert transform.startswith("matrix(0.975"), (sel, pressed)
    assert "brightness(0.93)" in str(pressed["filter"]), (sel, pressed)
    page.wait_for_timeout(50)
    assert _style(page, sel)["outline"] == "none", f"a tap left a ring on {sel}"
    assert page.evaluate(_BARE_FOCUS) == []


def _assert_keyboard_ring(page: Page, sel: str) -> None:
    page.evaluate("(sel) => document.querySelector(sel).blur()", sel)
    for _ in range(20):
        page.keyboard.press("Tab")
        if page.evaluate("(sel) => document.activeElement.matches(sel)", sel):
            break
    assert page.evaluate("(sel) => document.activeElement.matches(sel)", sel), sel
    assert _style(page, sel)["outline"] == "solid", f"no keyboard ring on {sel}"


def _gate(page: Page, width: int) -> None:
    page.set_viewport_size({"width": width, "height": 800})
    registered_here(page)

    def auth(route: Route) -> None:
        route.fulfill(status=200, content_type="application/json", body=json.dumps(_LOCKED))

    page.route("**/api/auth/**", auth)
    page.route(
        ORIGIN,
        lambda route: route.fulfill(status=200, content_type="text/html", body=_GATE_ONLY),
    )
    page.goto(ORIGIN)
    page.wait_for_function("() => window.TherapyAccountGate?.settled === true")
    page.locator("#therapy-lock-passkey").wait_for(state="visible")


@pytest.mark.parametrize("width", [320, 414])
def test_the_lock_sheet_unlock_button_taps_like_a_native_control(
    static_page: Page, width: int
) -> None:
    _gate(static_page, width)
    for sel in ("#therapy-lock-passkey", "#therapy-lock button:not(#therapy-lock-passkey)"):
        _assert_native(static_page, sel)
    _assert_press_and_focus(static_page, "#therapy-lock-passkey")
    _assert_keyboard_ring(static_page, "#therapy-lock-passkey")


@pytest.mark.parametrize("width", [320, 414])
def test_sign_in_buttons_tap_like_native_controls(static_page: Page, width: int) -> None:
    static_page.set_viewport_size({"width": width, "height": 800})
    static_page.goto(f"{ORIGIN}signin.html")
    static_page.locator("#submit").wait_for(state="visible")
    _assert_native(static_page, "#submit")
    assert _style(static_page, "#email")["tap"] == "rgba(0, 0, 0, 0)"
    assert _style(static_page, "#email")["select"] != "none"
    _assert_press_and_focus(static_page, "#submit")
    _assert_keyboard_ring(static_page, "#submit")


@pytest.mark.parametrize("width", [320, 414])
def test_app_controls_tap_like_native_controls_and_the_transcript_stays_selectable(
    static_page: Page, width: int
) -> None:
    static_page.set_viewport_size({"width": width, "height": 800})
    static_page.route(
        ORIGIN,
        lambda route: route.fulfill(status=200, content_type="text/html", body=_APP_SHELL),
    )
    static_page.goto(ORIGIN)
    for sel in ("#talk", "#card"):
        _assert_native(static_page, sel)
    assert _style(static_page, "#link")["tap"] == "rgba(0, 0, 0, 0)"
    assert _style(static_page, "#said")["select"] != "none"
    _assert_press_and_focus(static_page, "#talk")
    _assert_keyboard_ring(static_page, "#talk")


def test_reduced_motion_presses_without_scaling(static_page: Page) -> None:
    static_page.emulate_media(reduced_motion="reduce")
    _gate(static_page, 360)
    box = static_page.locator("#therapy-lock-passkey").bounding_box()
    assert box is not None
    static_page.mouse.move(box["x"] + 10, box["y"] + 10)
    static_page.mouse.down()
    static_page.wait_for_timeout(200)
    pressed = _style(static_page, "#therapy-lock-passkey")
    static_page.mouse.up()
    assert pressed["transform"] == "none", pressed
    assert "brightness(0.93)" in str(pressed["filter"]), pressed
