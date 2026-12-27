"""Returning from typing mode back to the 3-button voice dock (keyboard, hold-to-talk, hands-free).

Owner report (2026-12-27):
Tapping the keyboard button (`#text-toggle`) opened `.dock.typing` and hid both `#text-toggle`
and `#hands-free`, leaving no visible button to return to the 3-button voice dock — and on
Android, dismissing the soft keyboard or tapping the chat transcript never blurred `#text`,
trapping the user in typing mode.
"""

from __future__ import annotations

from typing import cast

import pytest
from playwright.sync_api import Page, expect

from tests.suites.dom.harness import AppHarness
from tests.suites.dom.test_holiday_portraits import dom_browser as dom_browser

pytestmark = pytest.mark.dom

PHONE_WIDTHS = (320, 360, 390, 414)


_TYPING_LAYOUT_CHECK = """() => {
  const vw = document.documentElement.clientWidth;
  const issues = [];
  if (document.documentElement.scrollWidth > vw + 1) {
    issues.push(["viewport-overflow", document.documentElement.scrollWidth, vw]);
  }
  const bar = document.getElementById("composer").getBoundingClientRect();
  const selectors = ["#text-toggle", "#text", "#send", "#mic"];
  const boxes = [];
  for (const sel of selectors) {
    const el = document.querySelector(sel);
    if (!el) { issues.push(["missing", sel]); continue; }
    const style = getComputedStyle(el);
    if (style.display === "none" || style.visibility === "hidden") {
      issues.push(["hidden", sel]);
      continue;
    }
    const r = el.getBoundingClientRect();
    if (r.width < 44 - 0.5 || r.height < 44 - 0.5) {
      issues.push(["too-small", sel, r.width, r.height]);
    }
    if (r.left < bar.left - 1 || r.right > bar.right + 1 || r.left < -1 || r.right > vw + 1) {
      issues.push(["outside-bar", sel, r.left, r.right, bar.left, bar.right, vw]);
    }
    boxes.push([sel, r]);
  }
  for (let i = 0; i < boxes.length - 1; i += 1) {
    const [s1, a] = boxes[i];
    const [s2, b] = boxes[i + 1];
    if (a.right > b.left + 1) {
      issues.push(["overlap", s1, s2, a.right, b.left]);
    }
  }
  return issues;
}"""


def _assert_three_voice_controls_visible(page: Page) -> None:
    expect(page.locator("#composer")).not_to_have_class("typing")
    for sel in ("#text-toggle", "#mic", "#hands-free"):
        expect(page.locator(sel)).to_be_visible()
    expect(page.locator("#text")).to_be_hidden()


def test_text_toggle_stays_visible_as_close_button_and_returns_to_three_voice_controls(
    app: AppHarness,
) -> None:
    """Tapping #text-toggle opens typing and flips to ×; tapping it again (empty or with draft) returns to voice."""
    page = app.page
    page.set_viewport_size({"width": 390, "height": 844})

    _assert_three_voice_controls_visible(page)
    expect(page.locator("#text-toggle")).to_have_attribute("aria-expanded", "false")

    # Open typing mode -> #text-toggle stays visible on the left with × icon and Back to voice label.
    page.locator("#text-toggle").click()
    expect(page.locator("#text")).to_be_visible()
    expect(page.locator("#text-toggle")).to_be_visible()
    expect(page.locator("#text-toggle")).to_have_attribute("aria-expanded", "true")
    expect(page.locator("#text-toggle")).to_have_attribute(
        "aria-label", cast("str", page.evaluate("() => I18n.t('backToVoice')"))
    )
    expect(page.locator("#text-toggle .icon-close")).to_be_visible()
    expect(page.locator("#text-toggle .icon-type")).to_be_hidden()
    expect(page.locator("#hands-free")).to_be_hidden()

    # Check layout containment at every phone width (320-414 px).
    for width in PHONE_WIDTHS:
        page.set_viewport_size({"width": width, "height": 780})
        issues = cast("list[object]", page.evaluate(_TYPING_LAYOUT_CHECK))
        assert issues == [], (width, issues)

    # Tapping #text-toggle while #text is focused & empty must cleanly exit (no blur-then-reopen race!).
    page.locator("#text").focus()
    page.locator("#text-toggle").click()
    _assert_three_voice_controls_visible(page)
    expect(page.locator("#text-toggle")).to_have_attribute("aria-expanded", "false")
    expect(page.locator("#text-toggle .icon-type")).to_be_visible()
    expect(page.locator("#text-toggle .icon-close")).to_be_hidden()

    # Tapping #text-toggle with unsent draft text ALSO exits back to the 3-button voice dock
    # and preserves the draft when re-opening.
    page.locator("#text-toggle").click()
    page.locator("#text").fill("Half-written thought")
    page.locator("#text-toggle").click()
    _assert_three_voice_controls_visible(page)

    page.locator("#text-toggle").click()
    expect(page.locator("#text")).to_have_value("Half-written thought")


def test_escape_and_tapping_outside_composer_exit_empty_typing_mode(
    app: AppHarness,
) -> None:
    """Pressing Escape or tapping the chat area (even if Android never blurs #text) returns to voice."""
    page = app.page
    page.set_viewport_size({"width": 390, "height": 844})

    # 1. Escape closes typing mode (even with draft text) and returns focus to #text-toggle.
    page.locator("#text-toggle").click()
    page.locator("#text").fill("Draft")
    page.keyboard.press("Escape")
    _assert_three_voice_controls_visible(page)

    # 2. Tapping outside #composer while #text has a draft does NOT hide the draft.
    page.locator("#text-toggle").click()
    expect(page.locator("#text")).to_have_value("Draft")
    page.evaluate(
        "() => document.getElementById('chat').dispatchEvent(new PointerEvent('pointerdown', { bubbles: true }))"
    )
    expect(page.locator("#text")).to_be_visible()

    # 3. Clearing #text and tapping outside #composer (without native blur, simulating Android)
    #    exits typing mode back to the 3-button voice dock.
    page.locator("#text").fill("")
    page.evaluate(
        "() => document.getElementById('chat').dispatchEvent(new PointerEvent('pointerdown', { bubbles: true }))"
    )
    _assert_three_voice_controls_visible(page)


@pytest.mark.parametrize("locale", ["en", "es", "pt"])
def test_typing_close_label_tracks_locale(app: AppHarness, locale: str) -> None:
    """Back-to-voice label is localized in EN, ES, and PT and updates on live locale switches."""
    page = app.page
    page.evaluate("loc => window.I18n.setLocale(loc)", locale)
    page.locator("#text-toggle").click()
    expected = cast("str", page.evaluate("() => I18n.t('backToVoice')"))
    assert expected
    assert expected != "backToVoice"
    expect(page.locator("#text-toggle")).to_have_attribute("aria-label", expected)
    expect(page.locator("#text-toggle")).to_have_attribute("title", expected)
