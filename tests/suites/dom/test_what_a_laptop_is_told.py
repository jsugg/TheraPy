"""What the app says and shows on a laptop has to be true there.

The large portrait said "just speak" while nothing was listening, a companion's line
slipped under its picture, and a short window cut the portrait and the hint that says
how to talk.
"""

from __future__ import annotations

import pytest
from playwright.sync_api import Page, expect

from tests.suites.dom.harness import AppHarness

pytestmark = pytest.mark.dom


def _phone(page: Page) -> None:
    """The lane's browser has a mouse; a phone answers this query with no."""
    page.evaluate(
        """() => {
            const real = window.matchMedia.bind(window);
            window.matchMedia = query => query.includes("pointer: fine")
              ? {matches: false, media: query, addEventListener() {}, removeEventListener() {}} : real(query);
        }"""
    )


@pytest.mark.parametrize("device", ["computer", "phone"])
def test_the_large_portrait_asks_for_a_press_unless_it_is_listening(app: AppHarness, device: str) -> None:
    if device == "phone":
        _phone(app.page)
    hint = app.page.locator("#focus-hint")
    app.page.locator("#avatar-frame").click()
    expect(hint).to_have_text("Close this view and press the microphone to talk")
    app.page.evaluate("() => I18n.setLocale('pt')")
    expect(hint).to_have_text("Feche esta tela e pressione o microfone para falar")
    app.page.locator("#focus-exit").click()

    app.page.evaluate("() => I18n.setLocale('en')")
    # Hands-free starts the conversation, and the portrait leaves with it.
    app.page.evaluate("() => { document.querySelector('#hands-free').click(); document.querySelector('#avatar-frame').click(); }")
    expect(hint).to_have_text("Just speak to talk; use the close button to leave focus")


@pytest.mark.parametrize("width", [320, 360, 375, 390, 414, 1366])
def test_every_companions_line_stays_under_its_name(app: AppHarness, width: int) -> None:
    app.page.set_viewport_size({"width": width, "height": 800})
    app.page.locator("#avatar-pick").click()
    rows = app.page.locator(".sheet.show .opt.persona")
    expect(rows).to_have_count(2)

    for row in rows.all():
        image, name, line, whole = row.evaluate(
            """row => [...['img', '.ot', '.od'].map(part => row.querySelector(part)), row].map(part => {
              const {left, right, bottom} = part.getBoundingClientRect(); return {left, right, bottom}; })"""
        )
        assert abs(line["left"] - name["left"]) <= 1, (width, name, line)
        assert line["left"] >= image["right"], (width, image, line)
        assert line["bottom"] <= whole["bottom"], (width, line, whole)


@pytest.mark.parametrize(("width", "height"), [
    (853, 390), (911, 422), (1024, 468), (960, 510), (1093, 506), (1280, 585), (1366, 633), (1920, 945),
])
def test_a_short_window_shows_the_whole_first_screen(app: AppHarness, width: int, height: int) -> None:
    """Laptop windows at 100, 125 and 150 %, less the browser's own bars."""
    app.page.set_viewport_size({"width": width, "height": height})
    app.page.wait_for_timeout(400)
    box = app.page.evaluate(
        """() => Object.fromEntries(['.app-header', '#avatar-frame .breath-ring', '#avatar-tagline', '#talk-hint', '#composer']
          .map(selector => { const {top, bottom} = document.querySelector(selector).getBoundingClientRect();
            return [selector, [Math.round(top), Math.round(bottom)]]; }))"""
    )

    order = [box[name] for name in (".app-header", "#avatar-frame .breath-ring", "#avatar-tagline", "#talk-hint", "#composer")]
    assert all(above[1] <= below[0] for above, below in zip(order, order[1:], strict=False)), box
    assert box["#composer"][1] <= height, box
