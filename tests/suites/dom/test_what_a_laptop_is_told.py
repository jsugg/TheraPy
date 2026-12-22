"""What the app says and shows on a laptop has to be true there.

A blocked microphone sent people to the "phone settings", a computer without a
microphone was told that another app was using it, the large portrait said "just
speak" while nothing was listening, a companion's line slipped under its picture,
and a short window cut the portrait and the hint that says how to talk.
"""

from __future__ import annotations

import pytest
from playwright.sync_api import Page, expect

from tests.suites.dom.harness import AppHarness

pytestmark = pytest.mark.dom

NOTICE = "#microphone-notice-text"
PHONE_WORDS = (" phone", "teléfono", "celular")
BLOCKED = {
    "en": "Allow it in your browser or computer settings, then try again.",
    "es": "Permítelo en los ajustes del navegador o del equipo y reintenta.",
    "pt": "Permita nos ajustes do navegador ou do computador e tente de novo.",
}
BLOCKED_PHONE = {
    "en": "Allow it in your browser or phone settings, then try again.",
    "es": "Permítelo en los ajustes del navegador o del teléfono y reintenta.",
    "pt": "Permita nos ajustes do navegador ou do celular e tente de novo.",
}
MISSING = {
    "en": "No microphone was found.",
    "es": "No se encontró ningún micrófono.",
    "pt": "Nenhum microfone foi encontrado.",
}
IN_USE = {
    "en": "Another app may be using it. Close it and try again.",
    "es": "Puede que otra app lo esté usando. Ciérrala y reintenta.",
    "pt": "Outro app pode estar usando. Feche e tente de novo.",
}


def _phone(page: Page) -> None:
    """The lane's browser has a mouse; a phone answers this query with no."""
    page.evaluate(
        """() => {
            const real = window.matchMedia.bind(window);
            window.matchMedia = query => query.includes("pointer: fine")
              ? {matches: false, media: query, addEventListener() {}, removeEventListener() {}} : real(query);
        }"""
    )


def _press_with(app: AppHarness, error: str, message: str = "refused", permission: str = "denied") -> None:
    app.page.evaluate(
        """([name, message, state]) => {
            navigator.mediaDevices.getUserMedia = () => Promise.reject(new DOMException(message, name));
            navigator.permissions.query = async () => ({state});
        }""",
        [error, message, permission],
    )
    app.page.locator("#mic").click()


@pytest.mark.parametrize("locale", ["en", "es", "pt"])
def test_a_blocked_microphone_names_the_computers_settings(app: AppHarness, locale: str) -> None:
    app.page.evaluate("locale => I18n.setLocale(locale)", locale)
    _press_with(app, "NotAllowedError")

    expect(app.page.locator(NOTICE)).to_contain_text(BLOCKED[locale])
    assert not any(word in app.page.locator(NOTICE).inner_text() for word in PHONE_WORDS)


def test_a_microphone_the_system_blocks_is_blocked_and_not_in_use(app: AppHarness) -> None:
    """Chrome keeps the site's permission as granted when macOS refuses the browser."""
    _press_with(app, "NotAllowedError", "Permission denied by system", "granted")

    expect(app.page.locator(NOTICE)).to_contain_text(BLOCKED["en"])


@pytest.mark.parametrize("locale", ["en", "es", "pt"])
def test_a_computer_without_a_microphone_is_told_so(app: AppHarness, locale: str) -> None:
    app.page.evaluate("locale => I18n.setLocale(locale)", locale)
    _press_with(app, "NotFoundError", permission="prompt")

    expect(app.page.locator(NOTICE)).to_contain_text(MISSING[locale])
    expect(app.page.locator(NOTICE)).not_to_contain_text(IN_USE[locale])
    expect(app.page.locator("#microphone-retry")).to_be_visible()


def test_a_microphone_in_use_still_says_so(app: AppHarness) -> None:
    _press_with(app, "NotReadableError", permission="granted")

    expect(app.page.locator(NOTICE)).to_contain_text(IN_USE["en"])


@pytest.mark.parametrize("locale", ["en", "es", "pt"])
@pytest.mark.parametrize(("error", "said"), [("NotAllowedError", BLOCKED_PHONE), ("NotFoundError", IN_USE)])
def test_a_phone_reads_what_it_read_before(
    app: AppHarness, error: str, said: dict[str, str], locale: str,
) -> None:
    _phone(app.page)
    app.page.evaluate("locale => I18n.setLocale(locale)", locale)
    _press_with(app, error)

    expect(app.page.locator(NOTICE)).to_contain_text(said[locale])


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
