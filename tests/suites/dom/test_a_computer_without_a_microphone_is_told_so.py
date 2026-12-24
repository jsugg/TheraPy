"""A computer without a microphone was told that something else was using it."""

from __future__ import annotations

import pytest
from playwright.sync_api import expect

from tests.suites.dom.harness import AppHarness

pytestmark = pytest.mark.dom

WARNING = "#microphone-notice-text"
AGAIN = "#microphone-retry"
MISSING = {
    "en": "No microphone was found. Connect one, or allow it in your computer settings, then try again.",
    "es": "No se encontró ningún micrófono. Conecta uno, o permítelo en los ajustes del equipo, y reintenta.",
    "pt": "Nenhum microfone foi encontrado. Conecte um, ou permita nos ajustes do computador, e tente de novo.",
}
IN_USE = {
    "en": "Something else is using the microphone right now.",
    "es": "Otra cosa está usando el micrófono ahora mismo.",
    "pt": "Outra coisa está usando o microfone agora.",
}
AGAIN_SAYS = {"en": "Try again", "es": "Reintentar", "pt": "Tentar de novo"}


def _microphone(app: AppHarness, error: str | None) -> None:
    app.page.evaluate(
        """error => {
            const media = navigator.mediaDevices;
            window.__open ??= media.getUserMedia.bind(media);
            media.getUserMedia = (...args) => error
              ? Promise.reject(new DOMException("refused", error)) : window.__open(...args);
            navigator.permissions.query = async () => ({state: "granted"});
        }""",
        error,
    )


def _on_a_phone(app: AppHarness) -> None:
    app.page.evaluate(
        """() => {
            const real = window.matchMedia.bind(window);
            window.matchMedia = query => query.includes("pointer: fine")
              ? {matches: false, media: query, addEventListener() {}, removeEventListener() {}} : real(query);
        }"""
    )


@pytest.mark.parametrize("locale", ["en", "es", "pt"])
def test_without_a_microphone_it_says_that_none_was_found(app: AppHarness, locale: str) -> None:
    app.page.evaluate("locale => I18n.setLocale(locale)", locale)
    _microphone(app, "NotFoundError")
    app.page.locator("#mic").click()

    expect(app.page.locator(WARNING)).to_have_text(MISSING[locale])
    expect(app.page.locator(AGAIN)).to_have_text(AGAIN_SAYS[locale])
    expect(app.page.locator(AGAIN)).to_be_visible()


@pytest.mark.parametrize("locale", ["en", "es", "pt"])
def test_a_microphone_in_use_still_says_so(app: AppHarness, locale: str) -> None:
    app.page.evaluate("locale => I18n.setLocale(locale)", locale)
    _microphone(app, "NotReadableError")
    app.page.locator("#mic").click()

    expect(app.page.locator(WARNING)).to_have_text(IN_USE[locale])


def test_a_phone_reads_what_it_read_before(app: AppHarness) -> None:
    _on_a_phone(app)
    _microphone(app, "NotFoundError")
    app.page.locator("#mic").click()

    expect(app.page.locator(WARNING)).to_have_text(IN_USE["en"])


def test_try_again_tells_what_is_true_then(app: AppHarness) -> None:
    _microphone(app, "NotFoundError")
    app.page.locator("#mic").click()
    expect(app.page.locator(WARNING)).to_have_text(MISSING["en"])

    _microphone(app, "NotReadableError")
    app.page.locator(AGAIN).click()
    expect(app.page.locator(WARNING)).to_have_text(IN_USE["en"])

    _microphone(app, "NotFoundError")
    app.page.locator(AGAIN).click()
    expect(app.page.locator(WARNING)).to_have_text(MISSING["en"])

    _microphone(app, None)
    app.page.locator(AGAIN).click()
    expect(app.page.locator(AGAIN)).to_be_hidden()
