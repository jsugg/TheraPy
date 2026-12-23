"""On a keyboard, Enter sends what is typed. Shift+Enter and an accent being composed do not."""

import pytest
from playwright.sync_api import expect

from tests.suites.dom.harness import AppHarness

pytestmark = pytest.mark.dom


@pytest.fixture
def typing(app: AppHarness) -> AppHarness:
    app.page.evaluate(
        """() => { window.__sent = [];
          document.addEventListener('therapy:text-submit', event => __sent.push(event.detail.text)); }"""
    )
    app.page.locator("#text-toggle").click()
    app.page.keyboard.type("the first half")
    return app


def test_shift_enter_does_not_send_half_a_message(typing: AppHarness) -> None:
    typing.page.keyboard.press("Shift+Enter")
    typing.page.keyboard.type(" and the rest")

    assert typing.page.evaluate("() => __sent") == []
    expect(typing.page.locator("#text")).to_have_value("the first half and the rest")

    typing.page.keyboard.press("Enter")
    assert typing.page.evaluate("() => __sent") == ["the first half and the rest"]


def test_enter_that_finishes_an_accent_does_not_send(typing: AppHarness) -> None:
    typing.page.locator("#text").evaluate(
        "field => field.dispatchEvent(new KeyboardEvent('keydown', {key: 'Enter', isComposing: true, bubbles: true}))"
    )

    assert typing.page.evaluate("() => __sent") == []
    expect(typing.page.locator("#text")).to_have_value("the first half")
