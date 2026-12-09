"""`wait_for_async_predicate` waits for what an async predicate resolves to."""

from __future__ import annotations

import time

import pytest
from playwright.sync_api import Browser
from playwright.sync_api import TimeoutError as PlaywrightTimeoutError

from tests.utils.page_waits import wait_for_async_predicate


def test_an_async_predicate_that_stays_false_times_out(dom_browser: Browser) -> None:
    """The bare `wait_for_function` returns at once here; the helper must not."""
    page = dom_browser.new_page()
    try:
        started = time.monotonic()
        with pytest.raises(PlaywrightTimeoutError):
            wait_for_async_predicate(page, "async () => false", timeout=600)
        assert time.monotonic() - started >= 0.6
    finally:
        page.close()


def test_an_async_predicate_resolves_once_its_state_arrives(
    dom_browser: Browser,
) -> None:
    """Truthiness is read from the resolved value, after the state changes."""
    page = dom_browser.new_page()
    try:
        page.evaluate("() => setTimeout(() => { window.__ready = 7; }, 200)")
        wait_for_async_predicate(
            page,
            "async (want) => { await null; return window.__ready === want; }",
            7,
            timeout=3000,
        )
        assert page.evaluate("() => window.__ready") == 7
    finally:
        page.close()
