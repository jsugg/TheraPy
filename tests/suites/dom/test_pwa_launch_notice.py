"""Launch an installed app across two real service-worker releases."""

import pytest
from playwright.sync_api import Browser, BrowserContext, expect

from tests.suites.dom.harness import wait_for_client
from tests.suites.dom.test_holiday_portraits import dom_browser as dom_browser
from tests.suites.dom.test_one_unlock_per_launch import (
    UPDATE,
    Origin,
    _open,  # pyright: ignore[reportPrivateUsage]
    _unlock,  # pyright: ignore[reportPrivateUsage]
    wait_for_installed_update,
)
from tests.suites.dom.test_one_unlock_per_launch import origin as origin
from tests.suites.dom.test_one_unlock_per_launch import phone as phone

pytestmark = pytest.mark.dom

UPDATED = '.toast.show[data-notice="app-updated"]'


def test_launch_announces_a_new_release_once(phone: BrowserContext, origin: Origin) -> None:
    page = _open(phone, origin)
    _unlock(page)
    page.wait_for_load_state("networkidle")
    expect(page.locator(UPDATED)).to_have_count(0)
    expect(page.locator(UPDATE)).to_have_count(0)
    page.close()

    # Let the old shell open before the browser can finish installing its successor.
    origin.worker_ready.clear()
    origin.current = 1
    page = _open(phone, origin)
    wait_for_client(page)
    expect(page.locator('meta[name="therapy-shell-version"]')).to_have_attribute(
        "content", origin.releases[0].cache_name,
    )
    origin.worker_ready.set()
    wait_for_installed_update(page)
    _unlock(page)
    expect(page.locator(UPDATE + " .msg")).to_be_visible()
    expect(page.locator(UPDATE + " .msg")).to_have_text("Update ready")
    expect(page.locator(UPDATE + " .undo")).to_be_visible()
    page.locator("#more").click()
    expect(page.locator('.sheet [data-id="update"]')).to_be_visible()

    # Closing the last client lets the browser activate without a Refresh tap.
    origin.worker_activated.clear()
    page.close()
    assert origin.worker_activated.wait(20), "the waiting worker did not activate after the last window closed"
    page = _open(phone, origin)
    expect(page.locator('meta[name="therapy-shell-version"]')).to_have_attribute("content", origin.shell.cache_name)
    expect(page.locator(UPDATED)).to_have_count(0)
    _unlock(page)
    expect(page.locator(UPDATED + " .msg")).to_be_visible()
    expect(page.locator(UPDATED + " .msg")).to_have_text("TheraPy has been updated.")
    assert not page.evaluate(
        "async shell => Boolean(await caches.match('/.therapy-updated', {cacheName: shell}))",
        origin.shell.cache_name,
    ), "The next launch would announce this release again"
    expect(page.locator(UPDATE)).to_have_count(0)
    page.close()

    page = _open(phone, origin)
    _unlock(page)
    page.wait_for_load_state("networkidle")
    expect(page.locator(UPDATED)).to_have_count(0)
    expect(page.locator(UPDATE)).to_have_count(0)


def test_first_open_offers_the_next_release(dom_browser: Browser, origin: Origin) -> None:
    with dom_browser.new_context() as context:
        page = _open(context, origin)
        page.wait_for_function("navigator.serviceWorker.controller !== null", timeout=30000)
        _unlock(page)
        expect(page.locator(UPDATED)).to_have_count(0)
        expect(page.locator(UPDATE)).to_have_count(0)

        origin.current = 1
        page.evaluate("async () => { await (await navigator.serviceWorker.ready).update() }")
        wait_for_installed_update(page)
        expect(page.locator(UPDATE + " .msg")).to_have_text("Update ready")
        expect(page.locator(UPDATE + " .undo")).to_be_visible()
        page.locator("#more").click()
        expect(page.locator('.sheet [data-id="update"]')).to_be_visible()
        assert len(origin.documents) == 1
