from os import getenv

import pytest
from playwright.sync_api import BrowserContext, Page, Route, expect

from tests.suites.dom.harness import registered_here, wait_for_client
from tests.suites.dom.test_accounts_lock import (
    FakeServer,
    _until,  # pyright: ignore[reportPrivateUsage]
)
from tests.suites.dom.test_crisis_early_and_cover_focus import (
    CLOSE,
    DIRECTORY,
    OPENER,
    open_from_cover,
)
from tests.suites.dom.test_crisis_early_and_cover_focus import (
    account_client as account_client,
)
from tests.suites.dom.test_crisis_early_and_cover_focus import (
    dom_browser as dom_browser,
)
from tests.suites.dom.test_crisis_early_and_cover_focus import (
    rollout_origin as rollout_origin,
)


def slow_start(context: BrowserContext, url: str) -> tuple[Page, Route]:
    page = context.new_page()
    scripts: list[Route] = []
    path = "/ui/i18n.js" if getenv("THERAPY_DOM_CAPTURE_V61") else "/capture-v62/i18n.js"
    page.route(f"**{path}", lambda route: scripts.append(route))
    page.route("**/ui/crisis-resources.js", lambda route: route.abort())
    page.goto(url, wait_until="commit")
    _until(page, lambda: bool(scripts))
    expect(page.locator(OPENER)).to_be_focused()
    assert len(scripts) == 1
    assert page.evaluate("typeof window.I18n") == "undefined"
    assert page.evaluate("typeof window.startConversation") == "undefined"
    return page, scripts[0]


def test_focused_crisis_close_has_a_name_before_translation(
    account_client: tuple[BrowserContext, str, FakeServer],
) -> None:
    context, url, _ = account_client
    context.route("**/api/auth/me", lambda _: None)
    page, script = slow_start(context, url)
    expect(page.locator("#therapy-checking:modal")).to_be_attached()
    open_from_cover(page)

    close = page.locator(CLOSE)
    expect(close).to_have_accessible_name("Close", timeout=1000)

    script.continue_()
    wait_for_client(page)
    page.evaluate("window.I18n.setLocale('es')")
    expect(close).to_be_focused()
    expect(close).to_have_accessible_name("Cerrar")


@pytest.mark.parametrize("cover", ["checking", "unreachable", "lock"])
def test_other_early_crisis_and_account_controls_are_named(
    account_client: tuple[BrowserContext, str, FakeServer], cover: str,
) -> None:
    context, url, server = account_client
    if cover == "checking":
        context.route("**/api/auth/me", lambda _: None)
    server.unreachable = cover == "unreachable"
    server.locked = server.pin_set = cover == "lock"
    server.passkeys = 1 if cover == "lock" else 0
    if cover == "lock":
        registered_here(context)
    if cover != "checking":
        app = "/app.js" if getenv("THERAPY_DOM_CAPTURE_V61") else "/capture-v62/app.js"
        context.route(f"**{app}", lambda route: route.abort())
    page, script = slow_start(context, url)
    if cover != "checking":
        script.abort()
    sheet = page.locator(f"#therapy-{cover}:modal")
    expect(sheet).to_be_attached()

    opener = sheet.locator(OPENER)
    expect(opener).to_be_focused()
    expect(opener).to_have_accessible_name("Crisis resources")
    open_from_cover(page)
    page.keyboard.press("Tab")
    directory = page.locator(DIRECTORY)
    expect(directory).to_be_focused()
    expect(directory).to_have_accessible_name("Find a Helpline")
    page.keyboard.press("Escape")
    expect(opener).to_be_focused()

    if cover == "unreachable":
        expect(sheet.locator("#therapy-retry")).to_have_accessible_name("Try again")
    if cover == "lock":
        expect(sheet.locator("#therapy-lock-passkey")).to_have_accessible_name("Unlock with fingerprint or face")
        expect(sheet.locator("input")).to_have_accessible_name("PIN")
        expect(sheet.locator("button[type=submit]")).to_have_accessible_name("Unlock")
        expect(sheet.locator("a")).to_have_accessible_name("Sign in again")
