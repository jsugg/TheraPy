from os import getenv

import pytest
from playwright.sync_api import BrowserContext, Page, Route, expect

from tests.suites.dom.harness import wait_for_client
from tests.suites.dom.test_accounts_lock import (
    FakeServer,
    _until,  # pyright: ignore[reportPrivateUsage]
)
from tests.suites.dom.test_crisis_account_and_escape import CLOSE, CRISIS, FRAMES
from tests.suites.dom.test_crisis_account_and_escape import (
    account_client as account_client,
)
from tests.suites.dom.test_crisis_account_and_escape import (
    rollout_origin as rollout_origin,
)
from tests.suites.dom.test_crisis_geo_display import dom_browser as dom_browser
from tests.suites.dom.test_crisis_prompt_recovery import expect_inline_crisis_guidance

OPENER = "#therapy-lock-crisis"
DIRECTORY = f"{CRISIS} #crisis-fallback a"


def open_from_cover(page: Page) -> None:
    expect(page.locator(OPENER)).to_be_focused()
    page.keyboard.press("Enter")
    expect_inline_crisis_guidance(page)
    expect(page.locator(CLOSE)).to_be_focused()


def focus_description(page: Page) -> str:
    return str(page.evaluate("document.activeElement.outerHTML.split('>')[0] + '>'"))


@pytest.mark.parametrize("missing_sheet", [False, True], ids=["sheet-loaded", "sheet-blocked"])
@pytest.mark.parametrize("direction", ["backward", "forward"])
def test_crisis_wraps_when_the_app_script_is_still_downloading(
    account_client: tuple[BrowserContext, str, FakeServer], missing_sheet: bool, direction: str,
) -> None:
    context, url, _ = account_client
    page = context.new_page()
    checks: list[Route] = []
    scripts: list[Route] = []
    page.route("**/api/auth/me", lambda route: checks.append(route))
    page.route("**/ui/crisis-resources.js", lambda route: route.abort())
    if missing_sheet:
        page.route("**/ui/sheet.js", lambda route: route.abort())
    path = "/app.js" if getenv("THERAPY_DOM_CAPTURE_V61") else "/capture-v62/app.js"
    page.route(f"**{path}", lambda route: scripts.append(route))
    page.goto(url, wait_until="commit")
    _until(page, lambda: bool(checks and scripts))
    assert page.evaluate("typeof window.openCrisisResources === 'undefined'")
    assert page.evaluate("typeof window.Sheet") == ("undefined" if missing_sheet else "object")
    open_from_cover(page)

    close = page.locator(CLOSE)
    directory = page.locator(DIRECTORY)
    if direction == "forward":
        page.keyboard.press("Tab")
        expect(directory).to_be_focused()
        key, wrapped = "Tab", close
    else:
        key, wrapped = "Shift+Tab", directory
    page.keyboard.press(key)
    early_focus = focus_description(page)
    assert wrapped.evaluate("el => el === document.activeElement"), (
        f"{key} left the Crisis focus loop before the app loaded: {early_focus}"
    )

    with page.expect_response(scripts[0].request.url):
        scripts[0].continue_()
    wait_for_client(page)
    directory.focus()
    for next_key, target in (("Tab", close), ("Shift+Tab", directory), ("Shift+Tab", close)):
        page.keyboard.press(next_key)
        expect(target).to_be_focused()
    page.keyboard.press("Escape")
    expect(page.locator(CRISIS)).to_be_hidden()
    expect(page.locator(OPENER)).to_be_focused()


@pytest.mark.parametrize("outcome", ["fail", "lock", "unlock"])
@pytest.mark.parametrize("missing_sheet", [False, True], ids=["sheet-loaded", "sheet-blocked"])
def test_account_answer_keeps_crisis_open_and_preserves_directory_focus(
    account_client: tuple[BrowserContext, str, FakeServer], outcome: str, missing_sheet: bool,
) -> None:
    context, url, server = account_client
    server.pin_set = True
    page = context.new_page()
    checks: list[Route] = []
    page.route("**/api/auth/me", lambda route: checks.append(route))
    page.route("https://findahelpline.com/**", lambda route: route.fulfill(
        content_type="text/html", body="<p>Directory reached</p>",
    ))
    if missing_sheet:
        page.route("**/ui/sheet.js", lambda route: route.abort())
        page.route("**/ui/crisis-resources.js", lambda route: route.abort())
    page.goto(url)
    wait_for_client(page)
    _until(page, lambda: bool(checks))
    open_from_cover(page)
    page.keyboard.press("Tab")
    directory = page.locator(DIRECTORY)
    expect(directory).to_be_focused()
    page.locator(CRISIS).evaluate("""dialog => {
        dialog.openChanges = 0;
        new MutationObserver(records => { dialog.openChanges += records.length; })
            .observe(dialog, { attributes: true, attributeFilter: ["open"] });
    }""")

    server.locked = outcome == "lock"
    with page.expect_response(checks[0].request.url):
        if outcome == "fail":
            checks[0].fulfill(status=503, json={})
        else:
            checks[0].fulfill(json=server.me())
    page.wait_for_function("TherapyAccountGate.settled")
    page.evaluate(FRAMES)
    cover = {"fail": "#therapy-unreachable", "lock": "#therapy-lock"}.get(outcome)
    if cover:
        expect(page.locator(f"{cover}[open]")).to_be_attached()
        expect(page.locator("#more")).to_be_hidden()
    else:
        expect(page.locator("#therapy-checking")).to_have_count(0)
    expect(page.locator(CRISIS)).to_be_visible()
    after = focus_description(page)
    assert directory.evaluate("el => el === document.activeElement"), (
        f"The {outcome} account answer moved focus away from the directory: {after}"
    )
    assert page.locator(CRISIS).evaluate("dialog => dialog.openChanges") == 0, (
        f"The {outcome} account answer closed or reopened Crisis"
    )

    if cover:
        page.keyboard.press("Escape")
        expect(page.locator(CRISIS)).to_be_hidden()
        expect(page.locator(f"{cover} {OPENER}"), "Focus should return to the updated cover").to_be_focused()
        open_from_cover(page)
        page.keyboard.press("Tab")
        expect(directory).to_be_focused()
    page.keyboard.press("Enter")
    expect(page.get_by_text("Directory reached")).to_be_visible()
