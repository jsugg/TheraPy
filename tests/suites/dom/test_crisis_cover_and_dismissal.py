import json
from typing import cast

import httpx
import pytest
from playwright.sync_api import BrowserContext, Route, expect

from tests.suites.dom.harness import AppHarness, wait_for_client
from tests.suites.dom.test_accounts_lock import (
    _VISIBILITY,  # pyright: ignore[reportPrivateUsage]
    FakeServer,
    _until,  # pyright: ignore[reportPrivateUsage]
)
from tests.suites.dom.test_crisis_account_and_escape import (
    CRISIS,
    FRAMES,
    SHEET,
    assert_crisis_keyboard,
)
from tests.suites.dom.test_crisis_account_and_escape import (
    account_client as account_client,
)
from tests.suites.dom.test_crisis_account_and_escape import (
    rollout_origin as rollout_origin,
)
from tests.suites.dom.test_crisis_geo_display import dom_browser as dom_browser
from tests.suites.dom.test_crisis_prompt_recovery import (
    _forward,  # pyright: ignore[reportPrivateUsage]
    _fulfill,  # pyright: ignore[reportPrivateUsage]
    open_crisis_from_menu,
)
from tests.suites.integration.test_offer_api import FakeVoiceGateway
from tests.suites.integration.test_offer_api import gateway_client as gateway_client
from tests.utils.type_contracts import HttpTestClient


@pytest.mark.parametrize("dismissal", ["escape", "backdrop"])
@pytest.mark.parametrize("choice", ["accept", "decline"])
def test_timezone_offer_remains_unresolved_after_dismissal(
    app: AppHarness, gateway_client: tuple[HttpTestClient, FakeVoiceGateway], dismissal: str, choice: str,
) -> None:
    client, _ = gateway_client
    response = client.post("/api/timezone", json={"action": "accept", "timezone": "UTC"})
    assert response.status_code == 200
    page = app.page
    page.add_init_script("""(() => {
        const resolvedOptions = Intl.DateTimeFormat.prototype.resolvedOptions;
        Intl.DateTimeFormat.prototype.resolvedOptions = function () {
            return {...resolvedOptions.call(this), timeZone: 'Europe/Lisbon'};
        };
    })();""")
    held: list[tuple[Route, httpx.Response]] = []
    decisions: list[str] = []

    def forward(route: Route) -> None:
        response = _forward(route, client)
        action = cast(dict[str, str], json.loads(route.request.post_data or "{}"))["action"]
        if action == "detect" and not held:
            assert response.json()["suggested"] == "Europe/Lisbon"
            held.append((route, response))
            return
        if action != "detect":
            decisions.append(action)
        _fulfill(route, response)

    page.route("**/api/timezone", forward)
    with page.expect_request("**/api/timezone"):
        page.reload()
    wait_for_client(page)
    page.evaluate("I18n.setLocale('en')")
    open_crisis_from_menu(page)
    with page.expect_response("**/api/timezone"):
        _fulfill(*held[0])
    page.keyboard.press("Escape")
    expect(page.locator(CRISIS)).to_be_hidden()
    accept = page.locator(f'{SHEET} [data-id="accept"]')
    expect(accept).to_be_focused()
    if dismissal == "escape":
        page.keyboard.press("Escape")
    else:
        page.locator(".scrim.show").click(position={"x": 30, "y": 60})
    expect(page.locator(SHEET)).to_have_count(0)
    page.evaluate(FRAMES)
    detect = {"action": "detect", "timezone": "Europe/Lisbon"}
    after_dismissal = client.post("/api/timezone", json=detect)
    assert after_dismissal.status_code == 200
    suggested = after_dismissal.json()["suggested"]
    assert decisions == [], (
        f"{dismissal} resolved the timezone suggestion without a choice: {decisions}, suggestion={suggested}"
    )
    assert suggested == "Europe/Lisbon"

    with page.expect_response("**/api/timezone"):
        page.reload()
    wait_for_client(page)
    expect(accept).to_be_focused()
    button = accept if choice == "accept" else page.locator(SHEET).get_by_role("button", name="Keep UTC")
    with page.expect_response("**/api/timezone"):
        button.click()
    assert decisions == [choice]
    resolved = client.post("/api/timezone", json=detect)
    assert resolved.status_code == 200
    assert resolved.json()["suggested"] is None
    assert resolved.json()["timezone"] == ("Europe/Lisbon" if choice == "accept" else "UTC")


@pytest.mark.parametrize("pending", ["startup", "retry", "returning"])
def test_pending_account_cover_keeps_crisis_reachable_offline(
    account_client: tuple[BrowserContext, str, FakeServer], pending: str,
) -> None:
    context, url, server = account_client
    server.pin_set = True
    server.locked = pending != "returning"
    page = context.new_page()
    page.add_init_script(_VISIBILITY)
    page.route("**/ui/crisis-resources.js", lambda route: route.abort())
    page.route("**/ui/sheet.js", lambda route: route.abort())
    held: list[Route] = []
    checks = 0

    def auth(route: Route) -> None:
        nonlocal checks
        checks += 1
        if pending == "retry" and checks == 1:
            route.fulfill(status=503, json={})
        elif pending == "returning":
            route.fulfill(json=server.me())
        else:
            held.append(route)

    def presence(route: Route) -> None:
        if cast(dict[str, bool], route.request.post_data_json)["visible"]:
            held.append(route)
        else:
            route.fulfill(json=server.me())

    page.route("**/api/auth/me", auth)
    if pending == "returning":
        page.route("**/api/auth/presence", presence)
    with page.expect_request("**/api/auth/me"):
        page.goto(url)
    wait_for_client(page)
    if pending == "retry":
        retry = page.locator("#therapy-retry")
        expect(retry).to_be_visible()
        with page.expect_request("**/api/auth/me"):
            retry.click()
    elif pending == "returning":
        expect(page.locator("#more")).to_be_visible()
        with page.expect_response("**/api/auth/presence"):
            page.evaluate("__setHidden(true)")
        with page.expect_request("**/api/auth/presence"):
            page.evaluate("__setHidden(false)")

    _until(page, lambda: bool(held))
    assert len(held) == 1
    assert page.evaluate("[typeof window.Sheet, typeof window.CrisisResources]") == ["undefined", "undefined"]
    expect(page.locator("#more")).to_be_hidden()
    context.set_offline(True)
    page.wait_for_function("!navigator.onLine")
    opener = page.get_by_role("button", name="Crisis resources")
    assert opener.is_visible(), f"{pending} account check removed Crisis access while the app was covered"
    opener.focus()
    page.keyboard.press("Enter")
    assert_crisis_keyboard(page)
    expect(opener).to_be_focused()
    page.keyboard.press("Enter")
    expect(page.locator(CRISIS)).to_be_visible()

    server.locked = True
    context.set_offline(False)
    with page.expect_response(held[0].request.url):
        held[0].fulfill(json=server.me())
    expect(page.locator("#therapy-lock")).to_be_attached()
    assert_crisis_keyboard(page)
    expect(page.locator("#therapy-lock-crisis")).to_be_focused()
    expect(page.locator("#more")).to_be_hidden()
