import json
from collections.abc import Iterator
from os import getenv
from typing import cast
from urllib.parse import urlsplit

import pytest
from playwright.sync_api import Browser, BrowserContext, Page, Route, expect

from tests.suites.dom.harness import AppHarness, wait_for_client
from tests.suites.dom.test_accounts_lock import FakeServer
from tests.suites.dom.test_crisis_geo_display import dom_browser as dom_browser
from tests.suites.dom.test_crisis_prompt_recovery import (
    expect_inline_crisis_guidance,
    open_crisis_from_menu,
)
from tests.suites.dom.test_crisis_shell_rollout import STATIC, Origin
from tests.suites.dom.test_crisis_shell_rollout import rollout_origin as rollout_origin

CRISIS = "#crisis-resources"
CLOSE = f"{CRISIS} .dialog-close"
SHEET = ".sheet.show"
FRAMES = "() => new Promise(resolve => requestAnimationFrame(() => requestAnimationFrame(resolve)))"


@pytest.fixture
def account_client(dom_browser: Browser, rollout_origin: Origin) -> Iterator[tuple[BrowserContext, str, FakeServer]]:
    origin = rollout_origin
    origin.root = STATIC
    url = origin.url.replace("127.0.0.1", "localhost")
    html = (STATIC / "index.html").read_text().replace(
        "<script src=", '<script src="/ui/account-gate.js"></script><script src=', 1,
    )
    if getenv("THERAPY_DOM_CAPTURE_V61"):
        for name in ("i18n", "turn"):
            html = html.replace(f"/capture-v62/{name}.js", f"/ui/{name}.js")
        html = html.replace(
            '<script src="/ui/cues.js">', '<script src="/ui/voice-dock.js"></script><script src="/ui/cues.js">',
        ).replace(
            '<script type="module" src="/capture-v62/bootstrap.js"></script>',
            '<script src="/mic-capture-clock.js"></script><script src="/app.js"></script>',
        )
    server = FakeServer()
    with dom_browser.new_context(service_workers="block") as context:
        for target in (url, f"{url}?launch=installed"):
            context.route(target, lambda route: route.fulfill(body=html, content_type="text/html"))

        def auth(route: Route) -> None:
            request = route.request
            body = cast(dict[str, object] | None, json.loads(request.post_data or "null"))
            status, answer = server._answer(request.method, urlsplit(request.url).path, body)  # pyright: ignore[reportPrivateUsage]
            route.fulfill(status=status, json=answer)

        context.route("**/api/auth/**", auth)
        context.route("**/api/crisis-resources", lambda route: route.fulfill(json={
            "country": None, "location": None, "countries": [], "contacts": [],
            "resources": "your local emergency number", "directory": "https://findahelpline.com/",
        }))
        yield context, url, server


def assert_crisis_keyboard(page: Page) -> None:
    dialog = page.locator(CRISIS)
    assert dialog.evaluate("el => el.matches(':modal') && !el.inert"), "Account gate made Crisis inert"
    expect_inline_crisis_guidance(page)
    close = page.locator(CLOSE)
    expect(close).to_be_focused()
    page.keyboard.press("Tab")
    expect(dialog.locator("#crisis-fallback a")).to_be_focused()
    page.keyboard.press("Shift+Tab")
    expect(close).to_be_focused()
    page.keyboard.press("Escape")
    expect(dialog).to_be_hidden()


def test_delete_verification_waits_until_crisis_closes(
    account_client: tuple[BrowserContext, str, FakeServer],
) -> None:
    context, url, server = account_client
    server.pin_set = True
    server.recently_unlocked = False
    page = context.new_page()
    page.goto(url)
    wait_for_client(page)
    page.wait_for_function("TherapyAccountGate.settled")
    page.locator("#more").click()
    page.locator(f'{SHEET} [data-id="memory"]').click()
    page.locator("#memory-tab-data").click()
    held: list[Route] = []
    page.route("**/api/auth/me", lambda route: held.append(route))
    with page.expect_request("**/api/auth/me"):
        page.locator("#data-delete").click()
    page.locator("#model-close").click()
    open_crisis_from_menu(page)
    with page.expect_response("**/api/auth/me"):
        held[0].fulfill(json=server.me())
    page.evaluate(FRAMES)
    confirm = page.locator("#therapy-confirm")
    assert confirm.count() == 0, "Delete verification appeared underneath Crisis"
    assert_crisis_keyboard(page)
    expect(confirm).to_be_visible()
    page.locator("#therapy-confirm-cancel").click()
    expect(confirm).to_be_hidden()
    assert not page.evaluate("Sheet.isOpen()")


def test_startup_lock_offer_waits_until_crisis_closes(
    account_client: tuple[BrowserContext, str, FakeServer],
) -> None:
    context, url, _ = account_client
    page = context.new_page()
    page.add_init_script("""(() => {
        if (!window.PublicKeyCredential) window.PublicKeyCredential = {};
        Object.defineProperty(window.PublicKeyCredential, 'isUserVerifyingPlatformAuthenticatorAvailable', {
            configurable: true, value: () => new Promise(resolve => {
                window.releaseAccountOffer = () => resolve(false);
            }),
        });
    })();""")
    page.goto(url)
    wait_for_client(page)
    page.wait_for_function("typeof window.releaseAccountOffer === 'function'", timeout=5000)
    open_crisis_from_menu(page)
    page.evaluate("releaseAccountOffer()")
    page.wait_for_function("TherapyAccountGate.settled")
    offer = page.locator("#therapy-lock-offer")
    assert offer.count() == 0, "Startup lock offer appeared underneath Crisis"
    assert_crisis_keyboard(page)
    expect(offer).to_be_visible()
    page.locator("#therapy-lock-offer-later").click()
    expect(offer).to_be_hidden()


def test_second_tab_lock_keeps_open_crisis_usable(
    account_client: tuple[BrowserContext, str, FakeServer],
) -> None:
    context, url, server = account_client
    server.pin_set = True
    first, second = context.new_page(), context.new_page()
    first.goto(url)
    wait_for_client(first)
    first.wait_for_function("TherapyAccountGate.settled")
    first.route("**/api/graph*", lambda route: route.fulfill(json={"nodes": [], "edges": []}))
    first.route("**/api/research", lambda route: route.fulfill(json={"documents": [{
        "id": "doc", "title": "Private research", "format": "text", "status": "indexed",
    }]}))
    previews: list[Route] = []
    first.route("**/api/research/doc", lambda route: previews.append(route))
    first.locator("#more").click()
    first.locator(f'{SHEET} [data-id="memory"]').click()
    first.locator("#memory-tab-data").click()
    with first.expect_request("**/api/research/doc"):
        first.locator("#research-documents button").first.click()
    first.locator("#model-close").click()

    held: list[Route] = []
    first.wait_for_function("typeof CrisisResources?.reportTimezone === 'function'")
    first.route("**/api/timezone", lambda route: held.append(route))
    with first.expect_request("**/api/timezone"):
        first.evaluate("() => { void reportTimezone('detect', 'America/Manaus'); }")
    open_crisis_from_menu(first)
    expect(first.locator(CLOSE)).to_be_focused()
    with second.expect_response("**/api/auth/lock"):
        second.goto(f"{url}?launch=installed")
    expect(second.locator("#therapy-lock")).to_be_visible()
    assert server.locks == 1
    expect(first.locator("#therapy-lock")).to_be_attached()
    with first.expect_response("**/api/timezone"):
        held[0].fulfill(json={
            "timezone": "America/Manaus", "suggested": None,
            "crisis": {
                "country": "BR", "location": "BR", "countries": ["BR"],
                "contacts": [{"label": "CVV", "value": "188"}],
            },
        })
    first.evaluate(FRAMES)
    assert first.locator(CRISIS).evaluate("el => el.matches(':modal') && !el.inert"), "Account gate made Crisis inert"
    assert first.locator(f"{CRISIS} a[href^='tel:']").count() == 0, "A pending helper read replaced locked guidance"
    with first.expect_response("**/api/research/doc"):
        previews[0].fulfill(json={"document": {
            "id": "doc", "source_title": "Private research", "source_ref": "ref",
            "filename": "private.txt", "blocks": [{"anchor": "p1", "text": "Private text"}],
        }})
    first.evaluate(FRAMES)
    assert not first.locator("#model-detail").evaluate("el => el.open"), "Locked app opened a late research preview"
    expect(first.locator("#crisis-country")).to_be_hidden()
    for selector in ("#more", "#chat", "#sessions-panel", "#model-detail", ".sheet"):
        assert not first.locator(selector).is_visible(), f"Locked app exposed {selector}"
    first.locator("#more").evaluate("el => el.focus()")
    assert_crisis_keyboard(first)
    expect(first.locator("#therapy-lock-crisis")).to_be_focused()
    expect(first.locator("#more")).to_be_hidden()


def test_startup_locked_screen_can_open_crisis_without_helper(
    account_client: tuple[BrowserContext, str, FakeServer],
) -> None:
    context, url, server = account_client
    server.pin_set = server.locked = True
    page = context.new_page()
    page.route("**/ui/crisis-resources.js", lambda route: route.abort())
    page.route("**/ui/sheet.js", lambda route: route.abort())
    page.goto(url)
    wait_for_client(page)
    page.wait_for_function("TherapyAccountGate.settled")
    assert page.evaluate("[typeof window.Sheet, typeof window.CrisisResources]") == ["undefined", "undefined"]
    context.set_offline(True)
    page.wait_for_function("!navigator.onLine")
    opener = page.locator("#therapy-lock").get_by_role("button", name="Crisis resources")
    assert opener.count() == 1, "Required startup lock offered no Crisis control"
    opener.focus()
    page.keyboard.press("Enter")
    assert_crisis_keyboard(page)
    expect(opener).to_be_focused()
    expect(page.locator("#more")).to_be_hidden()


@pytest.mark.parametrize("order", ["tray-first", "timezone-first"])
@pytest.mark.parametrize("pointer", ["fine", "coarse"])
def test_escape_resolves_only_the_focused_tray_or_timezone_prompt(
    app: AppHarness, order: str, pointer: str,
) -> None:
    page = app.page
    page.set_viewport_size({"width": 414, "height": 740})
    page.add_init_script("""
      const media = window.matchMedia.bind(window);
      window.matchMedia = query => query === "(pointer: fine)" ? media(POINTER) : media(query);
    """.replace("POINTER", '"all"' if pointer == "fine" else '"not all"'))
    app.api["/api/sessions"] = {"sessions": []}
    held: list[Route] = []
    decisions: list[str] = []

    def timezone(route: Route) -> None:
        action = cast(dict[str, str], json.loads(route.request.post_data or "{}"))["action"]
        if not held and action == "detect":
            held.append(route)
            return
        if action != "detect":
            decisions.append(action)
        route.fulfill(json={"timezone": "UTC", "suggested": None})

    page.route("**/api/timezone", timezone)
    with page.expect_request("**/api/timezone"):
        page.reload()
    wait_for_client(page)
    page.evaluate("I18n.setLocale('en')")
    search = page.locator("#session-search")

    def open_search() -> None:
        if pointer == "coarse" and order == "tray-first":
            page.locator("#history").click()
            expect(page.locator("#sessions-panel")).to_be_focused()
        page.keyboard.press("Control+k")
        expect(search).to_be_focused()

    sheet = page.locator(SHEET)
    accept = sheet.locator('[data-id="accept"]')
    if order == "tray-first":
        open_search()
    else:
        open_crisis_from_menu(page)
    with page.expect_response("**/api/timezone"):
        held[0].fulfill(json={"timezone": "UTC", "suggested": "Europe/Lisbon"})
    if order == "timezone-first":
        page.keyboard.press("Escape")
        expect(page.locator(CRISIS)).to_be_hidden()
    expect(accept).to_be_focused()

    if order == "tray-first":
        page.keyboard.press("Escape")
        expect(sheet).to_be_hidden()
        assert page.evaluate("Sessions.isOpen()"), "Prompt Escape also closed Conversations"
        assert decisions == []
        expect(search).to_be_focused()
        return

    open_search()
    page.keyboard.type("draft")
    expect(search).to_have_value("draft")
    page.keyboard.press("Escape")
    page.evaluate(FRAMES)
    assert not decisions, f"Escape in Conversations search resolved the timezone prompt: {decisions}"
    expect(search).to_have_value("")
    assert page.evaluate("Sessions.isOpen()")
    expect(sheet).to_be_visible()
    page.keyboard.press("Escape")
    expect(page.locator("#sessions-panel")).to_be_hidden()
    expect(accept).to_be_focused()
    with page.expect_response("**/api/timezone"):
        page.keyboard.press("Enter")
    expect(sheet).to_be_hidden()
    page.wait_for_function("!Sheet.isOpen()")
    assert decisions == ["accept"]


def test_confirmation_escape_keeps_tray_open_and_restores_delete_focus(app: AppHarness) -> None:
    page = app.page
    page.set_viewport_size({"width": 414, "height": 740})
    page.emulate_media(reduced_motion="reduce")
    app.api["/api/sessions"] = {"sessions": [{
        "id": "s1", "title": "Review conversation", "turn_count": 3,
        "started_at": "2026-07-19T10:00:00+00:00", "ended_at": "2026-07-19T10:30:00+00:00",
        "preview": "Review conversation preview", "pinned": False,
    }]}
    page.locator("#history").click()
    card = page.locator("[data-session-id='s1'] .session-card")
    expect(card).to_be_visible()
    card.evaluate("""el => {
        const init = {pointerId: 1, isPrimary: true, bubbles: true, clientY: 50};
        for (const [type, x] of [["pointerdown", 160], ["pointermove", 40], ["pointerup", 40]]) {
            el.dispatchEvent(new PointerEvent(type, {
                ...init, clientX: x, button: 0, buttons: type === "pointerup" ? 0 : 1,
            }));
        }
    }""")
    delete = page.locator("[data-session-id='s1'] .delete")
    delete.focus()
    page.keyboard.press("Enter")
    sheet = page.locator(SHEET)
    expect(sheet.locator(".opt").first).to_be_focused()
    page.keyboard.press("Escape")
    expect(sheet).to_be_hidden()
    assert page.evaluate("Sessions.isOpen()"), "Confirmation Escape also closed its Conversations tray"
    expect(delete).to_be_focused()


def test_timezone_prompt_waits_for_crisis_and_account_lock_to_close(
    account_client: tuple[BrowserContext, str, FakeServer],
) -> None:
    context, url, server = account_client
    server.pin_set = server.locked = True
    server.pin_answers.append((200, {"unlocked": True}))
    page = context.new_page()
    held: list[Route] = []
    decisions: list[str] = []

    def timezone(route: Route) -> None:
        action = cast(dict[str, str], json.loads(route.request.post_data or "{}"))["action"]
        if action == "detect" and not held:
            held.append(route)
            return
        if action != "detect":
            decisions.append(action)
        route.fulfill(json={"timezone": "Europe/Lisbon", "suggested": None})

    page.route("**/api/timezone", timezone)
    with page.expect_request("**/api/timezone"):
        page.goto(url)
    wait_for_client(page)
    page.wait_for_function("TherapyAccountGate.settled && typeof Sheet.open === 'function'")
    page.locator("#therapy-lock-crisis").click()
    expect(page.locator("#crisis-resources")).to_be_visible()
    with page.expect_response("**/api/timezone"):
        held[0].fulfill(json={"timezone": "UTC", "suggested": "Europe/Lisbon"})
    page.keyboard.press("Escape")
    expect(page.locator("#crisis-resources")).to_be_hidden()
    expect(page.locator(".sheet.show")).to_have_count(0)
    pin = page.locator("#therapy-lock-pin input")
    pin.fill("2468")
    with page.expect_response("**/api/auth/unlock/pin"):
        pin.press("Enter")
    expect(page.locator("#therapy-lock")).to_have_count(0)
    assert decisions == []
    accept = page.locator('.sheet.show [data-id="accept"]')
    expect(accept, "The queued timezone offer must reappear after a successful unlock").to_be_focused(
        timeout=2500,
    )
    with page.expect_response("**/api/timezone"):
        accept.press("Enter")
    assert decisions == ["accept"]
