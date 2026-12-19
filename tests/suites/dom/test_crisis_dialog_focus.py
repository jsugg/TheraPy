from urllib.parse import urlsplit

import pytest
from playwright.sync_api import Page, Route, expect

from tests.suites.dom.harness import AppHarness, wait_for_client
from tests.suites.dom.test_crisis_geo_display import (
    _country_contacts,  # pyright: ignore[reportPrivateUsage]
)
from tests.suites.dom.test_crisis_geo_display import dom_browser as dom_browser
from tests.suites.dom.test_crisis_prompt_recovery import (
    expect_inline_crisis_guidance,
    open_crisis_from_menu,
)


def _prepare_crisis(page: Page, inline: bool) -> None:
    if inline:
        page.route("**/ui/crisis-resources.js", lambda route: route.abort())
        page.reload()
        wait_for_client(page)
    else:
        page.route("**/api/crisis-resources", lambda route: route.fulfill(json=_country_contacts("BR")))
        page.wait_for_function("typeof window.CrisisResources?.open === 'function'")
    page.evaluate("I18n.setLocale('en')")


@pytest.mark.parametrize("inline", [False, True], ids=["helper", "inline"])
def test_research_preview_over_crisis_keeps_keyboard_focus(app: AppHarness, inline: bool) -> None:
    page = app.page
    page.emulate_media(reduced_motion="reduce")
    _prepare_crisis(page, inline)
    app.api["/api/graph"] = {"nodes": [], "edges": []}
    app.api["/api/research"] = {"documents": [{
        "id": "doc", "title": "Review research", "format": "text", "status": "indexed",
    }]}
    app.hang("/api/research/doc")
    page.locator("#more").click()
    page.locator('.sheet.show button[data-id="memory"]').click()
    page.locator("#memory-tab-data").click()
    with page.expect_request("**/api/research/doc", timeout=5000):
        page.locator("#research-documents button").first.click(timeout=5000)
    page.locator("#model-close").click()
    open_crisis_from_menu(page)
    lower = page.locator("#crisis-resources")
    lower_close = lower.locator(".dialog-close")
    expect(lower_close).to_be_focused()

    app.answer_held("/api/research/doc", {"document": {
        "id": "doc", "source_title": "Review research", "source_ref": "ref", "filename": "review.txt",
        "blocks": [{"anchor": "p1", "text": "Original text"}],
    }})
    upper = page.get_by_role("dialog", name="Review research")
    upper_close = upper.locator(".dialog-close")
    expect(upper_close).to_be_focused()
    page.keyboard.press("Tab")
    correct = upper.get_by_role("button", name="Correct", exact=True)
    assert correct.evaluate("el => el === document.activeElement"), "Crisis intercepted Tab in the top modal"
    page.keyboard.press("Shift+Tab")
    expect(upper_close).to_be_focused()
    page.keyboard.press("Escape")
    expect(upper).to_be_hidden()
    expect(lower_close).to_be_focused()
    page.keyboard.press("Escape")
    expect(lower).to_be_hidden()
    expect(page.locator("#more")).to_be_focused()


@pytest.mark.parametrize("inline", [False, True], ids=["helper", "inline"])
def test_crisis_repairs_focus_after_css_visibility_change(app: AppHarness, inline: bool) -> None:
    page = app.page
    _prepare_crisis(page, inline)
    open_crisis_from_menu(page)
    dialog = page.locator("#crisis-resources")
    target = dialog.locator('#crisis-fallback a' if inline else '[href="tel:188"]')
    expect(target).to_be_visible()
    target.focus()
    expect(target).to_be_focused()
    assert target.evaluate("""async link => {
        link.style.visibility = 'hidden';
        await new Promise(resolve => requestAnimationFrame(() => requestAnimationFrame(resolve)));
        return link.getClientRects().length > 0;
    }"""), "test control must retain layout rectangles"
    assert dialog.evaluate("el => el === document.activeElement"), "CSS-hidden control lost dialog focus"

    page.keyboard.press("Shift+Tab")
    close = dialog.locator(".dialog-close")
    back = dialog.locator("[data-more-back]")
    expect(close if inline else dialog.locator("#crisis-country")).to_be_focused()
    page.keyboard.press("Tab")
    expect(back).to_be_focused()
    page.keyboard.press("Tab")
    expect(close).to_be_focused()
    page.keyboard.press("Escape")
    expect(page.locator("#more")).to_be_focused()


@pytest.mark.parametrize("helper_missing", [False, True], ids=["sheet-missing", "both-missing"])
def test_sheet_script_failure_preserves_startup_and_inline_crisis(app: AppHarness, helper_missing: bool) -> None:
    page = app.page.context.new_page()
    errors: list[str] = []
    requests: set[str] = set()
    blocked: list[str] = []

    def abort(route: Route) -> None:
        blocked.append(urlsplit(route.request.url).path)
        route.abort()

    page.on("pageerror", lambda error: errors.append(str(error)))
    page.on("request", lambda request: requests.add(urlsplit(request.url).path))
    page.route("**/ui/sheet.js", abort)
    page.route("**/api/timezone", lambda route: route.fulfill(json={"timezone": "UTC", "suggested": "Europe/Lisbon"}))
    if helper_missing:
        page.route("**/ui/crisis-resources.js", abort)
    page.goto(app.page.url, wait_until="load")
    assert "/ui/sheet.js" in blocked
    assert page.evaluate("typeof window.CrisisResources") == ("undefined" if helper_missing else "object")
    assert not errors, f"Missing sheet script stopped startup: {errors}"
    page.evaluate("I18n.setLocale('en')")
    startup = {"/api/timezone", "/api/resumable", "/api/ice-config"}
    assert startup <= requests, f"Missing startup requests: {sorted(startup - requests)}"

    speaker = page.locator("#speaker")
    pressed = speaker.get_attribute("aria-pressed")
    assert pressed in {"false", "true"}
    speaker.click()
    expect(speaker).to_have_attribute("aria-pressed", "false" if pressed == "true" else "true")

    page.locator("#more").click()
    expect_inline_crisis_guidance(page)
    expect(page.locator("#crisis-country")).to_be_hidden()
    assert "/api/crisis-resources" not in requests
    page.keyboard.press("Escape")
    expect(page.locator("#crisis-resources")).to_be_hidden()
    expect(page.locator("#more")).to_be_focused()
    assert not errors
