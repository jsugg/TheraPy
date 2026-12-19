import pytest
from playwright.sync_api import Browser, Route, expect

from tests.suites.dom.harness import AppHarness, wait_for_client
from tests.suites.dom.test_crisis_dialog_focus import (
    _prepare_crisis,  # pyright: ignore[reportPrivateUsage]
)
from tests.suites.dom.test_crisis_geo_display import dom_browser as dom_browser
from tests.suites.dom.test_crisis_prompt_recovery import (
    expect_inline_crisis_guidance,
    open_crisis_from_menu,
)
from tests.suites.dom.test_crisis_shell_rollout import (
    STATIC,
    Origin,
    _offline_reload,  # pyright: ignore[reportPrivateUsage]
)
from tests.suites.dom.test_crisis_shell_rollout import rollout_origin as rollout_origin

DIALOG = "#crisis-resources"
CLOSE = f"{DIALOG} .dialog-close"
DIRECTORY = "#crisis-fallback a"
CONTACT = f'{DIALOG} [href="tel:188"]'
SHEET = ".sheet.show"
FRAMES = "() => new Promise(resolve => requestAnimationFrame(() => requestAnimationFrame(resolve)))"


@pytest.mark.parametrize("inline", [False, True], ids=["helper", "inline"])
def test_timezone_suggestion_waits_for_crisis_to_close(app: AppHarness, inline: bool) -> None:
    page = app.page
    page.emulate_media(reduced_motion="reduce")
    if inline:
        page.route("**/ui/crisis-resources.js", lambda route: route.abort())
    else:
        page.route("**/api/crisis-resources", lambda route: route.abort())
    held: list[Route] = []
    page.route("**/api/timezone", lambda route: held.append(route))
    with page.expect_request("**/api/timezone"):
        page.reload()
    wait_for_client(page)
    page.evaluate("I18n.setLocale('en')")
    open_crisis_from_menu(page)
    expect_inline_crisis_guidance(page)
    expect(page.locator(CLOSE)).to_be_focused()

    with page.expect_response("**/api/timezone"):
        for route in held:
            route.fulfill(json={"timezone": "UTC", "suggested": "Europe/Lisbon"})
    page.evaluate(FRAMES)
    assert not page.evaluate("Sheet.isOpen()"), "Timezone sheet opened beneath Crisis"
    page.keyboard.press("Tab")
    expect(page.locator(DIRECTORY)).to_be_focused()
    page.keyboard.press("Shift+Tab")
    expect(page.locator(CLOSE)).to_be_focused()
    page.keyboard.press("Escape")
    expect(page.locator(DIALOG)).to_be_hidden()
    suggestion = page.locator(SHEET)
    expect(suggestion).to_have_accessible_name("Looks like you're in Lisbon now")
    expect(suggestion.locator(".opt:not(.ghost)")).to_be_focused()
    page.unroute("**/api/timezone")
    page.keyboard.press("Escape")
    expect(suggestion).to_be_hidden()
    expect(page.locator("#more")).to_be_focused()


def test_lower_sheet_cannot_consume_crisis_keys(app: AppHarness) -> None:
    page = app.page
    page.emulate_media(reduced_motion="reduce")
    _prepare_crisis(page, False)
    page.locator("#more").click()
    first = page.locator(f"{SHEET} .opt").first
    expect(first).to_be_focused()
    page.evaluate("() => { void CrisisResources.open(); }")
    expect(page.locator(CONTACT)).to_be_visible()
    page.keyboard.press("Tab")
    assert page.locator(CONTACT).evaluate("el => el === document.activeElement"), "Lower sheet intercepted Crisis Tab"
    page.keyboard.press("Escape")
    expect(page.locator(DIALOG)).to_be_hidden()
    expect(first).to_be_focused()
    page.keyboard.press("Escape")
    expect(page.locator("#more")).to_be_focused()


def test_research_correction_is_focusable_above_crisis(app: AppHarness) -> None:
    page = app.page
    page.emulate_media(reduced_motion="reduce")
    _prepare_crisis(page, False)
    app.api["/api/graph"] = {"nodes": [], "edges": []}
    app.api["/api/research"] = {"documents": [{
        "id": "doc", "title": "Review research", "format": "text", "status": "indexed",
    }]}
    app.hang("/api/research/doc")
    page.locator("#more").click()
    page.locator(f'{SHEET} button[data-id="memory"]').click()
    page.locator("#memory-tab-data").click()
    with page.expect_request("**/api/research/doc"):
        page.locator("#research-documents button").first.click()
    page.locator("#model-close").click()
    open_crisis_from_menu(page)
    expect(page.locator(CONTACT)).to_be_visible()
    app.answer_held("/api/research/doc", {"document": {
        "id": "doc", "source_title": "Review research", "source_ref": "ref", "filename": "review.txt",
        "blocks": [{"anchor": "p1", "text": "Original text"}],
    }})
    preview = page.locator("#model-detail")
    expect(preview.locator(".dialog-close")).to_be_focused()
    page.keyboard.press("Tab")
    expect(preview.get_by_role("button", name="Correct", exact=True)).to_be_focused()
    page.keyboard.press("Enter")
    field = page.locator(f"{SHEET} [data-sheet-input]")
    expect(field).to_be_visible()
    assert field.evaluate("el => el === document.activeElement"), "Research correction opened behind Crisis"
    page.keyboard.type(" revised")
    expect(field).to_have_value("Original text revised")
    page.keyboard.press("Tab")
    expect(page.locator(f'{SHEET} [data-id="save"]')).to_be_focused()
    page.keyboard.press("Shift+Tab")
    expect(field).to_be_focused()
    page.keyboard.press("Escape")
    expect(page.locator(SHEET)).to_be_hidden()
    expect(page.locator(CLOSE)).to_be_focused()
    page.keyboard.press("Escape")
    expect(page.locator("#more")).to_be_focused()


@pytest.mark.parametrize("inline", [False, True], ids=["helper", "inline"])
def test_zero_area_crisis_contact_leaves_tab_order(app: AppHarness, inline: bool) -> None:
    page = app.page
    _prepare_crisis(page, inline)
    open_crisis_from_menu(page)
    target = page.locator(DIRECTORY if inline else CONTACT)
    expect(target).to_be_visible()
    target.focus()
    expect(target).to_be_focused()
    geometry = target.evaluate("""async el => {
        el.style.cssText = 'display:block;position:absolute;width:0;height:0;padding:0;border:0;'
            + 'overflow:hidden;font-size:0';
        await new Promise(resolve => requestAnimationFrame(() => requestAnimationFrame(resolve)));
        const {width, height} = el.getBoundingClientRect();
        return [width, height, el.getClientRects().length];
    }""")
    assert geometry == [0, 0, 1]
    dialog = page.locator(DIALOG)
    assert dialog.evaluate("el => el === document.activeElement"), "Zero-area contact kept focus"
    back = dialog.locator("[data-more-back]")
    page.keyboard.press("Tab")
    expect(back).to_be_focused()
    page.keyboard.press("Tab")
    expect(page.locator(CLOSE)).to_be_focused()
    page.keyboard.press("Tab")
    expect(back if inline else page.locator('[href="tel:192"]')).to_be_focused()
    page.keyboard.press("Shift+Tab")
    expect(page.locator(CLOSE)).to_be_focused()


@pytest.mark.parametrize("inline", [False, True], ids=["helper", "inline"])
@pytest.mark.parametrize("key", ["Tab", "Shift+Tab"])
def test_next_crisis_tab_after_outside_style_change(app: AppHarness, inline: bool, key: str) -> None:
    page = app.page
    _prepare_crisis(page, inline)
    open_crisis_from_menu(page)
    selector = DIRECTORY if inline else CONTACT
    target = page.locator(selector)
    target.focus()
    expect(target).to_be_focused()
    page.add_style_tag(content=f"html.probe-hide {selector} {{ visibility: hidden }}")
    page.evaluate("document.documentElement.classList.add('probe-hide')")
    page.evaluate(FRAMES)
    before = page.evaluate("document.activeElement.id || document.activeElement.tagName")
    page.keyboard.press(key)
    after = page.evaluate("""() => {
        const control = document.activeElement;
        return {
            tag: control.tagName, id: control.id, href: control.getAttribute('href'),
            visibleCrisisControl: control.closest('dialog:modal')?.id === 'crisis-resources'
                && control.matches('button, a[href], select')
                && !control.matches(':disabled') && getComputedStyle(control).visibility === 'visible'
                && control.getClientRects().length > 0,
        };
    }""")
    print(f"OUTSIDE_STYLE {inline=} {key=} {before=} {after=}")
    assert after["visibleCrisisControl"], "Next key after outside style change missed visible Crisis controls"


def test_offline_crisis_wraps_without_either_script(dom_browser: Browser, rollout_origin: Origin) -> None:
    origin = rollout_origin
    origin.root = STATIC
    with dom_browser.new_context() as context:
        page = context.new_page()
        page.goto(origin.url)
        wait_for_client(page)
        page.wait_for_function("navigator.serviceWorker.controller !== null")
        assert page.evaluate("""async () => {
            const cache = await caches.open('therapy-shell-v71');
            return await cache.delete('/ui/sheet.js') && await cache.delete('/ui/crisis-resources.js');
        }""")
        _offline_reload(page, origin)
        assert page.evaluate("[typeof window.Sheet, typeof window.CrisisResources]") == ["undefined", "undefined"]
        page.evaluate("I18n.setLocale('en')")
        page.locator("#more").click()
        expect_inline_crisis_guidance(page)
        close = page.locator(CLOSE)
        directory = page.locator(DIRECTORY)
        expect(close).to_be_focused()
        page.keyboard.press("Shift+Tab")
        assert directory.evaluate("el => el === document.activeElement"), "Offline reverse Tab missed the directory"
        page.keyboard.press("Tab")
        expect(close).to_be_focused()
        page.keyboard.press("Tab")
        expect(directory).to_be_focused()
        page.keyboard.press("Tab")
        expect(close).to_be_focused()
        page.keyboard.press("Escape")
        expect(page.locator("#more")).to_be_focused()
