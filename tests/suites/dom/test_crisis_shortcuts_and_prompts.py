import json
from typing import Literal, cast

import pytest
from playwright.sync_api import Route, expect

from tests.suites.dom.harness import AppHarness, wait_for_client
from tests.suites.dom.test_crisis_geo_display import dom_browser as dom_browser
from tests.suites.dom.test_crisis_prompt_recovery import open_crisis_from_menu

CRISIS = "#crisis-resources"
SHEET = ".sheet.show"
PREVIEW = "#model-detail"
FRAMES = "() => new Promise(resolve => requestAnimationFrame(() => requestAnimationFrame(resolve)))"
Motion = Literal["no-preference", "reduce"]


@pytest.mark.parametrize("shortcut", ["Control+k", "Meta+k"])
@pytest.mark.parametrize("motion", ["no-preference", "reduce"])
def test_conversations_shortcut_leaves_crisis_on_top(app: AppHarness, shortcut: str, motion: Motion) -> None:
    page = app.page
    page.set_viewport_size({"width": 414, "height": 720})
    page.emulate_media(reduced_motion=motion)
    page.route("**/api/crisis-resources", lambda route: route.abort())
    open_crisis_from_menu(page)
    crisis = page.locator(CRISIS)
    close = crisis.locator(".dialog-close")
    expect(close).to_be_focused()
    page.keyboard.press(shortcut)
    opened = page.evaluate("Sessions.isOpen()")
    page.keyboard.press("Escape")
    page.evaluate(FRAMES)
    closed = not crisis.evaluate("el => el.open")
    assert not opened, f"{shortcut} opened Conversations under Crisis, first Escape closed Crisis={closed}"
    assert closed, "First Escape did not close Crisis"
    expect(page.locator("#more")).to_be_focused()
    page.keyboard.press(shortcut)
    expect(page.locator("#sessions-panel")).to_be_visible()
    page.keyboard.press("Escape")
    expect(page.locator("#sessions-panel")).to_be_hidden()


def test_escape_closes_crisis_before_companion_focus_mode(app: AppHarness) -> None:
    page = app.page
    page.wait_for_function("typeof window.CrisisResources?.open === 'function'")
    page.locator("#avatar-frame").focus()
    page.keyboard.press("Enter")
    overlay = page.locator("#focus-mode")
    expect(overlay).to_be_visible()
    page.evaluate("void CrisisResources.open()")
    expect(page.locator(f"{CRISIS} .dialog-close")).to_be_focused()
    page.keyboard.press("Escape")
    expect(page.locator(CRISIS)).to_be_hidden()
    assert overlay.is_visible(), "Crisis Escape also closed the lower companion focus mode"
    expect(page.locator("#focus-exit")).to_be_focused()
    page.keyboard.press("Escape")
    expect(overlay).to_be_hidden()


@pytest.mark.parametrize("motion", ["no-preference", "reduce"])
@pytest.mark.parametrize("decision", ["accept", "decline"])
def test_research_correction_preserves_explicit_timezone_choice(
    app: AppHarness, motion: Motion, decision: str,
) -> None:
    page = app.page
    page.emulate_media(reduced_motion=motion)
    page.route("**/api/crisis-resources", lambda route: route.abort())
    held: list[Route] = []
    decisions: list[str] = []

    def timezone(route: Route) -> None:
        action = cast(dict[str, str], json.loads(route.request.post_data or "{}"))["action"]
        if not held and action == "detect":
            held.append(route)
            return
        if action in {"accept", "decline"}:
            decisions.append(action)
        route.fulfill(json={"timezone": "UTC", "suggested": None})

    page.route("**/api/timezone", timezone)
    with page.expect_request("**/api/timezone"):
        page.reload()
    wait_for_client(page)
    page.evaluate("I18n.setLocale('en')")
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
    expect(page.locator(f"{CRISIS} .dialog-close")).to_be_focused()
    with page.expect_response("**/api/timezone"):
        held[0].fulfill(json={"timezone": "UTC", "suggested": "Europe/Lisbon"})
    page.evaluate(FRAMES)
    assert not page.evaluate("Sheet.isOpen()")
    page.keyboard.press("Escape")
    expect(page.locator(CRISIS)).to_be_hidden()
    sheet = page.locator(SHEET)
    accept = sheet.locator('[data-id="accept"]')
    expect(accept).to_be_focused()

    app.answer_held("/api/research/doc", {"document": {
        "id": "doc", "source_title": "Review research", "source_ref": "ref", "filename": "review.txt",
        "blocks": [{"anchor": "p1", "text": "Original text"}],
    }})
    preview = page.locator(PREVIEW)
    expect(preview.locator(".dialog-close")).to_be_focused()
    page.keyboard.press("Tab")
    expect(preview.get_by_role("button", name="Correct", exact=True)).to_be_focused()
    page.keyboard.press("Enter")
    expect(sheet.locator("[data-sheet-input]")).to_be_focused()
    page.keyboard.press("Escape")
    expect(preview).to_be_hidden()
    page.evaluate(FRAMES)
    assert not decisions, f"Research correction decided the timezone without input: {decisions}"
    expect(accept).to_be_focused()
    expect(sheet).to_have_accessible_name("Looks like you're in Lisbon now")
    with page.expect_response(
        lambda r: r.url.endswith("/api/timezone")
        and cast(dict[str, str], json.loads(r.request.post_data or "{}"))["action"] == decision
    ):
        if decision == "accept":
            page.keyboard.press("Enter")
        else:
            sheet.get_by_role("button", name="Keep UTC", exact=True).click()
    expect(sheet).to_be_hidden()
    assert decisions == [decision]


def test_displaced_text_prompt_keeps_its_draft_and_pending_choice(app: AppHarness) -> None:
    page = app.page
    page.evaluate("""() => {
        window.promptResults = [];
        void Sheet.text({title:"First", label:"Note", value:"original", saveLabel:"Save",
            cancelLabel:"Cancel"}).then(value => promptResults.push(["first", value]));
    }""")
    sheet = page.locator(SHEET)
    field = sheet.locator("[data-sheet-input]")
    expect(field).to_be_focused()
    field.fill("draft awaiting save")
    page.evaluate("""() => {
        void Sheet.text({title:"Second", label:"Note", value:"new", saveLabel:"Save",
            cancelLabel:"Cancel"}, {overCrisis:true}).then(value => promptResults.push(["second", value]));
    }""")
    expect(sheet).to_have_accessible_name("Second")
    expect(field).to_have_value("new")
    assert page.evaluate("promptResults") == [], "Displacement resolved an unanswered prompt"
    sheet.locator('[data-id="save"]').click()
    expect(sheet).to_have_accessible_name("First")
    expect(field).to_have_value("draft awaiting save")
    expect(field).to_be_focused()
    assert page.evaluate("promptResults") == [["second", "new"]]
    sheet.locator('[data-id="save"]').click()
    page.wait_for_function("promptResults.length === 2")
    assert page.evaluate("promptResults") == [["second", "new"], ["first", "draft awaiting save"]]


def test_two_deferred_sheets_wait_for_each_explicit_choice(app: AppHarness) -> None:
    page = app.page
    open_crisis_from_menu(page)
    expect(page.locator(f"{CRISIS} .dialog-close")).to_be_focused()
    page.evaluate("""() => {
        window.sheetChoices = [];
        for (const title of ["First", "Second"]) {
            void Sheet.open({title, options:[{id:"yes", label:"Yes"}], cancelLabel:"Cancel"})
                .then(choice => sheetChoices.push([title, choice]));
        }
    }""")
    assert not page.evaluate("Sheet.isOpen()")
    page.keyboard.press("Escape")
    expect(page.locator(CRISIS)).to_be_hidden()
    sheet = page.locator(SHEET)
    expect(sheet).to_be_visible()
    assert sheet.locator("#sheet-title").text_content() == "First", "A deferred request displaced the first unanswered sheet"
    expect(sheet.locator('[data-id="yes"]')).to_be_focused()
    assert page.evaluate("sheetChoices") == []
    page.keyboard.press("Enter")
    expect(sheet).to_have_accessible_name("Second")
    assert page.evaluate("sheetChoices") == [["First", "yes"]]
    page.keyboard.press("Escape")
    expect(sheet).to_be_hidden()
    assert page.evaluate("sheetChoices") == [["First", "yes"], ["Second", None]]
