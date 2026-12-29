"""The More menu and the screens it opens, as someone with a real account meets them."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta

import pytest
from playwright.sync_api import expect

from tests.suites.dom.harness import AppHarness
from tests.suites.dom.test_check_ins import _reflection, _speak, open_check_ins, stub_check_ins

pytestmark = pytest.mark.dom

SHEET = ".sheet.show"
_BRAZIL = {
    "contacts": [
        {"label": "CVV crisis support", "value": "188"},
        {"label": "SAMU emergency ambulance (free, 24/7 where SAMU operates)", "value": "192"},
    ],
    "resources": "CVV crisis support: 188; SAMU emergency ambulance (free, 24/7 where SAMU operates): 192",
    "directory": None, "emergency_guidance": None, "editing": "country", "location": "BR", "country": "BR",
    "detected_country": "BR", "country_override": None, "countries": ["BR", "ES", "US"],
}


@pytest.mark.parametrize(
    ("locale", "days", "expected"),
    [
        ("en", 0, "Offered today"), ("en", 1, "Offered yesterday"), ("en", 3, "Offered this week"),
        ("en", 30, "Offered earlier"),
        ("es", 0, "Mostrada hoy"), ("es", 3, "Mostrada esta semana"), ("es", 30, "Mostrada hace un tiempo"),
        ("pt", 1, "Mostrada ontem"), ("pt", 3, "Mostrada esta semana"), ("pt", 30, "Mostrada há algum tempo"),
    ],
)
def test_a_waiting_reflection_says_when_it_was_offered_in_words(
    app: AppHarness, locale: str, days: int, expected: str
) -> None:
    _speak(app, locale, 390)
    stub_check_ins(app)
    offered = (datetime.now(UTC) - timedelta(days=days, minutes=5)).isoformat()
    app.api["/api/graph"] = {
        **app.api["/api/graph"],
        "pending_insights": [_reflection(id="ins-1", state="shown", delivered_at=offered)],
    }

    open_check_ins(app)

    expect(app.page.locator("#pending-insights .reflection-status")).to_have_text(expected)


def test_a_choice_sheet_opens_at_its_top_on_a_small_phone(app: AppHarness) -> None:
    """The menu and its choice sheets share one scrolling element: a long choice
    sheet opened from a scrolled menu must still start at its title."""
    page = app.page
    page.set_viewport_size({"width": 320, "height": 568})
    page.evaluate("() => I18n.setLocale('pt')")
    page.locator("#more").click()
    expect(page.locator(f"{SHEET} button[data-id='voice']")).to_be_visible()
    page.evaluate(
        """() => {
          const sheet = document.querySelector('.sheet.show');
          sheet.scrollTop = sheet.scrollHeight;
          sheet.querySelector("button[data-id='voice']").click();
        }"""
    )
    expect(page.locator(f"{SHEET} button[data-id='patient']")).to_be_visible()
    page.wait_for_timeout(500)

    state = page.evaluate(
        """() => {
          const sheet = document.querySelector('.sheet.show');
          const box = sheet.getBoundingClientRect();
          const top = (el) => Math.round(el.getBoundingClientRect().top - box.top);
          return { scrolls: sheet.scrollHeight > sheet.clientHeight, scrollTop: sheet.scrollTop,
            back: top(sheet.querySelector('.sheet-back')), title: top(sheet.querySelector('h3')) };
        }"""
    )
    assert state["scrolls"], "the fixture no longer makes this sheet taller than a 568px phone"
    assert state["scrollTop"] == 0, f"the choice sheet opened scrolled: {state}"
    assert state["back"] >= 0 and state["title"] >= 0, f"Back or the title starts above the sheet: {state}"


@pytest.mark.parametrize("width", [320, 390, 414])
def test_a_crisis_number_is_a_target_a_shaking_hand_can_hit(app: AppHarness, width: int) -> None:
    page = app.page
    page.set_viewport_size({"width": width, "height": 844})
    app.api["/api/crisis-resources"] = _BRAZIL
    page.locator("#more").click()
    page.locator(f"{SHEET} button[data-id='crisis']").click()
    links = page.locator("#crisis-contacts a[href^='tel:']")
    expect(links).to_have_count(2)

    dialog = page.locator("#crisis-resources").bounding_box()
    assert dialog
    for index in range(2):
        box = links.nth(index).bounding_box()
        assert box
        assert box["height"] >= 44 and box["width"] >= 44, f"crisis number {index} is {box['width']}x{box['height']}"
        assert box["x"] >= dialog["x"] and box["x"] + box["width"] <= dialog["x"] + dialog["width"] + 0.5
    assert page.evaluate("() => document.documentElement.scrollWidth <= innerWidth")


_ROWS = """() => {
  const groups = [];
  for (const group of document.querySelectorAll('.sheet.show .opt-group')) {
    groups.push([group.dataset.group, [...group.querySelectorAll('.opt')].map((row) => row.dataset.id)]);
  }
  return groups;
}"""


def _signed_in_owner(app: AppHarness) -> None:
    from tests.suites.dom.test_owner_invites_and_accounts import _signed_in

    _signed_in(app, owner=True)
    app.page.evaluate("() => { window.TherapyAccountGate.deviceUnlock = () => false; }")


@pytest.mark.parametrize(
    ("locale", "labels"),
    [
        ("en", ["", "Conversation", "Voice", "Look and language", "Privacy and account", "Advanced"]),
        ("es", ["", "Conversación", "Voz", "Aspecto e idioma", "Privacidad y cuenta", "Avanzado"]),
        ("pt", ["", "Conversa", "Voz", "Aparência e idioma", "Privacidade e conta", "Avançado"]),
    ],
)
def test_the_menu_groups_each_setting_where_someone_would_look_for_it(
    app: AppHarness, locale: str, labels: list[str]
) -> None:
    _signed_in_owner(app)
    app.page.evaluate("locale => I18n.setLocale(locale)", locale)
    app.page.locator("#more").click()
    expect(app.page.locator(f"{SHEET} button[data-id='memory']")).to_be_visible()

    groups = app.page.evaluate(_ROWS)

    assert [label for label, _ in groups] == labels
    rows = [[row for row in ids if row != "seasonal-portraits"] for _, ids in groups]
    assert rows == [
        ["notifications", "memory", "crisis"],
        ["language", "style", "memory-search"],
        ["voice-mode", "voice", "voice-speed", "sound", "haptic"],
        ["interface", "appearance", "reading-comfort", "companion-animal", "birthday-celebration"],
        ["profile", "device-unlock", "your-data", "owner-accounts", "sign-out"],
        ["debug"],
    ]
    visible = [heading.inner_text() for heading in app.page.locator(f"{SHEET} .opt-group-label").all()]
    assert [text.casefold() for text in visible] == [label.casefold() for label in labels[1:]]


def test_ending_a_conversation_sits_with_the_conversation_rows(app: AppHarness) -> None:
    app.page.evaluate("() => { resumableSessionId = 'sess-1'; }")
    app.page.locator("#more").click()
    expect(app.page.locator(f"{SHEET} button[data-id='end']")).to_be_visible()

    groups = dict(app.page.evaluate(_ROWS))

    assert groups["Conversation"][-1] == "end"


@pytest.mark.parametrize(
    ("row", "tab"), [("memory", "memories"), ("your-data", "data")],
)
def test_memory_and_your_data_each_open_their_own_tab(app: AppHarness, row: str, tab: str) -> None:
    """Whatever tab the workspace was left on, each row opens the tab it names."""
    stub_check_ins(app)
    page = app.page
    page.evaluate("() => { setWorkspaceVisible(true); MemorySurface.select('outreach'); setWorkspaceVisible(false); }")

    page.locator("#more").click()
    page.locator(f"{SHEET} button[data-id='{row}']").click()

    expect(page.locator(f"[data-memory-panel='{tab}']")).to_be_visible()
    expect(page.locator(f"[data-memory-tab='{tab}']")).to_have_attribute("aria-selected", "true")
    page.locator("#model-workspace [data-more-back]").click()
    expect(page.locator(f"{SHEET} button[data-id='{row}']")).to_be_focused()


@pytest.mark.parametrize(
    ("locale", "words"),
    [
        ("en", ["Memory", "What Luna and Nico remember about you.", "Your data", "Export, limits and deletion.", "Close"]),
        ("es", ["Memoria", "Lo que Luna y Nico recuerdan sobre ti.", "Tus datos", "Exportar, límites y eliminación.", "Cerrar"]),
        ("pt", ["Memória", "O que Luna e Nico lembram sobre você.", "Seus dados", "Exportação, limites e exclusão.", "Fechar"]),
    ],
)
def test_the_menu_says_what_memory_and_your_data_hold_and_closes_with_close(
    app: AppHarness, locale: str, words: list[str]
) -> None:
    page = app.page
    page.evaluate("locale => I18n.setLocale(locale)", locale)
    page.locator("#more").click()
    memory, data = (page.locator(f"{SHEET} button[data-id='{row}']") for row in ("memory", "your-data"))

    assert [memory.locator(".ot").inner_text(), memory.locator(".od").inner_text(),
            data.locator(".ot").inner_text(), data.locator(".od").inner_text(),
            page.locator(f"{SHEET} .opt.ghost").inner_text()] == words


@pytest.mark.parametrize(
    ("row", "order"),
    [("voice-speed", ["0.85", "1", "1.15"]), ("memory-search", ["on", "off"]), ("sound", ["on", "off"])],
)
def test_choices_run_in_the_order_someone_expects(app: AppHarness, row: str, order: list[str]) -> None:
    """Slower before normal before faster, and On before Off on every on/off sheet."""
    app.api["/api/preferences"] = {
        "voice_speed": 1, "reading_comfort": "normal", "memory_search": "off",
        "tts_speed_supported": True, "memory_search_supported": True,
    }
    app.reopen()
    page = app.page
    page.locator("#more").click()
    page.locator(f"{SHEET} button[data-id='{row}']").click()
    expect(page.locator(f"{SHEET} button[data-id='{order[0]}']")).to_be_visible()

    shown = page.evaluate("() => [...document.querySelectorAll('.sheet.show .opt:not(.ghost)')].map((el) => el.dataset.id)")

    assert shown == order


_DESKTOP_MENU = """() => {
  const sheet = document.querySelector('.sheet.show');
  const box = sheet.getBoundingClientRect();
  const cancel = sheet.querySelector('.opt.ghost').getBoundingClientRect();
  const groups = [...sheet.querySelectorAll('.opt-group')].map((group) => ({
    name: group.dataset.group,
    lefts: [...new Set([...group.querySelectorAll('.opt')].map((row) => Math.round(row.getBoundingClientRect().left)))],
  }));
  const hidden = [];
  for (const row of sheet.querySelectorAll('.opt:not(.ghost)')) {
    row.scrollIntoView({ block: 'nearest' });
    const rect = row.getBoundingClientRect();
    if (rect.left < box.left || rect.right > box.right + 0.5 || rect.top < box.top - 0.5
        || rect.bottom > sheet.querySelector('.opt.ghost').getBoundingClientRect().top + 0.5) hidden.push(row.dataset.id);
  }
  sheet.scrollTop = 0;
  const middle = (el) => { const rect = el.getBoundingClientRect(); return rect.top + rect.height / 2; };
  const offCentre = [...sheet.querySelectorAll('.opt-group .opt:not(:has(.od))')]
    .filter((row) => Math.abs(middle(row.querySelector('.ot')) - middle(row)) > 1.5).map((row) => row.dataset.id);
  const tops = {};
  for (const group of sheet.querySelectorAll('.opt-group')) {
    const rect = group.getBoundingClientRect();
    tops[Math.round(rect.left)] = Math.min(tops[Math.round(rect.left)] ?? Infinity, Math.round(rect.top));
  }
  return { groups, hidden, offCentre, tops: [...new Set(Object.values(tops))], sideways: sheet.scrollWidth - sheet.clientWidth, scrolls: sheet.scrollHeight - sheet.clientHeight,
    margin: Math.round(Math.min(box.left - (document.querySelector('.sessions-panel')?.getBoundingClientRect().right || 0),
      innerWidth - box.right)), cancel: Math.round(cancel.width) };
}"""


@pytest.mark.parametrize(("width", "height", "columns"), [(1440, 900, 3), (1280, 720, 3), (1024, 768, 2)])
def test_the_desktop_menu_stands_whole_groups_side_by_side(
    app: AppHarness, width: int, height: int, columns: int
) -> None:
    """Each group reads top to bottom in one column, and every row can be reached."""
    page = app.page
    page.set_viewport_size({"width": width, "height": height})
    _signed_in_owner(app)
    page.locator("#more").click()
    expect(page.locator(f"{SHEET} button[data-id='sign-out']")).to_be_attached()
    page.wait_for_timeout(400)

    state = page.evaluate(_DESKTOP_MENU)

    assert state["hidden"] == [], f"rows no one can reach: {state}"
    assert state["sideways"] <= 0, state
    assert all(len(group["lefts"]) == 1 for group in state["groups"]), f"a group is split across columns: {state}"
    assert len({group["lefts"][0] for group in state["groups"]}) == columns, state
    assert state["margin"] >= 8, f"the menu touches the edge of its space: {state}"
    assert state["offCentre"] == [], f"one-line rows whose title sits off the row's middle: {state}"
    assert len(state["tops"]) == 1, f"the columns' first blocks start at different heights: {state}"
    if height >= 900:
        assert state["scrolls"] <= 0, f"the menu scrolls on a full desktop window: {state}"
