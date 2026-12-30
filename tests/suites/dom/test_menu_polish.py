"""The More menu and the screens it opens, as someone with a real account meets them."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from typing import Any

import pytest
from playwright.sync_api import Route, expect

from tests.suites.dom.harness import AppHarness
from tests.suites.dom.test_check_ins import (
    _SOON,  # pyright: ignore[reportPrivateUsage]
    _channel,  # pyright: ignore[reportPrivateUsage]
    _fake_push_subscription,  # pyright: ignore[reportPrivateUsage]
    _job,  # pyright: ignore[reportPrivateUsage]
    _reflection,  # pyright: ignore[reportPrivateUsage]
    _speak,  # pyright: ignore[reportPrivateUsage]
    _waiting,  # pyright: ignore[reportPrivateUsage]
    open_check_ins,
    stub_check_ins,
)
from tests.suites.dom.test_owner_invites_and_accounts import (
    _signed_in,  # pyright: ignore[reportPrivateUsage]
)
from tests.suites.dom.test_your_data import (
    _open_data_panel,  # pyright: ignore[reportPrivateUsage]
    _stub_workspace,  # pyright: ignore[reportPrivateUsage]
)

pytestmark = pytest.mark.dom

SHEET = ".sheet.show"
_BRAZIL: dict[str, object] = {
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
    assert state["back"] >= 0, f"Back or the title starts above the sheet: {state}"
    assert state["title"] >= 0, f"Back or the title starts above the sheet: {state}"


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
        assert box["height"] >= 44, f"crisis number {index} is {box['width']}x{box['height']}"
        assert box["width"] >= 44, f"crisis number {index} is {box['width']}x{box['height']}"
        assert box["x"] >= dialog["x"]
        assert box["x"] + box["width"] <= dialog["x"] + dialog["width"] + 0.5
    assert page.evaluate("() => document.documentElement.scrollWidth <= innerWidth")


_ROWS = """() => {
  const groups = [];
  for (const group of document.querySelectorAll('.sheet.show .opt-group')) {
    groups.push([group.dataset.group, [...group.querySelectorAll('.opt')].map((row) => row.dataset.id)]);
  }
  return groups;
}"""


def _signed_in_owner(app: AppHarness) -> None:
    _signed_in(app, owner=True)
    app.page.evaluate("() => { window.TherapyAccountGate.deviceUnlock = () => false; }")


@pytest.mark.parametrize(
    ("locale", "labels"),
    [
        ("en", ["", "Conversation", "Look and language", "Voice", "Privacy and account", "Advanced", ""]),
        ("es", ["", "Conversación", "Aspecto e idioma", "Voz", "Privacidad y cuenta", "Avanzado", ""]),
        ("pt", ["", "Conversa", "Aparência e idioma", "Voz", "Privacidade e conta", "Avançado", ""]),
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
        ["memory", "reflections", "notifications", "crisis"],
        ["language", "style", "memory-search"],
        ["interface", "appearance", "reading-comfort", "companion-animal"],
        ["voice-mode", "voice", "voice-speed", "sound", "haptic"],
        ["profile", "device-unlock", "your-data", "owner-accounts"],
        ["debug"],
        # Leaving is the last thing in the menu, in a block of its own.
        ["sign-out"],
    ]
    visible = [heading.inner_text() for heading in app.page.locator(f"{SHEET} .opt-group-label").all()]
    assert [text.casefold() for text in visible] == [label.casefold() for label in labels[1:-1]]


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
    expect(page.locator(f"[data-memory-tab='{tab}']")).to_be_focused()
    page.locator("#model-workspace [data-more-back]").click()
    expect(page.locator(f"{SHEET} button[data-id='{row}']")).to_be_focused()


@pytest.mark.parametrize(
    ("locale", "words"),
    [
        ("en", ["Memories", "What Luna and Nico remember about you.", "Your data",
                "What's stored, limits, export, import, sources and deletion.", "Close"]),
        ("es", ["Recuerdos", "Lo que Luna y Nico recuerdan sobre ti.", "Tus datos",
                "Qué se guarda, límites, exportación, importación, fuentes y eliminación.", "Cerrar"]),
        ("pt", ["Memórias", "O que Luna e Nico lembram sobre você.", "Seus dados",
                "O que fica guardado, limites, exportação, importação, fontes e exclusão.", "Fechar"]),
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
    [("voice-speed", ["0.85", "1", "1.15"])],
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
  const all = [...sheet.querySelectorAll('.opt-group')];
  // The first block is a strip across the top; the rest stand in columns.
  const lead = [...all[0].querySelectorAll('.opt')].map((row) => row.getBoundingClientRect());
  const strip = { lefts: new Set(lead.map((rect) => Math.round(rect.left))).size, rows: lead.length,
    spans: Math.round(all[0].getBoundingClientRect().width), of: Math.round(all[0].parentElement.getBoundingClientRect().width) };
  const groups = all.slice(1).map((group) => ({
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
  for (const group of all.slice(1, -1)) {
    const rect = group.getBoundingClientRect();
    tops[Math.round(rect.left)] = Math.min(tops[Math.round(rect.left)] ?? Infinity, Math.round(rect.top));
  }
  const floor = Math.max(...[...sheet.querySelectorAll('.opt-group')].map((group) => group.getBoundingClientRect().bottom));
  return { groups, strip, hidden, offCentre, tops: [...new Set(Object.values(tops))], breath: Math.round(cancel.top - floor), sideways: sheet.scrollWidth - sheet.clientWidth, scrolls: sheet.scrollHeight - sheet.clientHeight,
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
    assert state["strip"]["lefts"] >= 2, f"the places do not lead the menu as a strip: {state}"
    assert state["strip"]["spans"] == state["strip"]["of"], f"the places do not lead the menu as a strip: {state}"
    assert state["margin"] >= 8, f"the menu touches the edge of its space: {state}"
    assert state["offCentre"] == [], f"one-line rows whose title sits off the row's middle: {state}"
    assert len(state["tops"]) == 1, f"the columns' first blocks start at different heights: {state}"
    if height >= 900:
        assert state["scrolls"] <= 0, f"the menu scrolls on a full desktop window: {state}"
        assert state["breath"] >= 12, f"Close sits against the column above it: {state}"


@pytest.mark.parametrize(
    ("locale", "word"), [("en", "Push off"), ("es", "Push desactivado"), ("pt", "Push desligado")]
)
def test_notifications_never_asked_for_say_off_from_the_first_look(
    app: AppHarness, locale: str, word: str
) -> None:
    """Before Memory was ever opened the badge said "Settings", which is no state at all. And the
    row is "Notifications and schedule": a bare "Off" read as the schedule's state, so it names push."""
    page = app.page
    page.add_init_script(
        "Object.defineProperty(Notification, 'permission', { configurable: true, get: () => 'default' });"
    )
    app.reopen()
    page.evaluate("locale => I18n.setLocale(locale)", locale)
    page.locator("#more").click()

    badge = page.locator(f"{SHEET} button[data-id='notifications'] .ov")
    expect(badge).to_have_text(word)
    expect(badge).to_have_attribute("data-badge", "muted")


def test_opening_notifications_asks_the_browser_for_nothing_until_i_press_turn_on(app: AppHarness) -> None:
    """The row opens the settings; the permission prompt belongs to the button that names it."""
    page = app.page
    page.add_init_script(
        """Object.defineProperty(Notification, 'permission', { configurable: true, get: () => 'default' });
        window.__asked = 0;
        Notification.requestPermission = async () => { window.__asked += 1; return 'default'; };"""
    )
    stub_check_ins(app)
    app.reopen()
    _fake_push_subscription(app, subscribed=False)
    page.locator("#more").click()
    page.locator(f"{SHEET} button[data-id='notifications']").click()
    expect(page.locator("#proactivity-channels form").first).to_be_visible()
    page.wait_for_timeout(400)

    assert page.evaluate("() => window.__asked") == 0
    turn_on = page.locator("#push-subscribe")
    expect(turn_on).to_have_text("Turn on push notifications")
    expect(turn_on).to_be_focused()
    turn_on.click()
    page.wait_for_function("() => window.__asked === 1")


@pytest.mark.parametrize(
    ("locale", "titles"),
    [
        ("en", {"memories": "Memories", "outreach": "Reflections", "data": "Your data"}),
        ("es", {"memories": "Recuerdos", "outreach": "Reflexiones", "data": "Tus datos"}),
        ("pt", {"memories": "Memórias", "outreach": "Reflexões", "data": "Seus dados"}),
    ],
)
def test_the_workspace_is_titled_after_the_tab_it_shows(
    app: AppHarness, locale: str, titles: dict[str, str]
) -> None:
    """The count of memories belongs to Memory, not to Reflections or Your data."""
    _speak(app, locale, 390)
    stub_check_ins(app)
    open_check_ins(app)
    page = app.page
    expect(page.locator("#model-subtitle")).not_to_be_empty()

    for tab, title in titles.items():
        page.evaluate("tab => MemorySurface.select(tab)", tab)
        expect(page.locator("#model-workspace .workspace-header h2")).to_have_text(title)
        assert page.locator("#model-subtitle").is_visible() == (tab == "memories"), tab
    page.evaluate("() => I18n.setLocale('en')")
    expect(page.locator("#model-workspace .workspace-header h2")).to_have_text("Your data")


def test_the_notifications_row_opens_a_screen_that_is_only_notifications(app: AppHarness) -> None:
    """Reflections and waiting messages are not in the way, whatever loads after the tap."""
    _speak(app, "en", 390)
    stub_check_ins(
        app,
        messages=[_waiting(id=f"m{index}") for index in range(6)],
        reflections=[],
    )
    app.api["/api/graph"] = {
        **app.api["/api/graph"],
        "pending_insights": [_reflection(id=f"ins-{index}", state="shown") for index in range(3)],
    }
    _fake_push_subscription(app, subscribed=True)
    page = app.page
    page.locator("#more").click()
    page.locator(f"{SHEET} button[data-id='notifications']").click()
    expect(page.locator("#proactivity-channels form").first).to_be_visible()
    page.wait_for_timeout(600)

    title = page.locator("#model-workspace .workspace-header h2")
    expect(title).to_have_text("Notifications and schedule")
    expect(title).to_be_focused()
    expect(page.locator("#model-close")).to_have_attribute("aria-label", "Close")
    for gone in ("#memory-tabs", "#pending-insights", "#in-app-outreach", "#upcoming-check-in", "#past-check-ins",
                 "#model-subtitle"):
        expect(page.locator(gone)).to_be_hidden()
    panel = page.locator("#push-panel").bounding_box()
    assert panel, f"the push settings are not at the top of their screen: {panel}"
    assert panel["y"] <= 260, f"the push settings are not at the top of their screen: {panel}"
    page.locator("#model-workspace [data-more-back]").click()
    expect(page.locator(f"{SHEET} button[data-id='notifications']")).to_be_focused()


@pytest.mark.parametrize(
    ("locale", "words"),
    [
        ("en", ["Reflections", "Reflections to answer, digests and past check-ins.", "Notifications and schedule",
                "On this device, messages wait until you open the app."]),
        ("es", ["Reflexiones", "Reflexiones por responder, resúmenes y mensajes anteriores.", "Notificaciones y horarios",
                "En este dispositivo, los mensajes esperan a que abras la app."]),
        ("pt", ["Reflexões", "Reflexões para responder, resumos e mensagens anteriores.", "Notificações e horários",
                "Neste aparelho, as mensagens esperam você abrir o app."]),
    ],
)
def test_reflections_has_its_own_row_and_memories_lead_the_menu(
    app: AppHarness, locale: str, words: list[str]
) -> None:
    page = app.page
    page.set_viewport_size({"width": 320, "height": 568})
    page.add_init_script(
        "Object.defineProperty(Notification, 'permission', { configurable: true, get: () => 'default' });"
    )
    stub_check_ins(app)
    app.reopen()
    page.evaluate("locale => I18n.setLocale(locale)", locale)
    page.locator("#more").click()
    rows = {row: page.locator(f"{SHEET} button[data-id='{row}']") for row in ("reflections", "notifications")}

    assert [rows["reflections"].locator(".ot").inner_text(), rows["reflections"].locator(".od").inner_text(),
            rows["notifications"].locator(".ot").inner_text(), rows["notifications"].locator(".od").inner_text()] == words
    assert page.locator(f"{SHEET} .opt").first.get_attribute("data-id") == "memory"
    assert page.locator(f"{SHEET} .opt").nth(3).get_attribute("data-id") == "crisis"

    rows["reflections"].click()
    expect(page.locator("#model-workspace .workspace-header h2")).to_have_text(words[0])
    expect(page.locator("[data-memory-tab='outreach']")).to_be_focused()
    expect(page.locator("#memory-tabs")).to_be_visible()
    assert page.evaluate("() => document.querySelector('.content-shell, #model-workspace').scrollTop") == 0


def _busy_reflections(app: AppHarness, locale: str = "en") -> None:
    _speak(app, locale, 390)
    sent = [_job(id=f"sent-{n}", state="delivered", topic=f"Topic {n}", delivered_at=f"2026-12-{n + 1:02d}T12:00")
            for n in range(24)]
    upcoming = _job(id="soon", state="pending", topic="sleep", due_at="2026-12-30T16:00", delivered_at=None)
    stub_check_ins(app, messages=[_waiting(id=f"m{n}", job_id=f"j{n}") for n in range(5)],
                   jobs=[upcoming, *sent], devices=1)
    app.api["/api/graph"] = {
        **app.api["/api/graph"],
        "pending_insights": [
            _reflection(id=f"ins-{n}", state="shown", delivered_at=datetime.now(UTC).isoformat()) for n in range(5)
        ],
    }
    app.api["/api/proactivity/digests"] = {"digests": [{
        "period_start": "2026-12-21", "period_end": "2026-12-28", "content": "Reflection digest\n• Late calls.",
    }]}
    app.page.evaluate("() => { setWorkspaceVisible(true); MemorySurface.select('outreach'); }")
    expect(app.page.locator("#past-check-ins .check-in-entry").first).to_be_visible()


def test_reflections_reads_in_the_order_of_what_needs_a_person_first(app: AppHarness) -> None:
    """What waits for an answer, what waited, what is coming, then the digest and the history.
    Coming up is short, dated and has actions: it does not belong under a whole digest."""
    _busy_reflections(app)

    tops = app.page.evaluate(
        """() => ['check-ins-intro', 'reflections-schedule', 'insights-heading', 'in-app-outreach',
                  'upcoming-check-in-heading', 'digest-heading', 'past-check-ins-heading']
          .map((id) => Math.round(document.getElementById(id).getBoundingClientRect().top))"""
    )
    assert tops == sorted(tops), tops


@pytest.mark.parametrize(
    ("locale", "heading", "month"), [("en", "Digest", "Dec"), ("es", "Resumen", "dic"), ("pt", "Resumo", "dez")],
)
def test_the_digest_has_its_own_card_above_the_settings_with_dates_a_person_reads(
    app: AppHarness, locale: str, heading: str, month: str
) -> None:
    _speak(app, locale, 390)
    stub_check_ins(app)
    app.api["/api/proactivity/digests"] = {"digests": [{
        "period_start": "2026-12-21", "period_end": "2026-12-28",
        "content": "Reflection digest\n• Late calls.\n\nSuggested reading\n• Nothing new this week.",
    }]}
    open_check_ins(app)
    page = app.page

    card = page.locator("section.workspace-card:has(#digest-list)")
    expect(card.locator("h3")).to_have_text(heading)
    period = card.locator("#digest-list strong").inner_text()
    assert "2026-12" not in period, period
    assert "21" in period, period
    assert "28" in period, period
    assert month in period, period
    settings = page.locator("section.workspace-card:has(#push-panel)")
    assert card.bounding_box()["y"] < settings.bounding_box()["y"]  # type: ignore[index]
    expect(settings.locator("#digest-list")).to_have_count(0)


def test_an_account_with_no_digest_shows_no_empty_digest_card(app: AppHarness) -> None:
    _speak(app, "en", 390)
    stub_check_ins(app)
    open_check_ins(app)

    expect(app.page.locator("section.workspace-card:has(#digest-list)")).to_be_hidden()


def test_push_that_is_on_says_so_once(app: AppHarness) -> None:
    """The pill and the sentence say it; a greyed button saying it a third time is gone."""
    _speak(app, "en", 390)
    stub_check_ins(app)
    _fake_push_subscription(app, subscribed=True)
    open_check_ins(app)
    page = app.page

    expect(page.locator("#push-state")).to_have_text("On")
    expect(page.locator("#push-consequence")).to_be_visible()
    expect(page.locator("#push-subscribe")).to_be_hidden()
    expect(page.locator("#push-test")).to_be_visible()
    expect(page.locator("#push-unsubscribe")).to_be_visible()


@pytest.mark.parametrize(
    ("locale", "button", "meta"),
    [
        ("en", ["Choose a source file", "Choose a backup file"], "PDF · ready to use · 2 reviews"),
        ("es", ["Elegir un archivo fuente", "Elegir una copia de seguridad"], "PDF · lista para usar · 2 revisiones"),
        ("pt", ["Escolher um arquivo de fonte", "Escolher um backup"], "PDF · pronta para usar · 2 revisões"),
    ],
)
def test_your_data_speaks_the_app_language_all_the_way_down(
    app: AppHarness, locale: str, button: list[str], meta: str
) -> None:
    """The browser's own "Choose File" and the server's "pdf · indexed" were English in every language."""
    _speak(app, locale, 320)
    stub_check_ins(app)
    app.api["/api/research"] = {"documents": [
        {"id": 1, "title": "Sleep basics", "format": "pdf", "status": "indexed", "review_count": 2},
    ]}
    open_check_ins(app)
    page = app.page
    page.evaluate("() => MemorySurface.select('data')")

    expect(page.locator("#research-documents .meta")).to_have_text(meta)
    for field, words in zip(("research-file", "data-restore-file"), button, strict=True):
        label = page.locator(f"label:has(#{field})")
        expect(label.locator(".file-button")).to_have_text(words)
        native = page.locator(f"#{field}").bounding_box()
        assert native is None or native["width"] <= 1, f"the browser's own button still shows: {native}"
        box = label.locator(".file-button").bounding_box()
        assert box, box
        assert box["height"] >= 44, box
        words = label.locator(".file-button").evaluate(
            "el => { const range = document.createRange(); range.selectNodeContents(el);"
            " return range.getBoundingClientRect().width; }"
        )
        assert box["width"] <= words + 40, f"the button stretches past its words: {box['width']} for {words}"
    with page.expect_file_chooser() as chooser:
        page.locator("label:has(#research-file) .file-button").click()
    chooser.value.set_files({"name": "notes.txt", "mimeType": "text/plain", "buffer": b"hello"})
    expect(page.locator("label:has(#research-file)")).to_have_attribute("data-file", "notes.txt")
    assert page.evaluate("() => document.documentElement.scrollWidth <= innerWidth")


def test_only_the_check_in_asks_for_a_check_in_topic(app: AppHarness) -> None:
    _speak(app, "en", 390)
    stub_check_ins(app, channels=[
        _channel(channel=name, enabled=True, frequency="daily") for name in ("check_in", "greeting", "digest")
    ])
    open_check_ins(app)

    hints = app.page.locator("#proactivity-channels input[maxlength='500']").evaluate_all(
        "inputs => inputs.map((input) => input.placeholder)"
    )
    assert hints == ["Optional check-in topic", "Optional topic", "Optional topic"]


def test_spanish_text_spacing_agrees_with_its_noun(app: AppHarness) -> None:
    page = app.page
    page.evaluate("() => I18n.setLocale('es')")
    page.locator("#more").click()
    page.locator(f"{SHEET} button[data-id='reading-comfort']").click()

    expect(page.locator(f"{SHEET} button[data-id='spacious'] .ot")).to_have_text("Amplio")


_HEAD = """() => {
  const sheet = document.querySelector('.sheet.show');
  sheet.scrollTop = sheet.scrollHeight;
  const box = sheet.getBoundingClientRect();
  const shown = (el) => {
    const rect = el.getBoundingClientRect();
    const top = document.elementFromPoint(rect.left + rect.width / 2, rect.top + rect.height / 2);
    return rect.top >= box.top - 0.5 && rect.bottom <= box.bottom && (top === el || el.contains(top));
  };
  const title = sheet.querySelector('h3');
  const back = sheet.querySelector('.sheet-back');
  const headBottom = title.getBoundingClientRect().bottom;
  // A heading the pinned title is passing over shows whole or not at all.
  const sliced = [...sheet.querySelectorAll('.opt-group-label')].filter((label) => {
    const rect = label.getBoundingClientRect();
    const mid = document.elementFromPoint(rect.left + 4, rect.top + rect.height / 2);
    return rect.top < headBottom && rect.bottom > box.top && mid === label;
  }).map((label) => label.textContent);
  const line = getComputedStyle(sheet.querySelector('.sheet-head')).boxShadow;
  return { scrolled: sheet.scrollTop, title: shown(title), back: back.hidden || shown(back), sliced, line };
}"""


@pytest.mark.parametrize(("locale", "row"), [("es", None), ("pt", "voice"), ("en", "language")])
def test_a_long_sheet_keeps_its_title_and_back_in_reach_on_a_small_phone(
    app: AppHarness, locale: str, row: str | None
) -> None:
    _signed_in_owner(app)
    page = app.page
    page.set_viewport_size({"width": 320, "height": 568})
    page.evaluate("locale => I18n.setLocale(locale)", locale)
    page.locator("#more").click()
    expect(page.locator(f"{SHEET} button[data-id='memory']")).to_be_visible()
    if row:
        page.locator(f"{SHEET} button[data-id='{row}']").click()
        expect(page.locator(f"{SHEET} .sheet-back")).to_be_visible()
    page.wait_for_timeout(400)
    resting = page.evaluate("() => getComputedStyle(document.querySelector('.sheet.show .sheet-head')).boxShadow")

    state = page.evaluate(_HEAD)
    page.wait_for_timeout(100)
    state["line"] = page.evaluate("() => getComputedStyle(document.querySelector('.sheet.show .sheet-head')).boxShadow")

    assert state["scrolled"] > 0 or row == "language", f"the fixture no longer scrolls: {state}"
    assert state["title"], f"the title or Back scrolled away: {state}"
    assert state["back"], f"the title or Back scrolled away: {state}"
    assert state["sliced"] == [], f"a group heading is cut by the sheet's top edge: {state}"
    assert resting == "none", f"a sheet at rest draws a line under its title: {resting}"
    if state["scrolled"] > 0:
        assert state["line"] != "none", "rows pass under the title with nothing to mark its edge"


def test_a_choice_sheet_is_a_group_of_radios_the_arrow_keys_walk(app: AppHarness) -> None:
    page = app.page
    page.locator("#more").click()
    page.locator(f"{SHEET} button[data-id='voice']").click()
    group = page.locator(f"{SHEET} [role='radiogroup']")
    expect(group).to_have_count(1)
    assert page.evaluate(
        "() => document.getElementById(document.querySelector('.sheet.show [role=radiogroup]')"
        ".getAttribute('aria-labelledby')).textContent"
    ) == "Pause before sending"
    radios = group.get_by_role("radio")
    expect(radios).to_have_count(4)
    checked = group.get_by_role("radio", checked=True)
    expect(checked).to_have_count(1)
    expect(checked).to_be_focused()
    start = page.evaluate("() => document.activeElement.dataset.id")
    ids = radios.evaluate_all("rows => rows.map((row) => row.dataset.id)")

    page.keyboard.press("ArrowDown")
    assert page.evaluate("() => document.activeElement.dataset.id") == ids[(ids.index(start) + 1) % 4]
    page.keyboard.press("ArrowUp")
    page.keyboard.press("ArrowUp")
    assert page.evaluate("() => document.activeElement.dataset.id") == ids[(ids.index(start) - 1) % 4]
    page.keyboard.press("End")
    assert page.evaluate("() => document.activeElement.dataset.id") == ids[-1]
    page.keyboard.press("Home")
    assert page.evaluate("() => document.activeElement.dataset.id") == ids[0]
    # Walking the choices chooses nothing: the sheet is still open on the same answer.
    expect(group.get_by_role("radio", checked=True)).to_have_attribute("data-id", start)


def test_the_menu_itself_is_not_a_radio_group(app: AppHarness) -> None:
    app.page.locator("#more").click()
    expect(app.page.locator(f"{SHEET} button[data-id='memory']")).to_be_visible()

    expect(app.page.locator(f"{SHEET} [role='radiogroup'], {SHEET} [role='radio']")).to_have_count(0)


@pytest.mark.parametrize("width", [320, 360, 390])
def test_an_email_address_stays_whole_in_the_accounts_list(app: AppHarness, width: int) -> None:
    app.page.set_viewport_size({"width": width, "height": 700})
    server = _signed_in(app, owner=True)
    server.accounts = [
        {**server.accounts[0], "id": "acct_lucia", "emails": ["lucia.ribeiro@example.com"], "owner": False},
    ]
    page = app.page
    page.evaluate("() => I18n.setLocale('es')")
    page.locator("#more").click()
    page.locator(f"{SHEET} button[data-id='owner-accounts']").click()
    row = page.locator("[data-account-id='acct_lucia']")
    expect(row).to_be_visible()

    shape = row.evaluate(
        """(row) => {
          const label = row.querySelector('.owner-label');
          const range = document.createRange();
          range.selectNodeContents(label);
          const box = row.getBoundingClientRect();
          const action = row.querySelector('.owner-action').getBoundingClientRect();
          return { lines: new Set([...range.getClientRects()].map((rect) => Math.round(rect.top))).size,
            inside: action.left >= box.left && action.right <= box.right + 0.5, action: action.height };
        }"""
    )
    assert shape["lines"] == 1, f"the address is broken across lines: {shape}"
    assert shape["inside"], shape
    assert shape["action"] >= 44, shape
    assert page.evaluate("() => document.documentElement.scrollWidth <= innerWidth")


def test_the_birth_month_field_wears_the_apps_arrow(app: AppHarness) -> None:
    page = app.page
    page.locator("#more").click()
    page.locator(f"{SHEET} button[data-id='profile']").click()
    select = page.locator(".profile-form select").first
    expect(select).to_be_visible()

    style = select.evaluate(
        "el => { const s = getComputedStyle(el); return [s.appearance, s.backgroundImage.includes('svg'),"
        " parseFloat(s.paddingInlineEnd)]; }"
    )
    assert style[0] == "none", style
    assert style[1], style
    assert style[2] >= 28, style


@pytest.mark.parametrize(("locale", "word"), [("en", "Close"), ("es", "Cerrar"), ("pt", "Fechar")])
def test_a_sheet_opened_from_the_menu_offers_back_and_close_not_cancel(
    app: AppHarness, locale: str, word: str
) -> None:
    """Back goes up one level and the bottom button leaves, as it does on the menu itself."""
    page = app.page
    page.evaluate("locale => I18n.setLocale(locale)", locale)
    page.locator("#more").click()
    page.locator(f"{SHEET} button[data-id='appearance']").click()
    expect(page.locator(f"{SHEET} .sheet-back")).to_be_visible()

    leave = page.locator(f"{SHEET} .opt.ghost")
    expect(leave).to_have_text(word)
    leave.click()
    expect(page.locator(SHEET)).to_have_count(0)


def test_lifting_a_muted_topic_can_be_undone_like_any_other_limit(app: AppHarness) -> None:
    _speak(app, "en", 390)
    stub_check_ins(app)
    app.api["/api/graph"] = {
        **app.api["/api/graph"],
        "muted_themes": [{"claim_kind": "node", "claim_id": 7, "statement": "homework", "quotes": ["no homework"]}],
    }
    app.api["/api/graph/never-initiate/node/7"] = {"removed": True}
    open_check_ins(app)
    page = app.page
    page.evaluate("() => MemorySurface.select('data')")
    deleted: list[str] = []
    page.on("request", lambda request: deleted.append(request.url) if request.method == "DELETE" else None)

    page.locator(".muted-theme-row button").click()
    page.locator(f"{SHEET} button[data-id='confirm']").click()
    undo = page.get_by_role("button", name="Undo")
    expect(undo).to_be_visible()
    assert deleted == [], "the topic was lifted before I could take it back"
    undo.click()
    page.wait_for_timeout(5600)

    assert deleted == []
    expect(page.locator(".muted-theme-row")).to_have_count(1)


def test_the_birthday_celebration_is_set_where_the_birthday_is(app: AppHarness) -> None:
    page = app.page
    patches: list[object] = []
    saved: dict[str, object] = {"name": "Ana", "birthday": "1990-05-17", "celebrate": True, "timezone": "UTC", "birthday_week": None}

    def profile(route: Route) -> None:
        if route.request.method == "PATCH":
            patches.append(route.request.post_data_json)
            saved.update(route.request.post_data_json or {})
        route.fulfill(json=saved)

    page.route("**/api/profile", profile)
    app.reopen()
    page.set_viewport_size({"width": 320, "height": 640})
    page.locator("#more").click()
    expect(page.locator(f"{SHEET} button[data-id='profile']")).to_be_visible()
    expect(page.locator(f"{SHEET} button[data-id='birthday-celebration']")).to_have_count(0)
    page.locator(f"{SHEET} button[data-id='profile']").click()

    switch = page.locator("#profile-dialog").get_by_role("switch", name="Birthday celebration")
    expect(switch).to_have_attribute("aria-checked", "true")
    expect(page.locator("#profile-dialog")).to_contain_text("Birthday hats that week")
    box = switch.bounding_box()
    assert box, box
    assert box["height"] >= 44, box
    switch.click()
    expect(switch).to_have_attribute("aria-checked", "false")
    for _ in range(40):
        if patches:
            break
        page.wait_for_timeout(50)
    assert patches == [{"celebrate": False}]
    # It saves by itself, under a form with a Save button: it says that it did.
    expect(page.locator("#profile-dialog .profile-option [role='status']")).to_have_text("Saved")
    assert page.evaluate("() => document.documentElement.scrollWidth <= innerWidth")
    assert page.locator("#profile-dialog .profile-form").locator("input, select").count() == 4


@pytest.mark.parametrize(
    ("locale", "search", "off"),
    [
        ("es", "Tu compañía puede buscar por su cuenta en chats anteriores cuando los mencionas.", "Push desactivado"),
        ("pt", "Permite que sua companhia procure sozinha em conversas anteriores quando você as menciona.",
         "Push desligado"),
    ],
)
def test_one_word_for_the_companion_and_one_for_off_in_each_language(
    app: AppHarness, locale: str, search: str, off: str
) -> None:
    page = app.page
    page.add_init_script(
        "Object.defineProperty(Notification, 'permission', { configurable: true, get: () => 'default' });"
    )
    app.api["/api/preferences"] = {
        "voice_speed": 1, "reading_comfort": "normal", "memory_search": "off",
        "tts_speed_supported": True, "memory_search_supported": True,
    }
    app.reopen()
    page.evaluate("locale => I18n.setLocale(locale)", locale)
    page.locator("#more").click()

    expect(page.locator(f"{SHEET} button[data-id='memory-search'] .od")).to_have_text(search)
    expect(page.locator(f"{SHEET} button[data-id='notifications'] .ov")).to_have_text(off)
    words = page.evaluate(
        """() => ['neverRaiseDesc', 'checkInsIntro', 'memoryEmpty', 'limitsDesc', 'memorySearchDesc']
          .filter((key) => /acompañante|companheiro/i.test(I18n.t(key)))"""
    )
    assert words == [], f"a second word for the companion is still in use: {words}"


@pytest.mark.parametrize("width", [320, 390])
def test_a_muted_topic_and_its_remove_button_each_keep_their_shape(app: AppHarness, width: int) -> None:
    _speak(app, "es", width)
    stub_check_ins(app)
    app.api["/api/graph"] = {
        **app.api["/api/graph"],
        "boundaries": [{"kind": "exclude", "value": "mi sueldo"}],
        "muted_themes": [{"claim_kind": "node", "claim_id": 7, "statement": "deberes",
                          "quotes": ["no quiero deberes, de verdad"]}],
    }
    open_check_ins(app)
    page = app.page
    page.evaluate("() => MemorySurface.select('data')")

    shapes = page.locator("#boundary-list .boundary-row button").evaluate_all(
        """buttons => buttons.map((button) => { const range = document.createRange();
          range.selectNodeContents(button); const text = range.getBoundingClientRect();
          const box = button.getBoundingClientRect();
          return [Math.round(text.left - box.left), Math.round(box.right - text.right), Math.round(box.width)]; })"""
    )
    assert len(shapes) == 2
    for left, right, _ in shapes:
        assert abs(left - right) <= 1, f"a Remove label is pushed against its edge: {shapes}"
        assert left >= 12, f"a Remove label is pushed against its edge: {shapes}"
    assert shapes[0][2] == shapes[1][2], f"the two Remove buttons differ in width: {shapes}"


def test_the_push_panel_and_the_first_channel_do_not_read_as_one_double_border(app: AppHarness) -> None:
    _speak(app, "en", 390)
    stub_check_ins(app)
    open_check_ins(app)
    page = app.page

    gap = page.evaluate(
        """() => document.querySelector('#proactivity-channels .channel-settings').getBoundingClientRect().top
          - document.getElementById('push-panel').getBoundingClientRect().bottom"""
    )
    assert gap >= 12, f"the channel's rule sits {gap}px under the push panel"


@pytest.mark.parametrize(("locale", "line"), [("en", "Country: Brazil"), ("es", "País: Brasil"), ("pt", "País: Brasil")])
def test_crisis_numbers_say_which_country_they_are_for_before_the_numbers(
    app: AppHarness, locale: str, line: str
) -> None:
    page = app.page
    page.set_viewport_size({"width": 320, "height": 568})
    app.api["/api/crisis-resources"] = _BRAZIL
    page.evaluate("locale => I18n.setLocale(locale)", locale)
    page.locator("#more").click()
    page.locator(f"{SHEET} button[data-id='crisis']").click()
    expect(page.locator("#crisis-contacts a[href^='tel:']")).to_have_count(2)

    country = page.locator("#crisis-country-now")
    expect(country).to_have_text(line)
    named, first = country.bounding_box(), page.locator("#crisis-contacts li").first.bounding_box()
    assert named, (named, first)
    assert first, (named, first)
    assert named["y"] + named["height"] <= first["y"] + 0.5, (named, first)
    page.evaluate("() => I18n.setLocale('en')")
    expect(country).to_have_text("Country: Brazil")


@pytest.mark.parametrize("theme", ["dark", "light"])
def test_the_sheets_drag_handle_can_be_seen_in_both_appearances(app: AppHarness, theme: str) -> None:
    page = app.page
    page.set_viewport_size({"width": 390, "height": 844})
    page.evaluate("theme => { document.documentElement.dataset.theme = theme; }", theme)
    page.locator("#more").click()
    expect(page.locator(f"{SHEET} .grab")).to_be_visible()

    ratio = page.evaluate(
        """() => {
          const paint = (color) => { const c = document.createElement('canvas').getContext('2d');
            c.fillStyle = color; c.fillRect(0, 0, 1, 1); return [...c.getImageData(0, 0, 1, 1).data].slice(0, 3); };
          const light = (rgb) => { const [r, g, b] = rgb.map((v) => { v /= 255;
            return v <= 0.03928 ? v / 12.92 : ((v + 0.055) / 1.055) ** 2.4; }); return 0.2126 * r + 0.7152 * g + 0.0722 * b; };
          const sheet = document.querySelector('.sheet.show');
          const a = light(paint(getComputedStyle(sheet.querySelector('.grab')).backgroundColor));
          const b = light(paint(getComputedStyle(sheet).backgroundColor));
          return (Math.max(a, b) + 0.05) / (Math.min(a, b) + 0.05);
        }"""
    )
    assert ratio >= 3, f"the handle is {ratio:.2f}:1 against its sheet"


@pytest.mark.parametrize(
    ("locale", "phrase"), [("en", "DELETE EVERYTHING"), ("es", "BORRAR TODO"), ("pt", "APAGAR TUDO")],
)
def test_deleting_everything_asks_for_words_in_my_language_and_waits_for_them(
    app: AppHarness, locale: str, phrase: str
) -> None:
    """A wrong phrase used to close the sheet as if the data were gone."""
    _speak(app, locale, 390)
    stub_check_ins(app)
    app.api["/api/data"] = {"deleted": True}
    open_check_ins(app)
    page = app.page
    page.evaluate("() => MemorySurface.select('data')")
    sent: list[object] = []
    page.on("request", lambda request: sent.append(request.post_data_json) if request.method == "DELETE" else None)

    page.locator("#data-delete").click()
    sheet = page.locator(SHEET)
    expect(sheet.locator(".sub")).to_contain_text(phrase)
    delete = sheet.locator("[data-id='save']")
    field = sheet.locator("[data-sheet-input]")
    expect(delete).to_have_attribute("aria-disabled", "true")
    expect(field).to_have_attribute("placeholder", phrase)
    field.fill("DELETE")
    delete.evaluate("el => el.dispatchEvent(new MouseEvent('click', { bubbles: true, cancelable: true }))")
    page.wait_for_timeout(300)
    expect(sheet).to_be_visible()
    assert sent == []

    field.fill(f"  {phrase.lower()} ")
    expect(delete).to_have_attribute("aria-disabled", "false")
    with page.expect_request(lambda request: request.method == "DELETE" and request.url.endswith("/api/data")):
        delete.click()
    assert sent == [{"confirmation": "DELETE EVERYTHING"}]


def test_switching_an_account_off_or_revoking_a_link_takes_a_second_press(app: AppHarness) -> None:
    server = _signed_in(app, owner=True)
    page = app.page
    page.locator("#more").click()
    page.locator(f"{SHEET} button[data-id='owner-accounts']").click()
    friend = page.locator("[data-account-id='acct_friend']")
    expect(friend).to_be_visible()

    disable = friend.locator(".owner-action")
    disable.click()
    expect(disable).to_have_text("Press again to disable")
    assert not [call for call in server.calls if call.endswith("/disable")]
    expect(friend.locator(".owner-status")).to_have_text("Active")
    page.locator("#owner-accounts h2").click()
    disable.blur()
    expect(disable).to_have_text("Disable")

    invite = page.locator(".owner-invites .owner-row").first
    revoke = invite.locator(".owner-action")
    revoke.click()
    expect(revoke).to_have_text("Press again to revoke")
    assert not [call for call in server.calls if call.startswith("DELETE")]
    revoke.click()
    page.wait_for_function("count => document.querySelectorAll('.owner-invites .owner-row').length < count", arg=1)
    assert [call for call in server.calls if call.startswith("DELETE")]
    # The list is redrawn; the keyboard is not left on a button that no longer exists.
    expect(page.locator("#owner-accounts .owner-create")).to_be_focused()

    disable = page.locator("[data-account-id='acct_friend'] .owner-action")
    disable.click()
    disable.click()
    enable = page.locator("[data-account-id='acct_friend'] .owner-action")
    expect(enable).to_have_text("Enable")
    expect(enable).to_be_focused()


def test_the_most_patient_pause_says_it_waits_the_longest(app: AppHarness) -> None:
    page = app.page
    page.locator("#more").click()
    page.locator(f"{SHEET} button[data-id='voice']").click()

    expect(page.locator(f"{SHEET} button[data-id='extra_patient'] .od")).to_have_text(
        "Waits the longest, for long silences."
    )


def test_the_digest_reads_as_headings_and_lists_not_typed_bullets(app: AppHarness) -> None:
    _speak(app, "es", 320)
    stub_check_ins(app)
    app.api["/api/proactivity/digests"] = {"digests": [{
        "period_start": "2026-12-21", "period_end": "2026-12-28",
        "content": "Reflection digest\n• Las llamadas tarde y el poco sueño aparecieron cuatro noches seguidas.\n"
                   "• El domingo pesó menos.\n\nSuggested reading\n• Nada nuevo esta semana.",
    }]}
    open_check_ins(app)
    body = app.page.locator("#digest-list .digest-body")

    expect(body.locator("h4")).to_have_text(["Resumen de reflexiones", "Lecturas sugeridas"])
    expect(body.locator("li")).to_have_text([
        "Las llamadas tarde y el poco sueño aparecieron cuatro noches seguidas.", "El domingo pesó menos.",
        "Nada nuevo esta semana.",
    ])
    assert "•" not in body.inner_text()
    # A wrapped line hangs under its own words, not under the bullet.
    first = body.locator("li").first
    lines = first.evaluate(
        "el => { const range = document.createRange(); range.selectNodeContents(el);"
        " return [...new Set([...range.getClientRects()].map((rect) => Math.round(rect.left)))]; }"
    )
    assert len(lines) == 1, f"wrapped lines start at different edges: {lines}"
    assert app.page.evaluate("() => document.documentElement.scrollWidth <= innerWidth")


@pytest.mark.parametrize(("locale", "size"), [("en", (320, 568)), ("pt", (320, 568)), ("es", (390, 844)), ("pt", (390, 844))])
def test_a_menu_that_scrolls_says_so_without_giving_up_its_height(
    app: AppHarness, locale: str, size: tuple[int, int]
) -> None:
    """Ending exactly on a group's last row made the menu look finished; cutting a whole row
    away to show a peek cost a quarter of a small screen. A mark above Close says there is more."""
    page = app.page
    page.set_viewport_size({"width": size[0], "height": size[1]})
    stub_check_ins(app)
    page.evaluate("locale => I18n.setLocale(locale)", locale)
    page.locator("#more").click()
    expect(page.locator(f"{SHEET} button[data-id='memory']")).to_be_visible()
    page.wait_for_timeout(500)

    read = """() => {
      const sheet = document.querySelector('.sheet.show');
      const close = sheet.querySelector('.opt.ghost');
      const edge = close.getBoundingClientRect().top;
      const more = sheet.querySelector('.sheet-more');
      const mark = getComputedStyle(more, '::before');
      const labels = [...sheet.querySelectorAll('.opt-group-label')].map((label) => label.getBoundingClientRect());
      const tallest = Math.min(innerHeight * 0.88, 768);
      return { scrolls: sheet.scrollHeight > sheet.clientHeight + 1,
        mark: getComputedStyle(more).display !== 'none' && mark.content !== 'none' && parseFloat(mark.width) >= 20,
        on: Math.round(more.getBoundingClientRect().bottom - edge),
        close: document.elementFromPoint(innerWidth / 2, edge + 14) === close,
        size: [Math.round(more.getBoundingClientRect().width), Math.round(more.getBoundingClientRect().height)],
        top: sheet.scrollTop,
        given: Math.round(tallest - sheet.getBoundingClientRect().height),
        sliced: labels.filter((rect) => rect.top < edge - 0.5 && rect.bottom > edge + 0.5).length };
    }"""
    cut = page.evaluate(read)
    assert cut["scrolls"], f"the fixture no longer scrolls: {cut}"
    assert cut["mark"], f"nothing above Close says the menu goes on: {cut}"
    assert cut["sliced"] == 0, f"a group heading is cut through its letters: {cut}"
    assert cut["given"] <= 64, f"the menu gave up {cut['given']}px of a small screen: {cut}"

    # Its target stands on Close's edge and takes none of Close: a tap on the word still closes.
    assert abs(cut["on"]) <= 1, f"the mark's target is not just above Close: {cut}"
    assert cut["close"], f"the mark's target is not just above Close: {cut}"
    assert min(cut["size"]) >= 44, f"the mark is a small target: {cut}"
    # The mark is a control of its own: pressing it shows the next rows, and the menu stays open.
    page.locator(f"{SHEET} .sheet-more").click()
    page.wait_for_function("before => document.querySelector('.sheet.show')?.scrollTop > before", arg=cut["top"])
    expect(page.locator(SHEET)).to_be_visible()

    page.evaluate("() => { const s = document.querySelector('.sheet.show'); s.scrollTop = s.scrollHeight; }")
    page.wait_for_timeout(250)
    assert not page.evaluate(read)["mark"], "the mark still says there is more at the end of the menu"


@pytest.mark.parametrize(
    ("locale", "words", "tab"),
    [("en", "Notifications and schedule", "Reflections"), ("es", "Notificaciones y horarios", "Reflexiones"),
     ("pt", "Notificações e horários", "Reflexões")],
)
def test_reflections_holds_no_settings_and_one_control_opens_their_screen(
    app: AppHarness, locale: str, words: str, tab: str
) -> None:
    """Owner, 2026-12-29: the folded settings stood after what waits, what is coming and what was
    sent, and "that list will be large". Decided by the panel (Opus, Sol, Neon): the tab holds no
    settings; one control under the line that promises them opens the screen the menu opens."""
    _busy_reflections(app, locale)
    page = app.page
    control = page.locator("#memory-panel-outreach #reflections-schedule")
    expect(control).to_have_text(words)
    expect(control).to_be_in_viewport()
    box = control.bounding_box()
    assert box, box
    assert box["height"] >= 44, box
    assert box["x"] >= 0, box
    assert box["x"] + box["width"] <= 390, box
    expect(page.locator(".notification-settings")).to_be_hidden()
    expect(page.locator(".settings-toggle")).to_have_count(0)

    control.click()
    title = page.locator("#model-workspace .workspace-header h2")
    expect(title).to_have_text(words)
    expect(page.locator("#push-panel")).to_be_visible()
    expect(page.locator("#proactivity-channels form").first).to_be_visible()
    expect(page.locator("#pending-insights")).to_be_hidden()
    expect(page.locator("#memory-tabs")).to_be_hidden()

    back = page.locator("#model-workspace .workspace-header #reflections-return")
    expect(back).to_be_visible()
    size = back.bounding_box()
    assert size, size
    assert size["height"] >= 44, size
    back.click()
    expect(title).to_have_text(tab)
    expect(page.locator("#memory-tab-outreach")).to_have_attribute("aria-selected", "true")
    expect(page.locator("#pending-insights")).to_be_visible()
    expect(page.locator(".notification-settings")).to_be_hidden()
    expect(back).to_have_count(0)
    expect(control).to_be_focused()
    assert page.evaluate("() => document.documentElement.scrollWidth <= innerWidth")


def test_from_the_menu_reflections_then_its_settings_back_steps_one_screen_at_a_time(app: AppHarness) -> None:
    stub_check_ins(app)
    page = app.page
    page.locator("#more").click()
    page.locator(f"{SHEET} button[data-id='reflections']").click()
    page.locator("#reflections-schedule").click()
    expect(page.locator("#push-panel")).to_be_visible()
    # One Back on screen, and it goes to the tab this screen was opened from, not past it to the menu.
    expect(page.locator("#model-workspace .workspace-header button:visible").filter(has_text="Back")).to_have_count(1)
    page.locator("#reflections-return").click()
    expect(page.locator("#pending-insights")).to_be_visible()

    page.locator("#model-workspace [data-more-back]").click()
    expect(page.locator(f"{SHEET} button[data-id='reflections']")).to_be_focused()


def test_a_schedule_switched_off_on_its_screen_is_gone_from_coming_up_on_return(app: AppHarness) -> None:
    """The edit happens on another screen now: what it changes must be true when the person comes back."""
    _speak(app, "en", 390)
    soon = _job(id="soon", state="pending", topic="sleep", due_at="2026-12-30T16:00", delivered_at=None)
    stub_check_ins(app, channels=[_channel(channel="check_in", enabled=True, frequency="daily")], jobs=[soon])
    page = app.page
    page.evaluate("() => { setWorkspaceVisible(true); MemorySurface.select('outreach'); }")
    expect(page.locator("#upcoming-check-in .upcoming-when")).to_be_visible()

    page.locator("#reflections-schedule").click()
    app.api["/api/proactivity/check_in"] = {"channel": _channel(channel="check_in", enabled=False)}
    app.api["/api/proactivity/jobs"] = {"jobs": []}
    page.locator("#proactivity-channels .filter-chip[data-cadence='off']").click()
    expect(page.locator("#proactivity-channels [role='status']")).to_have_text("Saved")
    page.locator("#reflections-return").click()

    expect(page.locator("#upcoming-check-in")).to_have_text("Nothing is scheduled right now.")


def test_settings_that_did_not_load_still_say_so_in_reflections(app: AppHarness) -> None:
    """The tab shows no settings, but a schedule list that failed to load is not a silent failure."""
    _speak(app, "en", 390)
    stub_check_ins(app)
    app.break_endpoint("/api/proactivity", 500)
    page = app.page
    page.evaluate("() => { setWorkspaceVisible(true); MemorySurface.select('outreach'); }")

    retry = page.locator("#proactivity-channels button")
    expect(retry).to_have_text("Try again")
    expect(retry).to_be_visible()


def test_things_to_confirm_come_before_the_map_of_memories(app: AppHarness) -> None:
    _speak(app, "en", 390)
    stub_check_ins(app)
    app.api["/api/graph"] = {
        **app.api["/api/graph"],
        "nodes": [
            {"id": index, "type": kind, "statement": f"Memory {index}", "status": "proposed" if index < 2 else "observation",
             "confidence": 0.8, "last_seen": "2026-12-20T10:00:00+00:00", "evidence": []}
            for index, kind in enumerate(
                ["thought_record", "identity_fact", "preference", "strategy", "goal", "person", "value", "pattern",
                 "strength", "boundary", "thread", "routine"]
            )
        ],
    }
    page = app.page
    page.evaluate("() => { setWorkspaceVisible(true); MemorySurface.select('memories'); }")
    queue = page.locator("#review-queue")
    expect(queue).to_be_visible()

    tops = page.evaluate(
        "() => ['review-queue', 'model-graph'].map((id) => document.getElementById(id).getBoundingClientRect().top)"
    )
    assert tops[0] < tops[1], f"the map comes before what needs an answer: {tops}"
    # Every type's name stays inside the map, and the types are buttons a screen reader can reach.
    outside = page.evaluate(
        """() => { const box = document.getElementById('model-graph').getBoundingClientRect();
          return [...document.querySelectorAll('#model-graph .graph-label')].filter((label) => {
            const rect = label.getBoundingClientRect();
            return rect.left < box.left - 0.5 || rect.right > box.right + 0.5; }).map((label) => label.textContent); }"""
    )
    assert outside == [], f"type names run off the map: {outside}"
    assert page.locator("#model-graph").get_attribute("role") == "group"
    expect(page.locator("#model-graph").get_by_role("button", name="thought record, 1")).to_be_visible()


def test_each_channel_says_what_it_sends(app: AppHarness) -> None:
    _speak(app, "en", 390)
    stub_check_ins(app, channels=[
        _channel(channel=name, enabled=True, frequency="daily") for name in ("check_in", "greeting", "digest")
    ])
    open_check_ins(app)

    expect(app.page.locator("#proactivity-channels .channel-about")).to_have_text([
        "Asks how you are, about a topic if you set one.",
        "Offers one thing it noticed, for your opinion.",
        "A written summary of what came up.",
    ])
    expect(app.page.locator(".notification-settings")).not_to_contain_text("saved timezone")


@pytest.mark.parametrize(
    ("locale", "labels"),
    [
        ("en", ["Use past chats", "Recording vibration", "Unlock with fingerprint or face"]),
        ("es", ["Usar chats anteriores", "Vibración al grabar", "Desbloquear con huella o cara"]),
        ("pt", ["Usar conversas anteriores", "Vibração ao gravar", "Desbloquear com digital ou rosto"]),
    ],
)
def test_three_rows_say_what_they_do_not_what_they_are_made_of(
    app: AppHarness, locale: str, labels: list[str]
) -> None:
    """ "Search past chats" read as a search box; it is a permission for the companion."""
    app.api["/api/preferences"] = {
        "voice_speed": 1, "reading_comfort": "normal", "memory_search": "off",
        "tts_speed_supported": True, "memory_search_supported": True,
    }
    app.reopen()
    page = app.page
    page.evaluate("() => { window.TherapyAccountGate = { ...(window.TherapyAccountGate || {}), deviceUnlock: () => false }; }")
    page.evaluate("locale => I18n.setLocale(locale)", locale)
    page.locator("#more").click()

    shown = [page.locator(f"{SHEET} button[data-id='{row}'] .ot").inner_text()
             for row in ("memory-search", "haptic", "device-unlock")]
    assert shown == labels


@pytest.mark.parametrize(
    ("locale", "auto"),
    [("en", "Replies in the language you speak."), ("es", "Responde en el idioma en que hablas."),
     ("pt", "Responde no idioma em que você fala.")],
)
def test_the_reply_language_sheet_says_what_auto_does_and_names_languages_in_themselves(
    app: AppHarness, locale: str, auto: str
) -> None:
    page = app.page
    page.evaluate("locale => I18n.setLocale(locale)", locale)
    page.locator("#more").click()
    page.locator(f"{SHEET} button[data-id='language']").click()

    expect(page.locator(f"{SHEET} button[data-id='auto'] .od")).to_have_text(auto)
    names = [page.locator(f"{SHEET} button[data-id='{code}'] .ot").inner_text() for code in ("es", "en", "pt")]
    assert names == ["Español", "English", "Português"]


def test_back_starts_where_the_sheets_title_starts(app: AppHarness) -> None:
    page = app.page
    page.set_viewport_size({"width": 390, "height": 844})
    page.locator("#more").click()
    page.locator(f"{SHEET} button[data-id='appearance']").click()
    expect(page.locator(f"{SHEET} .sheet-back")).to_be_visible()
    page.wait_for_timeout(400)

    edges = page.evaluate(
        """() => { const sheet = document.querySelector('.sheet.show');
          const glyph = sheet.querySelector('.sheet-back svg use').getBoundingClientRect();
          const back = sheet.querySelector('.sheet-back').getBoundingClientRect();
          return [Math.round(glyph.left), Math.round(sheet.querySelector('h3').getBoundingClientRect().left),
                  Math.round(back.left - sheet.getBoundingClientRect().left), Math.round(back.height)]; }"""
    )
    assert abs(edges[0] - edges[1]) <= 2, f"Back's arrow is {edges[0] - edges[1]}px off the title's edge"
    assert edges[2] >= 0, f"Back left the sheet or shrank: {edges}"
    assert edges[3] >= 44, f"Back left the sheet or shrank: {edges}"


def test_a_sent_message_looks_like_something_to_open_and_is_ruled_straight(app: AppHarness) -> None:
    _speak(app, "en", 390)
    stub_check_ins(app, jobs=[
        _job(id=f"j{index}", state="delivered", session_id=f"s{index}", message=f"How did day {index} go?")
        for index in range(3)
    ])
    open_check_ins(app)
    rows = app.page.locator("#past-check-ins .check-in-entry-action")
    expect(rows.first).to_be_visible()

    looks = rows.evaluate_all(
        """rows => rows.map((row) => { const after = getComputedStyle(row, '::after');
          const style = getComputedStyle(row);
          return [after.content !== 'none' && parseFloat(after.width) >= 12, parseFloat(style.borderTopLeftRadius),
                  parseFloat(style.paddingRight) >= 24]; })"""
    )
    assert looks, looks
    assert all(look == [True, 0, True] for look in looks), looks


def test_a_scrolled_sheet_is_scrolled_by_a_drag_on_its_rows_not_closed(app: AppHarness) -> None:
    """Only the pinned head, or a sheet at its top, turns a downward drag into a dismissal."""
    page = app.page
    page.set_viewport_size({"width": 390, "height": 700})
    page.locator("#more").click()
    expect(page.locator(f"{SHEET} button[data-id='memory']")).to_be_visible()
    page.wait_for_timeout(400)

    drag = """async ([selector, scrolled]) => {
      const sheet = document.querySelector('.sheet.show');
      sheet.scrollTop = scrolled ? 200 : 0;
      await new Promise((resolve) => requestAnimationFrame(resolve));
      const target = [...sheet.querySelectorAll(selector)].find((el) => {
        const rect = el.getBoundingClientRect();
        return el.closest('.sheet-head')
          || (rect.top > sheet.getBoundingClientRect().top + 70 && rect.bottom < innerHeight - 90); });
      const rect = target.getBoundingClientRect();
      const at = (type, dy) => target.dispatchEvent(new PointerEvent(type, { bubbles: true, cancelable: true,
        pointerId: 7, pointerType: 'touch', isPrimary: true, button: 0, clientX: rect.left + 8, clientY: rect.top + 4 + dy }));
      sheet.setPointerCapture = () => {};
      at('pointerdown', 0); at('pointermove', 60); at('pointermove', 120); at('pointerup', 120);
      await new Promise((resolve) => setTimeout(resolve, 500));
      return Boolean(document.querySelector('.sheet.show'));
    }"""
    assert page.evaluate(drag, [".opt-group-label", True]), "a drag on a scrolled sheet's heading closed the menu"
    assert not page.evaluate(drag, [".sheet-head h3", True]), "the pinned head no longer dismisses"


_EDGE_CONTRAST = """(selector) => {
  const paint = (color) => { const c = document.createElement('canvas').getContext('2d');
    c.fillStyle = color; c.fillRect(0, 0, 1, 1); return [...c.getImageData(0, 0, 1, 1).data]; };
  const light = (rgb) => { const [r, g, b] = rgb.slice(0, 3).map((v) => { v /= 255;
    return v <= 0.03928 ? v / 12.92 : ((v + 0.055) / 1.055) ** 2.4; }); return 0.2126 * r + 0.7152 * g + 0.0722 * b; };
  const ground = (el) => { for (let at = el; at; at = at.parentElement) {
      const rgba = paint(getComputedStyle(at).backgroundColor); if (rgba[3] === 255) return rgba; } return [0, 0, 0, 255]; };
  return [...document.querySelectorAll(selector)].filter((el) => el.offsetParent).map((el) => {
    // A translucent outline is what it looks like over its ground, not its nominal colour.
    const under = ground(el.parentElement), edge = paint(getComputedStyle(el).borderTopColor);
    const seen = edge.slice(0, 3).map((value, at) => (value * edge[3] + under[at] * (255 - edge[3])) / 255);
    const a = light(seen), b = light(under);
    return Math.round(((Math.max(a, b) + 0.05) / (Math.min(a, b) + 0.05)) * 100) / 100; });
}"""


@pytest.mark.parametrize("theme", ["dark", "light"])
def test_an_unchosen_chip_still_looks_like_something_to_press(app: AppHarness, theme: str) -> None:
    """Off and Weekly beside a filled Daily were outlined at 1.23:1 in the dark."""
    _speak(app, "en", 390)
    stub_check_ins(app, channels=[_channel(channel="check_in", enabled=True, frequency="daily")])
    app.api["/api/graph"] = {
        **app.api["/api/graph"],
        "nodes": [{"id": 1, "type": "goal", "statement": "Sleep earlier", "status": "observation", "confidence": 0.8,
                   "last_seen": "2026-12-20T10:00:00+00:00", "evidence": []}],
    }
    app.page.evaluate("theme => { document.documentElement.dataset.theme = theme; }", theme)
    open_check_ins(app)

    edges = app.page.evaluate(_EDGE_CONTRAST, "#proactivity-channels .filter-chip[aria-pressed='false']")
    assert len(edges) == 2, f"unchosen cadence outlines against their card: {edges}"
    assert min(edges) >= 3, f"unchosen cadence outlines against their card: {edges}"
    app.page.evaluate("() => MemorySurface.select('memories')")
    status = app.page.evaluate(_EDGE_CONTRAST, "#graph-status-chips .filter-chip[aria-pressed='false']")
    assert status, f"unchosen status outlines: {status}"
    assert min(status) >= 3, f"unchosen status outlines: {status}"


def test_the_chosen_answer_is_no_taller_than_the_others(app: AppHarness) -> None:
    page = app.page
    page.locator("#more").click()
    page.locator(f"{SHEET} button[data-id='appearance']").click()
    expect(page.locator(f"{SHEET} [role='radio']")).to_have_count(2)

    heights = page.locator(f"{SHEET} [role='radio']").evaluate_all(
        "rows => rows.map((row) => row.getBoundingClientRect().height)"
    )
    assert abs(heights[0] - heights[1]) <= 0.5, f"the check mark stretches its row: {heights}"


def test_account_actions_sit_in_the_same_place_whatever_the_address_length(app: AppHarness) -> None:
    app.page.set_viewport_size({"width": 390, "height": 800})
    server = _signed_in(app, owner=True)
    base = server.accounts[0]
    server.accounts = [
        {**base, "id": "acct_short", "emails": ["ivan@example.org"], "owner": False},
        {**base, "id": "acct_long", "emails": ["diego.fernandez.alvarez@a-rather-long-domain.example"], "owner": False},
    ]
    page = app.page
    page.locator("#more").click()
    page.locator(f"{SHEET} button[data-id='owner-accounts']").click()
    expect(page.locator("[data-account-id='acct_long']")).to_be_visible()

    places = page.locator(".owner-people .owner-row").evaluate_all(
        """rows => rows.map((row) => { const box = row.getBoundingClientRect();
          const action = row.querySelector('.owner-action').getBoundingClientRect();
          const text = row.querySelector('.owner-text').getBoundingClientRect();
          return [Math.round(action.left - box.left), action.top >= text.bottom - 0.5, Math.round(action.height)]; })"""
    )
    assert places[0][:2] == places[1][:2], f"Disable moves with the address: {places}"
    assert places[0][1], f"Disable moves with the address: {places}"
    assert all(place[2] >= 44 for place in places), places
    assert page.evaluate("() => document.documentElement.scrollWidth <= innerWidth")


def test_memories_can_be_filtered_by_type_with_an_ordinary_control(app: AppHarness) -> None:
    """The map of types is a picture to many people and to every screen reader before it was a group."""
    _speak(app, "es", 390)
    stub_check_ins(app)
    kinds = ["goal", "goal", "person", "value"]
    app.api["/api/graph"] = {
        **app.api["/api/graph"],
        "nodes": [{"id": index, "type": kind, "statement": f"Recuerdo {index}", "status": "observation",
                   "confidence": 0.8, "last_seen": "2026-12-20T10:00:00+00:00", "evidence": []}
                  for index, kind in enumerate(kinds)],
    }
    page = app.page
    asked: list[str] = []
    page.on("request", lambda request: asked.append(request.url) if "/api/graph" in request.url else None)
    page.evaluate("() => { setWorkspaceVisible(true); MemorySurface.select('memories'); }")
    control = page.locator("#graph-type")
    expect(control).to_be_visible()
    expect(page.locator("label:has(#graph-type) > span")).to_have_text("Tipo")
    assert control.get_attribute("aria-hidden") is None
    assert control.get_attribute("tabindex") is None
    expect(control.locator("option").first).to_have_text("Todos los tipos")
    box = control.bounding_box()
    assert box, box
    assert box["height"] >= 44, box
    # On a phone it runs the width of its row, as the tabs and cards around it do.
    row = page.locator("label:has(#graph-type)").bounding_box()
    assert row, (box, row)
    assert abs(box["width"] - row["width"]) <= 1, (box, row)

    control.select_option("goal")
    page.wait_for_function("() => document.querySelector('#graph-type-active .filter-chip')")
    assert any("type=goal" in url for url in asked), asked
    expect(page.locator("#model-graph .graph-cluster[data-type='goal']")).to_have_attribute("aria-pressed", "true")
    page.locator("#graph-type-active .filter-chip").click()
    expect(control).to_have_value("")
    assert page.evaluate("() => document.documentElement.scrollWidth <= innerWidth")


def test_your_data_puts_what_a_person_controls_before_the_reading_sources(app: AppHarness) -> None:
    _speak(app, "en", 390)
    stub_check_ins(app)
    open_check_ins(app)
    app.page.evaluate("() => MemorySurface.select('data')")

    order = app.page.locator("[data-memory-panel='data'] > section > h3").all_inner_texts()
    assert order == ["What's stored", "Limits", "Export", "Import", "Research corpus", "Delete"], order


def test_a_mouse_drag_on_the_desktop_menu_does_not_close_it(app: AppHarness) -> None:
    """Selecting a description's words with the mouse is not a swipe."""
    page = app.page
    page.set_viewport_size({"width": 1280, "height": 800})
    page.locator("#more").click()
    title = page.locator(f"{SHEET} h3")
    expect(title).to_be_visible()
    page.wait_for_timeout(400)
    box = title.bounding_box()
    assert box
    page.mouse.move(box["x"] + 5, box["y"] + 5)
    page.mouse.down()
    page.mouse.move(box["x"] + 5, box["y"] + 160, steps=6)
    page.mouse.up()
    page.wait_for_timeout(500)

    expect(page.locator(SHEET)).to_be_visible()


@pytest.mark.parametrize(
    ("row", "probe", "about"),
    [
        ("sound", "() => window.Cues.sound === true", "A soft tone when a turn starts and ends."),
        ("haptic", "() => window.Cues.haptic === true", "A brief vibration when you press and release to talk."),
        ("debug", "() => voiceDebugOn()", "Shows every voice message status in words"),
    ],
)
def test_an_on_off_setting_is_switched_in_the_menu_itself(app: AppHarness, row: str, probe: str, about: str) -> None:
    """Opening a sheet to choose between On and Off was three steps for one."""
    page = app.page
    page.set_viewport_size({"width": 320, "height": 568})
    page.locator("#more").click()
    switch = page.locator(f"{SHEET} button[data-id='{row}']")
    switch.scroll_into_view_if_needed()
    expect(switch).to_have_attribute("role", "switch")
    expect(switch).to_have_attribute("aria-checked", "false")
    expect(switch.locator(".od")).to_contain_text(about)
    box = switch.bounding_box()
    assert box, box
    assert box["height"] >= 44, box

    switch.click()
    expect(switch).to_have_attribute("aria-checked", "true")
    expect(page.locator(f"{SHEET} #sheet-title")).to_have_text("More")
    expect(page.locator(f"{SHEET} .sheet-back")).to_be_hidden()
    expect(switch).to_be_focused()
    assert page.evaluate(probe) is True
    switch.press("Enter")
    expect(switch).to_have_attribute("aria-checked", "false")
    assert page.evaluate(probe) is False
    assert page.evaluate("() => document.documentElement.scrollWidth <= innerWidth")


def test_a_badge_keeps_its_distance_from_the_rows_title(app: AppHarness) -> None:
    """On desktop in Portuguese "Bloqueadas" touched the last letter of the title beside it."""
    page = app.page
    page.add_init_script(
        "Object.defineProperty(Notification, 'permission', { configurable: true, get: () => 'denied' });"
    )
    app.reopen()
    for size in ((1440, 900), (1280, 800), (320, 568)):
        page.set_viewport_size({"width": size[0], "height": size[1]})
        page.evaluate("() => I18n.setLocale('pt')")
        page.locator("#more").click()
        row = page.locator(f"{SHEET} button[data-id='notifications']")
        expect(row.locator(".ov")).to_have_text("Push bloqueado")
        # However long the badge, the title keeps the width its longest word needs.
        row.locator(".ov").evaluate("el => { el.textContent = 'Instale primeiro'; }")  # the longest real badge
        fits = row.locator(".ot").evaluate("el => [el.scrollWidth, el.clientWidth]")
        assert fits[0] <= fits[1] + 1, f"the title is squeezed by its badge at {size[0]}px: {fits}"
        row.locator(".ov").evaluate("el => { el.textContent = 'Bloqueadas'; }")
        gap = row.evaluate(
            """row => { const range = document.createRange(); range.selectNodeContents(row.querySelector('.ot'));
              const words = [...range.getClientRects()], badge = row.querySelector('.ov').getBoundingClientRect();
              const beside = words.filter((rect) => rect.bottom > badge.top && rect.top < badge.bottom);
              return beside.length ? Math.round(badge.left - Math.max(...beside.map((rect) => rect.right))) : 99; }"""
        )
        assert gap >= 8, f"the badge sits {gap}px from the title at {size[0]}px"
        page.keyboard.press("Escape")
        expect(page.locator(SHEET)).to_have_count(0)


def test_a_rows_description_reads_easily_in_the_dark(app: AppHarness) -> None:
    page = app.page
    page.evaluate("() => { document.documentElement.dataset.theme = 'dark'; }")
    page.locator("#more").click()
    expect(page.locator(f"{SHEET} button[data-id='memory'] .od")).to_be_visible()

    ratio = page.evaluate(
        """() => { const paint = (color) => { const c = document.createElement('canvas').getContext('2d');
            c.fillStyle = color; c.fillRect(0, 0, 1, 1); return [...c.getImageData(0, 0, 1, 1).data].slice(0, 3); };
          const light = (rgb) => { const [r, g, b] = rgb.map((v) => { v /= 255;
            return v <= 0.03928 ? v / 12.92 : ((v + 0.055) / 1.055) ** 2.4; }); return 0.2126 * r + 0.7152 * g + 0.0722 * b; };
          const row = document.querySelector(".sheet.show button[data-id='memory']");
          const a = light(paint(getComputedStyle(row.querySelector('.od')).color)), b = light(paint(getComputedStyle(row).backgroundColor));
          return (Math.max(a, b) + 0.05) / (Math.min(a, b) + 0.05); }"""
    )
    assert ratio >= 6.5, f"descriptions carry the menu's meaning at {ratio:.2f}:1"


@pytest.mark.parametrize("theme", ["dark", "light"])
def test_a_quiet_button_in_a_card_still_has_an_edge_that_can_be_seen(app: AppHarness, theme: str) -> None:
    """Not now, Send test notification, Decline: outlined at 1.6:1 in the dark."""
    _speak(app, "en", 390)
    stub_check_ins(app)
    app.api["/api/graph"] = {
        **app.api["/api/graph"],
        "pending_insights": [_reflection(id="ins-1", state="shown")],
    }
    _fake_push_subscription(app, subscribed=True)
    app.page.evaluate("theme => { document.documentElement.dataset.theme = theme; }", theme)
    open_check_ins(app)

    for selector in ("#pending-insights .item-actions button:not(.confirm):not(.danger)", "#push-test", "#push-unsubscribe"):
        edges = app.page.evaluate(_EDGE_CONTRAST, selector)
        assert edges, f"{selector} is outlined at {edges} against its card"
        assert min(edges) >= 3, f"{selector} is outlined at {edges} against its card"


@pytest.mark.parametrize(
    ("locale", "about"),
    [
        ("en", "More room between lines in messages, transcripts and notes."),
        ("es", "Más espacio entre líneas en mensajes, transcripciones y notas."),
        ("pt", "Mais espaço entre as linhas em mensagens, transcrições e notas."),
    ],
)
def test_text_spacing_says_what_it_changes(app: AppHarness, locale: str, about: str) -> None:
    page = app.page
    page.evaluate("locale => I18n.setLocale(locale)", locale)
    page.locator("#more").click()
    page.locator(f"{SHEET} button[data-id='reading-comfort']").click()

    expect(page.locator(f"{SHEET} .sub")).to_have_text(about)


def test_the_first_card_of_reflections_is_not_a_third_reflections_heading(app: AppHarness) -> None:
    _speak(app, "en", 390)
    stub_check_ins(app)
    open_check_ins(app)

    expect(app.page.locator("#model-workspace .workspace-header h2")).to_have_text("Reflections")
    expect(app.page.locator("#insights-heading")).to_have_text("Waiting for your answer")
    app.page.evaluate("() => I18n.setLocale('es')")
    expect(app.page.locator("#insights-heading")).to_have_text("Esperan tu respuesta")
    app.page.evaluate("() => I18n.setLocale('pt')")
    expect(app.page.locator("#insights-heading")).to_have_text("Esperando sua resposta")


def test_an_armed_account_action_is_said_aloud(app: AppHarness) -> None:
    _signed_in(app, owner=True)
    page = app.page
    page.locator("#more").click()
    page.locator(f"{SHEET} button[data-id='owner-accounts']").click()
    disable = page.locator("[data-account-id='acct_friend'] .owner-action")
    expect(disable).to_be_visible()
    status = page.locator("#owner-accounts .owner-live")
    expect(status).to_have_attribute("role", "status")
    before = disable.bounding_box()

    disable.click()
    expect(status).to_have_text("Press again to disable")
    after = disable.bounding_box()
    assert before, "arming the button moved it under the finger"
    assert after, "arming the button moved it under the finger"
    assert abs(after["y"] - before["y"]) < 1, "arming the button moved it under the finger"
    disable.blur()
    expect(status).to_have_text("")


def test_the_two_file_buttons_say_which_file_each_wants(app: AppHarness) -> None:
    _speak(app, "en", 390)
    stub_check_ins(app)
    open_check_ins(app)
    app.page.evaluate("() => MemorySurface.select('data')")

    expect(app.page.locator("label:has(#research-file) .file-button")).to_have_text("Choose a source file")
    expect(app.page.locator("label:has(#data-restore-file) .file-button")).to_have_text("Choose a backup file")


def test_tab_reaches_a_group_of_answers_once_and_the_arrows_walk_it(app: AppHarness) -> None:
    page = app.page
    page.locator("#more").click()
    page.locator(f"{SHEET} button[data-id='voice']").click()
    radios = page.locator(f"{SHEET} [role='radio']")
    expect(radios).to_have_count(4)

    stops = radios.evaluate_all("rows => rows.map((row) => row.tabIndex)")
    checked = radios.evaluate_all("rows => rows.map((row) => row.getAttribute('aria-checked') === 'true')")
    assert stops == [0 if on else -1 for on in checked], f"every answer is its own Tab stop: {stops}"
    start = page.evaluate("() => document.activeElement.dataset.id")
    page.keyboard.press("Tab")
    assert page.evaluate("() => document.activeElement.getAttribute('role')") != "radio"
    page.keyboard.press("Shift+Tab")
    assert page.evaluate("() => document.activeElement.dataset.id") == start
    page.keyboard.press("ArrowDown")
    assert page.evaluate("() => document.activeElement.getAttribute('role')") == "radio"
    moved = page.evaluate("() => document.activeElement.dataset.id")
    assert moved != start
    # The group's one Tab stop goes with the arrows: Tab leaves from where they stopped and comes back to it.
    assert radios.evaluate_all("rows => rows.filter((row) => row.tabIndex === 0).map((row) => row.dataset.id)") == [moved]
    page.keyboard.press("Tab")
    after = page.evaluate("() => document.activeElement.className")
    page.keyboard.press("Shift+Tab")
    assert page.evaluate("() => document.activeElement.dataset.id") == moved, f"Tab went to {after} and did not come back"



def test_a_choice_shows_in_the_menu_before_the_server_answers(app: AppHarness) -> None:
    """The menu stayed away until the save came back: on a slow line, a wait with nothing on screen."""
    app.api["/api/preferences"] = {
        "voice_timing": "normal", "voice_speed": 1, "reading_comfort": "normal", "memory_search": "off",
        "tts_speed_supported": True, "memory_search_supported": True,
    }
    app.reopen()
    page = app.page
    held: list[Route] = []

    def hold(route: Route) -> None:
        if route.request.method == "PATCH":
            held.append(route)
        else:
            route.fallback()

    page.route("**/api/preferences", hold)
    page.locator("#more").click()
    page.locator(f"{SHEET} button[data-id='voice-speed']").click()
    page.locator(f"{SHEET} button[data-id='1.15']").click()

    row = page.locator(f"{SHEET} button[data-id='voice-speed']")
    expect(row.locator(".ov")).to_have_text("Faster")
    expect(row).to_be_focused()
    assert len(held) == 1, "the save has not been answered yet"

    # A save that fails puts the old value back where the person is looking, and says so.
    held[0].fulfill(status=500, content_type="application/json", body="{}")
    expect(page.locator(".toast .msg")).to_have_text("That action did not finish. Try again.")
    expect(row.locator(".ov")).to_have_text("Normal")
    expect(page.locator(f"{SHEET} #sheet-title")).to_have_text("More")


_SWITCH_PAINT = """(id) => {
  const paint = (color) => { const c = document.createElement('canvas').getContext('2d');
    c.fillStyle = color; c.fillRect(0, 0, 1, 1); return [...c.getImageData(0, 0, 1, 1).data]; };
  const light = (rgb) => { const [r, g, b] = rgb.slice(0, 3).map((v) => { v /= 255;
    return v <= 0.03928 ? v / 12.92 : ((v + 0.055) / 1.055) ** 2.4; }); return 0.2126 * r + 0.7152 * g + 0.0722 * b; };
  const row = document.querySelector(`.sheet.show button[data-id='${id}']`);
  let under = [0, 0, 0, 255];
  for (let at = row; at; at = at.parentElement) {
    const rgba = paint(getComputedStyle(at).backgroundColor); if (rgba[3] === 255) { under = rgba; break; } }
  const track = getComputedStyle(row, '::after');
  const against = (color) => { const a = light(paint(color)), b = light(under);
    return Math.round(((Math.max(a, b) + 0.05) / (Math.min(a, b) + 0.05)) * 100) / 100; };
  const knob = /(?:rgba?|color)\\([^)]+\\)/.exec(track.backgroundImage)[0];
  return { fill: paint(track.backgroundColor)[3], edge: against(track.borderTopColor), knob: against(knob),
    heavy: knob === getComputedStyle(row).color };
}"""


@pytest.mark.parametrize("theme", ["dark", "light"])
def test_a_switch_that_is_off_is_an_empty_outline_not_a_dark_slab(app: AppHarness, theme: str) -> None:
    """Off was the heaviest thing in the light menu: a near-black knob on a dark grey track."""
    page = app.page
    page.set_viewport_size({"width": 390, "height": 844})
    page.evaluate("theme => { document.documentElement.dataset.theme = theme; }", theme)
    page.locator("#more").click()
    switch = page.locator(f"{SHEET} button[data-id='sound']")
    switch.scroll_into_view_if_needed()

    off = page.evaluate(_SWITCH_PAINT, "sound")
    assert off["fill"] == 0, f"an off track is filled or its knob is text-coloured: {off}"
    assert not off["heavy"], f"an off track is filled or its knob is text-coloured: {off}"
    assert off["edge"] >= 3, f"an off switch cannot be made out: {off}"
    assert off["knob"] >= 3, f"an off switch cannot be made out: {off}"
    # Under a pointer the row lightens: the switch still has to be made out against it.
    switch.hover()
    page.wait_for_timeout(300)
    over = page.evaluate(_SWITCH_PAINT, "sound")
    assert over["edge"] >= 3, f"an off switch fades under the pointer: {over}"
    assert over["knob"] >= 3, f"an off switch fades under the pointer: {over}"

    switch.click()
    expect(switch).to_have_attribute("aria-checked", "true")
    page.wait_for_timeout(600)
    on = page.evaluate(_SWITCH_PAINT, "sound")
    assert on["fill"] == 255, f"an on track is not filled: {on}"
    assert on["edge"] >= 3, f"an on track is not filled: {on}"


@pytest.mark.parametrize("push", ["default", "denied"])
@pytest.mark.parametrize("locale", ["en", "es", "pt"])
def test_the_desktop_menu_shows_every_row_at_once_in_each_language(app: AppHarness, locale: str, push: str) -> None:
    """Spanish alone scrolled at 1440x900: its longer lines pushed the last rows under Close. With
    push blocked the Notifications cell is at its tallest, and Sign out went under the fold again."""
    app.page.add_init_script(
        f"Object.defineProperty(Notification, 'permission', {{ configurable: true, get: () => '{push}' }});"
    )
    _signed_in_owner(app)
    page = app.page
    page.set_viewport_size({"width": 1440, "height": 900})
    page.evaluate("locale => I18n.setLocale(locale)", locale)
    page.locator("#more").click()
    expect(page.locator(f"{SHEET} button[data-id='crisis']")).to_be_visible()
    page.wait_for_timeout(600)

    spill = page.evaluate("() => { const s = document.querySelector('.sheet.show'); return s.scrollHeight - s.clientHeight; }")
    assert spill <= 0, f"the {locale} menu scrolls by {spill}px"


def test_using_past_chats_is_switched_in_its_row_and_a_failed_save_switches_it_back(app: AppHarness) -> None:
    """On or Off behind a sheet was three steps; the other on/off rows already switch in place."""
    app.api["/api/preferences"] = {
        "voice_speed": 1, "reading_comfort": "normal", "memory_search": "off",
        "tts_speed_supported": True, "memory_search_supported": True,
    }
    app.reopen()
    page = app.page
    held: list[Route] = []

    def hold(route: Route) -> None:
        if route.request.method == "PATCH":
            held.append(route)
        else:
            route.fallback()

    page.route("**/api/preferences", hold)
    page.locator("#more").click()
    row = page.locator(f"{SHEET} button[data-id='memory-search']")
    expect(row).to_have_attribute("role", "switch")
    expect(row).to_have_attribute("aria-checked", "false")
    expect(row.locator(".ov")).to_have_count(0)

    row.click()
    expect(row).to_have_attribute("aria-checked", "true")
    expect(page.locator(f"{SHEET} #sheet-title")).to_have_text("More")
    assert [route.request.post_data_json for route in held] == [{"memory_search": "on"}]

    held[0].fulfill(status=500, content_type="application/json", body="{}")
    expect(page.locator(".toast .msg")).to_have_text("That action did not finish. Try again.")
    expect(row).to_have_attribute("aria-checked", "false")


def test_a_schedule_that_did_not_save_offers_to_try_again_where_it_failed(app: AppHarness) -> None:
    """ "Not saved. Try again." named an action and offered nothing to press but the chip that just failed."""
    _speak(app, "en", 320)
    stub_check_ins(app, channels=[_channel(channel="check_in", enabled=True, frequency="weekly")])
    page = app.page
    puts: list[Any] = []
    failing = [True]

    def put(route: Route) -> None:
        if route.request.method != "PUT":
            route.fallback()
            return
        puts.append((route.request.post_data_json or {})["frequency"])
        if failing[0]:
            route.fulfill(status=500, json={})
        else:
            route.fulfill(json={"channel": _channel(channel="check_in")})

    page.route("**/api/proactivity/check_in", put)
    open_check_ins(app)
    form = page.locator("#proactivity-channels .channel-settings").first
    retry = form.get_by_role("button", name="Try again")
    expect(retry).to_be_hidden()

    form.locator(".filter-chip[data-cadence='daily']").click()
    expect(form.locator("[role='status']")).to_have_text("Not saved.")
    expect(retry).to_be_visible()
    box, card = retry.bounding_box(), form.bounding_box()
    assert box, box
    assert card, box
    assert box["height"] >= 44, box
    assert box["x"] >= card["x"], (box, card)
    assert box["x"] + box["width"] <= card["x"] + card["width"], (box, card)

    failing[0] = False
    retry.click()
    expect(form.locator("[role='status']")).to_have_text("Saved")
    expect(retry).to_be_hidden()
    assert puts == ["daily", "daily"]


@pytest.mark.parametrize(
    ("locale", "words"),
    [
        ("en", "Downloads all of your data as one JSON file you can keep or move to another device."),
        ("es", "Descarga todos tus datos en un archivo JSON que puedes guardar o llevar a otro dispositivo."),
        ("pt", "Baixa todos os seus dados como um único arquivo JSON que você pode guardar ou levar para outro dispositivo."),
    ],
)
def test_export_says_what_it_downloads_without_pointing_up_the_page(app: AppHarness, locale: str, words: str) -> None:
    """ "Everything above" stopped being true when the reading sources moved below Export."""
    assert app.page.evaluate("locale => { I18n.setLocale(locale); return I18n.t('exportDesc'); }", locale) == words


def test_a_group_of_answers_with_none_chosen_can_still_be_reached_by_tab(app: AppHarness) -> None:
    """One Tab stop on the chosen answer left a group with no chosen answer out of the Tab order."""
    page = app.page
    page.evaluate(
        "() => { void Sheet.open({ title: 'Pick one', cancelLabel: 'Cancel', options: ["
        "{ id: 'a', label: 'A', selected: false }, { id: 'b', label: 'B', selected: false }] }); }"
    )
    radios = page.locator(f"{SHEET} [role='radio']")
    expect(radios).to_have_count(2)

    assert radios.evaluate_all("rows => rows.map((row) => row.tabIndex)") == [0, -1]


def test_the_close_button_does_not_call_reflections_or_your_data_memory(app: AppHarness) -> None:
    stub_check_ins(app)
    page = app.page
    page.evaluate("() => setWorkspaceVisible(true)")
    names = {}
    for tab in ("memories", "outreach", "data"):
        page.evaluate("tab => MemorySurface.select(tab)", tab)
        names[tab] = page.locator("#model-close").get_attribute("aria-label")

    assert names == {"memories": "Close memory", "outreach": "Close", "data": "Close"}


@pytest.mark.parametrize(("locale", "later"), [("en", "For later"), ("es", "Para más tarde"), ("pt", "Para depois")])
def test_a_postponed_reflection_waits_below_the_ones_not_yet_answered(app: AppHarness, locale: str, later: str) -> None:
    """A reflection put off until Sunday led the "Waiting for your answer" card, as pressing as the rest."""
    _speak(app, locale, 390)
    stub_check_ins(app)
    until = (datetime.now(UTC) + timedelta(days=5)).isoformat()
    app.api["/api/graph"] = {
        **app.api["/api/graph"],
        "pending_insights": [
            _reflection(id="ins-later", state="snoozed", snoozed_until=until),
            _reflection(id="ins-now", state="shown", delivered_at=datetime.now(UTC).isoformat()),
        ],
    }
    open_check_ins(app)
    expect(app.page.locator("#pending-insights .reflection-card")).to_have_count(2)

    order = app.page.evaluate(
        "() => [...document.querySelectorAll('#pending-insights > *')].map((el) =>"
        " el.matches('.reflection-card') ? el.querySelector('[data-reflection-id], button')"
        "?.closest('.reflection-card').dataset.state : el.textContent)"
    )
    assert order == ["shown", later, "snoozed"], order


def _upcoming(app: AppHarness) -> None:
    _speak(app, "en", 390)
    stub_check_ins(
        app,
        channels=[_channel(channel="check_in", enabled=True)],
        jobs=[_job(id="soon", state="pending", topic="work stress", due_at=_SOON, delivered_at=None)],
    )


def test_skipping_a_check_in_cannot_be_pressed_twice_and_a_failure_is_said(app: AppHarness) -> None:
    """Skip this one and Not this topic sent their request and showed nothing: not that it was
    under way, and not that it failed."""
    _upcoming(app)
    page = app.page
    held: list[Route] = []
    page.route("**/api/proactivity/jobs/soon/suppress", lambda route: held.append(route))
    open_check_ins(app)
    skip, mute = page.locator(".upcoming-skip"), page.locator(".upcoming-mute")
    skip.click()
    expect(skip).to_be_disabled()
    expect(mute).to_be_disabled()
    assert len(held) == 1

    held[0].fulfill(status=500, json={})
    expect(page.locator(".toast .msg")).to_have_text("That action did not finish. Try again.")
    expect(skip).to_be_enabled()
    expect(mute).to_be_enabled()


def test_muting_a_topic_says_what_it_did_and_promises_no_undo_that_does_not_exist(app: AppHarness) -> None:
    """Not this topic changes a standing rule; it looked like skipping one message and said nothing."""
    _upcoming(app)
    app.api["/api/proactivity/topics/suppress"] = {"topic": "work stress", "cancelled": 1}
    open_check_ins(app)
    app.page.locator(".upcoming-mute").click()

    expect(app.page.locator(".toast .msg")).to_have_text(
        "Got it. I won't bring up “work stress” first."
    )


def test_an_empty_reflections_card_is_as_tight_below_its_line_as_above_its_heading(app: AppHarness) -> None:
    """Three cards with one line each stood twice as deep below the line as above the heading."""
    _speak(app, "pt", 390)
    stub_check_ins(app)
    open_check_ins(app)
    expect(app.page.locator("#past-check-ins > p")).to_be_visible()

    gaps = app.page.evaluate(
        """() => ['pending-insights', 'upcoming-check-in', 'past-check-ins'].map((id) => {
          const line = document.querySelector(`#${id} > p:only-child`);
          const card = line.closest('.workspace-card'), heading = card.querySelector('h3');
          const box = card.getBoundingClientRect();
          return [Math.round(heading.getBoundingClientRect().top - box.top),
                  Math.round(box.bottom - line.getBoundingClientRect().bottom)];
        })"""
    )
    assert all(abs(top - bottom) <= 2 for top, bottom in gaps), gaps


@pytest.mark.parametrize("locale", ["en", "es", "pt"])
def test_a_switch_does_not_also_say_in_words_that_it_starts_off(app: AppHarness, locale: str) -> None:
    """ "Off by default." under a switch that shows it is off: a line of every narrow row spent on it."""
    said = app.page.evaluate(
        "locale => { I18n.setLocale(locale);"
        " return ['recordingSoundDesc', 'recordingHapticDesc', 'debugNoticesDesc'].map((key) => I18n.t(key)); }",
        locale,
    )
    assert all(line.count(".") == 1 and not any(word in line for word in ("default", "defecto", "padrão"))
               for line in said), said


_HEAD_ROWS = """() => {
  const back = [...document.querySelectorAll('[data-more-back]')].find((el) => el.offsetParent);
  const head = back.parentElement, title = head.querySelector('h2');
  const close = [...head.querySelectorAll('button')].find((el) => el !== back && el.offsetParent);
  const b = back.getBoundingClientRect(), t = title.getBoundingClientRect(), c = close.getBoundingClientRect();
  const line = parseFloat(getComputedStyle(title).lineHeight);
  return { above: Math.round(t.top - b.bottom), lines: Math.round(t.height / line),
    closeOnBackRow: Math.abs((c.top + c.height / 2) - (b.top + b.height / 2)) <= 2
      && c.left - b.right > 40,
    startsLevel: Math.abs(Math.round(t.left - b.left)) <= 12, title: title.textContent };
}"""


@pytest.mark.parametrize("width", [320, 390])
@pytest.mark.parametrize("row", ["crisis", "notifications", "profile", "owner-accounts"])
def test_on_a_phone_back_stands_above_a_screens_title_as_it_does_on_a_sheet(
    app: AppHarness, row: str, width: int
) -> None:
    """Beside Back and the close button a title had half the width: "Crisis resources" and
    "Invitaciones y cuentas" broke over two lines at 320px, "Notifications and schedule" at 390px."""
    _signed_in_owner(app)
    stub_check_ins(app)
    page = app.page
    page.set_viewport_size({"width": width, "height": 640})
    page.evaluate("() => I18n.setLocale('es')")
    page.locator("#more").click()
    page.locator(f"{SHEET} button[data-id='{row}']").click()
    page.wait_for_function("() => [...document.querySelectorAll('[data-more-back]')].some((el) => el.offsetParent)")
    page.wait_for_timeout(400)

    head = page.evaluate(_HEAD_ROWS)
    assert head["above"] >= 0, f"Back is not on a line above the title: {head}"
    assert head["closeOnBackRow"], f"Back is not on a line above the title: {head}"
    assert head["lines"] == 1, f"the title does not run the header's width: {head}"
    assert head["startsLevel"], f"the title does not run the header's width: {head}"
    assert page.evaluate("() => document.documentElement.scrollWidth <= innerWidth")


@pytest.mark.parametrize(
    ("locale", "words"),
    [
        ("en", "Nothing is sent until you choose how often."),
        ("es", "No se envía nada hasta que elijas con qué frecuencia."),
        ("pt", "Nada é enviado até você escolher a frequência."),
    ],
)
def test_the_note_above_the_schedules_is_true_when_one_is_already_on(app: AppHarness, locale: str, words: str) -> None:
    """ "Each channel stays off until you turn it on" stood above channels set to Daily, in a word
    ("channel") the rest of the app never uses with a person."""
    assert app.page.evaluate("locale => { I18n.setLocale(locale); return I18n.t('proactivityPrivacy'); }", locale) == words


def test_coming_up_leaves_its_heading_room(app: AppHarness) -> None:
    _upcoming(app)
    open_check_ins(app)
    gap = app.page.evaluate(
        "() => document.querySelector('#upcoming-check-in .upcoming-when').getBoundingClientRect().top"
        " - document.getElementById('upcoming-check-in-heading').getBoundingClientRect().bottom"
    )
    assert gap >= 6, f"the line sits {gap}px under its heading"


def test_invites_keeps_the_keyboard_inside_once_its_lists_have_loaded(app: AppHarness) -> None:
    """Focus was put on Create invite link, which was switched off for the load a moment later:
    in a browser that blurs a disabled control, the keyboard was left on the page behind."""
    _signed_in_owner(app)
    page = app.page
    page.locator("#more").click()
    page.locator(f"{SHEET} button[data-id='owner-accounts']").click()
    expect(page.locator("[data-account-id='acct_friend']")).to_be_visible()
    # What a browser that blurs a disabled control leaves behind while the lists load.
    page.wait_for_timeout(200)

    where = page.evaluate(
        "() => { const at = document.activeElement, dialog = document.querySelector('dialog[open]');"
        " return [dialog.contains(at), at.tagName, at.disabled === true]; }"
    )
    assert where[0], f"the keyboard is at {where[1]}, outside the screen or on a dead control"
    assert not where[2], f"the keyboard is at {where[1]}, outside the screen or on a dead control"


@pytest.mark.parametrize(
    ("locale", "chips"),
    [("es", ["Desactivada", "Semanal", "Diaria"]), ("pt", ["Desligada", "Semanal", "Diária"])],
)
def test_the_three_answers_to_how_often_agree_with_each_other(app: AppHarness, locale: str, chips: list[str]) -> None:
    """ "Desactivado / Semanal / Diaria": one control, two genders."""
    _speak(app, locale, 390)
    stub_check_ins(app)
    open_check_ins(app)

    shown = app.page.locator("#proactivity-channels .channel-settings").first.locator(".filter-chip").all_text_contents()
    assert shown == chips


def test_on_a_phone_whats_stored_is_two_rows_that_start_together(app: AppHarness) -> None:
    """A two-line pill centred over a short one: the same kind of row, in two shapes."""
    _stub_workspace(app, claims=68, conversations=14)
    app.page.set_viewport_size({"width": 390, "height": 844})
    app.page.evaluate("() => I18n.setLocale('es')")
    _open_data_panel(app)
    app.page.wait_for_function("() => document.querySelectorAll('#stored-counts button').length >= 2")

    rows = app.page.evaluate(
        """() => { const wide = document.getElementById('stored-counts').getBoundingClientRect();
          return [...document.querySelectorAll('#stored-counts button')].map((row) => {
            const box = row.getBoundingClientRect(), range = document.createRange();
            range.selectNodeContents(row);
            const words = range.getBoundingClientRect();
            return [Math.round(wide.width - box.width), Math.round(words.left - box.left), Math.round(box.height)]; }); }"""
    )
    assert all(short <= 1 for short, _, _ in rows), f"rows of different widths: {rows}"
    assert len({indent for _, indent, _ in rows}) == 1, f"the rows' words start at different places: {rows}"
    assert all(height >= 44 for _, _, height in rows), rows


@pytest.mark.parametrize(("locale", "word"), [("en", "Refresh"), ("es", "Actualizar"), ("pt", "Atualizar")])
def test_a_reading_source_is_refreshed_not_reindexed(app: AppHarness, locale: str, word: str) -> None:
    """ "Reindex" and "indexed" are the machine's words for what a person sees as up to date."""
    assert app.page.evaluate("locale => { I18n.setLocale(locale); return I18n.t('reindex'); }", locale) == word


def test_a_device_that_cannot_vibrate_is_not_offered_recording_vibration(app: AppHarness) -> None:
    """On an iPhone, and in desktop Safari and Firefox, the switch turned on and nothing ever buzzed."""
    page = app.page
    page.locator("#more").click()
    expect(page.locator(f"{SHEET} button[data-id='haptic']")).to_have_count(1)
    page.locator(f"{SHEET} .opt.ghost").click()

    page.evaluate("() => Object.defineProperty(navigator, 'vibrate', { configurable: true, value: undefined })")
    page.locator("#more").click()
    expect(page.locator(f"{SHEET} button[data-id='sound']")).to_have_count(1)
    expect(page.locator(f"{SHEET} button[data-id='haptic']")).to_have_count(0)


def test_a_crisis_call_link_says_whom_it_calls_when_read_by_itself(app: AppHarness) -> None:
    """In a screen reader's list of links the two were "188" and "192": numbers with nobody behind them."""
    page = app.page
    app.api["/api/crisis-resources"] = _BRAZIL
    page.locator("#more").click()
    page.locator(f"{SHEET} button[data-id='crisis']").click()
    dialog = page.locator("#crisis-resources")
    expect(dialog.locator("#crisis-contacts a[href^='tel:']")).to_have_count(2)

    # Its name stays the number that is seen and pressed; whom it calls is its description.
    link = dialog.get_by_role("link", name="188", exact=True)
    expect(link).to_have_attribute("href", "tel:188")
    expect(link).to_have_accessible_description("CVV crisis support")


def _five_waiting(app: AppHarness, locale: str = "en") -> None:
    _speak(app, locale, 390)
    stub_check_ins(
        app,
        messages=[_waiting(id=f"m{n}", job_id=f"j{n}", about=f"Topic {n}") for n in range(5)],
        devices=1,
    )
    open_check_ins(app)


@pytest.mark.parametrize(
    ("locale", "more", "why"),
    [
        ("en", "Show 3 more messages", "No notification was sent for these. They waited for you here."),
        ("es", "Mostrar 3 mensajes más", "No se envió ninguna notificación para estos mensajes. Te esperaron aquí."),
        ("pt", "Mostrar mais 3 mensagens", "Nenhuma notificação foi enviada para estas mensagens. Elas esperaram por você aqui."),
    ],
)
def test_many_waiting_messages_show_the_two_newest_and_say_once_why_they_waited(
    app: AppHarness, locale: str, more: str, why: str
) -> None:
    """Seven messages stood between the reflections and the digest, each one repeating why it waited."""
    _five_waiting(app, locale)
    page = app.page
    cards = page.locator("#in-app-outreach .outreach-message")
    expect(cards).to_have_count(5)
    assert cards.evaluate_all("cards => cards.map((card) => card.offsetParent !== null)") == [True, True, False, False, False]
    expect(page.locator("#in-app-outreach .outreach-note")).to_have_text([why])
    button = page.locator("#in-app-outreach .outreach-more")
    expect(button).to_have_text(more)
    box = button.bounding_box()
    assert box, box
    assert box["height"] >= 44, box
    # Every card keeps what it could do.
    assert all(count >= 3 for count in cards.evaluate_all("cards => cards.map((card) => card.querySelectorAll('button').length)"))

    button.click()
    assert cards.evaluate_all("cards => cards.every((card) => card.offsetParent !== null)")
    expect(button).to_have_count(0)
    assert page.evaluate("() => document.activeElement.dataset.messageId") == "m2"


def test_one_or_two_waiting_messages_stay_as_they_were(app: AppHarness) -> None:
    _speak(app, "en", 390)
    stub_check_ins(app, messages=[_waiting(), _waiting(id="m2", job_id="j2")], devices=1)
    open_check_ins(app)
    page = app.page
    expect(page.locator("#in-app-outreach .outreach-message")).to_have_count(2)

    expect(page.locator("#in-app-outreach .outreach-message .outreach-note")).to_have_count(2)
    expect(page.locator("#in-app-outreach .outreach-more")).to_have_count(0)


def test_waiting_messages_keep_the_gap_every_card_keeps(app: AppHarness) -> None:
    """The first message that waited sat flush against the card above it."""
    _speak(app, "en", 390)
    stub_check_ins(app, messages=[_waiting()])
    app.api["/api/graph"] = {**app.api["/api/graph"], "pending_insights": [_reflection(id="ins-1", state="shown")]}
    open_check_ins(app)
    expect(app.page.locator("#in-app-outreach .outreach-message")).to_have_count(1)

    gap = app.page.evaluate(
        "() => document.getElementById('in-app-outreach').getBoundingClientRect().top"
        " - document.getElementById('pending-insights').closest('.workspace-card').getBoundingClientRect().bottom"
    )
    assert 14 <= gap <= 18, f"the messages start {gap}px under the card above"


def test_a_menu_left_open_while_the_phone_is_turned_keeps_its_title_on_screen(app: AppHarness) -> None:
    """The sheet's height was measured once, when it opened: turned on its side, a tall phone's
    sheet stood taller than the screen and its title and Back went off the top."""
    page = app.page
    page.set_viewport_size({"width": 390, "height": 844})
    page.evaluate("() => I18n.setLocale('pt')")
    page.locator("#more").click()
    expect(page.locator(f"{SHEET} button[data-id='crisis']")).to_be_visible()
    page.wait_for_timeout(400)

    page.set_viewport_size({"width": 844, "height": 390})
    page.wait_for_timeout(400)
    box = page.evaluate(
        "() => { const sheet = document.querySelector('.sheet.show').getBoundingClientRect();"
        " const title = document.querySelector('.sheet.show #sheet-title').getBoundingClientRect();"
        " return [Math.round(sheet.top), Math.round(title.top), Math.round(sheet.bottom), innerHeight]; }"
    )
    assert box[0] >= 0, f"sheet top, title top, sheet bottom, screen: {box}"
    assert box[1] >= 0, f"sheet top, title top, sheet bottom, screen: {box}"
    assert box[2] <= box[3] + 1, f"sheet top, title top, sheet bottom, screen: {box}"


def test_the_note_that_nothing_is_sent_goes_once_something_is_scheduled(app: AppHarness) -> None:
    """ "Nothing is sent until you choose how often" stood above a check-in set to Daily."""
    _speak(app, "en", 390)
    stub_check_ins(app, channels=[_channel(channel="check_in", enabled=False)])
    open_check_ins(app)
    note = app.page.locator(".notification-settings > p[data-i18n='proactivityPrivacy']")
    expect(note).to_be_visible()

    app.api["/api/proactivity/check_in"] = {"channel": _channel(channel="check_in", enabled=True)}
    app.page.locator("#proactivity-channels .filter-chip[data-cadence='daily']").click()
    expect(note).to_be_hidden()
    app.page.locator("#proactivity-channels .filter-chip[data-cadence='off']").click()
    expect(note).to_be_visible()


@pytest.mark.parametrize(("code", "name"), [("es", "Español"), ("pt", "Português"), ("en", "English")])
def test_the_reply_language_row_names_the_language_as_its_sheet_does(app: AppHarness, code: str, name: str) -> None:
    """The sheet said "Español"; the row that opens it said "Spanish"."""
    page = app.page
    page.evaluate(
        "code => { const select = document.getElementById('lang'); select.value = code;"
        " select.dispatchEvent(new Event('change')); }",
        code,
    )
    page.locator("#more").click()

    expect(page.locator(f"{SHEET} button[data-id='language'] .ov")).to_have_text(name)


@pytest.mark.parametrize("locale", ["en", "es", "pt"])
def test_skip_and_mute_are_called_the_same_on_a_waiting_card_and_under_coming_up(app: AppHarness, locale: str) -> None:
    """One tab, one pair of actions, two pairs of names: "Omitir este / No este tema" on a message
    that waited and "Saltar este / Este tema no" under Coming up."""
    names = app.page.evaluate(
        "locale => { I18n.setLocale(locale);"
        " return ['checkInSkip', 'skipThisOne', 'checkInMute', 'notThisTopic'].map((key) => I18n.t(key)); }",
        locale,
    )
    assert names[0] == names[1], names
    assert names[2] == names[3], names


@pytest.mark.parametrize(
    ("locale", "words"),
    [
        ("en", "Changes here save as you make them."),
        ("es", "Los cambios se guardan a medida que los haces."),
        ("pt", "As alterações são salvas à medida que você as faz."),
    ],
)
def test_the_schedules_say_that_they_save_by_themselves(app: AppHarness, locale: str, words: str) -> None:
    """No Save button and a "Saved" that fades in a second and a half: nothing said that an edit was kept."""
    _speak(app, locale, 390)
    stub_check_ins(app, channels=[_channel(channel="check_in", enabled=True, frequency="daily")])
    open_check_ins(app)

    expect(app.page.locator(".notification-settings .autosave-hint")).to_have_text(words)
    expect(app.page.locator(".notification-settings .autosave-hint")).to_be_visible()


def test_muting_a_topic_from_a_waiting_message_says_what_it_did_too(app: AppHarness) -> None:
    """Under Coming up the mute said what it did; on a message that waited, the same standing rule
    was set without a word."""
    _speak(app, "en", 390)
    stub_check_ins(app, messages=[_waiting(about="Running")])
    app.api["/api/proactivity/topics/suppress"] = {"cancelled": 1}
    app.api["/api/proactivity/in-app/m1/dismiss"] = {"dismissed": "m1"}
    open_check_ins(app)
    app.api["/api/proactivity/in-app"] = {"messages": []}
    app.page.locator("#in-app-outreach .outreach-message").get_by_role("button", name="Not this topic").click()

    expect(app.page.locator(".toast .msg")).to_have_text(
        "Got it. I won't bring up “Running” first."
    )


def test_a_selected_message_gets_its_own_explanation_back_when_the_group_shrinks(app: AppHarness) -> None:
    """Three waiting messages say once why they waited. When one goes and the selected card is
    kept as it stands, that card has to say it again: the shared line is gone."""
    _speak(app, "en", 390)
    three = [_waiting(id=f"m{n}", job_id=f"j{n}", about=f"Topic {n}") for n in range(3)]
    stub_check_ins(app, messages=three, devices=1)
    app.api["/api/proactivity/jobs/j0/message"] = three[0]
    open_check_ins(app)
    page = app.page
    page.evaluate("() => { loadWaiting('j0', () => true, () => {}); }")
    hero = page.locator("#in-app-outreach .outreach-message.check-in-hero[data-message-id='m0']")
    expect(hero).to_be_visible()
    expect(page.locator("#in-app-outreach > .outreach-note")).to_have_count(1)
    expect(hero.locator(".outreach-note")).to_have_count(0)

    app.api["/api/proactivity/in-app"] = {"messages": three[:2], "devices": 1}
    page.evaluate("() => { loadWaiting('j0', () => true, () => {}); }")
    expect(page.locator("#in-app-outreach .outreach-message")).to_have_count(2)
    expect(page.locator("#in-app-outreach > .outreach-note")).to_have_count(0)
    expect(hero).to_be_visible()
    expect(hero.locator(".outreach-note")).to_have_text("No notification was sent for this one. It waited for you here.")


@pytest.mark.parametrize("theme", ["dark", "light"])
def test_a_tab_that_is_not_chosen_still_has_an_edge(app: AppHarness, theme: str) -> None:
    """In the dark the two unchosen tabs had an outline too faint to see: they read as switched off."""
    _speak(app, "en", 390)
    stub_check_ins(app)
    app.page.evaluate("theme => { document.documentElement.dataset.theme = theme; }", theme)
    open_check_ins(app)

    edges = app.page.evaluate(_EDGE_CONTRAST, ".memory-tabs button[aria-selected='false']")
    assert len(edges) == 2, f"unchosen tabs are outlined at {edges}"
    assert min(edges) >= 3, f"unchosen tabs are outlined at {edges}"


@pytest.mark.parametrize(
    ("locale", "word"), [("en", "Conversations"), ("es", "Conversaciones"), ("pt", "Conversas")]
)
def test_limits_names_the_list_of_chats_as_the_app_does(app: AppHarness, locale: str, word: str) -> None:
    """ "Past chats stay in History": no screen in the app is called History."""
    said = app.page.evaluate("locale => { I18n.setLocale(locale); return I18n.t('limitsDesc'); }", locale)
    assert word in said, said
    assert not any(old in said for old in ("History", "Historial", "Histórico")), said
    # Nor does any other line send a person to a History that is not there.
    source = app.page.evaluate("() => fetch('/capture-v62/i18n.js').then((response) => response.text())")
    assert not any(old in source for old in ("in History", "el Historial", "no Histórico"))


def test_the_two_stored_rows_end_in_arrows_of_one_size(app: AppHarness) -> None:
    _stub_workspace(app, claims=68, conversations=14)
    app.page.set_viewport_size({"width": 390, "height": 844})
    app.page.evaluate("() => I18n.setLocale('es')")
    _open_data_panel(app)
    app.page.wait_for_function("() => document.querySelectorAll('#stored-counts button').length >= 2")

    widths = app.page.evaluate(
        "() => [...document.querySelectorAll('#stored-counts button')]"
        ".map((row) => Math.round(parseFloat(getComputedStyle(row, '::after').width)))"
    )
    assert len(set(widths)) == 1, widths
    assert widths[0] >= 12, widths


@pytest.mark.parametrize("width", [320, 390, 414])
@pytest.mark.parametrize("locale", ["pt", "es", "en"])
def test_on_a_small_phone_the_push_badge_sits_under_the_title_it_would_squeeze(
    app: AppHarness, locale: str, width: int
) -> None:
    """At 320px "Push bloqueado" beside "Notificações e horários" broke the title over two lines;
    at 390px "Notificaciones y horarios" still did. On a phone the badge has the line under the title."""
    page = app.page
    page.add_init_script(
        "Object.defineProperty(Notification, 'permission', { configurable: true, get: () => 'denied' });"
    )
    app.reopen()
    page.set_viewport_size({"width": width, "height": 844})
    page.evaluate("locale => I18n.setLocale(locale)", locale)
    page.locator("#more").click()
    row = page.locator(f"{SHEET} button[data-id='notifications']")
    expect(row.locator(".ov.badge")).to_be_visible()

    place = row.evaluate(
        """(row) => { const title = row.querySelector('.ot'), badge = row.querySelector('.ov');
          const t = title.getBoundingClientRect(), b = badge.getBoundingClientRect();
          const range = document.createRange(); range.selectNodeContents(title);
          return { lines: range.getClientRects().length, under: Math.round(b.top - t.bottom),
            level: Math.round(b.left - t.left), badge: badge.textContent }; }"""
    )
    assert place["lines"] == 1, f"the title is on {place['lines']} lines: {place}"
    assert place["under"] >= 0, f"the badge is not under the title: {place}"
    assert place["level"] == 0, f"the badge is not under the title: {place}"
    assert page.evaluate("() => document.documentElement.scrollWidth <= innerWidth")


def test_check_again_has_the_edge_the_other_push_buttons_have(app: AppHarness) -> None:
    """Send test notification and Turn off were given an outline that can be seen; Check again,
    which a blocked browser shows in their place, was left at 1.45:1 in the dark."""
    _speak(app, "en", 390)
    stub_check_ins(app)
    open_check_ins(app)

    edges = app.page.evaluate(
        "() => ['push-recheck', 'push-test'].map((id) => getComputedStyle(document.getElementById(id)).borderTopColor)"
    )
    assert edges[0] == edges[1], edges


def test_escape_leaves_the_memory_screen_as_its_close_button_does(app: AppHarness) -> None:
    """Every sheet and dialog closed on Escape; the screen behind Memories, Reflections and Your data did not."""
    stub_check_ins(app)
    page = app.page
    page.set_viewport_size({"width": 1280, "height": 800})
    page.locator("#more").click()
    page.locator(f"{SHEET} button[data-id='memory']").click()
    workspace = page.locator("#model-workspace")
    expect(workspace).to_be_visible()

    # A sheet opened over the screen takes Escape for itself.
    page.evaluate("() => { void Sheet.open({ title: 'Over', cancelLabel: 'Cancel', options: [{ id: 'a', label: 'A' }] }); }")
    expect(page.locator(SHEET)).to_be_visible()
    page.keyboard.press("Escape")
    expect(page.locator(SHEET)).to_have_count(0)
    expect(workspace).to_be_visible()

    page.keyboard.press("Escape")
    expect(workspace).to_be_hidden()
    expect(page.locator(SHEET)).to_have_count(0)


def test_cats_or_dogs_is_chosen_looking_at_the_two_faces(app: AppHarness) -> None:
    """ "Cats" and "Dogs" were two words: nothing showed what the companion would look like as either."""
    page = app.page
    page.locator("#more").click()
    page.locator(f"{SHEET} button[data-id='companion-animal']").click()
    cats = page.locator(f"{SHEET} button[data-id='cats'] img")
    dogs = page.locator(f"{SHEET} button[data-id='dogs'] img")
    expect(cats).to_be_visible()
    expect(dogs).to_be_visible()

    assert (cats.get_attribute("src") or "").endswith("/portrait-sm.webp"), cats.get_attribute("src")
    assert (dogs.get_attribute("src") or "").endswith("/portrait-sm-dog.webp"), dogs.get_attribute("src")
    page.wait_for_function(
        "() => [...document.querySelectorAll('.sheet.show .opt img')].every((img) => img.complete && img.naturalWidth > 0)"
    )
    sizes = page.evaluate(
        "() => [...document.querySelectorAll('.sheet.show .opt img')].map((img) => [img.offsetWidth, img.offsetHeight])"
    )
    assert sizes == [[44, 44], [44, 44]], sizes
    expect(page.locator(f"{SHEET} button[data-id='cats'] .ot")).to_have_text("Cats")


_STAR_CLASHES = """() => {
  const stars = [...document.querySelectorAll('#model-graph .graph-cluster')].map((star) => ({
    type: star.dataset.type,
    disc: star.querySelector('circle:not(.graph-hit)').getBoundingClientRect(),
    label: star.querySelector('.graph-label').getBoundingClientRect(),
  }));
  const hit = (a, b) => a.left < b.right - 1 && b.left < a.right - 1 && a.top < b.bottom - 1 && b.top < a.bottom - 1;
  const clashes = [];
  for (const a of stars) for (const b of stars) {
    if (a === b) continue;
    if (hit(a.label, b.disc)) clashes.push(`${a.type} label on ${b.type} star`);
    if (a.type < b.type && hit(a.label, b.label)) clashes.push(`${a.type} label on ${b.type} label`);
  }
  return [stars.length, clashes];
}"""


@pytest.mark.parametrize("kinds", [5, 6, 7, 8, 9])
@pytest.mark.parametrize("locale", ["pt", "es", "en"])
def test_on_a_phone_no_star_wears_its_name_across_another(app: AppHarness, locale: str, kinds: int) -> None:
    """With seven to nine types on the round orbit, the names along its sides ran into the next
    star: "ponto forte" on "valor", "padrão" on the star under it."""
    types = ["strength", "value", "identity_fact", "person", "pattern", "topic", "goal", "boundary", "strategy"][:kinds]
    _speak(app, locale, 390)
    stub_check_ins(app)
    app.api["/api/graph"] = {
        **app.api["/api/graph"],
        "nodes": [{"id": index, "type": kind, "statement": f"Memory {index}", "status": "observation",
                   "confidence": 0.8, "last_seen": "2026-12-20T10:00:00+00:00", "evidence": []}
                  for index, kind in enumerate(types)],
    }
    page = app.page
    page.evaluate("() => { setWorkspaceVisible(true); MemorySurface.select('memories'); }")
    page.wait_for_function("count => document.querySelectorAll('#model-graph .graph-cluster').length === count", arg=kinds)

    count, clashes = page.evaluate(_STAR_CLASHES)
    assert count == kinds, clashes
    assert clashes == [], clashes


@pytest.mark.parametrize("theme", ["dark", "light"])
def test_revoke_and_disable_have_an_edge_that_can_be_seen(app: AppHarness, theme: str) -> None:
    """Their words were clear and their outline was not: in the dark they read as loose text."""
    _signed_in_owner(app)
    page = app.page
    page.evaluate("theme => { document.documentElement.dataset.theme = theme; }", theme)
    page.locator("#more").click()
    page.locator(f"{SHEET} button[data-id='owner-accounts']").click()
    expect(page.locator("[data-account-id='acct_friend']")).to_be_visible()

    edges = page.evaluate(_EDGE_CONTRAST, ".owner-action")
    assert edges, f"account actions are outlined at {edges}"
    assert min(edges) >= 3, f"account actions are outlined at {edges}"


@pytest.mark.parametrize(("locale", "more"), [("en", "Show 3 more reflections"), ("es", "Mostrar 3 reflexiones más"), ("pt", "Mostrar mais 3 reflexões")])
def test_reflections_waiting_for_an_answer_show_two_and_fold_the_rest(app: AppHarness, locale: str, more: str) -> None:
    """Panel decision after the owner's "that list will be large": each card is a third of a phone
    screen, and this was the one list on the tab with no limit."""
    _busy_reflections(app, locale)
    page = app.page
    cards = page.locator("#pending-insights .reflection-card")
    expect(cards).to_have_count(5)
    assert cards.evaluate_all("cards => cards.map((card) => card.offsetParent !== null)") == [True, True, False, False, False]
    button = page.locator("#pending-insights .reflections-more")
    expect(button).to_have_text(more)
    box = button.bounding_box()
    assert box, box
    assert box["height"] >= 44, box

    button.click()
    assert cards.evaluate_all("cards => cards.every((card) => card.offsetParent !== null)")
    expect(button).to_have_count(0)
    assert page.evaluate("() => document.activeElement.classList.contains('reflection-card')")


def test_two_reflections_waiting_are_shown_as_they_were(app: AppHarness) -> None:
    _speak(app, "en", 390)
    stub_check_ins(app)
    app.api["/api/graph"] = {
        **app.api["/api/graph"],
        "pending_insights": [_reflection(id="ins-1", state="shown"), _reflection(id="ins-2", state="snoozed")],
    }
    open_check_ins(app)

    expect(app.page.locator("#pending-insights .reflection-card:visible")).to_have_count(2)
    expect(app.page.locator("#pending-insights .reflections-more")).to_have_count(0)


def test_a_failed_save_puts_its_switch_back_even_while_another_setting_is_saving(app: AppHarness) -> None:
    """Past chats switched on, its save still out; voice speed changed; the first save fails. The
    switch stayed on, on a setting that decides what the companion may look through."""
    app.api["/api/preferences"] = {
        "voice_speed": 1, "reading_comfort": "normal", "memory_search": "off",
        "tts_speed_supported": True, "memory_search_supported": True,
    }
    app.reopen()
    page = app.page
    held: list[Route] = []

    def hold(route: Route) -> None:
        if route.request.method == "PATCH":
            held.append(route)
        else:
            route.fallback()

    page.route("**/api/preferences", hold)
    page.locator("#more").click()
    switch = page.locator(f"{SHEET} button[data-id='memory-search']")
    switch.click()
    expect(switch).to_have_attribute("aria-checked", "true")
    page.locator(f"{SHEET} button[data-id='voice-speed']").click()
    page.locator(f"{SHEET} button[data-id='1.15']").click()
    expect(page.locator(f"{SHEET} button[data-id='voice-speed'] .ov")).to_have_text("Faster")
    assert len(held) == 2

    held[0].fulfill(status=500, content_type="application/json", body="{}")
    expect(page.locator(".toast .msg")).to_have_text("That action did not finish. Try again.")
    expect(switch).to_have_attribute("aria-checked", "false")
    held[1].fulfill(json={
        "voice_speed": 1.15, "reading_comfort": "normal", "memory_search": "off",
        "tts_speed_supported": True, "memory_search_supported": True,
    })
    page.wait_for_timeout(200)
    expect(switch).to_have_attribute("aria-checked", "false")
    expect(page.locator(f"{SHEET} button[data-id='voice-speed'] .ov")).to_have_text("Faster")
    assert page.evaluate("() => ConversationSettings.rows('', { switches: true }).find((row) => row.id === 'memory-search').on") is False


@pytest.mark.parametrize(
    ("locale", "words"),
    [
        ("en", "Blocked in this browser, so messages wait until you open the app."),
        ("es", "Bloqueado en este navegador, así que los mensajes esperan a que abras la app."),
        ("pt", "Bloqueado neste navegador, então as mensagens esperam você abrir o app."),
    ],
)
def test_the_line_under_push_blocked_agrees_with_its_badge(app: AppHarness, locale: str, words: str) -> None:
    """Under "Push bloqueado" the line began "Bloqueadas…", agreeing with a noun that was not there."""
    assert app.page.evaluate("locale => { I18n.setLocale(locale); return I18n.t('notificationsBlockedDesc'); }", locale) == words


def test_cats_and_dogs_sit_level_with_their_faces(app: AppHarness) -> None:
    """A persona row keeps room for a tagline; with none, the word sat above the middle of the portrait."""
    page = app.page
    page.locator("#more").click()
    page.locator(f"{SHEET} button[data-id='companion-animal']").click()
    expect(page.locator(f"{SHEET} button[data-id='cats'] img")).to_be_visible()

    off = page.evaluate(
        """() => [...document.querySelectorAll('.sheet.show .opt.persona')].map((row) => {
          const word = row.querySelector('.ot').getBoundingClientRect(), face = row.querySelector('img').getBoundingClientRect();
          return Math.round((word.top + word.height / 2) - (face.top + face.height / 2)); })"""
    )
    assert all(abs(gap) <= 2 for gap in off), off


def _to_the_settings_from_reflections(app: AppHarness) -> None:
    stub_check_ins(app)
    page = app.page
    page.locator("#more").click()
    page.locator(f"{SHEET} button[data-id='reflections']").click()
    page.locator("#reflections-schedule").click()
    expect(page.locator("#push-panel")).to_be_visible()


def test_the_phones_back_steps_from_the_settings_to_reflections_and_then_to_the_menu(app: AppHarness) -> None:
    """The screen's own Back returned to Reflections; the phone's Back jumped past it to the menu."""
    _to_the_settings_from_reflections(app)
    page = app.page

    page.go_back()
    expect(page.locator("#pending-insights")).to_be_visible()
    expect(page.locator(".notification-settings")).to_be_hidden()
    expect(page.locator("#reflections-return")).to_have_count(0)
    expect(page.locator("#reflections-schedule")).to_be_focused()

    page.go_back()
    expect(page.locator(f"{SHEET} #sheet-title")).to_have_text("More")
    expect(page.locator("#model-workspace")).to_be_hidden()
    page.go_back()
    expect(page.locator(SHEET)).to_have_count(0)


def test_after_the_screens_own_back_the_phones_back_goes_to_the_menu_once(app: AppHarness) -> None:
    _to_the_settings_from_reflections(app)
    page = app.page
    page.locator("#reflections-return").click()
    expect(page.locator("#pending-insights")).to_be_visible()

    page.go_back()
    expect(page.locator(f"{SHEET} #sheet-title")).to_have_text("More")
    page.go_back()
    expect(page.locator(SHEET)).to_have_count(0)
    expect(page.locator("#model-workspace")).to_be_hidden()


def test_closing_the_settings_opened_from_reflections_leaves_nothing_behind_for_back(app: AppHarness) -> None:
    _to_the_settings_from_reflections(app)
    page = app.page
    page.locator("#model-close").click()
    expect(page.locator("#model-workspace")).to_be_hidden()
    expect(page.locator(SHEET)).to_have_count(0)

    # The menu opens and closes as on a first visit: no step of the earlier one is left in history.
    page.locator("#more").click()
    expect(page.locator(f"{SHEET} #sheet-title")).to_have_text("More")
    page.go_back()
    expect(page.locator(SHEET)).to_have_count(0)
    expect(page.locator("#model-workspace")).to_be_hidden()


@pytest.mark.parametrize("row", ["crisis", "profile", "owner-accounts"])
def test_on_desktop_a_dialog_opens_where_the_menu_did(app: AppHarness, row: str) -> None:
    """The menu and its choice sheets centre on the conversation, beside the list of conversations;
    Crisis, Profile and Invites centred on the window, 160px to the left of where the menu had been."""
    _signed_in_owner(app)
    page = app.page
    page.set_viewport_size({"width": 1440, "height": 900})
    page.locator("#more").click()
    expect(page.locator(f"{SHEET} button[data-id='{row}']")).to_be_visible()
    page.wait_for_timeout(400)
    menu = page.evaluate("() => { const box = document.querySelector('.sheet.show').getBoundingClientRect();"
                         " return Math.round(box.left + box.width / 2); }")
    page.locator(f"{SHEET} button[data-id='{row}']").click()
    page.wait_for_function("() => document.querySelector('dialog[open]')")
    page.wait_for_timeout(400)

    dialog = page.evaluate("() => { const box = document.querySelector('dialog[open]').getBoundingClientRect();"
                           " return Math.round(box.left + box.width / 2); }")
    assert abs(dialog - menu) <= 2, f"the dialog's middle is at {dialog}px, the menu's was at {menu}px"


def test_the_arrow_that_shows_more_rows_does_not_glide_for_someone_who_asked_for_less_motion(app: AppHarness) -> None:
    page = app.page
    page.emulate_media(reduced_motion="reduce")
    page.set_viewport_size({"width": 320, "height": 568})
    page.locator("#more").click()
    expect(page.locator(f"{SHEET} .sheet-more")).to_be_visible()
    page.wait_for_timeout(400)

    moved = page.evaluate(
        "() => { const sheet = document.querySelector('.sheet.show'); sheet.querySelector('.sheet-more').click();"
        " return sheet.scrollTop; }"
    )
    assert moved > 0, "the rows are still gliding into place"


@pytest.mark.parametrize(
    ("locale", "words"),
    [("en", ["Show 3 more reflections", "Show 3 more messages"]),
     ("es", ["Mostrar 3 reflexiones más", "Mostrar 3 mensajes más"]),
     ("pt", ["Mostrar mais 3 reflexões", "Mostrar mais 3 mensagens"])],
)
def test_each_show_more_says_what_it_shows(app: AppHarness, locale: str, words: list[str]) -> None:
    """Two buttons one above the other both said "Show 3 more"."""
    _busy_reflections(app, locale)
    page = app.page

    expect(page.locator("#pending-insights .reflections-more")).to_have_text(words[0])
    expect(page.locator("#in-app-outreach .outreach-more")).to_have_text(words[1])
    assert page.evaluate("() => [I18n.plural('showMoreReflections', 1), I18n.plural('showMoreWaiting', 1)]") == {
        "en": ["Show 1 more reflection", "Show 1 more message"],
        "es": ["Mostrar 1 reflexión más", "Mostrar 1 mensaje más"],
        "pt": ["Mostrar mais 1 reflexão", "Mostrar mais 1 mensagem"],
    }[locale]


@pytest.mark.parametrize(("locale", "where"), [("en", "this device"), ("es", "este dispositivo"), ("pt", "este aparelho")])
def test_push_on_or_off_is_said_of_this_device(app: AppHarness, locale: str, where: str) -> None:
    """Push is a subscription of one browser. "Messages wait until you open the app" read as a
    promise about the account, to someone who has it on a phone and a laptop."""
    said = app.page.evaluate(
        "locale => { I18n.setLocale(locale);"
        " return ['menuPushOn', 'menuPushOff', 'pushOnConsequence', 'pushOffConsequence'].map((key) => I18n.t(key)); }",
        locale,
    )
    assert all(where in line for line in said), said


def test_a_file_button_has_the_corners_of_the_buttons_beside_it(app: AppHarness) -> None:
    """Choose a source file was a pill; Import locally, under it, a rounded rectangle."""
    _stub_workspace(app, claims=3, conversations=2)
    app.page.set_viewport_size({"width": 390, "height": 844})
    _open_data_panel(app)

    corners = app.page.evaluate(
        "() => [document.querySelector('label:has(#research-file) .file-button'),"
        " document.querySelector('#research-upload button[type=submit]')]"
        ".map((el) => getComputedStyle(el).borderTopLeftRadius)"
    )
    assert corners[0] == corners[1], corners


def _deployment_contacts(value: str, location: str = "BR") -> dict[str, Any]:
    return {
        "country": location, "location": location, "countries": [location], "directory": None,
        "contacts": [{"label": "Deployment support", "value": value}],
        "resources": f"Deployment support: {value}", "editing": "environment-only",
        "emergency_guidance": None, "detected_country": location, "country_override": None,
    }


def test_a_deployments_own_contacts_are_not_filed_under_the_visitors_country(app: AppHarness) -> None:
    """A UK helpline set by whoever runs the server stood under "Country: Brazil" for a visitor in Brazil."""
    page = app.page
    app.api["/api/crisis-resources"] = _deployment_contacts("+44 555-0100")
    page.locator("#more").click()
    page.locator(f"{SHEET} button[data-id='crisis']").click()
    expect(page.locator("#crisis-contacts li")).to_have_count(1)

    expect(page.locator("#crisis-country-now")).to_have_text("")


@pytest.mark.parametrize("width", [320, 390])
def test_a_long_contact_that_cannot_be_dialled_wraps_inside_its_row(app: AppHarness, width: int) -> None:
    """A configured contact may be an address of up to 300 characters; it was laid out as a pill that cannot shrink."""
    page = app.page
    page.set_viewport_size({"width": width, "height": 700})
    app.api["/api/crisis-resources"] = _deployment_contacts(
        "https://support.example.org/" + "find-someone-to-talk-to/" * 10, "CH",
    )
    page.locator("#more").click()
    page.locator(f"{SHEET} button[data-id='crisis']").click()
    expect(page.locator("#crisis-contacts .crisis-contact-number")).to_be_visible()

    boxes = page.evaluate(
        """() => {
          const dialog = document.querySelector('#crisis-resources');
          const row = dialog.querySelector('#crisis-contacts li').getBoundingClientRect();
          const value = dialog.querySelector('.crisis-contact-number').getBoundingClientRect();
          const name = dialog.querySelector('.crisis-contact-name').getBoundingClientRect();
          const frame = dialog.getBoundingClientRect();
          return { row: [row.left, row.right], value: [value.left, value.right], name: name.width,
                   frame: [frame.left, frame.right], scroll: dialog.scrollWidth - dialog.clientWidth };
        }"""
    )
    assert boxes["scroll"] <= 0, boxes
    assert boxes["row"][1] <= boxes["frame"][1] + 0.5, boxes
    assert boxes["row"][0] - 0.5 <= boxes["value"][0], boxes
    assert boxes["value"][1] <= boxes["row"][1] + 0.5, boxes
    assert boxes["name"] >= 120, f"the contact's name is squeezed to {boxes['name']}px"


def test_pressing_disable_twice_in_one_double_click_does_not_switch_the_account_off(app: AppHarness) -> None:
    """The second press confirms the first; the two clicks of one double-click are a single gesture."""
    server = _signed_in(app, owner=True)
    page = app.page
    page.locator("#more").click()
    page.locator(f"{SHEET} button[data-id='owner-accounts']").click()
    disable = page.locator("[data-account-id='acct_friend'] .owner-action")
    expect(disable).to_be_visible()

    disable.dblclick()
    page.wait_for_timeout(200)

    expect(disable).to_have_text("Press again to disable")
    assert not [call for call in server.calls if call.endswith("/disable")], server.calls
    disable.click()
    expect(page.locator("[data-account-id='acct_friend'] .owner-action")).to_have_text("Enable")


def test_an_account_action_that_finishes_does_not_pull_the_keyboard_from_where_it_went(app: AppHarness) -> None:
    """Disable confirmed, then Tab to Close while it saved: the answer threw focus back to the row."""
    _signed_in(app, owner=True)
    page = app.page
    held: list[Route] = []
    page.route("**/api/auth/accounts/*/disable", lambda route: held.append(route))
    page.locator("#more").click()
    page.locator(f"{SHEET} button[data-id='owner-accounts']").click()
    disable = page.locator("[data-account-id='acct_friend'] .owner-action")
    disable.click()
    disable.click()
    for _ in range(40):
        if held:
            break
        page.wait_for_timeout(50)
    close = page.locator("#owner-accounts .owner-close")
    close.focus()

    held[0].fallback()

    expect(page.locator("[data-account-id='acct_friend'] .owner-action")).to_have_text("Enable")
    expect(close).to_be_focused()


def test_enter_on_a_star_filters_as_a_tap_on_it_does(app: AppHarness) -> None:
    """The stars take the keyboard, but Enter on one that was not yet chosen did nothing."""
    _speak(app, "en", 390)
    stub_check_ins(app)
    app.api["/api/graph"] = {
        **app.api["/api/graph"],
        "nodes": [{"id": index, "type": kind, "statement": f"Memory {index}", "status": "observation",
                   "confidence": 0.8, "last_seen": "2026-12-20T10:00:00+00:00", "evidence": []}
                  for index, kind in enumerate(["goal", "goal", "person", "value"])],
    }
    page = app.page
    page.evaluate("() => { setWorkspaceVisible(true); MemorySurface.select('memories'); }")
    star = page.locator("#model-graph .graph-cluster[data-type='goal']")
    expect(star).to_be_visible()

    star.focus()
    page.keyboard.press("Enter")

    page.wait_for_function("() => document.querySelector('#graph-type-active .filter-chip')", timeout=3000)
    expect(page.locator("#graph-type")).to_have_value("goal")


def test_the_notifications_screen_is_named_notifications_to_a_screen_reader(app: AppHarness) -> None:
    """It was announced as the panel of the Reflections tab, a tab that screen does not show."""
    _speak(app, "en", 390)
    stub_check_ins(app)
    page = app.page
    page.locator("#more").click()
    page.locator(f"{SHEET} button[data-id='notifications']").click()
    expect(page.locator("#push-panel")).to_be_visible()

    panel = page.locator("#memory-panel-outreach")
    expect(panel).to_have_role("region")
    expect(panel).to_have_accessible_name("Notifications and schedule")
    page.evaluate("() => MemorySurface.select('outreach')")
    expect(panel).to_have_role("tabpanel")
    expect(panel).to_have_accessible_name("Reflections")


def _held_preferences(app: AppHarness) -> list[Route]:
    app.api["/api/preferences"] = {
        "voice_speed": 1, "reading_comfort": "normal", "memory_search": "off",
        "tts_speed_supported": True, "memory_search_supported": True,
    }
    app.reopen()
    held: list[Route] = []

    def hold(route: Route) -> None:
        if route.request.method == "PATCH":
            held.append(route)
        else:
            route.fallback()

    app.page.route("**/api/preferences", hold)
    return held


def _past_chats_on(page: Any) -> bool:
    return bool(page.evaluate(
        "() => ConversationSettings.rows('', { switches: true }).find((row) => row.id === 'memory-search').on"
    ))


def test_a_later_saves_answer_does_not_undo_a_setting_still_being_saved(app: AppHarness) -> None:
    """Past chats switched on, then voice speed changed; the speed's answer came first, written
    before the switch reached the server, and the menu took its "off" for the truth."""
    held = _held_preferences(app)
    page = app.page
    page.locator("#more").click()
    switch = page.locator(f"{SHEET} button[data-id='memory-search']")
    switch.click()
    page.locator(f"{SHEET} button[data-id='voice-speed']").click()
    page.locator(f"{SHEET} button[data-id='1.15']").click()
    expect(page.locator(f"{SHEET} button[data-id='voice-speed'] .ov")).to_have_text("Faster")
    assert len(held) == 2
    answer = {"reading_comfort": "normal", "tts_speed_supported": True, "memory_search_supported": True}

    held[1].fulfill(json={**answer, "voice_speed": 1.15, "memory_search": "off"})
    page.wait_for_timeout(150)
    held[0].fulfill(json={**answer, "voice_speed": 1, "memory_search": "on"})
    page.wait_for_timeout(150)

    assert _past_chats_on(page) is True
    expect(switch).to_have_attribute("aria-checked", "true")
    expect(page.locator(f"{SHEET} button[data-id='voice-speed'] .ov")).to_have_text("Faster")


def test_two_failed_presses_of_one_switch_leave_it_as_the_server_has_it(app: AppHarness) -> None:
    """On, then off again, and neither save arrives: the switch went back to "on", a value never saved."""
    held = _held_preferences(app)
    page = app.page
    page.locator("#more").click()
    switch = page.locator(f"{SHEET} button[data-id='memory-search']")
    switch.click()
    switch.click()
    assert len(held) == 2

    for route in held:
        route.fulfill(status=500, content_type="application/json", body="{}")
    page.wait_for_timeout(200)

    expect(switch).to_have_attribute("aria-checked", "false")
    assert _past_chats_on(page) is False


def test_the_birthday_switch_waits_for_its_save_before_it_takes_another_press(app: AppHarness) -> None:
    """Two presses in a slow moment sent two saves that could land in either order."""
    page = app.page
    held: list[Route] = []
    saved = {"name": "Ana", "birthday": "1990-05-17", "celebrate": True, "timezone": "UTC", "birthday_week": None}

    def profile(route: Route) -> None:
        if route.request.method == "PATCH":
            held.append(route)
        else:
            route.fulfill(json=saved)

    page.route("**/api/profile", profile)
    app.reopen()
    page.locator("#more").click()
    page.locator(f"{SHEET} button[data-id='profile']").click()
    switch = page.locator("#profile-dialog").get_by_role("switch", name="Birthday celebration")
    switch.click()
    expect(switch).to_have_attribute("aria-checked", "false")

    switch.click()
    page.wait_for_timeout(200)

    assert len(held) == 1, [route.request.post_data_json for route in held]
    expect(switch).to_have_attribute("aria-checked", "false")
    held[0].fulfill(json={**saved, "celebrate": False})
    expect(page.locator("#profile-dialog .profile-option [role='status']")).to_have_text("Saved")
    switch.click()
    expect(switch).to_have_attribute("aria-checked", "true")


def test_settings_that_load_on_a_second_try_leave_reflections_again(app: AppHarness) -> None:
    """The card shown for its retry stayed in Reflections after the retry worked, beside the control that opens it."""
    _speak(app, "en", 390)
    stub_check_ins(app)
    app.break_endpoint("/api/proactivity", 500)
    page = app.page
    page.evaluate("() => { setWorkspaceVisible(true); MemorySurface.select('outreach'); }")
    retry = page.locator("#proactivity-channels button")
    expect(retry).to_have_text("Try again")

    app.repair_endpoint("/api/proactivity")
    retry.click()

    expect(page.locator("#model-workspace .notification-settings")).to_be_hidden()
    expect(page.locator("#reflections-schedule")).to_be_visible()
