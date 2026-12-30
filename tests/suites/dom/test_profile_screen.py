"""Name and birthday on the real page and gate: asked after the PIN, edited in the menu.

Both clients run from a real origin with the account gate and the service worker.
"""

from __future__ import annotations

import json
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import UTC, date, datetime, timedelta

import pytest
from playwright.sync_api import BrowserContext, Page, Route, expect

from tests.suites.dom.test_one_unlock_per_launch import Origin
from tests.suites.dom.test_one_unlock_per_launch import origin as origin
from tests.suites.dom.test_one_unlock_per_launch import phone as phone

pytestmark = pytest.mark.dom

BLANK: dict[str, object] = {
    "name": None, "birthday": None, "celebrate": True, "timezone": "UTC", "birthday_week": None,
}
ANA = {**BLANK, "name": "Ana", "birthday": "1990-05-17"}
COPY = {
    "en": {
        "title": "About you", "name": "What do you like to be called?", "birthday": "When is your birthday?",
        "where": "Profile", "crisis": "Crisis resources", "option": "Birthday celebration",
        "wrong_date": "Check the day, month and year.", "no_name": "Write what you like to be called.",
        "not_saved": "I couldn't save this. You can go in now, and I'll ask again next time.",
    },
    "es": {
        "title": "Sobre ti", "name": "¿Cómo te gusta que te llamen?", "birthday": "¿Cuándo es tu cumpleaños?",
        "where": "Perfil", "crisis": "Ayuda en crisis", "option": "Celebración de cumpleaños",
        "wrong_date": "Revisa el día, el mes y el año.", "no_name": "Escribe cómo te gusta que te llamen.",
        "not_saved": "No pude guardarlo. Puedes entrar ahora y te lo preguntaré la próxima vez.",
    },
    "pt": {
        "title": "Sobre você", "name": "Como você gosta que te chamem?", "birthday": "Quando é seu aniversário?",
        "where": "Perfil", "crisis": "Ajuda em crise", "option": "Comemoração de aniversário",
        "wrong_date": "Confira o dia, o mês e o ano.", "no_name": "Escreva como você gosta que te chamem.",
        "not_saved": "Não consegui salvar. Você pode entrar agora, e eu pergunto de novo na próxima vez.",
    },
}


@dataclass
class Person:
    """What the server knows of the person, and how it answers for them."""

    saved: dict[str, object] = field(default_factory=lambda: dict(BLANK))
    asked: int = 0
    patches: list[dict[str, object]] = field(default_factory=list[dict[str, object]])
    get_status: int = 200
    patch_status: int = 200
    hold_get: bool = False

    def answer(self, route: Route) -> None:
        if route.request.method == "PATCH":
            body = json.loads(route.request.post_data or "{}")
            self.patches.append(body)
            if self.patch_status == 0:
                route.abort()
                return
            if self.patch_status == 200:
                self.saved.update(body)
            route.fulfill(status=self.patch_status, json=self.saved)
            return
        self.asked += 1
        if not self.hold_get:
            route.fulfill(status=self.get_status, json=self.saved)


@pytest.fixture
def person(phone: BrowserContext, origin: Origin) -> Person:
    known = Person()
    phone.route("**/api/profile", known.answer)
    # The first installed page met somebody who had answered.
    page = phone.new_page()
    page.goto(origin.url + "manifest.webmanifest")
    page.evaluate("localStorage.clear()")
    page.close()
    return known


def _open(phone: BrowserContext, origin: Origin, *, width: int = 390, language: str = "en") -> Page:
    page = phone.new_page()
    page.add_init_script(f"localStorage.setItem('uiLanguage', '{language}')")
    page.set_viewport_size({"width": width, "height": 800})
    page.goto(origin.url + "?launch=installed")
    expect(page.locator("#therapy-lock-pin input")).to_be_visible(timeout=15000)
    return page


def _unlock(page: Page) -> None:
    page.locator("#therapy-lock-pin input").fill("1234")
    page.locator("#therapy-lock-pin input").press("Enter")


def _fill(page: Page, name: str, born: str) -> None:
    year, month, day = born.split("-")
    page.locator(".profile-form [name=name]").fill(name)
    page.locator(".profile-form [name=day]").fill(str(int(day)))
    page.locator(".profile-form [name=month]").select_option(str(int(month)))
    page.locator(".profile-form [name=year]").fill(year)


def _save(page: Page) -> None:
    page.locator(".profile-form [type=submit]").click()


def test_the_questions_follow_the_pin_and_end_once_answered(
    phone: BrowserContext, origin: Origin, person: Person,
) -> None:
    page = _open(phone, origin)
    page.wait_for_timeout(300)
    assert person.asked == 0, "the PIN waited behind a request for the profile"
    _unlock(page)
    ask = page.locator("#profile-ask")
    expect(ask).to_be_visible()
    expect(page.locator("#mic")).to_be_hidden()
    page.keyboard.press("Escape")
    expect(ask).to_be_visible()
    assert ask.get_by_role("button").all_inner_texts() == ["Save", "Crisis resources"], "nothing skips the questions"

    _fill(page, "  Ana ", "1990-05-17")
    page.wait_for_function("!document.querySelector('[data-gate-leaving]')")
    _save(page)
    expect(page.locator("#mic")).to_be_visible()
    expect(ask).to_have_count(0)
    expect(page.locator("[data-gate-leaving]")).to_have_count(0)
    assert person.patches == [{"name": "Ana", "birthday": "1990-05-17"}]

    # From now on the chat never waits for them.
    page.close()
    person.hold_get = True
    page = _open(phone, origin)
    _unlock(page)
    expect(page.locator("#mic")).to_be_visible(timeout=2000)
    expect(page.locator("#profile-ask")).to_have_count(0)


@pytest.mark.parametrize("status", [0, 500])
def test_a_failed_save_lets_the_person_in_and_asks_at_the_next_opening(
    phone: BrowserContext, origin: Origin, person: Person, status: int,
) -> None:
    person.patch_status = status
    page = _open(phone, origin, language="pt")
    _unlock(page)
    go_in = page.locator(".profile-continue")
    expect(page.locator("#profile-ask")).to_be_visible()
    expect(go_in).to_have_count(0)
    _fill(page, "Ana", "1990-05-17")
    _save(page)
    expect(page.get_by_role("alert").filter(has_text=COPY["pt"]["not_saved"])).to_be_visible()
    go_in.click()
    expect(page.locator("#mic")).to_be_visible()
    page.close()

    person.patch_status = 200
    page = _open(phone, origin)
    _unlock(page)
    expect(page.locator("#profile-ask")).to_be_visible()


@pytest.mark.parametrize("silent", [False, True])
def test_a_server_that_cannot_say_keeps_nobody_waiting(
    phone: BrowserContext, origin: Origin, person: Person, silent: bool,
) -> None:
    person.get_status, person.hold_get = 404, silent
    page = _open(phone, origin)
    _unlock(page)
    expect(page.locator("#mic")).to_be_visible(timeout=6000)
    expect(page.locator("#profile-ask")).to_have_count(0)


def test_only_impossible_answers_are_refused(phone: BrowserContext, origin: Origin, person: Person) -> None:
    person.patch_status = 500
    page = _open(phone, origin)
    _unlock(page)
    expect(page.locator("#profile-ask")).to_be_visible()
    today = datetime.now(UTC).date()
    message = page.locator(".profile-message")

    _fill(page, "   ", "1990-05-17")
    _save(page)
    expect(message).to_have_text(COPY["en"]["no_name"])
    expect(page.locator("[name=name]")).to_be_focused()
    for born in (
        "1990-02-30", "1991-02-29", "1990-04-31",
        (today + timedelta(days=2)).isoformat(),
        (today.replace(year=today.year - 120, day=min(today.day, 28)) - timedelta(days=2)).isoformat(),
        "0090-05-17",
    ):
        _fill(page, "Ana", born)
        _save(page)
        expect(message).to_have_text(COPY["en"]["wrong_date"])
        assert page.locator("[name=day]").get_attribute("aria-invalid") == "true", born
    page.locator("[name=year]").fill("90")
    _save(page)
    expect(message).to_have_text(COPY["en"]["wrong_date"])
    assert person.patches == []

    for born in ((today - timedelta(days=3)).isoformat(), date(today.year - 119, 1, 2).isoformat(), "1992-02-29"):
        _fill(page, "Ana", born)
        with page.expect_response("**/api/profile"):
            _save(page)
        assert person.patches[-1] == {"name": "Ana", "birthday": born}


def test_crisis_help_opens_over_the_questions_and_returns_to_them(
    phone: BrowserContext, origin: Origin, person: Person,
) -> None:
    del person
    page = _open(phone, origin, width=320)
    _unlock(page)
    page.locator("#profile-ask").get_by_role("button", name="Crisis resources").click()
    crisis = page.locator("#crisis-resources")
    expect(crisis).to_be_visible()
    crisis.locator(".dialog-close").click()
    expect(crisis).to_be_hidden()
    expect(page.locator("#profile-ask")).to_be_visible()


def test_a_lock_while_the_questions_are_open_asks_for_the_pin_first(
    phone: BrowserContext, origin: Origin, person: Person,
) -> None:
    del person
    page = _open(phone, origin)
    _unlock(page)
    expect(page.locator("#profile-ask")).to_be_visible()
    origin.locked = True
    page.evaluate("new BroadcastChannel('therapy-lock').postMessage('locked')")
    expect(page.locator("#therapy-lock[open]")).to_be_visible()
    expect(page.locator("#profile-ask")).to_have_count(0)
    _unlock(page)
    expect(page.locator("#profile-ask")).to_be_visible()


# Every element inside its own container, no text cut, nothing off the screen.
_LAYOUT = """(root) => {
  const issues = [];
  const box = root.getBoundingClientRect();
  if (document.documentElement.scrollWidth > innerWidth) issues.push('page scrolls sideways');
  if (root.scrollWidth > root.clientWidth) issues.push('dialog scrolls sideways');
  for (const child of root.querySelectorAll('*')) {
    if (['OPTION', 'use'].includes(child.tagName)) continue;
    const a = child.getBoundingClientRect(), b = child.parentElement.getBoundingClientRect();
    if (!a.width) continue;
    if (a.left < b.left - 1 || a.right > b.right + 1 || a.right > box.right + 1) issues.push([child.tagName, child.className, a.left, a.right, b.left, b.right]);
    if (child.children.length === 0 && child.name !== 'name' && child.scrollWidth > child.clientWidth + 1 && child.clientWidth) issues.push(['cut', child.tagName, child.textContent]);
  }
  const month = root.querySelector('select');
  const style = getComputedStyle(month), pen = document.createElement('canvas').getContext('2d');
  pen.font = style.font;
  const longest = Math.max(...[...month.options].map(option => pen.measureText(option.text).width));
  const room = month.clientWidth - parseFloat(style.paddingLeft) - parseFloat(style.paddingRight) - 20;
  if (longest > room) issues.push(['month is cut', longest, room]);
  for (const control of root.querySelectorAll('input, select, button')) {
    if (control.getBoundingClientRect().height < 44) issues.push(['small target', control.name || control.textContent]);
    if (control.matches('input, select') && parseFloat(getComputedStyle(control).fontSize) < 16) issues.push('iOS would zoom in');
  }
  return issues;
}"""


@pytest.mark.parametrize("language", ["en", "es", "pt"])
def test_the_screen_and_the_profile_fit_every_phone(
    phone: BrowserContext, origin: Origin, person: Person, language: str,
) -> None:
    copy = COPY[language]
    person.patch_status = 500
    page = _open(phone, origin, language=language)
    _unlock(page)
    ask = page.locator("#profile-ask")
    expect(ask.get_by_role("heading")).to_have_text(copy["title"])
    expect(ask.get_by_text(copy["name"])).to_be_visible()
    expect(ask.get_by_text(copy["birthday"])).to_be_visible()
    expect(ask.locator("> p").first).to_contain_text(copy["where"])
    expect(ask.get_by_role("button", name=copy["crisis"])).to_be_visible()

    def check(selector: str) -> None:
        for width, scale in ((320, 100), (360, 100), (390, 100), (414, 100), (320, 125)):
            page.set_viewport_size({"width": width, "height": 800})
            page.evaluate("scale => { document.documentElement.style.fontSize = scale + '%'; }", scale)
            assert page.locator(selector).evaluate(_LAYOUT) == [], (selector, width, scale)
        page.evaluate("document.documentElement.style.fontSize = ''")

    check("#profile-ask")
    _fill(page, "Maximiliana Wolfeschlegelsteinhausenberg"[:40], "1990-09-17")
    _save(page)
    expect(page.locator(".profile-continue")).to_be_visible()
    check("#profile-ask")
    person.patch_status = 200
    _save(page)
    expect(page.locator("#mic")).to_be_visible()

    page.locator("#more").click()
    page.locator('.sheet.show [data-id="profile"]').click()
    expect(page.locator("#profile-dialog").get_by_role("heading")).to_have_text(copy["where"])
    check("#profile-dialog")


def _menu_row(page: Page, name: str) -> Callable[[str], None]:
    row = page.locator(f'.sheet.show [data-id="{name}"]')
    return lambda value: expect(row.locator(".ov")).to_have_text(value)


def test_the_menu_edits_the_answers_and_turns_the_celebration_off(
    phone: BrowserContext, origin: Origin, person: Person,
) -> None:
    now = datetime.now(UTC)
    person.saved = {**ANA, "birthday_week": [(now - timedelta(days=1)).isoformat(), (now + timedelta(days=6)).isoformat()]}
    page = _open(phone, origin)
    _unlock(page)
    expect(page.locator("#mic")).to_be_visible()
    page.wait_for_function("Companion.avatarSmUrl().includes('-birthday')")

    page.locator("#more").click()
    _menu_row(page, "profile")("Ana")
    page.locator('.sheet.show [data-id="profile"]').click()
    form = page.locator("#profile-dialog .profile-form")
    assert form.locator("[name=name]").input_value() == "Ana"
    assert [form.locator(f"[name={part}]").input_value() for part in ("day", "month", "year")] == ["17", "5", "1990"]
    assert form.locator("input, select").count() == 4, "only the name and the birthday"
    _fill(page, "Nita", "1991-06-18")
    _save(page)
    _menu_row(page, "profile")("Nita")
    assert person.patches == [{"name": "Nita", "birthday": "1991-06-18"}]

    # The celebration is switched where the birthday is, and saves by itself.
    page.locator('.sheet.show [data-id="profile"]').click()
    celebration = page.locator("#profile-dialog").get_by_role("switch", name=COPY["en"]["option"])
    expect(celebration).to_have_attribute("aria-checked", "true")
    expect(page.locator("#profile-dialog .profile-option")).to_contain_text("On by default")
    person.saved["birthday_week"] = None
    celebration.click()
    expect(celebration).to_have_attribute("aria-checked", "false")
    page.wait_for_function("!Companion.avatarSmUrl().includes('-birthday')")
    assert person.patches[-1] == {"celebrate": False}


def test_a_failed_edit_says_so_and_keeps_the_words(phone: BrowserContext, origin: Origin, person: Person) -> None:
    person.saved = dict(ANA)
    page = _open(phone, origin)
    _unlock(page)
    page.wait_for_function("TherapyProfile.row('profile').value === 'Ana'")
    person.patch_status = 500
    page.locator("#more").click()
    page.locator('.sheet.show [data-id="profile"]').click()
    _fill(page, "Nita", "1990-05-17")
    _save(page)
    expect(page.locator("#profile-dialog .profile-message")).to_have_text("That action did not finish. Try again.")
    assert page.locator("#profile-dialog [name=name]").input_value() == "Nita"
    expect(page.locator("#profile-dialog .profile-continue")).to_have_count(0)


def test_birthday_day_and_year_reject_non_digit_punctuation(
    phone: BrowserContext, origin: Origin, person: Person,
) -> None:
    """Field 2026-12-24: Android's numeric keypad offers `.`, `-`, and `,`, and typing
    them produced `.1` in Day and `.9,5` in Year. Both fields must only accept digits.
    """
    del person
    page = _open(phone, origin, language="pt")
    _unlock(page)
    expect(page.locator("#profile-ask")).to_be_visible()
    day = page.locator(".profile-form [name=day]")
    year = page.locator(".profile-form [name=year]")

    day.click()
    page.keyboard.type(".1")
    assert day.input_value() == "1"

    year.click()
    page.keyboard.type(".9,5")
    assert year.input_value() == "95"

    # Pasting mixed punctuation/letters strips non-digits before maxlength clips.
    day.fill("")
    day.evaluate(
        """(el) => {
          const dt = new DataTransfer();
          dt.setData('text/plain', '0.7a');
          el.dispatchEvent(new ClipboardEvent('paste', { clipboardData: dt, cancelable: true }));
        }"""
    )
    assert day.input_value() == "07"
    year.fill("")
    year.evaluate(
        """(el) => {
          const dt = new DataTransfer();
          dt.setData('text/plain', '19-9,5x');
          el.dispatchEvent(new ClipboardEvent('paste', { clipboardData: dt, cancelable: true }));
        }"""
    )
    assert year.input_value() == "1995"
    # Direct input event (e.g. Android IME composition commit) strips non-digits too.
    year.fill("1.9,")
    assert year.input_value() == "19"
