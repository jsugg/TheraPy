"""Check-in channel settings save themselves, the way settings on a phone do.

Each channel form used to end in a "Save channel" button: change a cadence chip,
scroll, find the button, tap it, or lose the change. Now a chip, a select or a
time saves on change, the topic saves 700 ms after typing stops and at once on
blur or when the memory sheet closes, and a quiet "Saved" (or an inline error)
says what happened. The timezone is a select of IANA zones, not free text.
"""

from __future__ import annotations

import json

import pytest
from playwright.sync_api import Locator, Request

from tests.suites.dom.harness import AppHarness
from tests.suites.dom.test_check_ins import (
    OUTREACH_PANEL,
    _channel,  # pyright: ignore[reportPrivateUsage]
    open_check_ins,
    stub_check_ins,
)

pytestmark = pytest.mark.dom

_ENDPOINT = "/api/proactivity/check_in"
_FORM = f"{OUTREACH_PANEL} .channel-settings"
_STATUS = f"{_FORM} [role='status']"


def _open(app: AppHarness, **overrides: object) -> list[dict[str, object]]:
    """Open check-ins on one channel and record every settings PUT it sends."""
    stub_check_ins(app, channels=[_channel(channel="check_in", **overrides)])
    app.api[_ENDPOINT] = {"channel": _channel(channel="check_in")}
    puts: list[dict[str, object]] = []

    def record(request: Request) -> None:
        if request.method == "PUT" and request.url.endswith(_ENDPOINT):
            puts.append(json.loads(request.post_data or "{}"))

    app.page.on("request", record)
    open_check_ins(app)
    return puts


def _field(app: AppHarness, label: str) -> Locator:
    """The control under a visible field caption. A select's accessible name also
    carries its chosen option, so an exact label match cannot find it."""
    return app.page.locator(
        f"{_FORM} > label:has(> span:text-is('{label}')) > :is(input, select)"
    )


def _wait_for_puts(app: AppHarness, puts: list[dict[str, object]], count: int) -> None:
    for _ in range(60):
        if len(puts) >= count:
            return
        app.page.wait_for_timeout(50)
    raise AssertionError(f"expected {count} settings save(s), saw {len(puts)}: {puts}")


def _status(app: AppHarness) -> dict[str, str]:
    return app.page.eval_on_selector(
        _STATUS,
        "el => ({ text: (el.textContent || '').trim(), state: el.dataset.state || '' })",
    )


def _wait_for_status(app: AppHarness, state: str) -> dict[str, str]:
    app.page.wait_for_function(
        "([sel, state]) => document.querySelector(sel)?.dataset.state === state",
        arg=[_STATUS, state],
        timeout=4000,
    )
    return _status(app)


def test_the_channel_form_has_no_save_button(app: AppHarness) -> None:
    _open(app, enabled=True)
    buttons = app.page.locator(f"{_FORM} button[type='submit']")
    assert buttons.count() == 0, "the channel still asks for a Save tap"
    assert app.page.get_by_role("button", name="Save channel").count() == 0


def test_a_cadence_chip_saves_on_tap_and_says_saved(app: AppHarness) -> None:
    puts = _open(app, enabled=False, frequency="weekly")
    app.page.locator(f"{_FORM} .filter-chip[data-cadence='weekly']").click()
    _wait_for_puts(app, puts, 1)
    assert puts[0]["enabled"] is True, puts
    assert puts[0]["frequency"] == "weekly", puts
    status = _wait_for_status(app, "saved")
    assert status["text"] == "Saved", status


@pytest.mark.parametrize(
    ("label", "value", "field", "expected"),
    [
        ("Timezone", "America/Sao_Paulo", "timezone", "America/Sao_Paulo"),
        ("Day", "5", "schedule_day", 5),
    ],
)
def test_a_select_saves_on_change(
    app: AppHarness, label: str, value: str, field: str, expected: object
) -> None:
    puts = _open(app, enabled=True)
    _field(app, label).select_option(value)
    _wait_for_puts(app, puts, 1)
    assert puts[-1][field] == expected, puts
    assert _wait_for_status(app, "saved")["text"] == "Saved"


def test_a_delivery_time_saves_on_change(app: AppHarness) -> None:
    puts = _open(app, enabled=True)
    _field(app, "Delivery time").fill("09:30")
    _wait_for_puts(app, puts, 1)
    assert puts[-1]["schedule_time"] == "09:30", puts
    assert _wait_for_status(app, "saved")["text"] == "Saved"


def test_the_topic_saves_once_typing_pauses(app: AppHarness) -> None:
    puts = _open(app, enabled=True)
    topic = _field(app, "Topic")
    topic.click()
    topic.press_sequentially("sleep", delay=60)
    app.page.wait_for_timeout(250)
    assert puts == [], f"each keystroke saved instead of the pause: {puts}"
    _wait_for_puts(app, puts, 1)
    app.page.wait_for_timeout(900)
    assert [put["topic"] for put in puts] == ["sleep"], puts
    assert _wait_for_status(app, "saved")["text"] == "Saved"


def test_the_topic_saves_at_once_on_blur(app: AppHarness) -> None:
    puts = _open(app, enabled=True)
    topic = _field(app, "Topic")
    topic.fill("work")
    topic.blur()
    app.page.wait_for_timeout(200)
    assert [put["topic"] for put in puts] == ["work"], (
        f"blur did not flush the typed topic before the debounce: {puts}"
    )


def test_enter_in_the_topic_saves_without_reloading(app: AppHarness) -> None:
    puts = _open(app, enabled=True)
    app.page.evaluate("() => { window.__notReloaded = true; }")
    topic = _field(app, "Topic")
    topic.fill("family")
    topic.press("Enter")
    app.page.wait_for_timeout(200)
    assert [put["topic"] for put in puts] == ["family"], puts
    assert app.page.evaluate("() => window.__notReloaded === true"), "Enter reloaded the page"


def test_closing_the_sheet_saves_a_topic_still_being_typed(app: AppHarness) -> None:
    puts = _open(app, enabled=True)
    # Typed without focus, so no blur can stand in for the close: this pins the
    # close itself (Android back, Escape) as the moment the topic is kept.
    _field(app, "Topic").evaluate(
        "el => { el.value = 'money'; el.dispatchEvent(new Event('input', { bubbles: true })); }"
    )
    app.page.evaluate("() => setWorkspaceVisible(false)")
    app.page.wait_for_timeout(200)
    assert [put["topic"] for put in puts] == ["money"], (
        f"closing the sheet dropped the typed topic: {puts}"
    )


def test_a_failed_save_says_so_inline_and_never_saved(app: AppHarness) -> None:
    puts = _open(app, enabled=True)
    app.break_endpoint(_ENDPOINT, 500)
    app.page.locator(f"{_FORM} .filter-chip[data-cadence='daily']").click()
    _wait_for_puts(app, puts, 1)
    status = _wait_for_status(app, "error")
    assert status["text"], "the failure is silent"
    assert "Saved" not in status["text"], status
    app.page.wait_for_timeout(2000)
    assert _status(app)["state"] == "error", "the error faded away like a success"


def test_overlapping_saves_land_in_order(app: AppHarness) -> None:
    puts = _open(app, enabled=True, frequency="weekly")
    app.hang(_ENDPOINT)
    app.page.locator(f"{_FORM} .filter-chip[data-cadence='off']").click()
    _wait_for_puts(app, puts, 1)
    app.page.locator(f"{_FORM} .filter-chip[data-cadence='daily']").click()
    app.page.wait_for_timeout(300)
    assert len(puts) == 1, f"a second save raced the first: {puts}"
    app.answer_held(_ENDPOINT, {"channel": _channel(channel="check_in")})
    _wait_for_puts(app, puts, 2)
    assert puts[-1]["enabled"] is True, puts
    assert puts[-1]["frequency"] == "daily", puts
    pressed = app.page.locator(f"{_FORM} .filter-chip[aria-pressed='true']")
    assert pressed.get_attribute("data-cadence") == "daily"
    assert _wait_for_status(app, "saved")["text"] == "Saved"


def test_saved_fades_out(app: AppHarness) -> None:
    puts = _open(app, enabled=True)
    app.page.locator(f"{_FORM} .filter-chip[data-cadence='daily']").click()
    _wait_for_puts(app, puts, 1)
    _wait_for_status(app, "saved")
    app.page.wait_for_function(
        "sel => document.querySelector(sel)?.dataset.state === ''",
        arg=_STATUS,
        timeout=4000,
    )


@pytest.mark.parametrize(("lang", "word"), [("es", "Guardado"), ("pt-BR", "Salvo")])
def test_saved_is_translated(app: AppHarness, lang: str, word: str) -> None:
    puts = _open(app, enabled=True)
    app.page.evaluate("(lang) => window.I18n.setLocale(lang)", lang)
    app.page.evaluate("() => loadProactivity()")
    app.page.locator(f"{_FORM} .filter-chip[data-cadence='daily']").click()
    _wait_for_puts(app, puts, 1)
    assert _wait_for_status(app, "saved")["text"] == word


def test_the_timezone_is_a_select_of_iana_zones(app: AppHarness) -> None:
    _open(app, enabled=True, timezone="Etc/GMT+3")
    zone = _field(app, "Timezone")
    found = zone.evaluate(
        """el => ({ tag: el.tagName, value: el.value,
                    values: [...el.options].map((o) => o.value),
                    detected: Intl.DateTimeFormat().resolvedOptions().timeZone })"""
    )
    assert found["tag"] == "SELECT", found["tag"]
    assert found["value"] == "Etc/GMT+3", "the saved zone is not the selection"
    for required in ("America/Sao_Paulo", "Europe/Madrid", "Etc/GMT+3", found["detected"]):
        assert required in found["values"], f"{required} is missing from the timezone list"
    assert found["values"] == sorted(found["values"]), "the timezone list is not sorted"


@pytest.mark.parametrize("state", ["saved", "error"])
@pytest.mark.parametrize("width", [320, 414])
def test_every_control_stays_inside_its_card_on_a_phone(
    app: AppHarness, width: int, state: str
) -> None:
    app.page.set_viewport_size({"width": width, "height": 900})
    puts = _open(app, enabled=True, timezone="America/Argentina/ComodRivadavia")
    # Portuguese carries the longest failure line.
    app.page.evaluate("() => { window.I18n.setLocale('pt-BR'); return loadProactivity(); }")
    if state == "error":
        app.break_endpoint(_ENDPOINT, 500)
    app.page.locator(f"{_FORM} .filter-chip[data-cadence='daily']").click()
    _wait_for_puts(app, puts, 1)
    _wait_for_status(app, state)
    found = app.page.eval_on_selector(
        _FORM,
        """form => {
          const box = form.getBoundingClientRect();
          const out = [...form.querySelectorAll('label, input, select, button, [role=status], h4')]
            .map((el) => [el.tagName + (el.dataset.cadence ? ':' + el.dataset.cadence : ''),
                          el.getBoundingClientRect()])
            .filter(([, r]) => r.left < box.left - 0.5 || r.right > box.right + 0.5)
            .map(([name, r]) => `${name} ${Math.round(r.left)}..${Math.round(r.right)}`);
          return { out, overflow: form.scrollWidth - form.clientWidth,
                   page: document.documentElement.scrollWidth - innerWidth };
        }""",
    )
    app.screenshot(f"channel-autosave-{state}-{width}px", _FORM)
    assert found["out"] == [], f"controls leave the card at {width}px: {found['out']}"
    assert found["overflow"] <= 0, found
    assert found["page"] <= 0, found
