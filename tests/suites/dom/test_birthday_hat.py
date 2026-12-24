"""The birthday hat: worn by every companion for the week the server names, and only then."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta

import pytest
from playwright.sync_api import Page, Route, expect

from tests.suites.dom.harness import AppHarness
from tests.suites.dom.test_holiday_portraits import (
    STATIC,
    _assistant_chip_srcs,  # pyright: ignore[reportPrivateUsage]
    _mock_local_date,  # pyright: ignore[reportPrivateUsage]
    _open_more_sheet,  # pyright: ignore[reportPrivateUsage]
    _render_assistant_bubbles,  # pyright: ignore[reportPrivateUsage]
    _wait_image_loaded,  # pyright: ignore[reportPrivateUsage]
)
from tests.suites.dom.test_holiday_portraits import dom_browser as dom_browser

pytestmark = pytest.mark.dom

LARGE = "/avatars/luna/portrait-birthday.webp"
SMALL = "/avatars/luna/portrait-sm-birthday.webp"
PLAIN = "/avatars/luna/portrait.webp"
CHRISTMAS = "/avatars/luna/portrait-holiday.webp"


def _picture(route: Route) -> None:
    """The art arrives on its own: any picture will do to see where it is worn."""
    path = route.request.url.split("/avatars/", 1)[1].replace("-birthday", "")
    route.fulfill(content_type="image/webp", body=(STATIC / "avatars" / path).read_bytes())


def _birthday(app: AppHarness, start: timedelta, end: timedelta, *, now: datetime | None = None) -> None:
    moment = now or datetime.now(UTC)
    app.api["/api/profile"] = {
        "name": "Ana", "birthday": "1990-05-17", "celebrate": True, "timezone": "UTC",
        "birthday_week": [(moment + start).isoformat(), (moment + end).isoformat()],
    }


def _reopen(app: AppHarness, *, art: bool = True) -> Page:
    if art:
        app.page.context.route("**/avatars/*/*-birthday.webp", _picture)
    app.page.evaluate("Companion.init()")
    app.page.wait_for_load_state("networkidle")
    app.reopen()
    app.page.evaluate("Companion.init()")
    return app.page


def _return(page: Page) -> None:
    page.evaluate("document.dispatchEvent(new Event('visibilitychange'))")


def _worn(page: Page) -> str:
    return str(page.locator("#avatar").get_attribute("src"))


def test_every_shipped_portrait_is_there_on_the_first_offline_opening() -> None:
    shell = (STATIC / "sw.js").read_text(encoding="utf-8").split("const SHELL = [", 1)[1].split("];", 1)[0]
    shipped = ["/" + picture.relative_to(STATIC).as_posix() for picture in (STATIC / "avatars").glob("*/*.webp")]
    assert shipped
    assert [path for path in shipped if f'"{path}"' not in shell] == []


def test_every_picture_of_every_companion_wears_the_hat(app: AppHarness) -> None:
    _birthday(app, timedelta(days=-3), timedelta(days=4))
    page = _reopen(app)
    _wait_image_loaded(page, "#avatar", LARGE)
    assert page.locator("#avatar").get_attribute("srcset") == f"{SMALL} 96w, {LARGE} 512w"
    _wait_image_loaded(page, "#avatar-chip", SMALL)
    assert page.locator("#focus-avatar").get_attribute("src") == LARGE

    page.locator("#avatar-pick").click()
    assert page.locator(".sheet.show .opt.persona img").evaluate_all("all => all.map(img => img.getAttribute('src'))") == [
        "/avatars/luna/portrait-sm-birthday.webp", "/avatars/nico/portrait-sm-birthday.webp",
    ]
    page.keyboard.press("Escape")
    _render_assistant_bubbles(page, "luna", "nico")
    assert _assistant_chip_srcs(page) == [SMALL, "/avatars/nico/portrait-sm-birthday.webp"]


def test_the_hat_wins_over_christmas_and_gives_it_back(app: AppHarness) -> None:
    _mock_local_date(app, month_zero_based=11, day=22)
    christmas = datetime(2026, 12, 22, tzinfo=UTC)
    _birthday(app, timedelta(days=-3), timedelta(days=4), now=christmas)
    page = _reopen(app)
    _wait_image_loaded(page, "#avatar", LARGE)
    page.evaluate("Companion.setBirthdayWeek([])")
    _wait_image_loaded(page, "#avatar", CHRISTMAS)
    _open_more_sheet(page)
    expect(page.locator('.sheet.show [data-id="seasonal-portraits"]')).to_be_visible()


@pytest.mark.parametrize("edge", ["start", "end"])
def test_the_hat_follows_the_edges_of_the_week_without_a_reload(app: AppHarness, edge: str) -> None:
    app.page.clock.install()
    page = _reopen(app)
    now = int(page.evaluate("Date.now()"))
    page.evaluate(
        "([start, end]) => Companion.setBirthdayWeek([start, end])",
        [now + 5000, now + 9_000_000] if edge == "start" else [now - 9_000_000, now + 5000],
    )
    before, after = (PLAIN, LARGE) if edge == "start" else (LARGE, PLAIN)
    page.evaluate("Companion.setSeasonalPortraits(false)")
    assert _worn(page) == before
    page.clock.pause_at((now + 4000) / 1000)
    page.clock.run_for(now + 4999 - int(page.evaluate("Date.now()")))
    _return(page)
    assert _worn(page) == before
    page.clock.run_for(1)
    _return(page)
    assert _worn(page) == after


def test_without_a_birthday_week_nobody_wears_a_hat(app: AppHarness) -> None:
    app.api["/api/profile"] = {
        "name": "Ana", "birthday": "1990-05-17", "celebrate": False, "timezone": "UTC", "birthday_week": None,
    }
    page = _reopen(app)
    page.evaluate("Companion.setSeasonalPortraits(false)")
    _wait_image_loaded(page, "#avatar", PLAIN)


def test_a_companion_without_the_picture_keeps_its_own(app: AppHarness) -> None:
    _birthday(app, timedelta(days=-3), timedelta(days=4))
    app.page.context.route("**/avatars/*/*-birthday.webp", lambda route: route.fulfill(status=404, body=""))
    page = _reopen(app, art=False)
    _wait_image_loaded(page, "#avatar", PLAIN)
    _wait_image_loaded(page, "#avatar-chip", "/avatars/luna/portrait-sm.webp")


def test_a_change_made_on_another_device_arrives_when_the_page_returns(app: AppHarness) -> None:
    _birthday(app, timedelta(days=-3), timedelta(days=4))
    page = _reopen(app)
    _wait_image_loaded(page, "#avatar", LARGE)
    app.api["/api/profile"] = {**app.api["/api/profile"], "celebrate": False, "birthday_week": None}
    page.evaluate("() => { const now = performance.now.bind(performance); performance.now = () => now() + 61_000; }")
    page.evaluate("Companion.setSeasonalPortraits(false)")
    _return(page)
    _wait_image_loaded(page, "#avatar", PLAIN)
