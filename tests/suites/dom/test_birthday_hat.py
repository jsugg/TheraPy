"""The birthday hat: worn by every companion for the week the server names, and only then."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from io import BytesIO
from typing import cast

import pytest
from PIL import Image
from playwright.sync_api import Page, expect

from tests.suites.dom.harness import AppHarness
from tests.suites.dom.test_holiday_portraits import (
    STATIC,
    _assert_contained,  # pyright: ignore[reportPrivateUsage]
    _assistant_chip_srcs,  # pyright: ignore[reportPrivateUsage]
    _clear_chat,  # pyright: ignore[reportPrivateUsage]
    _close_sheet,  # pyright: ignore[reportPrivateUsage]
    _mock_local_date,  # pyright: ignore[reportPrivateUsage]
    _open_more_sheet,  # pyright: ignore[reportPrivateUsage]
    _render_assistant_bubbles,  # pyright: ignore[reportPrivateUsage]
    _wait_assistant_chips_loaded,  # pyright: ignore[reportPrivateUsage]
    _wait_image_loaded,  # pyright: ignore[reportPrivateUsage]
)
from tests.suites.dom.test_holiday_portraits import dom_browser as dom_browser
from tests.suites.dom.test_light_mode import (
    _STILL,  # pyright: ignore[reportPrivateUsage]
    Colour,
    _luminance,  # pyright: ignore[reportPrivateUsage]
    _sample_portrait_rim,  # pyright: ignore[reportPrivateUsage]
)

pytestmark = pytest.mark.dom

LARGE = "/avatars/luna/portrait-birthday.webp"
SMALL = "/avatars/luna/portrait-sm-birthday.webp"
PLAIN = "/avatars/luna/portrait.webp"
CHRISTMAS = "/avatars/luna/portrait-holiday.webp"
BIRTHDAY_ASSETS = (
    ("portrait-birthday.webp", (512, 512)),
    ("portrait-sm-birthday.webp", (96, 96)),
    ("portrait-dog-birthday.webp", (512, 512)),
    ("portrait-sm-dog-birthday.webp", (96, 96)),
)


def _birthday(app: AppHarness, start: timedelta, end: timedelta, *, now: datetime | None = None) -> None:
    moment = now or datetime.now(UTC)
    app.api["/api/profile"] = {
        "name": "Ana", "birthday": "1990-05-17", "celebrate": True, "timezone": "UTC",
        "birthday_week": [(moment + start).isoformat(), (moment + end).isoformat()],
    }


def _reopen(app: AppHarness) -> Page:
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


def test_birthday_hat_assets_are_shipped_transparent_rgba_and_precached() -> None:
    shell = (STATIC / "sw.js").read_text(encoding="utf-8").split("const SHELL = [", 1)[1].split("];", 1)[0]
    for persona in ("luna", "nico"):
        for filename, expected_size in BIRTHDAY_ASSETS:
            asset_path = STATIC / "avatars" / persona / filename
            assert asset_path.is_file(), f"missing birthday asset: {asset_path}"
            with Image.open(asset_path) as image:
                assert image.format == "WEBP", (asset_path, image.format)
                assert image.size == expected_size, (asset_path, image.size)
                assert image.mode == "RGBA", (asset_path, image.mode)
                alpha = image.getchannel("A")
                w, h = image.size
                for corner in ((0, 0), (w - 1, 0), (0, h - 1), (w - 1, h - 1)):
                    assert cast(int, alpha.getpixel(corner)) == 0, (asset_path.name, corner)
                hist = alpha.histogram()
                total = w * h
                assert sum(hist[:16]) / total >= 0.45, (asset_path.name, sum(hist[:16]) / total)
                assert sum(hist[245:]) / total >= 0.30, (asset_path.name, sum(hist[245:]) / total)
            assert f'"/avatars/{persona}/{filename}"' in shell, (
                f"/avatars/{persona}/{filename} missing from sw.js SHELL"
            )


def test_every_picture_of_every_companion_wears_the_hat(app: AppHarness) -> None:
    _birthday(app, timedelta(days=-3), timedelta(days=4))
    page = _reopen(app)
    avatar = _wait_image_loaded(page, "#avatar", LARGE)
    assert cast("int", avatar["naturalWidth"]) > 0
    assert page.locator("#avatar").get_attribute("srcset") == f"{SMALL} 96w, {LARGE} 512w"
    chip = _wait_image_loaded(page, "#avatar-chip", SMALL)
    assert chip["naturalWidth"] == 96
    focus = _wait_image_loaded(page, "#focus-avatar", LARGE)
    assert cast("int", focus["naturalWidth"]) > 0

    page.locator("#avatar-pick").click()
    for persona in ("luna", "nico"):
        thumb = _wait_image_loaded(
            page,
            f'.sheet.show .opt.persona[data-id="{persona}"] img',
            f"/avatars/{persona}/portrait-sm-birthday.webp",
        )
        assert thumb["naturalWidth"] == 96
    assert page.locator(".sheet.show .opt.persona img").evaluate_all("all => all.map(img => img.getAttribute('src'))") == [
        "/avatars/luna/portrait-sm-birthday.webp", "/avatars/nico/portrait-sm-birthday.webp",
    ]
    _close_sheet(page)
    _render_assistant_bubbles(page, "luna", "nico")
    _wait_assistant_chips_loaded(page, [SMALL, "/avatars/nico/portrait-sm-birthday.webp"])
    assert _assistant_chip_srcs(page) == [SMALL, "/avatars/nico/portrait-sm-birthday.webp"]


@pytest.mark.parametrize("mode", ["dark", "light"])
def test_dog_companions_wear_the_birthday_hat_in_dark_and_light_mode(app: AppHarness, mode: str) -> None:
    _birthday(app, timedelta(days=-3), timedelta(days=4))
    page = _reopen(app)
    page.set_viewport_size({"width": 390, "height": 844})
    page.evaluate("mode => { Appearance.mode = mode; }", mode)
    page.evaluate("Companion.setCompanionAnimal('dogs')")
    page.add_style_tag(content=_STILL)
    if mode == "light":
        expect(page.locator("html")).to_have_attribute("data-theme", "light")
    else:
        assert not page.locator("html[data-theme]").count()

    rims: dict[str, Colour] = {}
    for persona in ("luna", "nico"):
        page.evaluate("p => Companion.selectAvatar(p)", persona)
        page.wait_for_function("p => document.documentElement.dataset.persona === p", arg=persona)
        large = f"/avatars/{persona}/portrait-dog-birthday.webp"
        small = f"/avatars/{persona}/portrait-sm-dog-birthday.webp"
        avatar = _wait_image_loaded(page, "#avatar", large)
        assert cast("int", avatar["naturalWidth"]) > 0
        assert page.locator("#avatar").get_attribute("srcset") == f"{small} 96w, {large} 512w"
        chip = _wait_image_loaded(page, "#avatar-chip", small)
        assert chip["naturalWidth"] == 96
        focus = _wait_image_loaded(page, "#focus-avatar", large)
        assert cast("int", focus["naturalWidth"]) > 0
        _assert_contained(page, "#avatar", "#avatar-frame")

        page.wait_for_timeout(150)
        box = page.locator("#avatar").bounding_box()
        assert box is not None
        shot = Image.open(BytesIO(page.screenshot(animations="disabled"))).convert("RGB")
        rim = _sample_portrait_rim(shot, box)
        rims[persona] = rim
        if mode == "light":
            assert _luminance(rim) > 0.60, (mode, persona, rim)
        else:
            assert _luminance(rim) < 0.08, (mode, persona, rim)

    if mode == "light":
        assert rims["nico"][0] > rims["nico"][2] + 8, rims["nico"]
        assert rims["luna"][1] > rims["luna"][2], rims["luna"]

    page.locator("#avatar-pick").click()
    for persona in ("luna", "nico"):
        thumb = _wait_image_loaded(
            page,
            f'.sheet.show .opt.persona[data-id="{persona}"] img',
            f"/avatars/{persona}/portrait-sm-dog-birthday.webp",
        )
        assert thumb["naturalWidth"] == 96
    _close_sheet(page)

    _render_assistant_bubbles(page, "luna", "nico")
    _wait_assistant_chips_loaded(
        page,
        ["/avatars/luna/portrait-sm-dog-birthday.webp", "/avatars/nico/portrait-sm-dog-birthday.webp"],
    )
    _clear_chat(page)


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
    page = _reopen(app)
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
