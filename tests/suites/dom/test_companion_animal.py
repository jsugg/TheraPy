"""Luna and Nico can be shown as dogs instead of cats. Only the pictures change."""

import os
from collections.abc import Iterator
from dataclasses import replace
from datetime import datetime
from io import BytesIO
from typing import Any, cast
from unittest.mock import patch

import pytest
from PIL import Image, ImageChops, ImageStat
from playwright.sync_api import (
    Browser,
    BrowserContext,
    Page,
    Request,
    Route,
    expect,
    sync_playwright,
)

from tests.suites.dom.conftest import STATIC
from tests.suites.dom.harness import ORIGIN, AppHarness, wait_for_client
from tests.suites.dom.test_focus_mode import (
    _allow_synthetic_microphone,  # pyright: ignore[reportPrivateUsage]
)
from tests.suites.dom.test_holiday_portraits import (
    VIEWPORT_WIDTHS,
    _assert_contained,  # pyright: ignore[reportPrivateUsage]
    _assert_sheet_rows_contained,  # pyright: ignore[reportPrivateUsage]
    _clear_chat,  # pyright: ignore[reportPrivateUsage]
    _close_sheet,  # pyright: ignore[reportPrivateUsage]
    _mock_local_date,  # pyright: ignore[reportPrivateUsage]
    _open_more_sheet,  # pyright: ignore[reportPrivateUsage]
    _render_assistant_bubbles,  # pyright: ignore[reportPrivateUsage]
    _reopen_settled,  # pyright: ignore[reportPrivateUsage]
    _wait_assistant_chips_loaded,  # pyright: ignore[reportPrivateUsage]
    _wait_image_loaded,  # pyright: ignore[reportPrivateUsage]
)
from tests.suites.dom.test_one_unlock_per_launch import (
    Origin,
    _open,  # pyright: ignore[reportPrivateUsage]
    _unlock,  # pyright: ignore[reportPrivateUsage]
)
from tests.suites.dom.test_one_unlock_per_launch import origin as origin
from tests.suites.dom.test_one_unlock_per_launch import phone as phone
from tests.utils import current_chrome

pytestmark = pytest.mark.dom

ROW = '.sheet.show button.opt[data-id="companion-animal"]'
COPY = {
    "en": ("Companion portraits", "Cats", "Dogs"),
    "es": ("Retratos de tu compañía", "Gatos", "Perros"),
    "pt": ("Retratos da sua companhia", "Gatos", "Cachorros"),
}
CAT, DOG = (255, 0, 255), (0, 255, 0)
# Each portrait with the element it has to stay inside.
HOME = [["#avatar", "#avatar-frame"], ["#avatar-chip", "#avatar-chip-frame"]]
FOCUS = [["#focus-avatar", "#focus-avatar-frame"]]
PICKER = [[".sheet.show .opt.persona img", ".opt.persona"]]
CHAT = [["#avatar-chip", "#avatar-chip-frame"], ["#chat .assistant-chip img", ".assistant-chip"],
        ["#chat .assistant-chip img", ".msg.assistant"]]


@pytest.fixture(scope="module", params=["chromium", "webkit", "firefox"])
def dom_browser(request: pytest.FixtureRequest) -> Iterator[Browser]:
    with sync_playwright() as play:
        if request.param == "chromium":
            browser = play.chromium.launch(
                **cast(dict[str, Any], current_chrome.launch_options()),
                args=["--use-fake-device-for-media-stream", "--use-fake-ui-for-media-stream"],
            )
            current_chrome.confirm(browser)
        elif request.param == "webkit":
            browser = play.webkit.launch()
        else:
            browser = play.firefox.launch(firefox_user_prefs={
                "media.navigator.streams.fake": True, "media.navigator.permission.disabled": True,
            })
        new_context = browser.new_context

        def without_permissions(**options: Any) -> BrowserContext:
            # Firefox knows no microphone permission to grant.
            options.pop("permissions", None)
            return new_context(**options)

        try:
            if request.param == "firefox":
                with patch.object(browser, "new_context", side_effect=without_permissions):
                    yield browser
            else:
                yield browser
        finally:
            browser.close()


@pytest.fixture(scope="module", autouse=True)
def capture_before_fonts_load() -> Iterator[None]:
    # WebKit waits for held scripts before resolving document.fonts.ready.
    with pytest.MonkeyPatch.context() as patch:
        patch.setenv("PW_TEST_SCREENSHOT_NO_FONTS_READY", "1")
        yield


def _expect_everywhere(page: Page, look: str, persona: str = "luna", other: str = "nico") -> None:
    """Every place that shows a companion shows this look, loaded."""
    _wait_image_loaded(page, "#avatar", f"/avatars/{persona}/portrait{look}.webp")
    assert page.locator("#avatar").get_attribute("srcset") == (
        f"/avatars/{persona}/portrait-sm{look}.webp 96w, /avatars/{persona}/portrait{look}.webp 512w"
    )
    _wait_image_loaded(page, "#avatar-chip", f"/avatars/{persona}/portrait-sm{look}.webp")
    _wait_image_loaded(page, "#focus-avatar", f"/avatars/{persona}/portrait{look}.webp")
    _render_assistant_bubbles(page, persona, other)
    _wait_assistant_chips_loaded(
        page, [f"/avatars/{persona}/portrait-sm{look}.webp", f"/avatars/{other}/portrait-sm{look}.webp"],
    )
    _clear_chat(page)
    page.locator("#avatar-pick").click()
    for each in (persona, other):
        _wait_image_loaded(
            page, f'.sheet.show .opt.persona[data-id="{each}"] img', f"/avatars/{each}/portrait-sm{look}.webp",
        )
    _close_sheet(page)


def _choose(page: Page, animal: str) -> None:
    _open_more_sheet(page)
    page.locator(ROW).click()
    page.locator(f'.sheet.show button.opt[data-id="{animal}"]').click()
    expect(page.locator(ROW)).to_be_visible()
    _close_sheet(page)


@pytest.mark.parametrize("persona", ["luna", "nico"])
@pytest.mark.parametrize("season", ["", "-holiday"])
@pytest.mark.parametrize("size", ["", "-sm"])
def test_each_dog_picture_matches_the_cat_picture_it_replaces(persona: str, season: str, size: str) -> None:
    cat = STATIC / f"avatars/{persona}/portrait{size}{season}.webp"
    dog = STATIC / f"avatars/{persona}/portrait{size}-dog{season}.webp"
    with Image.open(cat) as before, Image.open(dog) as after:
        assert (after.format, after.size, after.mode) == (before.format, before.size, before.mode)
        for corner in ((0, 0), (after.width - 1, 0)):
            box = (*corner, corner[0] + 1, corner[1] + 1)
            edges = ImageChops.difference(before.convert("RGB").crop(box), after.convert("RGB").crop(box))
            assert max(ImageStat.Stat(edges).mean) <= 6, corner
    assert abs(dog.stat().st_size - cat.stat().st_size) < 1500
    shell = (STATIC / "sw.js").read_text().split("const SHELL = [", 1)[1].split("];", 1)[0]
    assert f'"/avatars/{persona}/{dog.name}"' in shell


@pytest.mark.parametrize("persona", ["luna", "nico"])
@pytest.mark.parametrize("season", ["", "-holiday"])
def test_the_small_dog_is_the_large_dog_with_its_eyes_and_colours(persona: str, season: str) -> None:
    folder = STATIC / "avatars" / persona
    with Image.open(folder / f"portrait-dog{season}.webp") as large, Image.open(
        folder / f"portrait-sm-dog{season}.webp"
    ) as small:
        face = (30, 18, 76, 46)
        scaled = large.convert("RGB").resize(small.size, Image.Resampling.LANCZOS).crop(face)
        difference = ImageStat.Stat(ImageChops.difference(scaled, small.convert("RGB").crop(face))).mean
    assert sum(difference) / 3 < 4


def test_cats_stay_the_default_and_no_dog_is_loaded(app: AppHarness) -> None:
    _mock_local_date(app, month_zero_based=6, day=15)
    asked: list[str] = []

    def note(request: Request) -> None:
        asked.append(request.url)

    app.page.on("request", note)
    page = _reopen_settled(app)
    _expect_everywhere(page, "")
    assert page.evaluate("localStorage.getItem('companionAnimal')") is None
    assert any("/avatars/luna/portrait.webp" in url for url in asked)
    assert not [url for url in asked if "-dog" in url]
    _open_more_sheet(page)
    expect(page.locator(f"{ROW} .ov")).to_have_text("Cats")


@pytest.mark.parametrize("locale", list(COPY))
def test_choosing_dogs_changes_every_portrait_at_once_and_is_remembered(app: AppHarness, locale: str) -> None:
    _mock_local_date(app, month_zero_based=6, day=15)
    app.page.evaluate("lang => localStorage.setItem('uiLanguage', lang)", locale)
    page = _reopen_settled(app)
    label, cats, dogs = COPY[locale]
    worn = """() => {
        for (const change of document.getAnimations()) if (change instanceof CSSTransition) change.finish();
        const text = id => document.getElementById(id).textContent;
        const { x, y, width, height } = document.getElementById("avatar").getBoundingClientRect();
        return [document.documentElement.dataset.persona, text("avatar-name"), text("avatar-tagline"),
            document.getElementById("avatar").alt, x, y, width, height,
            getComputedStyle(document.documentElement).getPropertyValue("--accent")];
    }"""
    before = page.evaluate(worn)
    _render_assistant_bubbles(page, "luna", "nico")

    _open_more_sheet(page)
    row = page.locator(ROW)
    expect(row.locator(".ot")).to_have_text(label)
    expect(row.locator(".ov")).to_have_text(cats)
    expect(row.locator(".od")).to_have_count(0)
    if not os.getenv("THERAPY_DOM_CAPTURE_V61"):
        group = {"en": "Look and language", "es": "Aspecto e idioma", "pt": "Aparência e idioma"}[locale]
        assert row.evaluate("el => el.closest('.opt-group')?.dataset.group") == group
    for width in VIEWPORT_WIDTHS:
        page.set_viewport_size({"width": width, "height": 844})
        _assert_sheet_rows_contained(page, ROW)
    page.set_viewport_size({"width": 320, "height": 844})
    row.click()
    sheet = page.locator(".sheet.show")
    expect(sheet.locator("#sheet-title")).to_have_text(label)
    expect(sheet.locator(".sub")).to_be_hidden()
    expect(sheet.locator(".od")).to_have_count(0)
    expect(sheet.locator(".opt:not(.ghost) .ot")).to_have_text([cats, dogs])
    expect(sheet.locator('[data-id="cats"]')).to_have_attribute("aria-checked", "true")
    expect(sheet.locator('[data-id="dogs"]')).to_have_attribute("aria-checked", "false")
    for width in VIEWPORT_WIDTHS:
        page.set_viewport_size({"width": width, "height": 844})
        _assert_sheet_rows_contained(page)
    sheet.locator('[data-id="dogs"]').click()
    expect(row.locator(".ov")).to_have_text(dogs)
    _close_sheet(page)

    _wait_assistant_chips_loaded(
        page, ["/avatars/luna/portrait-sm-dog.webp", "/avatars/nico/portrait-sm-dog.webp"],
    )
    _clear_chat(page)
    page.set_viewport_size({"width": 390, "height": 844})
    assert page.evaluate(worn) == before
    _expect_everywhere(page, "-dog")

    page = _reopen_settled(app)
    _expect_everywhere(page, "-dog")
    page.locator("#avatar-pick").click()
    page.locator('.sheet.show .opt.persona[data-id="nico"]').click()
    _expect_everywhere(page, "-dog", "nico", "luna")
    for width in VIEWPORT_WIDTHS:
        page.set_viewport_size({"width": width, "height": 844})
        _assert_contained(page, "#avatar", "#avatar-frame")
        _assert_contained(page, "#avatar-chip", "#avatar-chip-frame")
    _allow_synthetic_microphone(app)
    page.locator("#hands-free").click()
    for width in VIEWPORT_WIDTHS:
        page.set_viewport_size({"width": width, "height": 844})
        _assert_contained(page, "#focus-avatar", "#focus-avatar-frame")
    page.locator("#focus-exit").click()
    for width in VIEWPORT_WIDTHS:
        page.set_viewport_size({"width": width, "height": 844})
        _assert_contained(page, "#avatar-chip", "#avatar-chip-frame")
    page.set_viewport_size({"width": 390, "height": 844})

    _choose(page, "cats")
    _expect_everywhere(page, "", "nico", "luna")


@pytest.mark.parametrize("day", [18, 19, 26, 27])
@pytest.mark.parametrize("hats", [None, "off"])
def test_dogs_wear_the_hat_exactly_when_the_cats_do(app: AppHarness, day: int, hats: str | None) -> None:
    app.page.evaluate("hats => hats && localStorage.setItem('seasonalPortraits', hats)", hats)
    _mock_local_date(app, month_zero_based=11, day=day)
    page = _reopen_settled(app)
    season = "-holiday" if hats is None and 19 <= day <= 26 else ""
    _expect_everywhere(page, season)
    _choose(page, "dogs")
    _expect_everywhere(page, "-dog" + season)


def test_turning_the_hats_off_and_on_repaints_the_dogs(app: AppHarness) -> None:
    app.page.evaluate("localStorage.setItem('companionAnimal', 'dogs')")
    _mock_local_date(app, month_zero_based=11, day=22)
    page = _reopen_settled(app)
    for choice, look in (("off", "-dog"), ("on", "-dog-holiday")):
        _open_more_sheet(page)
        page.locator('.sheet.show button.opt[data-id="seasonal-portraits"]').click()
        page.locator(f'.sheet.show button.opt[data-id="{choice}"]').click()
        expect(page.locator(ROW)).to_be_visible()
        _close_sheet(page)
        _expect_everywhere(page, look)


def _fit(page: Page, pairs: list[list[str]]) -> list[list[float]]:
    """Size of each portrait and its distance to each side of its container, after checking both."""
    fits = cast("list[list[float]]", page.evaluate("""pairs => {
        for (const change of document.getAnimations()) if (change instanceof CSSTransition) change.finish();
        return pairs.flatMap(([portrait, container]) => [...document.querySelectorAll(portrait)].map(img => {
            const own = img.getBoundingClientRect(), box = img.closest(container).getBoundingClientRect();
            return [own.width, own.height, own.left - box.left, own.top - box.top, box.right - own.right,
                box.bottom - own.bottom, own.left, document.documentElement.clientWidth - own.right];
        }));
    }""", pairs))
    assert len(fits) >= len(pairs), pairs
    for width, height, *gaps in fits:
        assert width > 20, (pairs, fits)
        assert abs(width - height) < 0.6, (pairs, fits)
        assert min(gaps) > -0.6, (pairs, fits)
    return [[round(value) for value in fit[:6]] for fit in fits]


@pytest.mark.parametrize(("day", "season"), [(15, ""), (22, "-holiday")])
def test_every_dog_stays_inside_its_container_as_the_cat_does(app: AppHarness, day: int, season: str) -> None:
    _mock_local_date(app, month_zero_based=11, day=day)
    page = _reopen_settled(app)
    layouts: dict[str, list[list[float]]] = {}
    for animal, look in (("cats", season), ("dogs", "-dog" + season)):
        page.evaluate("animal => window.Companion.setCompanionAnimal(animal)", animal)
        fits = layouts[animal] = []
        for width in (320, 360, 390, 414, 1280):
            page.set_viewport_size({"width": width, "height": 844})
            _wait_image_loaded(page, "#avatar", f"/avatars/luna/portrait{look}.webp")
            fits += _fit(page, HOME)
            page.locator("#avatar-pick").click()
            for persona in ("luna", "nico"):
                _wait_image_loaded(
                    page, f'.sheet.show .opt.persona[data-id="{persona}"] img',
                    f"/avatars/{persona}/portrait-sm{look}.webp",
                )
            fits += _fit(page, PICKER)
            _close_sheet(page)
            _render_assistant_bubbles(page, "luna", "nico")
            _wait_assistant_chips_loaded(
                page, [f"/avatars/{persona}/portrait-sm{look}.webp" for persona in ("luna", "nico")],
            )
            fits += _fit(page, CHAT)
            _clear_chat(page)
    # Opening hands-free (#hands-free) opens the fullscreen portrait view.
    _allow_synthetic_microphone(app)
    page.locator("#hands-free").click()
    for animal, look in (("cats", season), ("dogs", "-dog" + season)):
        page.evaluate("animal => window.Companion.setCompanionAnimal(animal)", animal)
        for width in (320, 360, 390, 414, 1280):
            page.set_viewport_size({"width": width, "height": 844})
            _wait_image_loaded(page, "#focus-avatar", f"/avatars/luna/portrait{look}.webp")
            layouts[animal] += _fit(page, FOCUS)
    page.locator("#focus-exit").click()
    assert layouts["dogs"] == layouts["cats"]


def _solid(colour: tuple[int, int, int]) -> bytes:
    out = BytesIO()
    Image.new("RGB", (96, 96), colour).save(out, "PNG")
    return out.getvalue()


def _painted(page: Page, colour: tuple[int, int, int]) -> bool:
    shot = Image.open(BytesIO(page.screenshot())).convert("RGB")
    apart = ImageChops.difference(shot, Image.new("RGB", shot.size, colour))
    red, green, blue = (channel.point([255] * 40 + [0] * 216) for channel in apart.split())
    return ImageChops.darker(ImageChops.darker(red, green), blue).getbbox() is not None


@pytest.mark.parametrize(
    ("animal", "persona"), [("dogs", "luna"), ("dogs", "nico"), ("cats", "luna")],
)
def test_no_cat_is_painted_while_the_app_opens_for_someone_who_chose_dogs(
    app: AppHarness, animal: str, persona: str,
) -> None:
    _mock_local_date(app, month_zero_based=6, day=15)
    _reopen_settled(app)
    page = app.page
    page.evaluate(
        "([animal, persona]) => { localStorage.setItem('companionAnimal', animal);"
        " localStorage.setItem('avatar', persona); }", [animal, persona],
    )
    scripts: list[Route] = []
    dogs: list[Route] = []
    page.route("**/companion.js", lambda route: scripts.append(route))
    page.route("**/avatars/*/portrait*.webp", lambda route: (
        dogs.append(route) if "-dog" in route.request.url
        else route.fulfill(content_type="image/png", body=_solid(CAT))
    ))
    page.goto(ORIGIN, wait_until="commit")
    page.wait_for_function("document.getElementById('focus-avatar')?.naturalWidth > 0")
    expect(page.locator("#more")).to_be_visible()
    assert _painted(page, CAT) is (animal == "cats")

    scripts[0].fallback()
    wait_for_client(page)
    page.evaluate("window.Companion.init()")
    expect(page.locator("html")).to_have_attribute("data-persona", persona)
    if animal == "cats":
        assert not dogs
        assert _painted(page, CAT)
        return
    assert not _painted(page, CAT)
    page.unroute("**/avatars/*/portrait*.webp")
    page.route("**/avatars/*/portrait*-dog.webp",
               lambda route: route.fulfill(content_type="image/png", body=_solid(DOG)))
    for route in dogs:
        route.fulfill(content_type="image/png", body=_solid(DOG))
    _wait_image_loaded(page, "#avatar", f"/avatars/{persona}/portrait-dog.webp")
    _wait_image_loaded(page, "#avatar-chip", f"/avatars/{persona}/portrait-sm-dog.webp")
    assert _painted(page, DOG)
    assert not _painted(page, CAT)


@pytest.mark.parametrize(("day", "season"), [(15, ""), (22, "-holiday")])
def test_the_installed_app_shows_the_chosen_animal_offline(
    phone: BrowserContext, origin: Origin, day: int, season: str,
) -> None:
    phone.clock.set_fixed_time(datetime(2026, 12, day, 12))
    page = _open(phone, origin)
    _unlock(page)
    wait_for_client(page)
    # The server has none of these pictures any more: they can only come from the installed app.
    first, second = (
        replace(shell, assets={path: asset for path, asset in shell.assets.items() if "/portrait" not in path})
        for shell in origin.releases
    )
    origin.releases = (first, second)
    # Playwright's WebKit cuts a page off from its service worker too.
    if phone.browser is not None and phone.browser.browser_type.name == "chromium":
        phone.set_offline(True)
    for animal, look in (("dogs", "-dog"), ("cats", "")):
        _choose(page, animal)
        for persona in ("nico", "luna"):
            page.evaluate("id => window.Companion.selectAvatar(id, {persist: true})", persona)
            _wait_image_loaded(page, "#avatar", f"/avatars/{persona}/portrait{look}{season}.webp")
            _wait_image_loaded(page, "#avatar-chip", f"/avatars/{persona}/portrait-sm{look}{season}.webp")
    _choose(page, "dogs")
    page.close()
    page = phone.new_page()
    page.goto(origin.url + "?launch=installed")
    _wait_image_loaded(page, "#avatar", f"/avatars/luna/portrait-dog{season}.webp")
