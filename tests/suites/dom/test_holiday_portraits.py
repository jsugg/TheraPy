"""Seasonal holiday portraits (Dec 19-26) and subtle More-menu toggle.

Luna and Nico wear holiday portraits during December 19 through December 26
inclusive (local time), enabled by default. During that window, a subtle
"Seasonal portraits" row appears in the More menu's App group (and in the
legacy More menu) so anyone who prefers the standard portraits can switch
them off in one tap, repainting every rendered portrait immediately and
persisting across reloads. Outside December 19-26, standard portraits are
always used and the toggle is hidden so the menu stays uncluttered.
"""

from __future__ import annotations

import json
import os
from collections.abc import Generator
from pathlib import Path
from typing import Any, cast

import pytest
from PIL import Image
from playwright.sync_api import Browser, Page, Route, expect, sync_playwright

from tests.suites.dom.harness import AppHarness
from tests.utils import current_chrome

pytestmark = pytest.mark.dom

STATIC = Path(__file__).resolve().parents[3] / "src/therapy/server/static"
VIEWPORT_WIDTHS = (320, 390, 414, 1280)

LOCALE_COPY: dict[str, dict[str, str]] = {
    "en": {
        "label": "Seasonal portraits",
        "on": "On",
        "off": "Off",
        "app_group": "Look and language",
    },
    "pt": {
        "label": "Retratos sazonais",
        "on": "Ligado",
        "off": "Desligado",
        "app_group": "Aparência e idioma",
    },
    "es": {
        "label": "Retratos de temporada",
        "on": "Activado",
        "off": "Desactivado",
        "app_group": "Aspecto e idioma",
    },
}


@pytest.fixture(scope="module", params=["chromium", "webkit"])
def dom_browser(request: pytest.FixtureRequest) -> Generator[Browser]:
    """Run across both Chromium and Playwright WebKit."""
    with sync_playwright() as play:
        if request.param == "chromium":
            browser = play.chromium.launch(
                **cast(dict[str, Any], current_chrome.launch_options()),
                args=[
                    "--use-fake-device-for-media-stream",
                    "--use-fake-ui-for-media-stream",
                    "--autoplay-policy=no-user-gesture-required",
                    "--disable-features=AudioServiceOutOfProcess",
                    "--disable-audio-output",
                ],
            )
            current_chrome.confirm(browser)
        else:
            if not Path(play.webkit.executable_path).is_file():
                pytest.skip("Playwright WebKit is not installed")
            browser = play.webkit.launch()
        try:
            yield browser
        finally:
            browser.close()


def _mock_local_date(
    app: AppHarness,
    *,
    year: int = 2026,
    month_zero_based: int,
    day: int,
    hour: int = 12,
    minute: int = 0,
) -> None:
    """Pin local `Date` before reload/reopen without freezing timers."""
    app.page.context.add_init_script(
        f"""(() => {{
            const RealDate = Date;
            const fixedMs = new RealDate({year}, {month_zero_based}, {day}, {hour}, {minute}, 0).getTime();
            function MockDate(...args) {{
                if (!new.target) return new RealDate(fixedMs).toString();
                return args.length === 0 ? new RealDate(fixedMs) : new RealDate(...args);
            }}
            MockDate.prototype = RealDate.prototype;
            Object.setPrototypeOf(MockDate, RealDate);
            MockDate.now = () => fixedMs;
            window.Date = MockDate;
        }})();"""
    )


def _wait_for_companion(page: Page) -> None:
    page.evaluate("() => window.Companion.init()")
    page.wait_for_load_state("networkidle")


def _reopen_settled(app: AppHarness) -> Page:
    # Let in-flight startup fetches (avatar manifests, capture worklet sources)
    # finish before navigating so WebKit does not abort them as access-control errors.
    _wait_for_companion(app.page)
    app.reopen()
    page = app.page
    _wait_for_companion(page)
    return page


def _wait_image_loaded(page: Page, selector: str, expected_src: str) -> dict[str, object]:
    page.wait_for_function(
        """([selector, expectedSrc]) => {
            const img = document.querySelector(selector);
            return Boolean(
                img
                && img.getAttribute('src') === expectedSrc
                && img.complete
                && img.naturalWidth > 0
                && img.naturalHeight > 0
            );
        }""",
        arg=[selector, expected_src],
        timeout=8000,
    )
    return cast(
        "dict[str, object]",
        page.evaluate(
            """(selector) => {
                const img = document.querySelector(selector);
                return {
                    src: img.getAttribute('src') || '',
                    srcset: img.getAttribute('srcset') || '',
                    hidden: img.hidden,
                    complete: img.complete,
                    naturalWidth: img.naturalWidth,
                    naturalHeight: img.naturalHeight,
                };
            }""",
            selector,
        ),
    )


def _assert_contained(page: Page, child_selector: str, container_selector: str) -> None:
    report = cast(
        "dict[str, object]",
        page.evaluate(
            """([childSel, containerSel]) => {
                const child = document.querySelector(childSel);
                const container = document.querySelector(containerSel);
                if (!child || !container) return { missing: true };
                const c = child.getBoundingClientRect();
                const p = container.getBoundingClientRect();
                return {
                    missing: false,
                    scrollWidth: document.documentElement.scrollWidth,
                    clientWidth: document.documentElement.clientWidth,
                    child: { left: c.left, right: c.right, top: c.top, bottom: c.bottom, width: c.width, height: c.height },
                    parent: { left: p.left, right: p.right, top: p.top, bottom: p.bottom, width: p.width, height: p.height },
                };
            }""",
            [child_selector, container_selector],
        ),
    )
    assert not report["missing"], (child_selector, container_selector)
    assert cast("int", report["scrollWidth"]) <= cast("int", report["clientWidth"]) + 1, report
    child = cast("dict[str, float]", report["child"])
    parent = cast("dict[str, float]", report["parent"])
    assert child["width"] > 0, report
    assert child["height"] > 0, report
    assert child["left"] >= parent["left"] - 1.0, report
    assert child["right"] <= parent["right"] + 1.0, report
    assert child["top"] >= parent["top"] - 1.0, report
    assert child["bottom"] <= parent["bottom"] + 1.0, report
    assert child["right"] <= cast("int", report["clientWidth"]) + 1.0, report


def _assert_sheet_rows_contained(page: Page, selector: str = ".sheet.show .opt:not(.ghost)") -> None:
    defects = cast(
        "list[object]",
        page.evaluate(
            """(selector) => {
                const sheet = document.querySelector('.sheet.show');
                if (!sheet) return ['missing sheet'];
                const s = sheet.getBoundingClientRect();
                const vw = document.documentElement.clientWidth;
                const issues = [];
                if (document.documentElement.scrollWidth > vw + 1) {
                    issues.push(['viewport-overflow', document.documentElement.scrollWidth, vw]);
                }
                if (s.left < -0.5 || s.right > vw + 0.5) {
                    issues.push(['sheet-outside-viewport', s.left, s.right, vw]);
                }
                for (const row of document.querySelectorAll(selector)) {
                    const r = row.getBoundingClientRect();
                    if (r.left < s.left - 1 || r.right > s.right + 1) {
                        issues.push(['row-outside-sheet', row.dataset.id, r.left, r.right, s.left, s.right]);
                    }
                    for (const child of row.children) {
                        const b = child.getBoundingClientRect();
                        if (
                            b.left < r.left - 1
                            || b.right > r.right + 1
                            || b.top < r.top - 1
                            || b.bottom > r.bottom + 1
                            || child.scrollWidth > child.clientWidth + 1
                        ) {
                            issues.push([
                                'child-overflow',
                                row.dataset.id,
                                child.className,
                                b.left,
                                b.right,
                                r.left,
                                r.right,
                                child.scrollWidth,
                                child.clientWidth,
                            ]);
                        }
                    }
                }
                return issues;
            }""",
            selector,
        ),
    )
    assert defects == [], defects


def _render_assistant_bubbles(page: Page, first_persona: str, second_persona: str) -> None:
    page.evaluate(
        """([firstPersona, secondPersona]) => {
            const chat = document.getElementById('chat');
            chat.replaceChildren();
            const first = document.createElement('div');
            first.className = 'msg assistant';
            first.dataset.persona = firstPersona;
            first.textContent = 'Holiday greeting from current persona.';
            const divider = document.createElement('div');
            divider.className = 'msg user';
            divider.textContent = 'Hello!';
            const second = document.createElement('div');
            second.className = 'msg assistant';
            second.dataset.persona = secondPersona;
            second.textContent = 'Earlier reply from the other persona.';
            chat.append(first, divider, second);
        }""",
        [first_persona, second_persona],
    )
    page.wait_for_function(
        "() => document.querySelectorAll('#chat .msg.assistant .assistant-chip img').length === 2",
        timeout=5000,
    )


def _clear_chat(page: Page) -> None:
    page.evaluate("() => { document.getElementById('chat').replaceChildren(); }")
    page.wait_for_function(
        "() => !document.documentElement.classList.contains('conversation-settled')",
        timeout=5000,
    )


def _assistant_chip_srcs(page: Page) -> list[str]:
    return cast(
        "list[str]",
        page.evaluate(
            """() => [...document.querySelectorAll('#chat .msg.assistant .assistant-chip img')]
                .map((img) => img.getAttribute('src') || '')"""
        ),
    )


def _wait_assistant_chips_loaded(page: Page, expected_srcs: list[str]) -> None:
    page.wait_for_function(
        """(expected) => {
            const imgs = [...document.querySelectorAll('#chat .msg.assistant .assistant-chip img')];
            return imgs.length === expected.length && imgs.every((img, idx) => (
                img.getAttribute('src') === expected[idx]
                && img.complete
                && img.naturalWidth > 0
                && img.naturalHeight > 0
            ));
        }""",
        arg=expected_srcs,
        timeout=8000,
    )


def _open_more_sheet(page: Page) -> None:
    page.locator("#more").click()
    expect(page.locator(".sheet.show")).to_be_visible(timeout=5000)


def _close_sheet(page: Page) -> None:
    page.keyboard.press("Escape")
    expect(page.locator(".sheet.show")).to_have_count(0, timeout=5000)


def test_holiday_portrait_assets_exist_and_are_precached() -> None:
    sw_source = (STATIC / "sw.js").read_text(encoding="utf-8")
    shell_block = sw_source.split("const SHELL = [", 1)[1].split("];", 1)[0]
    for persona in ("luna", "nico"):
        for filename, expected_size in (
            ("portrait-holiday.webp", (512, 512)),
            ("portrait-sm-holiday.webp", (96, 96)),
        ):
            asset_path = STATIC / "avatars" / persona / filename
            assert asset_path.is_file(), f"missing holiday asset: {asset_path}"
            with Image.open(asset_path) as image:
                assert image.format == "WEBP", (asset_path, image.format)
                assert image.size == expected_size, (asset_path, image.size)
            assert f'"/avatars/{persona}/{filename}"' in shell_block, (
                f"/avatars/{persona}/{filename} missing from sw.js SHELL"
            )


def test_resuming_an_installed_app_rechecks_the_season_without_a_reload(app: AppHarness) -> None:
    _mock_local_date(app, month_zero_based=11, day=18)
    page = _reopen_settled(app)
    page.set_viewport_size({"width": 390, "height": 844})
    _wait_image_loaded(page, "#avatar", "/avatars/luna/portrait.webp")
    for day, suffix in ((19, "-holiday"), (27, "")):
        page.evaluate("""day => {
            const Previous = Date;
            window.Date = class extends Previous {
                constructor(...args) { super(...(args.length ? args : [2026, 11, day, 10])); }
            };
            if (day === 19) document.dispatchEvent(new Event("visibilitychange"));
            else window.dispatchEvent(new PageTransitionEvent("pageshow", {persisted: true}));
        }""", day)
        large = f"/avatars/luna/portrait{suffix}.webp"
        small = f"/avatars/luna/portrait-sm{suffix}.webp"
        expect(page.locator("#avatar")).to_have_attribute("src", large, timeout=1500)
        _wait_image_loaded(page, "#avatar", large)
        _wait_image_loaded(page, "#avatar-chip", small)
        _wait_image_loaded(page, "#focus-avatar", large)


@pytest.mark.parametrize("day", [19, 26], ids=["dec-19", "dec-26"])
def test_holiday_window_renders_loaded_holiday_portraits_for_luna_and_nico(
    app: AppHarness, day: int
) -> None:
    _mock_local_date(app, month_zero_based=11, day=day, hour=12, minute=0)
    page = _reopen_settled(app)

    # Luna renders holiday portraits everywhere by default.
    avatar = _wait_image_loaded(page, "#avatar", "/avatars/luna/portrait-holiday.webp")
    assert cast("int", avatar["naturalWidth"]) > 0
    assert "/avatars/luna/portrait-sm-holiday.webp 96w" in str(avatar["srcset"])
    assert "/avatars/luna/portrait-holiday.webp 512w" in str(avatar["srcset"])

    chip = _wait_image_loaded(page, "#avatar-chip", "/avatars/luna/portrait-sm-holiday.webp")
    assert chip["naturalWidth"] == 96

    expect(page.locator("#focus-avatar")).to_have_attribute(
        "src", "/avatars/luna/portrait-holiday.webp"
    )

    for width in VIEWPORT_WIDTHS:
        page.set_viewport_size({"width": width, "height": 844})
        _assert_contained(page, "#avatar", "#avatar-frame")

    # Persona picker thumbnails use holiday portraits and fit at every width.
    page.locator("#avatar-pick").click()
    expect(page.locator(".sheet.show")).to_be_visible()
    for persona in ("luna", "nico"):
        thumb = _wait_image_loaded(
            page,
            f'.sheet.show .opt.persona[data-id="{persona}"] img',
            f"/avatars/{persona}/portrait-sm-holiday.webp",
        )
        assert thumb["naturalWidth"] == 96
    for width in VIEWPORT_WIDTHS:
        page.set_viewport_size({"width": width, "height": 844})
        _assert_sheet_rows_contained(page, ".sheet.show .opt.persona")

    # Picking Nico switches every portrait to Nico's holiday portrait.
    page.locator('.sheet.show .opt.persona[data-id="nico"]').click()
    expect(page.locator(".sheet.show")).to_have_count(0)

    nico_avatar = _wait_image_loaded(page, "#avatar", "/avatars/nico/portrait-holiday.webp")
    assert cast("int", nico_avatar["naturalWidth"]) > 0
    nico_chip = _wait_image_loaded(page, "#avatar-chip", "/avatars/nico/portrait-sm-holiday.webp")
    assert nico_chip["naturalWidth"] == 96
    expect(page.locator("#focus-avatar")).to_have_attribute(
        "src", "/avatars/nico/portrait-holiday.webp"
    )

    # Focus mode displays and decodes the holiday portrait cleanly.
    from tests.suites.dom.test_focus_mode import (
        _allow_synthetic_microphone,  # pyright: ignore[reportPrivateUsage]
    )

    _allow_synthetic_microphone(app)
    page.locator("#hands-free").click()
    expect(page.locator("#focus-mode")).to_be_visible()
    focus_img = _wait_image_loaded(page, "#focus-avatar", "/avatars/nico/portrait-holiday.webp")
    assert cast("int", focus_img["naturalWidth"]) > 0
    _assert_contained(page, "#focus-avatar", "#focus-avatar-frame")
    page.locator("#focus-exit").click()
    expect(page.locator("#focus-mode")).to_be_hidden()

    # Assistant message bubble chips wear each speaker's holiday portrait cleanly.
    _render_assistant_bubbles(page, "nico", "luna")
    _wait_assistant_chips_loaded(
        page,
        ["/avatars/nico/portrait-sm-holiday.webp", "/avatars/luna/portrait-sm-holiday.webp"],
    )
    for width in VIEWPORT_WIDTHS:
        page.set_viewport_size({"width": width, "height": 844})
        _assert_contained(page, "#chat .msg.assistant .assistant-chip img", "#chat .msg.assistant")


@pytest.mark.parametrize("locale", ["en", "pt", "es"])
def test_seasonal_portraits_toggle_repaints_live_and_persists_across_reload(
    app: AppHarness, locale: str
) -> None:
    _mock_local_date(app, month_zero_based=11, day=19, hour=12, minute=0)
    page = _reopen_settled(app)
    page.evaluate("(lang) => window.I18n.setLocale(lang)", locale)
    copy = LOCALE_COPY[locale]
    is_legacy = bool(os.getenv("THERAPY_DOM_CAPTURE_V61"))

    _wait_image_loaded(page, "#avatar", "/avatars/luna/portrait-holiday.webp")
    _wait_image_loaded(page, "#avatar-chip", "/avatars/luna/portrait-sm-holiday.webp")
    _render_assistant_bubbles(page, "luna", "nico")
    _wait_assistant_chips_loaded(
        page,
        ["/avatars/luna/portrait-sm-holiday.webp", "/avatars/nico/portrait-sm-holiday.webp"],
    )

    # Open More menu and verify localized row, value, grouping, and layout containment.
    _open_more_sheet(page)
    row = page.locator('.sheet.show button.opt[data-id="seasonal-portraits"]')
    expect(row).to_be_visible()
    expect(row.locator(".ot")).to_have_text(copy["label"])
    expect(row.locator(".ov")).to_have_text(copy["on"])
    if not is_legacy:
        assert row.evaluate(
            "(el) => el.closest('.opt-group')?.dataset?.group || ''"
        ) == copy["app_group"]
    for width in VIEWPORT_WIDTHS:
        page.set_viewport_size({"width": width, "height": 844})
        _assert_sheet_rows_contained(page, '.sheet.show button.opt[data-id="seasonal-portraits"]')

    # Toggle OFF via subsheet and confirm immediate repaint without page reload.
    page.set_viewport_size({"width": 320, "height": 844})
    row.click()
    subsheet = page.locator(".sheet.show")
    expect(subsheet.locator("#sheet-title")).to_have_text(copy["label"])
    expect(subsheet.locator('button.opt[data-id="on"]')).to_have_attribute("aria-checked", "true")
    expect(subsheet.locator('button.opt[data-id="off"]')).to_have_attribute("aria-checked", "false")
    _assert_sheet_rows_contained(page)

    subsheet.locator('button.opt[data-id="off"]').click()
    more_after_off = page.locator('.sheet.show button.opt[data-id="seasonal-portraits"]')
    expect(more_after_off).to_be_visible()
    expect(more_after_off.locator(".ov")).to_have_text(copy["off"])
    _close_sheet(page)

    assert page.evaluate("() => localStorage.getItem('seasonalPortraits')") == "off"
    _wait_image_loaded(page, "#avatar", "/avatars/luna/portrait.webp")
    _wait_image_loaded(page, "#avatar-chip", "/avatars/luna/portrait-sm.webp")
    expect(page.locator("#focus-avatar")).to_have_attribute("src", "/avatars/luna/portrait.webp")
    _wait_assistant_chips_loaded(
        page,
        ["/avatars/luna/portrait-sm.webp", "/avatars/nico/portrait-sm.webp"],
    )

    # Persona picker thumbnails immediately reflect OFF state on an empty conversation.
    _clear_chat(page)
    page.locator("#avatar-pick").click()
    expect(page.locator(".sheet.show")).to_be_visible()
    for persona in ("luna", "nico"):
        _wait_image_loaded(
            page,
            f'.sheet.show .opt.persona[data-id="{persona}"] img',
            f"/avatars/{persona}/portrait-sm.webp",
        )
    _close_sheet(page)

    # Reload persists OFF state across sessions.
    page = _reopen_settled(app)
    assert page.evaluate("() => localStorage.getItem('seasonalPortraits')") == "off"
    _wait_image_loaded(page, "#avatar", "/avatars/luna/portrait.webp")
    _wait_image_loaded(page, "#avatar-chip", "/avatars/luna/portrait-sm.webp")
    _render_assistant_bubbles(page, "luna", "nico")
    _wait_assistant_chips_loaded(
        page,
        ["/avatars/luna/portrait-sm.webp", "/avatars/nico/portrait-sm.webp"],
    )

    # Toggle back ON and confirm immediate repaint to holiday portraits.
    _open_more_sheet(page)
    row = page.locator('.sheet.show button.opt[data-id="seasonal-portraits"]')
    expect(row.locator(".ov")).to_have_text(copy["off"])
    row.click()
    subsheet = page.locator(".sheet.show")
    expect(subsheet.locator('button.opt[data-id="off"]')).to_have_attribute("aria-checked", "true")
    subsheet.locator('button.opt[data-id="on"]').click()
    more_after_on = page.locator('.sheet.show button.opt[data-id="seasonal-portraits"]')
    expect(more_after_on).to_be_visible()
    expect(more_after_on.locator(".ov")).to_have_text(copy["on"])
    _close_sheet(page)

    assert page.evaluate("() => localStorage.getItem('seasonalPortraits')") == "on"
    _wait_image_loaded(page, "#avatar", "/avatars/luna/portrait-holiday.webp")
    _wait_image_loaded(page, "#avatar-chip", "/avatars/luna/portrait-sm-holiday.webp")
    expect(page.locator("#focus-avatar")).to_have_attribute(
        "src", "/avatars/luna/portrait-holiday.webp"
    )
    _wait_assistant_chips_loaded(
        page,
        ["/avatars/luna/portrait-sm-holiday.webp", "/avatars/nico/portrait-sm-holiday.webp"],
    )

    _clear_chat(page)
    page.locator("#avatar-pick").click()
    expect(page.locator(".sheet.show")).to_be_visible()
    for persona in ("luna", "nico"):
        _wait_image_loaded(
            page,
            f'.sheet.show .opt.persona[data-id="{persona}"] img',
            f"/avatars/{persona}/portrait-sm-holiday.webp",
        )
    _close_sheet(page)


@pytest.mark.parametrize(
    ("month_zero_based", "day", "hour", "minute"),
    [
        pytest.param(11, 18, 23, 59, id="dec-18"),
        pytest.param(11, 27, 0, 0, id="dec-27"),
        pytest.param(6, 15, 12, 0, id="jul-15"),
    ],
)
def test_outside_holiday_window_always_uses_standard_portraits_and_hides_toggle(
    app: AppHarness, month_zero_based: int, day: int, hour: int, minute: int
) -> None:
    app.page.evaluate("() => localStorage.setItem('seasonalPortraits', 'on')")
    _mock_local_date(
        app, month_zero_based=month_zero_based, day=day, hour=hour, minute=minute
    )
    page = _reopen_settled(app)

    _wait_image_loaded(page, "#avatar", "/avatars/luna/portrait.webp")
    _wait_image_loaded(page, "#avatar-chip", "/avatars/luna/portrait-sm.webp")
    expect(page.locator("#focus-avatar")).to_have_attribute("src", "/avatars/luna/portrait.webp")

    page.locator("#avatar-pick").click()
    expect(page.locator(".sheet.show")).to_be_visible()
    for persona in ("luna", "nico"):
        _wait_image_loaded(
            page,
            f'.sheet.show .opt.persona[data-id="{persona}"] img',
            f"/avatars/{persona}/portrait-sm.webp",
        )
    _close_sheet(page)

    _render_assistant_bubbles(page, "luna", "nico")
    _wait_assistant_chips_loaded(
        page,
        ["/avatars/luna/portrait-sm.webp", "/avatars/nico/portrait-sm.webp"],
    )
    assert _assistant_chip_srcs(page) == [
        "/avatars/luna/portrait-sm.webp",
        "/avatars/nico/portrait-sm.webp",
    ]

    _open_more_sheet(page)
    expect(page.locator('.sheet.show button.opt[data-id="seasonal-portraits"]')).to_have_count(0)
    _close_sheet(page)


def test_custom_pack_without_holiday_assets_falls_back_cleanly(app: AppHarness) -> None:
    _mock_local_date(app, month_zero_based=11, day=19, hour=12, minute=0)
    luna_large = (STATIC / "avatars/luna/portrait.webp").read_bytes()
    luna_small = (STATIC / "avatars/luna/portrait-sm.webp").read_bytes()
    holiday_requests: list[str] = []

    def serve_custom_pack(route: Route) -> None:
        url = route.request.url
        if url.endswith("/avatars/index.json"):
            route.fulfill(
                status=200,
                content_type="application/json",
                body=json.dumps({"default": "sage", "avatars": ["sage", "luna"]}),
            )
            return
        if url.endswith("/avatars/sage/manifest.json"):
            route.fulfill(
                status=200,
                content_type="application/json",
                body=json.dumps(
                    {
                        "id": "sage",
                        "name": "Sage",
                        "tagline": "Quiet, steady",
                        "light": {"accent": "#3E625C", "accentSoft": "#D6E6E4"},
                        "dark": {"accent": "#7FB8AE", "accentSoft": "#3E625C"},
                    }
                ),
            )
            return
        if url.endswith("/avatars/sage/portrait.webp"):
            route.fulfill(status=200, content_type="image/webp", body=luna_large)
            return
        if url.endswith("/avatars/sage/portrait-sm.webp"):
            route.fulfill(status=200, content_type="image/webp", body=luna_small)
            return
        if url.endswith(
            ("/avatars/sage/portrait-holiday.webp", "/avatars/sage/portrait-sm-holiday.webp")
        ):
            holiday_requests.append(url)
            route.fulfill(status=404, content_type="text/plain", body="missing holiday asset")
            return
        route.fallback()

    _wait_for_companion(app.page)
    app.page.context.route("**/avatars/**", serve_custom_pack)
    app.reopen()
    page = app.page
    _wait_for_companion(page)

    avatar = _wait_image_loaded(page, "#avatar", "/avatars/sage/portrait.webp")
    assert avatar["hidden"] is False
    assert cast("int", avatar["naturalWidth"]) > 0

    chip = _wait_image_loaded(page, "#avatar-chip", "/avatars/sage/portrait-sm.webp")
    assert chip["naturalWidth"] == 96
    assert any(u.endswith("/avatars/sage/portrait-holiday.webp") for u in holiday_requests), (
        "holiday large portrait was never attempted before fallback"
    )
    assert any(u.endswith("/avatars/sage/portrait-sm-holiday.webp") for u in holiday_requests), (
        "holiday small portrait was never attempted before fallback"
    )

    from tests.suites.dom.test_focus_mode import (
        _allow_synthetic_microphone,  # pyright: ignore[reportPrivateUsage]
    )

    _allow_synthetic_microphone(app)
    page.locator("#hands-free").click()
    expect(page.locator("#focus-mode")).to_be_visible()
    focus_img = _wait_image_loaded(page, "#focus-avatar", "/avatars/sage/portrait.webp")
    assert cast("int", focus_img["naturalWidth"]) > 0
    page.locator("#focus-exit").click()
    expect(page.locator("#focus-mode")).to_be_hidden()

    page.locator("#avatar-pick").click()
    expect(page.locator(".sheet.show")).to_be_visible()
    picker_img = _wait_image_loaded(
        page, '.sheet.show .opt.persona[data-id="sage"] img', "/avatars/sage/portrait-sm.webp"
    )
    assert picker_img["naturalWidth"] == 96
    _close_sheet(page)

    page.evaluate(
        """() => {
            const chat = document.getElementById('chat');
            chat.replaceChildren();
            const msg = document.createElement('div');
            msg.className = 'msg assistant';
            msg.textContent = 'Fallback check.';
            chat.appendChild(msg);
        }"""
    )
    _wait_assistant_chips_loaded(page, ["/avatars/sage/portrait-sm.webp"])
