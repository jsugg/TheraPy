"""Light mode: chosen in the More menu, remembered on the device, and only a change of colours."""

from __future__ import annotations

import json
import re
from base64 import b64decode
from dataclasses import dataclass
from io import BytesIO
from typing import Any, cast

import pytest
from PIL import Image
from playwright.sync_api import BrowserContext, FloatRect, Page, expect

from tests.suites.dom.app_screens import API, SCREENS, show
from tests.suites.dom.conftest import STATIC
from tests.suites.dom.harness import ORIGIN, AppHarness
from tests.suites.dom.test_launch_breath import ScreencastFrame
from tests.suites.dom.test_one_unlock_per_launch import INSTALLED, Origin
from tests.suites.dom.test_one_unlock_per_launch import origin as origin
from tests.suites.dom.test_one_unlock_per_launch import phone as phone
from tests.utils.type_contracts import CdpCommands

pytestmark = pytest.mark.dom

LIGHT_GROUND = "#EFECE6"
DARK_GROUND = "#0B0F0E"
COPY = {
    "en": ("Appearance", "Light", "Dark"),
    "es": ("Apariencia", "Claro", "Oscuro"),
    "pt": ("Aparência", "Claro", "Escuro"),
}
# The dark mode people already have. Light mode may not move any of these.
DARK_TOKENS = {
    "--ink-000": "#0B0F0E", "--ink-100": "#141B19", "--ink-200": "#1C2523", "--ink-300": "#26312E",
    "--ink-400": "#33403D", "--field-edge": "#64716E", "--text-hi": "#E8EDEB", "--text-mid": "#A7B4B1",
    "--text-low": "#859592", "--warn": "#D9A441", "--danger": "#D9736B", "--offline": "#5A6664",
    "--positive": "#5FB283", "--positive-ink": "#0B0F0E", "--border": "rgb(255 255 255 / 0.08)",
    "--shadow": "0 18px 45px rgb(0 0 0 / 0.34)", "--edge-1": "inset 0 0 0 1px rgb(255 255 255 / .04)",
    "--edge-2": "inset 0 0 0 1px rgb(255 255 255 / .08)",
}
DARK_ACCENTS = {
    "luna": {"--accent": "#7FB8AE", "--accent-dim": "#3E625C", "--accent-soft": "#3E625C",
             "--accent-glow": "#B6E0D8", "--accent-ink": "#08110F"},
    "nico": {"--accent": "#C08457", "--accent-dim": "#5E4433", "--accent-soft": "#5E4433",
             "--accent-glow": "#E3B48D", "--accent-ink": "#120C08"},
}
_LOOK = """() => {
  const root = getComputedStyle(document.documentElement);
  return {ground: getComputedStyle(document.body).backgroundColor, scheme: root.colorScheme,
    bar: document.querySelector('meta[name=theme-color]').content};
}"""
_ROW = ".sheet.show button[data-id='appearance']"


def _look(ground: str, scheme: str) -> dict[str, str]:
    red, green, blue = (int(ground[at:at + 2], 16) for at in (1, 3, 5))
    return {"ground": f"rgb({red}, {green}, {blue})", "scheme": scheme, "bar": ground}


LIGHT, DARK = _look(LIGHT_GROUND, "light"), _look(DARK_GROUND, "dark")


@pytest.fixture(params=["v62", "v61"])
def client(request: pytest.FixtureRequest, app: AppHarness, monkeypatch: pytest.MonkeyPatch) -> AppHarness:
    if request.param == "v61":
        monkeypatch.setenv("THERAPY_DOM_CAPTURE_V61", "1")
    else:
        monkeypatch.delenv("THERAPY_DOM_CAPTURE_V61", raising=False)
    app.reopen()
    return app


def _choose(page: Page, mode: str) -> None:
    page.locator("#more").click()
    page.locator(_ROW).click()
    page.locator(f".sheet.show button[data-id='{mode}']").click()
    expect(page.locator(_ROW)).to_be_visible()


def _in_light(app: AppHarness, api: dict[str, dict[str, object]] | None = None) -> Page:
    app.api.update(api or {})
    app.page.evaluate("() => localStorage.setItem('appearance', 'light')")
    app.reopen()
    return app.page


@pytest.mark.parametrize("locale", COPY)
def test_the_menu_offers_light_and_dark_and_the_choice_survives_a_restart(client: AppHarness, locale: str) -> None:
    label, light, dark = COPY[locale]
    page = client.page
    page.evaluate("locale => I18n.setLocale(locale)", locale)
    page.locator("#more").click()
    row = page.locator(_ROW)
    expect(row.locator(".ot")).to_have_text(label)
    expect(row.locator(".ov")).to_have_text(dark)
    assert row.evaluate("el => el.parentElement === el.parentElement.querySelector('[data-id=interface]').parentElement")
    row.click()
    expect(page.locator(".sheet.show h3")).to_have_text(label)
    choices = page.locator(".sheet.show button[role=radio], .sheet.show button[aria-checked]")
    expect(choices.locator(".ot")).to_have_text([light, dark])
    expect(page.locator(".sheet.show [aria-checked=true] .ot")).to_have_text(dark)
    assert page.evaluate(_LOOK) == DARK

    page.locator(".sheet.show button[data-id='light']").click()
    expect(page.locator(_ROW).locator(".ov")).to_have_text(light)
    assert page.evaluate(_LOOK) == LIGHT

    client.reopen()
    assert client.page.evaluate(_LOOK) == LIGHT
    _choose(client.page, "dark")
    assert client.page.evaluate(_LOOK) == DARK
    client.reopen()
    assert client.page.evaluate(_LOOK) == DARK


@pytest.mark.parametrize("scheme", ["light", "dark"])
@pytest.mark.parametrize("persona", DARK_ACCENTS)
def test_dark_is_the_default_and_unchanged_whatever_the_phone_says(
    client: AppHarness, scheme: Any, persona: str,
) -> None:
    client.page.emulate_media(color_scheme=scheme)
    client.reopen()
    page = client.page
    page.evaluate("persona => Companion.selectAvatar(persona)", persona)
    page.wait_for_function("persona => document.documentElement.dataset.persona === persona", arg=persona)
    assert page.evaluate(_LOOK) == DARK
    expected = {**DARK_TOKENS, **DARK_ACCENTS[persona]}
    assert page.evaluate(
        """names => Object.fromEntries(names.map(name =>
          [name, getComputedStyle(document.documentElement).getPropertyValue(name).trim()]))""",
        list(expected),
    ) == expected


@pytest.mark.parametrize("scheme", ["light", "dark"])
def test_light_does_not_depend_on_the_phone(app: AppHarness, scheme: Any) -> None:
    app.page.emulate_media(color_scheme=scheme)
    assert _in_light(app).evaluate(_LOOK) == LIGHT


def test_light_mode_works_when_the_device_keeps_nothing(app: AppHarness) -> None:
    app.page.add_init_script(
        "Object.defineProperty(window, 'localStorage', {get() { throw new DOMException('no', 'SecurityError'); }})"
    )
    app.reopen()
    assert app.page.evaluate(_LOOK) == DARK
    _choose(app.page, "light")
    assert app.page.evaluate(_LOOK) == LIGHT


_STILL = "*, *::before, *::after { animation: none !important; transition: none !important; caret-color: transparent !important; }"


_COLOURS = """() => [document.documentElement, ...document.querySelectorAll('body *')].map((el) =>
  ['', '::before', '::after', '::placeholder'].map((part) => {
    const style = getComputedStyle(el, part || null);
    return [style.color, style.background, style.borderColor, style.boxShadow, style.outlineColor, style.fill,
      style.stroke, style.opacity, style.filter, style.colorScheme].join('|');
  }).join())"""


@pytest.mark.parametrize("name", ["chat", "more", "check-ins"])
def test_going_back_to_dark_leaves_no_trace(app: AppHarness, name: str) -> None:
    app.api.update(API)
    app.reopen()
    page = app.page
    show(page, name)
    page.add_style_tag(content=_STILL)
    before = page.evaluate(_COLOURS)
    page.evaluate("() => { Appearance.mode = 'light'; }")
    assert page.evaluate(_COLOURS) != before
    page.evaluate("() => { Appearance.mode = 'dark'; }")
    assert page.evaluate(_COLOURS) == before
    assert not page.locator("html[data-theme]").count()


# One step, so nothing the app does by itself lands between the two measurements.
_MOVED = """() => {
  const layout = () => [...document.querySelectorAll('body *')].map((el) => {
    // Blink's UA `details::details-content { content-visibility: hidden }` can report
    // 0x0 on the first getBoundingClientRect() and its unlocked rect after a root
    // style recalc even while the disclosure stays closed. Measure visibility and
    // computed style unconditionally; measure rects when not locked inside a closed details.
    const locked = Boolean(el.closest('details:not([open])') && !el.closest('summary') && !el.matches('details'));
    const box = locked ? {x: 0, y: 0, width: 0, height: 0} : el.getBoundingClientRect();
    const style = getComputedStyle(el);
    return [el.tagName + '#' + el.id + '.' + (el.getAttribute('class') || ''), el.checkVisibility(),
      box.x, box.y, box.width, box.height,
      style.font, style.letterSpacing, style.padding, style.borderWidth, style.borderRadius, style.display,
      el.children.length ? '' : el.textContent].join(' ');
  });
  const dark = layout();
  Appearance.mode = 'light';
  const light = layout();
  const lit = document.documentElement.dataset.theme;
  Appearance.mode = 'dark';
  return {
    lit,
    count: dark.length,
    moved: dark.flatMap((line, at) => (line === light[at] ? [] : [{dark: line, light: light[at]}])).slice(0, 5),
  };
}"""
WIDTHS = (320, 390, 414, 1280)


@pytest.mark.parametrize("name", SCREENS)
def test_only_colours_change(app: AppHarness, name: str) -> None:
    app.api.update(API)
    app.reopen()
    page = app.page
    show(page, name)
    page.add_style_tag(content=_STILL)
    for width in WIDTHS:
        page.set_viewport_size({"width": width, "height": 844})
        page.wait_for_timeout(300)
        found = page.evaluate(_MOVED)
        assert found["lit"] == "light"
        assert found["count"] > 100
        assert found["moved"] == [], width


Colour = tuple[float, float, float]

_PAINTED = """() => {
  const colour = (value) => {
    const n = (value.match(/-?[\\d.]+(?:e-?\\d+)?/g) || [0, 0, 0, 0]).map(Number);
    const scale = value.startsWith('color(') ? 255 : 1;
    return [n[0] * scale, n[1] * scale, n[2] * scale, n[3] ?? 1];
  };
  const fade = (el) => { let all = 1; for (; el; el = el.parentElement) all *= Number(getComputedStyle(el).opacity); return all; };
  const name = (el) => el.tagName.toLowerCase() + (el.id ? '#' + el.id : '')
    + (el.getAttribute('class') ? '.' + el.getAttribute('class').trim().replace(/\\s+/g, '.') : '');
  const seen = (el, box) => {
    if (box.width < 1 || box.height < 1 || el.closest(':disabled, [aria-disabled=true], .sr-only')) return false;
    if (!el.checkVisibility({visibilityProperty: true})) return false;
    const x = box.x + box.width / 2, y = box.y + box.height / 2;
    if (x < 0 || y < 0 || x >= innerWidth || y >= innerHeight) return false;
    const top = document.elementFromPoint(x, y);
    return Boolean(top && (el.contains(top) || top.contains(el)));
  };
  const found = [];
  const add = (kind, el, box, colours, opacity = fade(el)) => {
    if (seen(el, box)) found.push({kind, name: name(el), box: [box.x, box.y, box.width, box.height],
      colours: colours.map(([r, g, b, a]) => [r, g, b, a * opacity])});
  };
  const walk = document.createTreeWalker(document.body, NodeFilter.SHOW_TEXT);
  for (let node = walk.nextNode(); node; node = walk.nextNode()) {
    const el = node.parentElement;
    if (!node.textContent.trim() || el.closest('script, style, option')) continue;
    const range = document.createRange();
    range.selectNodeContents(node);
    const style = getComputedStyle(el);
    const line = range.getClientRects()[0];
    if (line) add('text', el, line, [colour(el.closest('svg') ? style.fill : style.color)]);
  }
  for (const el of document.querySelectorAll('input, textarea, select')) {
    if (el.closest('[type=file], [type=hidden]')) continue;
    const text = el.value || el.tagName === 'SELECT' ? getComputedStyle(el) : getComputedStyle(el, '::placeholder');
    if (el.value || el.placeholder || el.tagName === 'SELECT') add('text', el, el.getBoundingClientRect(), [colour(text.color)]);
  }
  for (const el of document.querySelectorAll('svg.icon, .opt .check svg')) {
    add('symbol', el, el.getBoundingClientRect(), [colour(getComputedStyle(el).color)]);
  }
  for (const el of document.querySelectorAll('.wave-bar')) {
    add('symbol', el, el.getBoundingClientRect(), [colour(getComputedStyle(el).backgroundColor)]);
  }
  for (const el of document.querySelectorAll('.rec-dot, .voice-status-dots span, .grab')) {
    add('symbol', el, el.getBoundingClientRect(), [colour(getComputedStyle(el).backgroundColor)]);
  }
  for (const el of document.querySelectorAll('body *')) {
    for (const side of ['::before', '::after']) {
      const style = getComputedStyle(el, side);
      const shape = style.maskImage !== 'none' && style.maskImage.startsWith('url');
      if (style.content !== 'none' && shape && style.display !== 'none') {
        add('symbol', el, el.getBoundingClientRect(), [colour(style.backgroundColor)]);
      }
    }
  }
  const outlined = `input:not([type=file]):not([type=hidden]):not(.sessions-search input):not([type=time]), select, textarea,
    .sessions-search, .dock .aux, .halo, .opt[aria-checked=true], .opt.danger.hard, .filter-chip, .memory-tabs button,
    .network-banner, .banner-action, .danger-outline, .review-queue, .microphone-notice, #microphone-retry,
    .msg.user[data-queued], .msg.user[data-voice-unsent], .session-card:has(.session-active), .sessions-new,
    .workspace-card button:not(.filter-chip), .claim-decide button, .breath-ring,
    .graph-cluster circle:not(.graph-hit), [data-therapy-gate] :is(button:not(.is-quiet), input), #google, #submit`;
  for (const el of document.querySelectorAll(outlined)) {
    const style = getComputedStyle(el);
    const lines = [colour(style.backgroundColor)];
    if (parseFloat(style.borderTopWidth) && style.borderTopStyle !== 'none') lines.push(colour(style.borderTopColor));
    if (el.closest('svg')) lines.push(colour(style.stroke));
    const ring = style.boxShadow.match(/(?:rgba?|color)\\([^)]*\\)(?= 0px 0px 0px \\S+ inset)/);
    if (ring) lines.push(colour(ring[0]));
    if (el.matches('#push-subscribe, #push-unsubscribe') && !lines.some((line) => line[3])) continue;
    add('outline', el, el.getBoundingClientRect(), lines);
  }
  return found;
}"""

_BARE = """
  * { color: transparent !important; -webkit-text-fill-color: transparent !important; outline: none !important; pointer-events: auto !important; }
  svg.icon, .check svg, svg text, .wave-bar, .rec-dot, .voice-status-dots span, .grab { visibility: hidden !important; }
  ::placeholder { color: transparent !important; }
"""


def _luminance(colour: Colour) -> float:
    parts = [v / 255 for v in colour]
    red, green, blue = (v / 12.92 if v <= 0.04045 else ((v + 0.055) / 1.055) ** 2.4 for v in parts)
    return 0.2126 * red + 0.7152 * green + 0.0722 * blue


def _ratio(one: Colour, other: Colour) -> float:
    low, high = sorted((_luminance(one), _luminance(other)))
    return (high + 0.05) / (low + 0.05)


@dataclass(frozen=True)
class Faint:
    kind: str
    name: str
    ratio: float


def _audit(page: Page) -> tuple[int, list[Faint]]:
    """How many texts, symbols and outlines are on screen, and which are too faint against what is behind them."""
    hit = page.add_style_tag(content="* { pointer-events: auto !important; }")
    painted = cast("list[dict[str, Any]]", page.evaluate(_PAINTED))
    bare = page.add_style_tag(content=_BARE)
    picture = Image.open(BytesIO(page.screenshot(animations="disabled"))).convert("RGB")
    for style in (hit, bare):
        style.evaluate("el => el.remove()")

    def ground(points: list[tuple[float, float]]) -> Colour:
        inside = [cast(Colour, picture.getpixel((int(x), int(y)))) for x, y in points
                  if 0 <= x < picture.width and 0 <= y < picture.height]
        return sorted(inside, key=_luminance)[len(inside) // 2]

    faint: list[Faint] = []
    for item in painted:
        x, y, width, height = item["box"]
        if item["kind"] == "outline":
            points = [(x - 3, y + height / 2), (x + width + 3, y + height / 2), (x + width / 2, y - 3)]
        else:
            points = [(x + width * a / 8, y + height * b / 4) for a in range(1, 8) for b in range(1, 4)]
        behind = ground(points)
        ratio = max(
            _ratio(cast(Colour, tuple(c * alpha + b * (1 - alpha) for c, b in zip(colour, behind, strict=True))), behind)
            for *colour, alpha in item["colours"]
        )
        if ratio < (4.5 if item["kind"] == "text" else 3):
            faint.append(Faint(item["kind"], item["name"], round(ratio, 2)))
    return len(painted), faint


@pytest.mark.parametrize("name", SCREENS)
def test_everything_can_be_read_in_light_mode(app: AppHarness, name: str) -> None:
    page = _in_light(app, API)
    show(page, name)
    # The whole of a scrolling page, not only its first screen.
    height = 3000 if name in {"memory", "check-ins", "your-data"} else 1300
    for width, persona in zip(WIDTHS, ("luna", "nico", "luna", "nico"), strict=True):
        page.evaluate("persona => { document.documentElement.dataset.persona = persona; }", persona)
        page.set_viewport_size({"width": width, "height": height})
        page.wait_for_timeout(700)
        count, faint = _audit(page)
        # Clean hands-free portrait view intentionally shows only #focus-exit and #focus-presence (no subtitle).
        min_count = 2 if name == "focus" else 3
        assert count >= min_count, "The screen is empty"
        assert faint == [], (width, persona)
        assert page.evaluate("""() => [...document.querySelectorAll('input, select, textarea, button')]
          .filter((el) => getComputedStyle(el).colorScheme !== 'light').map((el) => el.id || el.className)""") == []


def test_the_mark_of_the_memory_map_brings_no_dark_tile(app: AppHarness) -> None:
    page = _in_light(app, API)
    show(page, "memory")
    box = page.locator(".graph-mark image").bounding_box()
    assert box is not None
    picture = Image.open(BytesIO(page.screenshot())).convert("RGB")
    corners = [cast(Colour, picture.getpixel((round(box["x"] + box["width"] * x), round(box["y"] + box["height"] * y))))
               for x in (0.15, 0.85) for y in (0.15, 0.85)]
    assert min(map(_luminance, corners)) > 0.8
    inside = picture.crop((round(box["x"]), round(box["y"]), round(box["x"] + box["width"]), round(box["y"] + box["height"])))
    assert min(_luminance(cast(Colour, colour)) for _, colour in inside.getcolors(4096) or []) < 0.4, "The mark is gone"


@pytest.mark.parametrize(("css", "kind"), [
    (".msg { color: var(--text-low) !important; opacity: .6; }", "text"),
    (".app-header .icon { color: #A7B4B1; }", "symbol"),
    (".dock .aux { box-shadow: inset 0 0 0 1px #C5CFCC !important; }", "outline"),
])
def test_the_contrast_check_sees_what_is_too_faint(app: AppHarness, css: str, kind: str) -> None:
    page = _in_light(app, API)
    show(page, "chat")
    page.add_style_tag(content=_STILL + css)
    assert kind in {item.kind for item in _audit(page)[1]}


_GATED: dict[str, object] = {
    "mode": "required", "account_id": "qa", "signed_in": True, "locked": True, "pin_set": True, "passkeys": 1,
    "recently_unlocked": False,
}


def _gate(page: Page, me: dict[str, object], status: int = 200) -> None:
    html = (STATIC / "index.html").read_text().split('<script src="/ui/toast.js">')[0]
    page.route(ORIGIN, lambda route: route.fulfill(
        content_type="text/html", body=html + '<script src="/ui/account-gate.js"></script></body></html>'))
    page.route("**/api/auth/**", lambda route: route.fulfill(status=status, json=me))


@pytest.mark.parametrize("width", WIDTHS)
@pytest.mark.parametrize(("me", "status", "sheet"), [
    (_GATED, 200, "therapy-lock"),
    ({**_GATED, "locked": False, "pin_set": False, "passkeys": 0}, 200, "therapy-lock-offer"),
    ({}, 503, "therapy-unreachable"),
])
def test_the_lock_screen_is_light_and_readable(
    static_page: Page, me: dict[str, object], status: int, sheet: str, width: int,
) -> None:
    page = static_page
    page.set_viewport_size({"width": width, "height": 844})
    _gate(page, me, status)
    page.add_init_script("localStorage.setItem('appearance', 'light')")
    page.goto(ORIGIN)
    expect(page.locator(f"#{sheet}")).to_be_visible()
    page.evaluate("""() => { const line = document.getElementById('therapy-lock-message');
      if (line) line.textContent = 'Wrong PIN.'; }""")
    page.wait_for_timeout(600)
    assert page.locator(f"#{sheet}").evaluate("el => getComputedStyle(el).backgroundColor") == LIGHT["ground"]
    count, faint = _audit(page)
    assert count > 3
    assert faint == []


def test_the_pin_is_light_even_when_the_app_styles_do_not_arrive(static_page: Page) -> None:
    page = static_page
    _gate(page, _GATED)
    page.route("**/*.css", lambda route: route.fulfill(status=503, body=""))
    page.add_init_script("localStorage.setItem('appearance', 'light')")
    page.goto(ORIGIN)
    expect(page.locator("#therapy-lock")).to_be_visible()
    page.wait_for_timeout(600)
    assert page.locator("#therapy-lock").evaluate("el => getComputedStyle(el).backgroundColor") == LIGHT["ground"]
    count, faint = _audit(page)
    assert count > 3
    assert faint == []


@pytest.mark.parametrize("width", [320, 414, 1280])
def test_sign_in_follows_the_choice(static_page: Page, width: int) -> None:
    page = static_page
    page.set_viewport_size({"width": width, "height": 844})
    page.goto(f"{ORIGIN}signin.html")
    assert page.evaluate(_LOOK) == DARK
    page.evaluate("() => localStorage.setItem('appearance', 'light')")
    page.reload()
    expect(page.locator("#credentials")).to_be_visible()
    page.evaluate("""() => {
      document.getElementById('form-error').textContent = 'That did not work.';
      document.getElementById('reveal').hidden = false;
      document.getElementById('forgot').hidden = false;
    }""")
    assert page.evaluate(_LOOK) == LIGHT
    count, faint = _audit(page)
    assert count > 3
    assert faint == []


def _film(phone: BrowserContext, origin: Origin, width: int) -> list[Image.Image]:
    """Every frame the screen shows from the tap on the icon to the open chat."""
    page = phone.new_page()
    page.set_viewport_size({"width": width, "height": 800})
    # Let about:blank finish painting at the wider viewport before filming;
    # otherwise frame 0 can catch the unpainted 390->414 resize gutter.
    page.evaluate("() => new Promise(resolve => requestAnimationFrame(() => requestAnimationFrame(resolve)))")
    session = phone.new_cdp_session(page)
    cdp = cast(CdpCommands, session)
    shots: list[tuple[float, bytes]] = []

    def keep(event: dict[str, object]) -> None:
        frame = cast(ScreencastFrame, event)
        shots.append((frame["metadata"]["timestamp"], b64decode(frame["data"])))
        cdp.send("Page.screencastFrameAck", {"sessionId": frame["sessionId"]})

    session.on("Page.screencastFrame", keep)
    cdp.send("Emulation.setCPUThrottlingRate", {"rate": 4})
    cdp.send("Page.startScreencast", {"format": "png", "everyNthFrame": 1})
    origin.locked = True
    page.goto(origin.url + "?launch=installed", wait_until="commit")
    expect(page.locator("#therapy-lock-pin input")).to_be_visible(timeout=15000)
    page.wait_for_timeout(500)
    page.locator("#therapy-lock-pin input").fill("1234")
    page.locator("#therapy-lock-pin input").press("Enter")
    expect(page.locator("#mic")).to_be_visible()
    page.wait_for_timeout(700)
    cdp.send("Page.stopScreencast")
    page.close()
    return [Image.open(BytesIO(data)).convert("RGB") for _, data in sorted(shots)]


def _corners(frame: Image.Image) -> list[float]:
    return [_luminance(cast(Colour, frame.getpixel((x, y))))
            for x in (4, frame.width - 5) for y in (4, frame.height - 5)]


@pytest.mark.parametrize("width", [320, 414])
def test_no_frame_of_a_light_opening_is_dark(phone: BrowserContext, origin: Origin, width: int) -> None:
    page = phone.new_page()
    page.goto(origin.url)
    page.evaluate("() => localStorage.setItem('appearance', 'light')")
    page.close()
    frames = _film(phone, origin, width)
    assert len(frames) > 10
    assert [n for n, frame in enumerate(frames) if min(_corners(frame)) < 0.6] == []


def test_the_first_light_picture_does_not_wait_for_anything(static_page: Page) -> None:
    page = static_page
    page.set_viewport_size({"width": 360, "height": 800})
    html = (STATIC / "index.html").read_text().split("<symbol ", 1)[0].replace(INSTALLED, "@media all")
    page.add_init_script("localStorage.setItem('appearance', 'light')")
    page.route(ORIGIN, lambda route: route.fulfill(content_type="text/html", body=html))
    asked: list[str] = []
    page.on("request", lambda request: asked.append(request.resource_type))
    page.goto(ORIGIN)
    expect(page.locator(".launch-name")).to_be_visible(timeout=1000)
    picture = Image.open(BytesIO(page.screenshot())).convert("RGB")
    assert min(_corners(picture)) > 0.6
    assert "script" not in asked
    assert page.locator("meta[name=theme-color]").get_attribute("content") == LIGHT_GROUND
    box = page.locator(".launch-name").bounding_box()
    assert box is not None
    name = page.locator(".launch-name").evaluate("el => getComputedStyle(el).color")
    red, green, blue = map(float, re.findall(r"[\d.]+", name)[:3])
    behind = cast(Colour, picture.getpixel((int(box["x"]) - 4, int(box["y"]))))
    assert _ratio((red, green, blue), behind) >= 4.5


def test_the_pages_name_the_light_ground_the_tokens_define() -> None:
    tokens = (STATIC / "ui/tokens.css").read_text()
    light = tokens.split(':root[data-theme="light"] {', 1)[1].split("}", 1)[0]
    values = dict(re.findall(r"(--[\w-]+):\s*(#[0-9A-Fa-f]{6});", light))
    assert values["--ink-000"] == LIGHT_GROUND
    assert values["--text-mid"].replace("#", "stroke='%23") in light
    for page in ("index.html", "signin.html"):
        assert LIGHT_GROUND in (STATIC / page).read_text(), page
    gate = (STATIC / "ui/account-gate.js").read_text()
    fallback = dict(re.findall(r"(--[\w-]+):(#[0-9a-f]{6})", gate.split(":where([data-theme=light])", 1)[1].split("}", 1)[0]))
    used = {name for name in re.findall(r"var\((--[\w-]+),#", gate)}
    assert fallback.keys() == used
    assert {name: value.upper() for name, value in fallback.items()} == {name: values[name] for name in used}


def test_the_manifest_still_draws_the_dark_launch() -> None:
    manifest = json.loads((STATIC / "manifest.webmanifest").read_text())
    assert (manifest["background_color"], manifest["theme_color"]) == (DARK_GROUND, DARK_GROUND)


def test_every_portrait_asset_is_transparent_for_theme_adaptive_backdrops() -> None:
    portraits = sorted((STATIC / "avatars").glob("*/*.webp"))
    assert len(portraits) == 24
    for path in portraits:
        with Image.open(path) as image:
            assert image.mode == "RGBA", f"{path.name} has mode {image.mode}, expected RGBA"
            alpha = image.getchannel("A")
            w, h = image.size
            for corner in ((0, 0), (w - 1, 0), (w // 8, 2), (w - 1 - w // 8, 2)):
                assert cast(int, alpha.getpixel(corner)) <= 10, (path.name, corner)
            hist = alpha.histogram()
            total = w * h
            transparent_share = sum(hist[:16]) / total
            opaque_share = sum(hist[245:]) / total
            assert transparent_share >= 0.45, (path.name, transparent_share)
            assert opaque_share >= 0.30, (path.name, opaque_share)


def _sample_portrait_rim(picture: Image.Image, box: FloatRect) -> Colour:
    """Sample upper outer ring pixels inside a circular portrait (just inside top arc)."""
    cx = box["x"] + box["width"] / 2
    cy = box["y"] + box["height"] / 2
    r = min(box["width"], box["height"]) / 2
    # Sample at roughly 10:30 and 1:30 along radius 0.78 (outside ears/head, inside the circle).
    points = [
        (cx - r * 0.54, cy - r * 0.56),
        (cx + r * 0.54, cy - r * 0.56),
        (cx - r * 0.62, cy - r * 0.44),
        (cx + r * 0.62, cy - r * 0.44),
    ]
    samples = [
        cast(Colour, picture.getpixel((round(x), round(y))))
        for x, y in points
        if 0 <= round(x) < picture.width and 0 <= round(y) < picture.height
    ]
    assert samples
    return sorted(samples, key=_luminance)[len(samples) // 2]


@pytest.mark.parametrize("animal", ["cats", "dogs"])
def test_portraits_harmonise_with_warm_paper_in_light_mode_and_twilight_in_dark_mode(
    app: AppHarness, animal: str,
) -> None:
    page = _in_light(app)
    page.evaluate(
        "animal => { localStorage.setItem('companionAnimal', animal); }",
        animal,
    )
    app.reopen()
    page = app.page
    page.set_viewport_size({"width": 390, "height": 844})
    page.evaluate("() => Companion.init()")
    page.wait_for_load_state("networkidle")
    page.add_style_tag(content=_STILL)

    # Warm Paper surface tokens on Light Mode.
    tokens = page.evaluate(
        """() => {
          const s = getComputedStyle(document.documentElement);
          return {
            ground: s.getPropertyValue('--ink-000').trim().toUpperCase(),
            card: s.getPropertyValue('--ink-100').trim().toUpperCase(),
            user: s.getPropertyValue('--user').trim().toUpperCase(),
          };
        }"""
    )
    assert tokens == {"ground": "#EFECE6", "card": "#FAF8F5", "user": "#E3DFD6"}

    # Check both Luna and Nico hero portraits in Light Mode (warm eucalyptus vs terracotta linen).
    rims: dict[str, Colour] = {}
    for persona in ("luna", "nico"):
        page.evaluate("p => Companion.selectAvatar(p)", persona)
        page.wait_for_function("p => document.documentElement.dataset.persona === p", arg=persona)
        page.wait_for_function("() => document.getElementById('avatar')?.complete")
        page.wait_for_timeout(150)
        box = page.locator("#avatar").bounding_box()
        assert box is not None
        shot = Image.open(BytesIO(page.screenshot(animations="disabled"))).convert("RGB")
        rim = _sample_portrait_rim(shot, box)
        rims[persona] = rim
        assert _luminance(rim) > 0.60, (animal, persona, rim)
    # Nico sits on warm terracotta linen (R > B); Luna sits on warm eucalyptus (G > B).
    assert rims["nico"][0] > rims["nico"][2] + 8, rims["nico"]
    assert rims["luna"][1] > rims["luna"][2], rims["luna"]

    # Companion picker renders BOTH Luna and Nico simultaneously with their own persona studio tints.
    expect(page.locator("#avatar-pick")).to_be_enabled()
    page.locator("#avatar-pick").click()
    expect(page.locator(".sheet.show .opt.persona img")).to_have_count(2)
    page.wait_for_timeout(150)
    picker_shot = Image.open(BytesIO(page.screenshot(animations="disabled"))).convert("RGB")
    picker_rims: dict[str, Colour] = {}
    for idx, persona in enumerate(("luna", "nico")):
        pbox = page.locator(".sheet.show .opt.persona img").nth(idx).bounding_box()
        assert pbox is not None
        prim = _sample_portrait_rim(picker_shot, pbox)
        picker_rims[persona] = prim
        assert _luminance(prim) > 0.55, ("picker", animal, persona, prim)
    assert picker_rims["nico"][0] > picker_rims["nico"][2] + 8, picker_rims["nico"]
    assert picker_rims["luna"][1] > picker_rims["luna"][2], picker_rims["luna"]
    page.keyboard.press("Escape")

    # Focus mode (#focus-avatar) also renders with warm light medallion.
    from tests.suites.dom.test_focus_mode import (
        _allow_synthetic_microphone,  # pyright: ignore[reportPrivateUsage]
    )

    _allow_synthetic_microphone(app)
    page.locator("#hands-free").click()
    expect(page.locator("#focus-mode")).to_be_visible()
    page.wait_for_timeout(150)
    fbox = page.locator("#focus-avatar").bounding_box()
    assert fbox is not None
    fshot = Image.open(BytesIO(page.screenshot(animations="disabled"))).convert("RGB")
    assert _luminance(_sample_portrait_rim(fshot, fbox)) > 0.60, ("focus", animal)
    page.locator("#focus-exit").click()
    expect(page.locator("#focus-mode")).to_be_hidden()

    # Assistant bubble chips (.assistant-chip) keep each speaker's own warm studio tint simultaneously.
    page.evaluate(
        """() => {
          const chat = document.getElementById('chat');
          chat.replaceChildren();
          const luna = document.createElement('div');
          luna.className = 'msg assistant';
          luna.dataset.persona = 'luna';
          luna.textContent = 'Warm paper reply from Luna.';
          const divider = document.createElement('div');
          divider.className = 'msg user';
          divider.textContent = 'Hello!';
          const nico = document.createElement('div');
          nico.className = 'msg assistant';
          nico.dataset.persona = 'nico';
          nico.textContent = 'Warm paper reply from Nico.';
          chat.append(luna, divider, nico);
        }"""
    )
    page.wait_for_function(
        "() => document.querySelectorAll('#chat .assistant-chip img').length === 2",
        timeout=5000,
    )
    page.wait_for_timeout(150)
    cshot = Image.open(BytesIO(page.screenshot(animations="disabled"))).convert("RGB")
    for idx, persona in enumerate(("luna", "nico")):
        cbox = page.locator("#chat .assistant-chip").nth(idx).bounding_box()
        assert cbox is not None
        assert _luminance(_sample_portrait_rim(cshot, cbox)) > 0.55, ("chat-chip", animal, persona)

    # Clear synthetic chat back to home hero, then verify Dark Mode preserves twilight depth.
    page.evaluate("() => { document.getElementById('chat').replaceChildren(); }")
    page.evaluate("() => { Appearance.mode = 'dark'; }")
    page.wait_for_timeout(150)
    dark_box = page.locator("#avatar").bounding_box()
    assert dark_box is not None
    dark_shot = Image.open(BytesIO(page.screenshot(animations="disabled"))).convert("RGB")
    dark_rim = _sample_portrait_rim(dark_shot, dark_box)
    assert _luminance(dark_rim) < 0.08, (animal, dark_rim)
    assert page.locator("#avatar").evaluate("el => getComputedStyle(el).filter") == "none"
