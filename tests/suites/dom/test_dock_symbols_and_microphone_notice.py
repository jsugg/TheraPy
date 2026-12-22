"""The dock's side buttons are easy to see and a broken microphone says so above the mic."""

from __future__ import annotations

import io
from typing import Any, cast

import pytest
from PIL import Image
from playwright.sync_api import Page, expect

from tests.suites.dom.harness import AppHarness

pytestmark = [
    pytest.mark.dom,
    pytest.mark.parametrize("dom_browser", ["chromium", "webkit"], indirect=True),
]

PHONE_WIDTHS = [320, 360, 375, 390, 414]
SIDES = ["#text-toggle", "#hands-free"]

# Ink measured on the dock that was too small to see (width, height in CSS px).
SMALL_INK = {"#text-toggle": (20, 14), "#hands-free": (20, 10)}

_CONTRAST = """
const probe = document.createElement("canvas").getContext("2d", {willReadFrequently: true});
const rgba = color => {
  probe.clearRect(0, 0, 1, 1);
  probe.fillStyle = color;
  probe.fillRect(0, 0, 1, 1);
  return [...probe.getImageData(0, 0, 1, 1).data];
};
const luminance = color => rgba(color).slice(0, 3)
  .map(v => v / 255).map(v => v <= 0.04045 ? v / 12.92 : ((v + 0.055) / 1.055) ** 2.4)
  .reduce((sum, v, i) => sum + v * [0.2126, 0.7152, 0.0722][i], 0);
const contrast = (a, b) => {
  const [hi, lo] = [luminance(a), luminance(b)].sort((x, y) => y - x);
  return (hi + 0.05) / (lo + 0.05);
};
"""

_PAINT = (
    "([selector]) => {"
    + _CONTRAST
    + """
  const style = getComputedStyle(document.querySelector(selector));
  const bar = getComputedStyle(document.getElementById("composer")).backgroundColor;
  const edge = style.boxShadow.match(/(?:rgba?|color)\\([^)]*\\)/)[0];
  return {
    fill: style.backgroundColor, edge, color: style.color,
    fillAlpha: rgba(style.backgroundColor)[3], edgeAlpha: rgba(edge)[3],
    edgeOnBar: contrast(edge, bar), symbolOnFill: contrast(style.color, style.backgroundColor),
  };
}"""
)

_FILL_CONTRAST = "([a, b]) => {" + _CONTRAST + "return contrast(a, b); }"

_BOXES = """(selectors) => Object.fromEntries(selectors.map(selector => {
  const r = document.querySelector(selector).getBoundingClientRect();
  return [selector, {left: r.left, right: r.right, top: r.top, bottom: r.bottom,
    width: r.width, height: r.height}];
}))"""

Box = dict[str, float]


def _boxes(page: Page, *selectors: str) -> dict[str, Box]:
    return cast("dict[str, Box]", page.evaluate(_BOXES, list(selectors)))


def _settle(page: Page) -> None:
    page.evaluate("() => document.fonts.ready")
    page.wait_for_timeout(600)


def _ink(page: Page, selector: str) -> dict[str, float]:
    """The symbol as painted: its extent, its painted area and its clearance from the button."""
    button = page.locator(selector)
    image = Image.open(io.BytesIO(button.screenshot())).convert("L")
    inset = 8
    width, height = image.size
    ground = cast("int", image.getpixel((width // 2, inset)))
    levels = [
        (x, y, abs(cast("int", image.getpixel((x, y))) - ground))
        for x in range(inset, width - inset)
        for y in range(inset, height - inset)
    ]
    strongest = max(level for _, _, level in levels)
    painted = [(x, y) for x, y, level in levels if level > strongest * 0.3]
    left, right = min(x for x, _ in painted), max(x for x, _ in painted) + 1
    top, bottom = min(y for _, y in painted), max(y for _, y in painted) + 1
    return {
        "width": right - left,
        "height": bottom - top,
        "area": sum(level for _, _, level in levels) / strongest,
        "clearance": min(left, top, width - right, height - bottom),
    }


def _phone(app: AppHarness, width: int, height: int = 844) -> Page:
    page = app.page
    page.set_viewport_size({"width": width, "height": height})
    _settle(page)
    return page


def test_the_side_symbols_are_exactly_twice_as_big_and_nothing_else_grew(app: AppHarness) -> None:
    """Twice as big is 100% more area. Twice the width and the height is four times as big."""
    page = _phone(app, 390)
    ink = {selector: _ink(page, selector) for selector in SIDES}
    for selector, (width, height) in SMALL_INK.items():
        area = ink[selector]["width"] * ink[selector]["height"] / (width * height)
        assert 1.8 <= area <= 2.2, (selector, area, ink)
    boxes = _boxes(page, "#text-toggle", "#mic", "#hands-free", "#mic > .icon")
    assert [round(box["width"]) for box in boxes.values()] == [46, 72, 46, 26], boxes


@pytest.mark.parametrize("scheme", ["dark", "light"])
@pytest.mark.parametrize("persona", ["luna", "nico"])
def test_the_side_buttons_stand_out_and_show_their_state(
    app: AppHarness, scheme: str, persona: str
) -> None:
    page = app.page
    page.emulate_media(color_scheme=cast("Any", scheme))
    page = _phone(app, 390)
    page.evaluate("persona => { document.documentElement.dataset.persona = persona; }", persona)
    _settle(page)
    paints: dict[str, dict[str, Any]] = {}
    for selector in SIDES:
        paints[selector] = page.evaluate(_PAINT, [selector])
    page.locator("#text-toggle").hover()
    page.mouse.down()
    _settle(page)
    paints["pressed"] = page.evaluate(_PAINT, ["#text-toggle"])
    page.mouse.move(5, 300)
    page.mouse.up()
    page.evaluate("() => document.getElementById('hands-free').setAttribute('aria-pressed', 'true')")
    page.locator("#hands-free").hover()
    _settle(page)
    paints["active"] = page.evaluate(_PAINT, ["#hands-free"])
    for name, paint in paints.items():
        assert paint["fillAlpha"] == paint["edgeAlpha"] == 255, f"{name} is translucent: {paint}"
        assert paint["edgeOnBar"] >= 3, (name, paint)
        assert paint["symbolOnFill"] >= 4.5, (name, paint)

    def apart(a: str, b: str) -> float:
        return page.evaluate(_FILL_CONTRAST, [paints[a]["fill"], paints[b]["fill"]])

    assert apart("#hands-free", "active") >= 3, "hands-free looks the same on and off"
    assert apart("#text-toggle", "pressed") >= 1.4, "a press leaves the button unchanged"
    assert apart("pressed", "active") >= 1.8, "pressed looks like active"


@pytest.mark.parametrize("text", ["100%", "150%", "200%"])
@pytest.mark.parametrize("safe", [0, 34])
def test_the_dock_fits_with_the_mic_centred_and_largest(
    app: AppHarness, text: str, safe: int
) -> None:
    page = app.page
    page.evaluate(
        """([text, safe]) => { document.documentElement.style.fontSize = text;
          document.documentElement.style.setProperty('--safe-b', safe + 'px'); }""",
        [text, safe],
    )
    for width in PHONE_WIDTHS:
        _phone(app, width)
        boxes = _boxes(page, "#text-toggle", "#mic", "#hands-free", "#composer")
        keyboard, mic, loop, bar = boxes.values()
        assert keyboard["left"] >= 12, (width, boxes)
        assert loop["right"] <= width - 12, (width, boxes)
        assert mic["left"] - keyboard["right"] >= 12, (width, boxes)
        assert loop["left"] - mic["right"] >= 12, (width, boxes)
        assert abs((mic["left"] + mic["right"]) / 2 - width / 2) <= 1, (width, boxes)
        assert mic["width"] >= 1.2 * keyboard["width"], f"the mic is not the main control: {boxes}"
        assert bar["bottom"] <= 844.5, (width, boxes)
        for box in (keyboard, mic, loop):
            assert box["top"] >= bar["top"], (width, boxes)
            assert box["bottom"] <= 844 - safe, (width, boxes)


@pytest.mark.parametrize("width", [320, 390])
def test_the_composer_keeps_its_field_and_buttons(app: AppHarness, width: int) -> None:
    page = _phone(app, width, 420)
    page.locator("#text-toggle").click()
    page.locator("#text").wait_for(state="visible")
    _settle(page)
    boxes = _boxes(page, "#text", "#send", "#mic")
    field, send, mic = boxes.values()
    assert field["left"] >= 12, boxes
    assert field["right"] <= send["left"], boxes
    assert send["right"] <= mic["left"], boxes
    assert mic["right"] <= width - 12, boxes
    assert field["width"] >= 140, boxes
    assert field["height"] == send["height"] == mic["height"] == 46, boxes
    for selector in SIDES:
        expect(page.locator(selector)).to_be_hidden()


COPY = {
    "en": ("The microphone stopped working.", "Try again"),
    "es": ("El micrófono dejó de funcionar.", "Reintentar"),
    "pt": ("O microfone parou de funcionar.", "Tentar de novo"),
}
NOTICE = "#microphone-notice"
RETRY = "#microphone-retry"


def _conversation(app: AppHarness) -> Page:
    app.start_conversation()
    app.open_channel()
    app.drive("connected")
    app.page.evaluate(
        """() => { for (let i = 0; i < 16; i += 1) {
             addMessage(i % 2 ? 'assistant' : 'user',
               'Earlier line ' + i + ' that takes a little room on a phone screen.', 'en');
           }
           const chat = document.getElementById('chat'); chat.scrollTop = chat.scrollHeight; }"""
    )
    return app.page


def _fail(page: Page, key: str) -> None:
    page.evaluate(
        """key => {
          if (key === 'no-audio') {
            Turn.capture(); Turn.endCapture(); Turn.report(Turn.STATES.FAILED, 'not_recorded');
          }
          Companion.setMicrophoneNotice(key);
        }""",
        key,
    )


@pytest.mark.parametrize("key", ["not-ready", "no-audio", "microphone_unavailable", "microphone_denied"])
@pytest.mark.parametrize("locale", ["en", "es", "pt"])
def test_a_microphone_problem_is_told_right_above_the_mic(
    app: AppHarness, key: str, locale: str
) -> None:
    page = _conversation(app)
    page.evaluate("locale => I18n.setLocale(locale)", locale)
    expect(page.locator(RETRY)).to_be_hidden()
    _fail(page, key)
    expect(page.locator(RETRY)).to_be_visible()
    expect(page.locator(RETRY)).to_have_text(COPY[locale][1])
    if key == "no-audio":
        expect(page.locator(NOTICE)).to_contain_text(COPY[locale][0])
    expect(page.locator("#turn-status")).to_be_empty()
    expect(page.locator("#turn-retry")).to_be_hidden()
    expect(page.locator("#network-banner")).to_be_hidden()

    for width in [*PHONE_WIDTHS, 1280]:
        _phone(app, width)
        boxes = _boxes(page, NOTICE, RETRY, "#mic", "#chat .msg:last-of-type", ".app-header")
        notice, retry, mic, _, header = boxes.values()
        last = page.evaluate("() => [...document.querySelectorAll('#chat .msg')].at(-1).getBoundingClientRect().bottom")
        assert notice["top"] >= header["bottom"], (width, boxes)
        assert 0 <= mic["top"] - notice["bottom"] <= 32, (width, boxes)
        assert last <= notice["top"], f"{width}px: the notice covers the last message, {last}, {boxes}"
        assert notice["left"] >= 12, (width, boxes)
        assert notice["right"] <= width - 12, (width, boxes)
        assert notice["left"] <= (mic["left"] + mic["right"]) / 2 <= notice["right"], (width, boxes)
        assert retry["height"] >= 48, (width, boxes)
        assert retry["width"] >= 120, (width, boxes)
        inside = page.evaluate(
            """() => { const card = document.getElementById('microphone-notice');
              const c = card.getBoundingClientRect();
              return [...card.querySelectorAll('svg, p, strong, span, button')].filter(el => {
                const r = el.getBoundingClientRect();
                return r.left < c.left || r.right > c.right || r.top < c.top || r.bottom > c.bottom
                  || el.scrollWidth > el.clientWidth + 1 && el.clientWidth > 0;
              }).map(el => el.id || el.tagName); }"""
        )
        assert inside == [], (width, inside)


def test_the_notice_reads_as_a_warning(app: AppHarness) -> None:
    page = _phone(app, 390)
    _fail(page, "microphone_unavailable")
    expect(page.locator(RETRY)).to_be_visible()
    found = page.evaluate(
        "() => {"
        + _CONTRAST
        + """
          const card = document.getElementById("microphone-notice");
          const css = el => getComputedStyle(el);
          const bar = css(document.getElementById("composer")).backgroundColor;
          const ground = css(card).backgroundColor;
          const retry = document.getElementById("microphone-retry");
          const body = parseFloat(css(document.body).fontSize);
          return {
            warn: css(document.documentElement).getPropertyValue("--warn").trim(),
            edge: contrast(css(card).borderTopColor, bar),
            icon: contrast(css(card.querySelector("svg")).color, ground),
            iconIsWarn: rgba(css(card.querySelector("svg")).color).join(),
            warnPixels: rgba(css(document.documentElement).getPropertyValue("--warn")).join(),
            text: [...card.querySelectorAll("strong, span")].map(el =>
              ({size: parseFloat(css(el).fontSize) / body, contrast: contrast(css(el).color, ground)})),
            button: contrast(css(retry).color, css(retry).backgroundColor),
            buttonEdge: contrast(css(retry).backgroundColor, ground),
          };
        }"""
    )
    assert found["iconIsWarn"] == found["warnPixels"], found
    assert found["edge"] >= 3, found
    assert found["icon"] >= 3, found
    assert found["text"], found
    for line in found["text"]:
        assert line["size"] >= 1, found
        assert line["contrast"] >= 7, found
    assert found["button"] >= 4.5, found
    assert found["buttonEdge"] >= 3, found


def test_the_notice_fits_above_the_keyboard(app: AppHarness) -> None:
    page = _conversation(app)
    _fail(page, "no-audio")
    page.locator("#text-toggle").click()
    page.locator("#text").wait_for(state="visible")
    _phone(app, 320, 420)
    boxes = _boxes(page, NOTICE, RETRY, "#mic", "#chat", ".app-header")
    assert boxes[NOTICE]["top"] >= boxes[".app-header"]["bottom"], boxes
    assert boxes[NOTICE]["bottom"] <= boxes["#mic"]["top"], boxes
    assert boxes["#mic"]["bottom"] <= 420, boxes
    assert boxes["#chat"]["height"] >= 60, f"nothing of the conversation is left: {boxes}"


@pytest.mark.parametrize("key", ["not-ready", "no-audio", "microphone_unavailable", "microphone_denied"])
def test_the_notice_leaves_room_at_double_text(app: AppHarness, key: str) -> None:
    page = _conversation(app)
    page.evaluate("() => { document.documentElement.style.fontSize = '200%'; }")
    for locale in ("en", "es", "pt"):
        page.evaluate("locale => I18n.setLocale(locale)", locale)
        _fail(page, key)
        expect(page.locator(RETRY)).to_be_visible()
        for width in (320, 390):
            _phone(app, width)
            boxes = _boxes(page, NOTICE, RETRY, "#mic", "#chat", ".app-header")
            assert boxes[".app-header"]["top"] >= 0, (locale, width, boxes)
            assert boxes["#chat"]["height"] >= 100, (locale, width, boxes)
            assert boxes[NOTICE]["top"] >= boxes[".app-header"]["bottom"], (locale, width, boxes)
            assert boxes[RETRY]["bottom"] <= boxes["#mic"]["top"], (locale, width, boxes)
            assert boxes["#mic"]["bottom"] <= 844, (locale, width, boxes)


def test_a_short_start_stays_quiet(app: AppHarness) -> None:
    page = _phone(app, 390)
    # Let go before the microphone arrived; it arrives a moment later.
    told = page.evaluate(
        """async () => {
          const wait = ms => new Promise(done => setTimeout(done, ms));
          const status = () => document.getElementById('turn-status').textContent;
          const retry = document.getElementById('microphone-retry');
          let shown = 0;
          new MutationObserver(() => { if (!retry.hidden) shown += 1; }).observe(retry, {attributes: true});
          Companion.setMicrophoneNotice('starting');
          const held = status();
          await wait(300);
          Companion.setMicrophoneNotice('not-ready');
          const released = status();
          await wait(200);
          Companion.setMicLevel(0.2);
          const heard = status();
          await wait(2500);
          return {held, released, heard, shown};
        }"""
    )
    assert told == {
        "held": "Starting microphone…", "released": "Starting microphone…", "heard": "", "shown": 0,
    }


def test_the_notice_leaves_once_the_microphone_is_heard(app: AppHarness) -> None:
    page = _phone(app, 390)
    page.evaluate(
        "() => { Companion.setMicrophoneNotice('starting'); Companion.setMicrophoneNotice('not-ready'); }"
    )
    expect(page.locator(RETRY)).to_be_visible(timeout=3_000)
    page.evaluate("() => { window.__level = setInterval(() => Companion.setMicLevel(0.05), 50); }")
    page.wait_for_timeout(2_500)
    # The meter of a microphone that died repeats its last level.
    expect(page.locator(RETRY)).to_be_visible()
    page.evaluate("() => { clearInterval(window.__level); setInterval(() => Companion.setMicLevel(Math.random() / 5), 50); }")
    expect(page.locator(RETRY)).to_be_hidden(timeout=3_000)
    expect(page.locator(NOTICE)).not_to_contain_text("microphone")


def test_a_problem_is_announced_once(app: AppHarness) -> None:
    page = _phone(app, 390)
    page.evaluate(
        """() => {
          window.__said = [];
          const live = document.querySelector('#microphone-notice [role="alert"]');
          window.__liveBefore = Boolean(live) && getComputedStyle(live).display !== 'none';
          new MutationObserver(() => { if (live.textContent.trim()) window.__said.push(live.textContent); })
            .observe(live, {childList: true, subtree: true, characterData: true});
        }"""
    )
    assert page.evaluate("() => window.__liveBefore"), "no live region waits for the message"
    page.evaluate("() => Companion.setMicrophoneNotice('microphone_unavailable')")
    expect(page.locator(RETRY)).to_be_visible()
    page.evaluate(
        """() => { Companion.setMicrophoneNotice('microphone_unavailable');
          Turn.capture(); Turn.endCapture(); Turn.reset(); }"""
    )
    page.wait_for_timeout(200)
    assert len(page.evaluate("() => window.__said")) == 1


def test_the_retry_reopens_inside_the_tap(app: AppHarness) -> None:
    page = _phone(app, 390)
    page.evaluate(
        """() => {
          window.__calls = [];
          window.startVoiceInput = async () => { window.__calls.push('start'); return true; };
          window.restartMicrophone = () => {
            window.__calls.push(['restart', navigator.userActivation?.isActive ?? true]);
            Companion.setMicrophoneNotice('starting');
            return new Promise(done => { window.__finish = done; });
          };
          Companion.setMicrophoneNotice('microphone_unavailable');
        }"""
    )
    retry = page.locator(RETRY)
    retry.click()
    assert page.evaluate("() => window.__calls") == [["restart", True]]
    # The card holds still while the microphone reopens.
    expect(retry).to_be_visible()
    expect(retry).to_have_text("Starting microphone…")
    expect(page.locator("#turn-status")).to_be_empty()
    page.evaluate(
        "() => { Companion.setMicrophoneNotice('microphone_unavailable'); window.__finish(false); }"
    )
    expect(retry).to_have_text("Try again")
    expect(retry).to_be_visible()

    # Nor does a retry that ends without a word leave the problem untold.
    retry.click()
    page.evaluate("() => window.__finish(false)")
    expect(retry).to_have_text("Try again")

    retry.click()
    page.evaluate("() => { Companion.setMicrophoneNotice(null, 'starting'); window.__finish(true); }")
    expect(retry).to_be_hidden()

    page.evaluate(
        "() => { window.restartMicrophone = undefined; window.__calls = []; }"
    )
    _fail(page, "no-audio")
    retry.click()
    assert page.evaluate("() => window.__calls") == ["start"]
    expect(retry).to_be_hidden()


def test_a_lost_connection_speaks_before_the_microphone(app: AppHarness) -> None:
    page = _phone(app, 390)
    _fail(page, "microphone_unavailable")
    expect(page.locator(RETRY)).to_be_visible()
    app.go_offline()
    expect(page.locator("#network-banner")).to_be_visible()
    expect(page.locator(RETRY)).to_be_hidden()


def test_a_toast_leaves_the_retry_free(app: AppHarness) -> None:
    page = _phone(app, 320)
    _fail(page, "microphone_unavailable")
    expect(page.locator(RETRY)).to_be_visible()
    page.evaluate("() => Toast.show({message: 'Something did not finish.', duration: 60000})")
    page.locator(".toast.show").wait_for(state="visible")
    _settle(page)
    boxes = _boxes(page, ".toast", NOTICE)
    assert boxes[".toast"]["bottom"] <= boxes[NOTICE]["top"], boxes
