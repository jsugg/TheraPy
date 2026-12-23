"""The lock screen looks as it did before the PIN was kept away from saved passwords."""

import io

import pytest
from PIL import Image, ImageChops
from playwright.sync_api import Browser, expect

from tests.suites.dom.every_browser import dom_browser as dom_browser
from tests.suites.dom.every_browser import still_page

pytestmark = pytest.mark.dom

LOCKED: dict[str, object] = {
    "mode": "required", "account_id": "qa", "signed_in": True, "pin_set": True, "passkeys": 0, "locked": True,
}
FIELD = "#therapy-lock-pin input"

_LOOK = """el => {
  const css = getComputedStyle(el);
  return {
    height: Math.round(el.getBoundingClientRect().height * 10) / 10, radius: css.borderRadius, font: css.fontSize,
    spacing: css.letterSpacing, border: `${css.borderTopWidth} ${css.borderTopColor}`, shadow: css.boxShadow,
    ground: css.backgroundColor, ring: el.matches(":focus") ? `${css.outlineWidth} ${css.outlineColor}` : "",
  };
}"""


@pytest.mark.parametrize("text", [100, 200])
@pytest.mark.parametrize("width", [320, 390, 414, 1280])
def test_the_pin_field_is_the_rounded_rectangle_it_was(dom_browser: Browser, width: int, text: int) -> None:
    page = still_page(dom_browser, width, scale=2, account=LOCKED)
    page.add_style_tag(content=f"html {{ font-size: {text}% }} * {{ caret-color: transparent !important }}")
    field = page.locator(FIELD)
    field.fill("24680")
    page.wait_for_timeout(600)
    was = {
        "height": pytest.approx(53.9 if text == 100 else 105.8, abs=0.2), "radius": f"{12 * text // 100}px",
        "font": f"{18 * text // 100}px", "spacing": f"{5.4 * text / 100:g}px", "border": "1px rgb(100, 113, 110)",
        "shadow": "none", "ground": "rgb(20, 27, 25)", "ring": "2px rgb(127, 184, 174)",
    }
    assert field.evaluate(_LOOK) == was
    field.evaluate("el => el.blur()")
    assert field.evaluate(_LOOK) == {**was, "ring": ""}

    now = Image.open(io.BytesIO(field.screenshot())).convert("L")
    # The field as it was: the browser's own password field, with none of the PIN's own rules.
    field.evaluate("el => { el.type = 'password'; el.className = ''; }")
    before = Image.open(io.BytesIO(field.screenshot())).convert("L")
    difference = ImageChops.difference(now, before).point(lambda level: 255 if level > 24 else 0)
    assert difference.getbbox() is None, "the typed PIN is drawn differently"


def test_the_pin_is_not_spell_checked(dom_browser: Browser) -> None:
    page = still_page(dom_browser, 390, account=LOCKED)
    assert page.locator(FIELD).evaluate("el => el.spellcheck") is False


@pytest.mark.parametrize("width", [320, 390, 414, 1280])
def test_a_later_lock_appears_at_once(dom_browser: Browser, width: int) -> None:
    """Only the opening glow fades into the PIN. A lock covers the chat in its first frame."""
    page = still_page(dom_browser, width, account={**LOCKED, "locked": False})
    page.wait_for_function("() => window.TherapyAccountGate?.settled")
    expect(page.locator("#mic")).to_be_visible()
    page.evaluate("""() => {
      window.frames_ = [];
      (function sample() {
        const lock = document.querySelector("#therapy-lock[open]");
        frames_.push({
          lock: lock && [lock, ...lock.children].map(el => Number(getComputedStyle(el).opacity)),
          chat: getComputedStyle(document.querySelector("#mic")).visibility === "visible",
        });
        requestAnimationFrame(sample);
      })();
      new BroadcastChannel("therapy-lock").postMessage("locked");
    }""")
    expect(page.locator(FIELD)).to_be_visible()
    page.wait_for_timeout(600)
    frames = [frame for frame in page.evaluate("frames_") if frame["lock"]]
    assert frames
    assert all(set(frame["lock"]) == {1} for frame in frames), f"the lock faded in: {frames[0]}"
    assert not any(frame["chat"] for frame in frames), "the chat showed behind the lock"
