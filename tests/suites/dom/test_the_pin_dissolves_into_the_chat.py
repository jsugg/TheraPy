"""Unlocking: the PIN screen fades into the chat, with no blank screen between them."""

from itertools import pairwise

import pytest
from playwright.sync_api import BrowserContext, Page, expect

from tests.suites.dom.test_one_unlock_per_launch import Origin
from tests.suites.dom.test_one_unlock_per_launch import origin as origin
from tests.suites.dom.test_one_unlock_per_launch import phone as phone

pytestmark = pytest.mark.dom

_WATCH = """() => {
  window.frames_ = [];
  const shown = element => Boolean(element) && element.getClientRects().length > 0
    && getComputedStyle(element).visibility === 'visible';
  (function sample() {
    const picture = document.querySelector('[data-gate-leaving]');
    frames_.push({lock: shown(document.querySelector('#therapy-lock[open]')),
      picture: picture ? Number(getComputedStyle(picture).opacity) : null, chat: shown(document.querySelector('#mic'))});
    requestAnimationFrame(sample);
  })();
}"""


def _locked(phone: BrowserContext, origin: Origin, width: int, *, reduced: bool = False) -> Page:
    page = phone.new_page()
    page.set_viewport_size({"width": width, "height": 800})
    page.emulate_media(reduced_motion="reduce" if reduced else "no-preference")
    page.goto(origin.url + "?launch=installed")
    expect(page.locator("#therapy-lock-pin input")).to_be_visible(timeout=15000)
    page.wait_for_timeout(900)
    page.evaluate(_WATCH)
    page.locator("#therapy-lock-pin input").fill("2468")
    page.locator("#therapy-lock-pin input").press("Enter")
    expect(page.locator("#mic")).to_be_visible()
    return page


@pytest.mark.parametrize("width", [320, 412])
def test_the_pin_dissolves_into_the_chat(phone: BrowserContext, origin: Origin, width: int) -> None:
    page = _locked(phone, origin, width)
    assert page.evaluate("""() => { const mic = document.querySelector('#mic').getBoundingClientRect();
      return Boolean(document.elementFromPoint(mic.x + mic.width / 2, mic.y + mic.height / 2)?.closest('#mic')); }""")
    expect(page.locator("[data-gate-leaving]")).to_have_count(0)
    frames = page.evaluate("frames_")
    assert all(frame["lock"] or frame["picture"] is not None or frame["chat"] for frame in frames), "a blank frame"
    fading = [frame["picture"] for frame in frames if frame["picture"] is not None and frame["chat"]]
    assert all(after <= before for before, after in pairwise(fading)), fading
    assert len([level for level in fading if 0.05 < level < 0.95]) >= 4, fading


def test_reduced_motion_goes_straight_to_the_chat(phone: BrowserContext, origin: Origin) -> None:
    page = _locked(phone, origin, 390, reduced=True)
    expect(page.locator("[data-gate-leaving]")).to_have_count(0)
    assert not [f for f in page.evaluate("frames_") if f["chat"] and f["picture"] is not None and 0.05 < f["picture"] < 0.95]


def test_a_lock_during_the_fade_covers_the_chat(phone: BrowserContext, origin: Origin) -> None:
    page = _locked(phone, origin, 390)
    # Another window of the app locks the account.
    page.evaluate("() => new BroadcastChannel('therapy-lock').postMessage('locked')")
    expect(page.locator("#therapy-lock[open]")).to_be_visible()
    expect(page.locator("#mic")).to_be_hidden()
    expect(page.locator("[data-gate-leaving]")).to_have_count(0)
