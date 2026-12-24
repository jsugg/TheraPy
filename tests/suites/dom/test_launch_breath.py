"""The opening glow as the screen shows it, from the first painted frame to the PIN."""

import time
from base64 import b64decode
from dataclasses import dataclass
from io import BytesIO
from itertools import pairwise
from typing import TypedDict, cast

import pytest
from PIL import Image, ImageStat
from playwright.sync_api import BrowserContext, Route, expect

from tests.suites.dom.test_one_unlock_per_launch import Origin
from tests.suites.dom.test_one_unlock_per_launch import origin as origin
from tests.suites.dom.test_one_unlock_per_launch import phone as phone
from tests.utils.type_contracts import CdpCommands

pytestmark = pytest.mark.dom

MARKS = """
  window.marks = {exposed: false};
  const now = () => performance.timeOrigin + performance.now();
  new MutationObserver(() => {
    if (marks.pin || !document.querySelector('#therapy-lock[open]')) return;
    marks.pin = now();
    marks.behind = getComputedStyle(document.querySelector('.launch')).visibility;
  }).observe(document, {subtree: true, childList: true, attributes: true});
  // A phone still loading the chat: every frame after the PIN opens takes this long.
  new MutationObserver((_, watch) => {
    if (!window.busyFrames || !document.querySelector('#therapy-lock[open]')) return;
    watch.disconnect();
    let left = 10;
    requestAnimationFrame(function load() {
      for (const until = performance.now() + busyFrames; performance.now() < until;);
      if (left -= 1) requestAnimationFrame(load);
    });
  }).observe(document, {subtree: true, childList: true, attributes: true});
  (function sample() {
    const mic = document.querySelector('#mic');
    if (mic?.getClientRects().length && getComputedStyle(mic).visibility === 'visible') marks.exposed = true;
    requestAnimationFrame(sample);
  })();
"""


class ScreencastMetadata(TypedDict):
    timestamp: float


class ScreencastFrame(TypedDict):
    data: str
    metadata: ScreencastMetadata
    sessionId: int


@dataclass
class Film:
    """Times in ms after the first frame that shows the mark."""

    halo: list[tuple[float, float]]
    button: list[tuple[float, float]]
    pin: float
    answered: float
    exposed: bool


def _film(
    phone: BrowserContext, origin: Origin, width: int, *,
    slowdown: int = 1, reduced: bool = False, check_takes: int, busy_frames: int = 0,
) -> Film:
    page = phone.new_page()
    page.set_viewport_size({"width": width, "height": 800})
    page.emulate_media(reduced_motion="reduce" if reduced else "no-preference")
    page.add_init_script(f"window.busyFrames = {busy_frames};" + MARKS)
    session = phone.new_cdp_session(page)
    cdp = cast(CdpCommands, session)
    shots: list[tuple[float, bytes]] = []

    def keep(event: dict[str, object]) -> None:
        frame = cast(ScreencastFrame, event)
        shots.append((frame["metadata"]["timestamp"] * 1000, b64decode(frame["data"])))
        cdp.send("Page.screencastFrameAck", {"sessionId": frame["sessionId"]})

    session.on("Page.screencastFrame", keep)
    cdp.send("Emulation.setCPUThrottlingRate", {"rate": slowdown})
    cdp.send("Page.startScreencast", {"format": "png", "everyNthFrame": 1})
    # A fast check shows the PIN before any artwork. The film needs both.
    held: list[Route] = []
    page.route("**/api/auth/me", lambda route: held.append(route))
    page.goto(origin.url + "?launch=installed", wait_until="commit")
    page.wait_for_timeout(check_takes)
    while not held:
        page.wait_for_timeout(50)
    origin.locked = True
    answered = time.time() * 1000
    held[0].fulfill(json=origin.api("GET", "/api/auth/me"))
    button = page.locator("#therapy-lock-pin button")
    expect(button).to_be_visible(timeout=15000)
    page.wait_for_function("() => !document.querySelector('#therapy-lock').getAnimations({subtree: true}).length")
    page.wait_for_timeout(700)
    cdp.send("Page.stopScreencast")
    box = button.bounding_box()
    assert box is not None
    pin, exposed = page.evaluate("() => [marks.pin, marks.exposed]")

    middle = width // 2
    halo: list[tuple[float, float]] = []
    pressed: list[tuple[float, float]] = []
    for at, data in sorted(shots):
        image = Image.open(BytesIO(data)).convert("L")

        def mean(left: float, top: float, right: float, bottom: float, image: Image.Image = image) -> float:
            return ImageStat.Stat(image.crop((round(left), round(top), round(right), round(bottom)))).mean[0]

        if at < pin and 105 < mean(middle - 48, 352, middle + 48, 448) < 180:
            halo.append((at, mean(middle - 40, 316, middle + 40, 336)))
        pressed.append((at, mean(box["x"] + 20, box["y"] + 6, box["x"] + 60, box["y"] + box["height"] - 6)))
    assert halo, "No launch artwork before the PIN"
    start = halo[0][0]
    page.close()
    return Film(
        [(at - start, level) for at, level in halo], [(at - start, level) for at, level in pressed],
        pin - start, answered - start, bool(exposed),
    )


@pytest.mark.parametrize(("width", "slowdown"), [(320, 1), (360, 4), (414, 6)])
def test_one_calm_breath_while_the_app_opens(
    phone: BrowserContext, origin: Origin, width: int, slowdown: int,
) -> None:
    film = _film(phone, origin, width, slowdown=slowdown, check_takes=4_200)
    levels = [level for _, level in film.halo]
    peak = levels.index(max(levels))
    trough = levels.index(min(levels[peak:]), peak)

    assert next(at for at, level in film.halo if level > levels[0] + 3) < 400, film.halo
    rising, falling = film.halo[:peak + 1], film.halo[peak:trough + 1]
    back = [(at, before - level) for (_, before), (at, level) in pairwise(rising) if before - level > 3]
    assert not back, f"The glow fell back while rising: {back}"
    again = [(at, level - before) for (_, before), (at, level) in pairwise(falling) if level - before > 3]
    assert not again, f"The glow rose again while falling: {again}"
    assert levels[peak] - levels[0] > 30, levels
    assert levels[peak] - levels[trough] > 30, levels
    # A full rise takes two seconds: at 1.2 s, and again at 1 s, it felt hurried.
    assert 1500 < film.halo[peak][0] < 2600, film.halo
    assert film.halo[trough][0] > 3400, film.halo
    assert not film.exposed


def test_the_pin_does_not_wait_for_the_glow(phone: BrowserContext, origin: Origin) -> None:
    page = phone.new_page()
    page.add_init_script(MARKS)
    page.goto(origin.url + "?launch=installed", wait_until="commit")
    expect(page.locator("#therapy-lock-pin button")).to_be_visible(timeout=15000)
    waited, exposed = page.evaluate("""() => [marks.pin - performance.timeOrigin - Math.max(
      performance.getEntriesByType('navigation')[0].domContentLoadedEventStart,
      performance.getEntriesByType('resource').find(({name}) => name.endsWith('/api/auth/me')).responseEnd),
      marks.exposed]""")
    assert waited < 400
    assert not exposed


@pytest.mark.parametrize(("slowdown", "busy_frames"), [(1, 0), (4, 0), (6, 0), (1, 250), (4, 250)])
def test_the_pin_fades_in_over_the_glow(phone: BrowserContext, origin: Origin, slowdown: int, busy_frames: int) -> None:
    film = _film(phone, origin, 390, slowdown=slowdown, check_takes=1_200, busy_frames=busy_frames)
    lit = film.button[-1][1]
    glow = max(level for at, level in film.button if 0 <= at < film.pin)
    assert lit - glow > 50
    between = [level for at, level in film.button if at >= film.pin and glow + 5 < level < lit - 5]
    assert len({round(level) for level in between}) >= 3, film.button


def test_a_phone_too_busy_to_draw_still_steps_through_the_fade(phone: BrowserContext, origin: Origin) -> None:
    """The film cannot always show it: a desktop finishes a timed fade while the page is busy."""
    origin.locked = True
    page = phone.new_page()
    page.add_init_script("window.busyFrames = 250;" + MARKS + """
      window.steps = [];
      (function step() {
        const button = document.querySelector('#therapy-lock[open] button');
        let seen = 1;
        for (let el = button; el; el = el.parentElement) seen *= Number(getComputedStyle(el).opacity);
        if (button) steps.push(seen);
        requestAnimationFrame(step);
      })();
    """)
    page.goto(origin.url + "?launch=installed", wait_until="commit")
    page.wait_for_function("steps.at(-1) === 1", timeout=15000)
    steps = page.evaluate("steps")
    assert all(after >= before for before, after in pairwise(steps)), steps
    assert len([level for level in steps if 0.02 < level < 0.98]) >= 4, steps


def test_a_slow_account_check_adds_no_wait_of_its_own(phone: BrowserContext, origin: Origin) -> None:
    answered: list[float] = []

    def answer(route: Route) -> None:
        time.sleep(2.6)
        answered.append(time.time() * 1000)
        route.fulfill(json=origin.api("GET", "/api/auth/me"))

    origin.locked = True
    phone.route("**/api/auth/me", answer)
    page = phone.new_page()
    page.add_init_script(MARKS)
    page.goto(origin.url + "?launch=installed", wait_until="commit")
    expect(page.locator("#therapy-lock")).to_be_visible(timeout=15000)
    assert page.evaluate("marks.pin") - answered[0] < 400


def test_reduced_motion_stays_still_and_adds_no_wait(phone: BrowserContext, origin: Origin) -> None:
    film = _film(phone, origin, 360, reduced=True, check_takes=1_200)
    levels = [level for _, level in film.halo]
    assert max(levels) - min(levels) < 1.5, levels
    assert film.pin - film.answered < 400
