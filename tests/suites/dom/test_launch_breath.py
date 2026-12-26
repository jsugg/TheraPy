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

# Paces rAF ticks once #therapy-lock[open] appears so each drawn frame can be
# captured as a real composited screenshot without wall-clock screencast starvation.
PIN_FADE_STEPPER = """
  (() => {
    const nativeRAF = window.requestAnimationFrame.bind(window);
    const nativeCancelRAF = window.cancelAnimationFrame.bind(window);
    let armed = false;
    let stepping = false;
    let nextId = 1;
    const queued = new Map();
    window.__armPinFadeStepper = () => { armed = true; };
    window.__releasePinFadeStepper = () => {
      armed = false;
      stepping = false;
      const callbacks = [...queued.values()];
      queued.clear();
      for (const cb of callbacks) nativeRAF(cb);
    };
    window.requestAnimationFrame = (cb) => {
      if (armed && !stepping && document.querySelector('#therapy-lock[open]')) {
        stepping = true;
      }
      if (!stepping) return nativeRAF(cb);
      const id = -nextId++;
      queued.set(id, cb);
      return id;
    };
    window.cancelAnimationFrame = (id) => {
      if (id < 0) queued.delete(id);
      else nativeCancelRAF(id);
    };
    window.__stepPinFadeFrame = () => new Promise((resolve) => {
      const callbacks = [...queued.values()];
      queued.clear();
      nativeRAF((now) => {
        for (const cb of callbacks) cb(now);
        // Wait one bare compositor tick so the pixels from this rAF commit before capture.
        nativeRAF(() => resolve(queued.size));
      });
    });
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
    shots: list[tuple[float, str]] = []

    def keep(event: dict[str, object]) -> None:
        frame = cast(ScreencastFrame, event)
        cdp.send("Page.screencastFrameAck", {"sessionId": frame["sessionId"]})
        shots.append((frame["metadata"]["timestamp"] * 1000, frame["data"]))

    session.on("Page.screencastFrame", keep)
    cdp.send("Emulation.setCPUThrottlingRate", {"rate": slowdown})
    cdp.send("Page.startScreencast", {"format": "jpeg", "quality": 90, "everyNthFrame": 1})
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
    for at, encoded in sorted(shots):
        image = Image.open(BytesIO(b64decode(encoded))).convert("L")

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


def _capture_grayscale(
    cdp: CdpCommands, clip: dict[str, float] | None = None
) -> Image.Image:
    params: dict[str, object] = {"format": "png"}
    if clip is not None:
        params["clip"] = clip
    shot = cast(dict[str, str], cdp.send("Page.captureScreenshot", params))
    return Image.open(BytesIO(b64decode(shot["data"]))).convert("L")


def _pin_fade_frames(
    phone: BrowserContext, origin: Origin, *, slowdown: int, busy_frames: int,
) -> tuple[float, list[float], bool]:
    """Real composited luminance of the PIN button before opening and on each rAF tick of the fade."""
    width = 390
    page = phone.new_page()
    page.set_viewport_size({"width": width, "height": 800})
    page.emulate_media(reduced_motion="no-preference")
    page.add_init_script(f"window.busyFrames = {busy_frames};" + MARKS + PIN_FADE_STEPPER)
    session = phone.new_cdp_session(page)
    cdp = cast(CdpCommands, session)
    cdp.send("Emulation.setCPUThrottlingRate", {"rate": slowdown})
    held: list[Route] = []
    page.route("**/api/auth/me", lambda route: held.append(route))
    page.goto(origin.url + "?launch=installed", wait_until="commit")
    page.wait_for_timeout(1_200)
    while not held:
        page.wait_for_timeout(50)

    middle = width // 2
    pre_pin = _capture_grayscale(cdp)
    deadline = time.monotonic() + 5.0
    while not (105 < ImageStat.Stat(pre_pin.crop((middle - 48, 352, middle + 48, 448))).mean[0] < 180):
        assert time.monotonic() < deadline, "No launch artwork before the PIN"
        page.wait_for_timeout(50)
        pre_pin = _capture_grayscale(cdp)

    page.evaluate("() => window.__armPinFadeStepper()")
    origin.locked = True
    held[0].fulfill(json=origin.api("GET", "/api/auth/me"))
    button = page.locator("#therapy-lock-pin button")
    expect(button).to_be_visible(timeout=15000)
    box = button.bounding_box()
    assert box is not None
    left, top = round(box["x"] + 20), round(box["y"] + 6)
    right, bottom = round(box["x"] + 60), round(box["y"] + box["height"] - 6)
    clip: dict[str, float] = {
        "x": float(left),
        "y": float(top),
        "width": float(right - left),
        "height": float(bottom - top),
        "scale": 1.0,
    }
    glow = ImageStat.Stat(pre_pin.crop((left, top, right, bottom))).mean[0]

    def button_level() -> float:
        return ImageStat.Stat(_capture_grayscale(cdp, clip)).mean[0]

    frames: list[float] = [button_level()]
    while page.evaluate("() => document.querySelector('#therapy-lock')?.getAnimations({subtree: true}).length ?? 0") > 0:
        assert len(frames) < 80, f"PIN fade did not finish within 80 rAF frames: {frames}"
        page.evaluate("() => window.__stepPinFadeFrame()")
        frames.append(button_level())

    page.evaluate("() => window.__releasePinFadeStepper()")
    page.wait_for_function("() => !document.querySelector('#therapy-lock').getAnimations({subtree: true}).length")
    frames.append(button_level())
    exposed = bool(page.evaluate("() => marks.exposed"))
    page.close()
    return glow, frames, exposed


@pytest.mark.parametrize(("slowdown", "busy_frames"), [(1, 0), (4, 0), (6, 0), (1, 250), (4, 250)])
def test_the_pin_fades_in_over_the_glow(phone: BrowserContext, origin: Origin, slowdown: int, busy_frames: int) -> None:
    glow, frames, exposed = _pin_fade_frames(phone, origin, slowdown=slowdown, busy_frames=busy_frames)
    lit = frames[-1]
    assert not exposed
    assert lit - glow > 50, (glow, frames)
    # Measure strictly rising rendered pixel frames from the fade's dark floor to full brightness:
    # `.launch` may finish its own fade-out underneath during slow/busy frames, so counting only
    # strictly increasing levels after the darkest frame ensures pre-fade glow motion cannot count.
    floor = min(frames)
    rising: list[float] = []
    for level in frames[frames.index(floor) + 1 :]:
        if floor + 5 < level < lit - 5 and (not rising or level > rising[-1] + 1):
            rising.append(level)
    assert len(rising) >= 3, (glow, frames, rising)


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
