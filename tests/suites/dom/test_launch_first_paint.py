from collections.abc import Iterator
from itertools import pairwise

import pytest
from playwright.sync_api import Page, Route, expect

from tests.suites.dom.conftest import STATIC
from tests.suites.dom.harness import ORIGIN
from tests.suites.dom.test_holiday_portraits import dom_browser as dom_browser
from tests.suites.dom.test_launch_breath import MARKS
from tests.suites.dom.test_launch_pending import (
    _halo,  # pyright: ignore[reportPrivateUsage]
)
from tests.suites.dom.test_one_unlock_per_launch import INSTALLED

pytestmark = pytest.mark.dom


@pytest.fixture(scope="module", autouse=True)
def capture_before_fonts_load() -> Iterator[None]:
    # WebKit waits for the blocked stylesheet before resolving document.fonts.ready.
    with pytest.MonkeyPatch.context() as patch:
        patch.setenv("PW_TEST_SCREENSHOT_NO_FONTS_READY", "1")
        yield


def test_uncached_installed_launch_glows_before_styles_arrive(static_page: Page) -> None:
    page = static_page
    page.set_viewport_size({"width": 360, "height": 800})
    html = (STATIC / "index.html").read_text().replace(
        "@media (display-mode: standalone), (display-mode: fullscreen), (display-mode: minimal-ui)", "@media all",
    )
    page.route(ORIGIN, lambda route: route.fulfill(content_type="text/html", body=html))
    held: list[Route] = []
    page.route("**/styles.css", lambda route: held.append(route))
    page.goto(ORIGIN, wait_until="commit")
    expect(page.locator(".launch-name")).to_be_visible(timeout=2000)
    assert held
    expect(page.locator("#mic")).to_be_hidden()
    first = _halo(page, 0)
    assert 8 < _halo(page, 450) - first < 50
    for route in held:
        route.fulfill(content_type="text/css", body=(STATIC / "styles.css").read_text())


def test_first_launch_chunk_can_paint_before_the_rest_of_the_document(static_page: Page) -> None:
    page = static_page
    page.set_viewport_size({"width": 360, "height": 800})
    # Stop the response before any chat controls, icon definitions or external styles.
    html = (STATIC / "index.html").read_text().split("<symbol ", 1)[0].replace(
        "@media (display-mode: standalone), (display-mode: fullscreen), (display-mode: minimal-ui)", "@media all",
    )
    page.route(ORIGIN, lambda route: route.fulfill(content_type="text/html", body=html))
    page.goto(ORIGIN)
    expect(page.locator(".launch-name")).to_be_visible(timeout=1000)
    image = page.locator(".launch img")
    expect(image).to_be_visible()
    assert image.evaluate("el => el.complete && el.naturalWidth * el.naturalHeight > 32 * 32")
    assert image.evaluate("el => el.currentSrc.startsWith('data:image/')")
    first = _halo(page, 0)
    assert 8 < _halo(page, 450) - first < 50


def _held_launch(page: Page, *, locked: bool) -> list[Route]:
    """An installed launch in either engine, waiting for its styles and its account."""
    html = (STATIC / "index.html").read_text().split('<script src="/ui/toast.js">')[0].replace(INSTALLED, "@media all")
    html += '<script src="/ui/account-gate.js"></script></body></html>'
    css = (STATIC / "styles.css").read_text().replace(INSTALLED, "@media all")
    held: list[Route] = []
    page.route("**/?launch=installed", lambda route: route.fulfill(content_type="text/html", body=html))
    page.route("**/styles.css", lambda route: route.fulfill(content_type="text/css", body=css))
    page.route("**/api/auth/me", lambda route: held.append(route))
    page.add_init_script(MARKS)
    page.add_init_script(f"window.lockedAccount = {str(locked).lower()}")
    page.goto(ORIGIN + "?launch=installed")
    page.wait_for_function("document.querySelector('.launch')?.getAnimations({subtree: true}).length")
    return held


@pytest.mark.parametrize("width", [320, 414])
@pytest.mark.parametrize("locked", [True, False])
def test_the_same_glow_carries_into_the_pin_or_the_chat(static_page: Page, locked: bool, width: int) -> None:
    page = static_page
    page.set_viewport_size({"width": width, "height": 700})
    page.add_init_script("""
      window.levels = [];
      requestAnimationFrame(function sample(shown) {
        const launch = document.querySelector('.launch');
        if (launch && launch.getClientRects().length && getComputedStyle(launch).visibility === 'visible') {
          const glow = getComputedStyle(launch, '::before');
          levels.push([launch.dataset.launch, Number(glow.opacity), new DOMMatrix(glow.transform).a, glow.animationName,
            shown]);
        }
        requestAnimationFrame(sample);
      });
    """)
    held = _held_launch(page, locked=locked)
    page.wait_for_timeout(700)
    held[0].fulfill(json={"mode": "required", "account_id": "qa", "signed_in": True, "locked": locked,
                          "pin_set": locked, "passkeys": 0})
    if locked:
        expect(page.locator("#therapy-lock")).to_be_visible()
        # Crisis support answers as soon as the PIN starts to appear.
        assert page.evaluate("""() => {
          const crisis = document.querySelector('#therapy-lock-crisis').getBoundingClientRect();
          return Boolean(document.elementFromPoint(crisis.x + crisis.width / 2, crisis.y + crisis.height / 2)
            .closest('#therapy-lock-crisis'));
        }""")
        assert page.evaluate("marks.behind") == "visible", "The splash was cut before the PIN covered it"
    expect(page.locator(".launch")).to_be_hidden()
    levels = page.evaluate("levels")
    assert levels
    assert all("launch-glow" in name for *_, name, _ in levels)
    # The rise is the fastest part: 45% of it in 180 ms.
    jumps = [(before, after) for before, after in pairwise(levels)
             if abs(after[2] - before[2]) > .1 + (after[4] - before[4]) * .002]
    assert not jumps
    assert page.evaluate("marks.exposed") is not locked


def test_a_launch_opened_in_the_background_shows_the_pin_when_it_is_seen(static_page: Page) -> None:
    page = static_page
    page.add_init_script("""
      Object.defineProperty(document, 'visibilityState', {value: 'hidden', configurable: true});
    """)
    held = _held_launch(page, locked=True)
    held[0].fulfill(json={"mode": "required", "account_id": "qa", "signed_in": True, "locked": True,
                          "pin_set": True, "passkeys": 0})
    page.wait_for_timeout(1000)
    page.route("**/api/auth/presence", lambda route: route.fulfill(json={
        "mode": "required", "account_id": "qa", "signed_in": True, "locked": True, "pin_set": True, "passkeys": 0}))
    page.evaluate("""() => {
      delete document.visibilityState;
      window.seenAt = performance.timeOrigin + performance.now();
      document.dispatchEvent(new Event('visibilitychange'));
    }""")
    expect(page.locator("#therapy-lock")).to_be_visible()
    assert page.evaluate("marks.pin - seenAt") < 500


def test_nothing_that_arrives_later_restarts_or_stalls_the_glow(static_page: Page) -> None:
    page = static_page
    html = (STATIC / "index.html").read_text().split('<script src="/ui/toast.js">')[0].replace(INSTALLED, "@media all")
    page.route(ORIGIN, lambda route: route.fulfill(content_type="text/html", body=html + "</body></html>"))
    held: list[Route] = []
    page.route("**/styles.css", lambda route: held.append(route))
    page.goto(ORIGIN, wait_until="commit")
    page.wait_for_function("document.querySelector('.launch-name')?.getClientRects().length")
    state = """() => {
      const body = getComputedStyle(document.body);
      const glow = document.querySelector('.launch').getAnimations({subtree: true})
        .filter(a => a.effect.pseudoElement === '::before');
      window.firstGlow ??= glow[0];
      return {body: [body.display, body.flexDirection], names: glow.map(a => a.animationName),
        same: glow[0] === window.firstGlow, timing: glow[0].effect.getTiming()};
    }"""
    first = page.evaluate(state)
    # Two animations of one property leave the compositor and stop whenever a script runs.
    assert first["names"] == ["launch-glow"]
    held[0].fulfill(content_type="text/css", body=(STATIC / "styles.css").read_text().replace(INSTALLED, "@media all"))
    page.wait_for_load_state("load")
    assert page.evaluate(state) == first
