from io import BytesIO

import pytest
from PIL import Image, ImageStat
from playwright.sync_api import Page, Route, expect

from tests.suites.dom.conftest import STATIC
from tests.suites.dom.harness import ORIGIN
from tests.suites.dom.test_holiday_portraits import dom_browser as dom_browser

pytestmark = pytest.mark.dom


def _halo(page: Page, ms: int, *, elapsed: int = 0) -> float:
    page.locator(".launch").evaluate("""(el, [ms, elapsed]) => {
      for (const a of el.getAnimations({subtree: true})) {
        a.pause();
        a.currentTime = ms + (a.animationName === 'launch-glow' ? elapsed : 0);
      }
    }""", [ms, elapsed])
    box = page.locator(".launch-mark").bounding_box()
    assert box is not None
    strip = page.screenshot(clip={"x": box["x"] + 20, "y": box["y"] - 24, "width": 80, "height": 20})
    return ImageStat.Stat(Image.open(BytesIO(strip)).convert("L")).mean[0]


def _installed_page(page: Page, *, pause: bool = False) -> None:
    css = (STATIC / "styles.css").read_text().replace(
        "@media (display-mode: standalone), (display-mode: fullscreen), (display-mode: minimal-ui)", "@media all",
    )
    if pause:
        css += ".launch, .launch::before { animation-play-state: paused !important; }"
    html = (STATIC / "index.html").read_text().split('<script src="/ui/toast.js">')[0]
    html += '<script src="/ui/account-gate.js"></script></body></html>'
    page.route(ORIGIN, lambda route: route.fulfill(content_type="text/html", body=html))
    page.route("**/styles.css", lambda route: route.fulfill(content_type="text/css", body=css))


@pytest.mark.parametrize(("width", "reduced"), [(320, False), (390, True), (414, False)])
def test_launch_during_account_check(static_page: Page, width: int, reduced: bool) -> None:
    page = static_page
    page.set_viewport_size({"width": width, "height": 800})
    page.emulate_media(reduced_motion="reduce" if reduced else "no-preference")
    held: list[Route] = []
    _installed_page(page)
    page.route("**/api/auth/me", lambda route: held.append(route))
    page.goto(ORIGIN)
    expect(page.locator("html")).to_have_class("therapy-covered")
    expect(page.locator("#mic")).to_be_hidden()
    mark = page.locator(".launch-mark")
    expect(mark).to_be_visible(timeout=1000)
    assert mark.evaluate("el => getComputedStyle(el).pointerEvents") == "none"
    levels = page.locator(".launch").evaluate("""el => {
      const glow = el.getAnimations({subtree: true}).find(a => a.animationName === 'launch-glow');
      return [0, 2000, 4000].map(t => {
        if (glow) { glow.pause(); glow.currentTime = t; }
        return Number(getComputedStyle(el, '::before').opacity);
      });
    }""")
    if reduced:
        assert levels[0] == levels[1] == levels[2]
    else:
        assert 0.15 < levels[1] - levels[0] < 0.6
        assert abs(levels[0] - levels[2]) < 0.01
    assert mark.evaluate("el => getComputedStyle(el).transform") == "none"
    start = _halo(page, 0)
    rise = _halo(page, 450) - start
    if reduced:
        assert abs(rise) < 1
    else:
        assert 8 < rise < 50
    glow = page.evaluate_handle("""() => document.getAnimations().find(a => a.animationName === 'launch-glow')""")
    assert len(held) == 1
    locked = width == 414
    held[0].fulfill(json={"mode": "required", "signed_in": True, "pin_set": True, "locked": locked})
    if not locked and not reduced:
        page.wait_for_function("TherapyAccountGate.settled")
        assert page.evaluate("glow => document.getAnimations().includes(glow)", glow)
    expect(page.locator(".launch")).to_be_hidden(timeout=1000)
    if locked:
        expect(page.locator("#therapy-lock")).to_be_visible()
        expect(page.locator("#mic")).to_be_hidden()
    else:
        expect(page.locator("#mic")).to_be_visible()


def test_fast_unlock_still_shows_the_first_glow(static_page: Page) -> None:
    page = static_page
    page.set_viewport_size({"width": 390, "height": 844})
    _installed_page(page, pause=True)
    page.route("**/api/auth/me", lambda route: route.fulfill(
        json={"mode": "required", "signed_in": True, "pin_set": True, "locked": False},
    ))
    page.goto(ORIGIN)
    page.wait_for_function("TherapyAccountGate.settled")
    expect(page.locator("#mic")).to_be_visible()
    first = _halo(page, 0)
    rise = _halo(page, 300) - first
    assert 8 < rise < 50
    expect(page.locator(".launch-mark")).to_be_visible()
    assert page.locator(".launch").evaluate("el => Number(getComputedStyle(el).opacity)") > 0.8
    assert _halo(page, 450) - first > 15
    assert page.locator(".launch").evaluate("el => Number(getComputedStyle(el).opacity)") > 0.9
    _halo(page, 800)
    expect(page.locator(".launch")).to_be_hidden()


@pytest.mark.parametrize("wait_for", ["onboarding", "foreground"])
def test_launch_stays_visible_until_the_app_can_be_revealed(static_page: Page, wait_for: str) -> None:
    page = static_page
    page.set_viewport_size({"width": 360, "height": 800})
    _installed_page(page)
    unlocked = {"mode": "required", "account_id": "qa", "signed_in": True, "pin_set": True, "locked": False}
    page.route("**/api/auth/me", lambda route: route.fulfill(json=unlocked))
    page.route("**/api/auth/presence", lambda route: route.fulfill(json=unlocked))
    if wait_for == "onboarding":
        page.add_init_script("""
          document.addEventListener("therapy:account-changed", () => {
            TherapyAccountGate.registerOnboardingStep(() => new Promise(resolve => {
              window.releaseLaunch = resolve;
            }));
          }, {once: true});
        """)
    else:
        page.add_init_script("""
          Object.defineProperty(document, "visibilityState", {value: "hidden", configurable: true});
          window.releaseLaunch = () => {
            delete document.visibilityState;
            document.dispatchEvent(new Event("visibilitychange"));
          };
        """)
    page.goto(ORIGIN)
    page.wait_for_function("window.releaseLaunch && TherapyAccountGate.signedIn")
    # Advance past both the normal exit and the script-failure timeout.
    page.locator(".launch").evaluate("""el => {
      for (const a of el.getAnimations({subtree: true})) a.currentTime = 13000;
    }""")
    expect(page.locator("#mic")).to_be_hidden()
    if wait_for == "onboarding":
        expect(page.locator(".launch-name")).to_be_visible(timeout=500)
        first = _halo(page, 12000)
        assert 8 < _halo(page, 12450) - first < 50
    page.evaluate("window.releaseLaunch()")
    expect(page.locator("#mic")).to_be_visible()
    expect(page.locator(".launch-name")).to_be_visible(timeout=500)
    # A late foreground can land on the quiet stretch of the existing glow.
    elapsed = 12900 if wait_for == "foreground" else 900
    first = _halo(page, 0, elapsed=elapsed)
    assert 8 < _halo(page, 350, elapsed=elapsed) - first < 50
    _halo(page, 800, elapsed=elapsed)
    expect(page.locator(".launch")).to_be_hidden(timeout=1000)
