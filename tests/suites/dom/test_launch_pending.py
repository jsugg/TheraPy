from io import BytesIO
from itertools import pairwise

import pytest
from PIL import Image, ImageStat
from playwright.sync_api import Page, Route, expect

from tests.suites.dom.conftest import STATIC
from tests.suites.dom.harness import ORIGIN, registered_here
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
    # The animation's own end: a runner without a GPU can take seconds to draw WebKit's frames.
    page.evaluate("""() => {
      const launch = document.querySelector(".launch");
      window.launchLeavesAt = new Promise((resolve) => {
        new MutationObserver((_, observer) => {
          observer.disconnect();
          resolve(Math.max(...launch.getAnimations().map(({effect}) => effect.getComputedTiming().endTime)));
        }).observe(launch, {attributeFilter: ["data-launch"]});
      });
    }""")
    held[0].fulfill(json={"mode": "required", "signed_in": True, "pin_set": True, "locked": locked})
    if not locked and not reduced:
        page.wait_for_function("TherapyAccountGate.settled")
        assert page.evaluate("glow => document.getAnimations().includes(glow)", glow)
    assert 0 < page.evaluate("() => window.launchLeavesAt") <= 1000
    expect(page.locator(".launch")).to_be_hidden()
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


def test_installed_return_glows_during_a_slow_presence_check(static_page: Page) -> None:
    page = static_page
    _installed_page(page)
    unlocked = {"mode": "required", "account_id": "qa", "signed_in": True, "pin_set": True, "locked": False}
    held: list[Route] = []

    def presence(route: Route) -> None:
        body = route.request.post_data_json
        assert isinstance(body, dict)
        if body["visible"]:
            held.append(route)
        else:
            route.fulfill(json=unlocked)

    page.route("**/api/auth/me", lambda route: route.fulfill(json=unlocked))
    page.route("**/api/auth/presence", presence)
    page.goto(ORIGIN)
    page.wait_for_function("TherapyAccountGate.settled")
    expect(page.locator(".launch")).to_be_hidden()
    page.evaluate("""() => {
      Object.defineProperty(document, 'visibilityState', {value: 'hidden', configurable: true});
      document.dispatchEvent(new Event('visibilitychange'));
      delete document.visibilityState;
      document.dispatchEvent(new Event('visibilitychange'));
    }""")
    expect(page.locator("#mic")).to_be_hidden()
    expect(page.locator(".launch-name")).to_be_visible(timeout=1800)
    assert held
    first = _halo(page, 0)
    assert 8 < _halo(page, 450) - first < 50
    held[0].fulfill(json=unlocked)
    expect(page.locator("#mic")).to_be_visible()
    expect(page.locator(".launch")).to_be_hidden()


@pytest.mark.parametrize("method", ["pin", "passkey", "offline"])
def test_installed_launch_requires_unlock_even_with_a_recent_session(static_page: Page, method: str) -> None:
    page = static_page
    _installed_page(page)
    page.add_init_script("""
      const actual = window.matchMedia.bind(window);
      window.PublicKeyCredential ||= class {};
      window.matchMedia = query => query.includes('display-mode: standalone') ? {matches: true} : actual(query);
    """)
    unlocked = {"mode": "required", "account_id": "qa", "signed_in": True, "recently_unlocked": True,
                "pin_set": method != "passkey", "passkeys": int(method == "passkey"), "locked": False}
    if method == "passkey":
        registered_here(page, "qa")
    page.route("**/api/auth/me", lambda route: route.fulfill(json=unlocked))
    held: list[Route] = []
    page.route("**/api/auth/lock", lambda route: held.append(route))
    with page.expect_request("**/api/auth/lock", timeout=3000):
        page.goto(ORIGIN)
    expect(page.locator("#mic")).to_be_hidden()
    assert len(held) == 1
    assert held[0].request.method == "POST"
    if method == "offline":
        held[0].abort()
        expect(page.locator("#therapy-unreachable")).to_be_visible()
    else:
        held[0].fulfill(json={"locked": True})
        expect(page.locator("#therapy-lock")).to_be_visible()
        if method == "pin":
            page.route("**/api/auth/unlock/pin", lambda route: route.fulfill(json={"unlocked": True}))
            page.locator("#therapy-lock-pin input").fill("1234")
            page.locator("#therapy-lock-pin input").press("Enter")
            expect(page.locator("#mic")).to_be_visible()
            return
        expect(page.locator("#therapy-lock-passkey")).to_be_visible()
    expect(page.locator("#mic")).to_be_hidden()


@pytest.mark.parametrize("outcome", ["locked", "offline", "unprotected", "signed-out"])
def test_installed_private_reads_wait_for_account_and_lock(static_page: Page, outcome: str) -> None:
    page = static_page
    _installed_page(page)
    page.add_init_script("""
      const media = window.matchMedia.bind(window);
      window.matchMedia = query => query.includes('display-mode: standalone') ? {matches: true} : media(query);
      localStorage.setItem('therapy.lock.offer.later', String(Date.now()));
    """)
    auth: list[Route] = []
    reads: list[str] = []

    def private(route: Route) -> None:
        path = route.request.url.removeprefix(ORIGIN)
        reads.append(path)
        route.fulfill(json={"path": path})

    page.route("**/api/auth/me", lambda route: auth.append(route))
    page.route("**/api/auth/lock", lambda route: route.abort() if outcome == "offline"
               else route.fulfill(json={"locked": True}))
    for path in ("sessions", "preferences", "resumable"):
        page.route(f"**/api/{path}", private)
    page.route("**/api/crisis-resources", lambda route: route.fulfill(json={}))
    page.goto(ORIGIN)
    page.evaluate("""async () => {
      window.reads = Promise.all([new Request('/api/sessions'), '/api/preferences', '/api/resumable']
        .map(async path => {
          const response = await fetch(path);
          return response.ok ? (await response.json()).path : response.status;
        })).then(data => window.results = data);
      await fetch('/api/crisis-resources');
    }""")
    assert not reads
    if outcome == "signed-out":
        auth[0].fulfill(status=401, json={"detail": "signed_out"})
        page.wait_for_url("**/signin.html**", timeout=3000)
        assert not reads
        return
    account = {"mode": "required", "account_id": "qa", "signed_in": True, "locked": False,
               "pin_set": outcome != "unprotected"}
    expected = ["api/sessions", "api/preferences", "api/resumable"]
    if outcome == "unprotected":
        auth[0].fulfill(json=account)
        page.wait_for_function("window.results", timeout=2000)
        assert page.evaluate("window.results") == expected
        return
    with page.expect_request("**/api/auth/lock"):
        auth[0].fulfill(json=account)
    assert not reads
    if outcome == "offline":
        expect(page.locator("#therapy-unreachable")).to_be_visible()
        page.wait_for_function("window.results", timeout=2000)
        assert page.evaluate("window.results") == [503, 503, 503]
        assert not reads
        return
    expect(page.locator("#therapy-lock")).to_be_visible()
    assert page.evaluate("window.results") is None
    page.evaluate("""() => {
      const controller = new AbortController();
      fetch('/api/sessions', { signal: controller.signal }).catch(e => window.canceled = e.name);
      controller.abort();
    }""")
    page.wait_for_function("window.canceled === 'AbortError'", timeout=1000)
    assert not reads
    page.route("**/api/auth/unlock/pin", lambda route: route.fulfill(json={"unlocked": True}))
    page.locator("#therapy-lock-pin input").fill("1234")
    page.locator("#therapy-lock-pin input").press("Enter")
    expect(page.locator("#mic")).to_be_visible()
    page.wait_for_function("window.results", timeout=2000)
    assert page.evaluate("window.results") == expected
    assert sorted(reads) == sorted(expected)


def _cold_start(page: Page, width: int, held: list[Route] | None = None) -> None:
    page.set_viewport_size({"width": width, "height": 800})
    _installed_page(page)
    page.add_init_script("""
      const media = window.matchMedia.bind(window);
      window.matchMedia = q => q.includes("display-mode: standalone") ? {matches: true} : media(q);
    """)
    account = {"mode": "required", "account_id": "qa", "signed_in": True,
               "pin_set": True, "locked": width in (320, 390)}
    page.route("**/api/auth/me", lambda route: route.fulfill(json=account) if held is None else held.append(route))
    page.route("**/api/auth/lock", lambda route: route.fulfill(json={"locked": True}))
    page.goto(ORIGIN, wait_until="domcontentloaded")


@pytest.mark.parametrize("width", [320, 360, 390, 414])
def test_an_immediate_pin_is_not_held_back_by_the_glow(static_page: Page, width: int) -> None:
    page = static_page
    page.add_init_script("""
      window.framesBeforePIN = [];
      addEventListener('DOMContentLoaded', () => { window.readyAt = performance.now(); });
      function sample(t) {
        const launch = document.querySelector('.launch');
        if (document.querySelector('#therapy-lock[open]')) { window.pinAt = performance.now(); return; }
        if (launch && launch.getClientRects().length && getComputedStyle(launch).visibility === 'visible') {
          const mic = document.querySelector('#mic');
          framesBeforePIN.push([t, Number(getComputedStyle(launch, '::before').opacity),
            mic && getComputedStyle(mic).visibility === 'visible' && mic.getClientRects().length > 0]);
        }
        requestAnimationFrame(sample);
      }
      requestAnimationFrame(sample);
    """)
    _cold_start(page, width)
    expect(page.locator("#therapy-lock")).to_be_visible(timeout=5000)
    expect(page.locator("#mic")).to_be_hidden()
    page.wait_for_function("window.pinAt")
    assert page.evaluate("pinAt - readyAt") < 700
    assert not any(frame[2] for frame in page.evaluate("framesBeforePIN"))


@pytest.mark.parametrize("width", [320, 390, 414])
def test_the_still_picture_fades_into_the_glow(static_page: Page, width: int) -> None:
    page = static_page
    held: list[Route] = []
    _cold_start(page, width, held)
    page.wait_for_function("document.querySelector('.launch')?.getAnimations({subtree: true}).length")
    name = page.locator(".launch-name")
    shown: list[tuple[float, float]] = []
    for moment in (0, 200, 400, 600, 800):
        halo = _halo(page, moment)
        shown.append((halo, name.evaluate("el => Number(getComputedStyle(el).opacity)")))
    # What the phone drew: the icon, without its name and without the glow.
    assert shown[0][1] == 0
    assert shown[0][0] < 21, shown
    assert all(after[0] > before[0] and after[1] > before[1] for before, after in pairwise(shown)), shown
    assert shown[-1][1] == 1
    assert shown[-1][0] - shown[0][0] > 15, shown


@pytest.mark.parametrize("hidden", [False, True])
def test_installed_pre_pin_halo_pixels(static_page: Page, hidden: bool) -> None:
    page = static_page
    if hidden:
        page.add_init_script("""
          Object.defineProperty(document, 'visibilityState', {value: 'hidden', configurable: true});
        """)
    held: list[Route] = []
    _cold_start(page, 360, held)
    page.wait_for_function("document.querySelector('.launch')?.getAnimations({subtree: true}).length")
    if hidden:
        page.wait_for_timeout(500)
        page.evaluate("""() => {
          delete document.visibilityState;
          document.dispatchEvent(new Event("visibilitychange"));
        }""")
    levels: list[float] = []
    # Hold the breath at each moment so a slow screenshot cannot miss the peak.
    for moment in (64, 2000, 3936):
        levels.append(_halo(page, moment))
        expect(page.locator(".launch-name")).to_be_visible(timeout=1000)
        expect(page.locator("#mic")).to_be_hidden()
        expect(page.locator("#therapy-lock")).to_be_hidden()
    assert levels[1] - max(levels[0], levels[-1]) > 12, levels
    held[0].fulfill(json={"mode": "required", "account_id": "qa", "signed_in": True, "pin_set": True, "locked": True})
    expect(page.locator("#therapy-lock")).to_be_visible()
