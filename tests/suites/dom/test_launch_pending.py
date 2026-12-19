import pytest
from playwright.sync_api import Page, Route, expect

from tests.suites.dom.conftest import STATIC
from tests.suites.dom.harness import ORIGIN
from tests.suites.dom.test_holiday_portraits import dom_browser as dom_browser

pytestmark = pytest.mark.dom


@pytest.mark.parametrize(("width", "reduced"), [(320, False), (390, True), (414, False)])
def test_launch_during_account_check(static_page: Page, width: int, reduced: bool) -> None:
    page = static_page
    page.set_viewport_size({"width": width, "height": 800})
    page.emulate_media(reduced_motion="reduce" if reduced else "no-preference")
    held: list[Route] = []
    css = (STATIC / "styles.css").read_text().replace(
        "@media (display-mode: standalone), (display-mode: fullscreen), (display-mode: minimal-ui)", "@media all",
    )
    html = (STATIC / "index.html").read_text().split('<script src="/ui/toast.js">')[0]
    html += '<script src="/ui/account-gate.js"></script></body></html>'
    page.route(ORIGIN, lambda route: route.fulfill(content_type="text/html", body=html))
    page.route("**/styles.css", lambda route: route.fulfill(content_type="text/css", body=css))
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
    assert len(held) == 1
    locked = width == 414
    held[0].fulfill(json={"mode": "required", "signed_in": True, "pin_set": True, "locked": locked})
    expect(page.locator(".launch")).to_be_hidden(timeout=1000)
    if locked:
        expect(page.locator("#therapy-lock")).to_be_visible()
        expect(page.locator("#mic")).to_be_hidden()
    else:
        expect(page.locator("#mic")).to_be_visible()
