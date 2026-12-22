from collections.abc import Iterator

import pytest
from playwright.sync_api import Page, Route, expect

from tests.suites.dom.conftest import STATIC
from tests.suites.dom.harness import ORIGIN
from tests.suites.dom.test_holiday_portraits import dom_browser as dom_browser
from tests.suites.dom.test_launch_pending import (
    _halo,  # pyright: ignore[reportPrivateUsage]
)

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
