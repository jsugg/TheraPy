"""The still page, without the client's scripts, in Chromium, Firefox and WebKit."""

import mimetypes
from collections.abc import Generator
from pathlib import Path
from typing import Any, cast

import pytest
from playwright.sync_api import Browser, Page, Route, sync_playwright

from tests.suites.dom.conftest import STATIC
from tests.suites.dom.harness import ORIGIN
from tests.utils import current_chrome


@pytest.fixture(scope="module", params=["chromium", "firefox", "webkit"])
def dom_browser(request: pytest.FixtureRequest) -> Generator[Browser]:
    with sync_playwright() as play:
        kind = getattr(play, str(request.param))
        if request.param == "chromium":
            browser = kind.launch(**cast(dict[str, Any], current_chrome.launch_options()))
            current_chrome.confirm(browser)
        else:
            if not Path(kind.executable_path).is_file():
                pytest.skip(f"Playwright {request.param} is not installed")
            browser = kind.launch()
        try:
            yield browser
        finally:
            browser.close()


def still_page(browser: Browser, width: int, *, scale: float = 1, account: dict[str, object] | None = None) -> Page:
    """The page as first painted. With an account, the account script runs too."""
    # Dozens of open pages at four times the size made WebKit stop answering.
    for earlier in browser.contexts:
        earlier.close()
    page = browser.new_page(viewport={"width": width, "height": 844}, device_scale_factor=scale)
    html = (STATIC / "index.html").read_text().split('<script src="/ui/toast.js">')[0]
    if account:
        html += '<script src="/ui/account-gate.js"></script>'

    def serve(route: Route) -> None:
        path = route.request.url.removeprefix(ORIGIN).split("?")[0]
        target = STATIC / path
        if not path:
            route.fulfill(content_type="text/html", body=html + "</body></html>")
        elif path == "api/auth/me":
            route.fulfill(json=account)
        elif target.is_file():
            route.fulfill(content_type=mimetypes.guess_type(target.name)[0] or "text/plain", body=target.read_bytes())
        else:
            route.fulfill(status=404, body="")

    page.route("**/*", serve)
    page.goto(ORIGIN)
    page.evaluate("() => document.fonts.ready")
    return page
