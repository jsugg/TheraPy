"""The voice stream v2 JS codec in Chromium and Firefox, where the client runs it, against the golden vectors."""

from __future__ import annotations

from pathlib import Path
from typing import Any, cast
from urllib.parse import urlparse

import pytest
from playwright.sync_api import Route, sync_playwright

from tests.suites.unit.test_voice_stream_wire import HARNESS, load_vectors, mismatches
from tests.utils import current_chrome

pytestmark = pytest.mark.dom

_CODEC = Path(__file__).resolve().parents[3] / "src/therapy/server/static/capture-v62/stream-wire.js"


def _serve(route: Route) -> None:
    if urlparse(route.request.url).path == "/capture-v62/stream-wire.js":
        route.fulfill(content_type="application/javascript", body=_CODEC.read_bytes())
    else:
        route.fulfill(content_type="text/html", body="<!doctype html><title>stream wire</title>")


@pytest.mark.parametrize("engine", ["chromium", "firefox"])
def test_javascript_codec_matches_every_vector_in_the_browser(engine: str) -> None:
    vectors = load_vectors()
    with sync_playwright() as playwright:
        if engine == "chromium":
            browser = playwright.chromium.launch(
                executable_path=current_chrome.executable() if current_chrome.requested() else None,
            )
        else:
            browser = playwright.firefox.launch()
        try:
            if engine == "chromium":
                current_chrome.confirm(browser)
            page = browser.new_page()
            page.route("**/*", _serve)
            page.goto("http://localhost/")
            results = cast(dict[str, Any], page.evaluate(
                "async (vectors) => { const wire = await import('/capture-v62/stream-wire.js');"
                f" const run = (wire, vectors) => {{{HARNESS}}}; return run(wire, vectors); }}",
                vectors,
            ))
            print(engine, browser.version)
        finally:
            browser.close()
    assert mismatches(results, vectors) == []
