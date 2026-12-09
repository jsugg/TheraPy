"""Autoplay-blocked boot must preserve the first trusted resume."""

from pathlib import Path
from urllib.parse import urlparse

import pytest
from playwright.sync_api import Route, expect, sync_playwright

from tests.utils import current_chrome

pytestmark = pytest.mark.dom

_FILES = Path(__file__).resolve().parents[3] / "src/therapy/server/static"
_PAGE = """<!doctype html><button type="button">Start</button><script type="module">
import {CaptureGraph} from '/capture-v62/capture-graph.js';
const graph = new CaptureGraph({producer:'render',tailMs:100,pushToTalk:()=>true,onEffect:()=>{}});
const context = graph.renderContext;
const resume = context.resume.bind(context);
const activation = [];
context.resume = () => {
  activation.push(navigator.userActivation.isActive);
  return resume();
};
graph.resumeRender();
window.resumeProbe = {boot:context.state, activation, context};
document.querySelector('button').onclick = () => graph.resumeRender();
</script>"""


def _serve(route: Route) -> None:
    path = urlparse(route.request.url).path
    if path == "/":
        route.fulfill(content_type="text/html", body=_PAGE)
    elif Path(path).parent.name in {"capture-v61", "capture-v62"} and path.endswith(
        ".js"
    ):
        target = _FILES / Path(path).parent.name / Path(path).name
        if target.is_file():
            route.fulfill(
                content_type="application/javascript", body=target.read_bytes()
            )
            return
        route.fulfill(status=404)
    else:
        route.fulfill(status=404)


@pytest.mark.parametrize("engine", ["chromium", "firefox"])
def test_first_trusted_resume_reaches_the_context_with_a_pending_boot_resume(
    engine: str,
) -> None:
    with sync_playwright() as playwright:
        if engine == "chromium":
            browser = playwright.chromium.launch(
                executable_path=current_chrome.executable()
                if current_chrome.requested()
                else None,
                args=[
                    "--autoplay-policy=document-user-activation-required",
                    "--disable-audio-output",
                ],
            )
        else:
            browser = playwright.firefox.launch(
                firefox_user_prefs={
                    "media.autoplay.default": 1,
                    "media.autoplay.block-webaudio": True,
                },
            )
        try:
            if engine == "chromium":
                current_chrome.confirm(browser)
            page = browser.new_page()
            page.route("**/*", _serve)
            page.goto("http://localhost/")
            page.wait_for_function("() => !!window.resumeProbe")
            assert page.evaluate("() => resumeProbe.boot") == "suspended"
            start = page.get_by_role("button", name="Start")
            expect(start).to_be_enabled()
            start.click()
            assert page.evaluate("() => resumeProbe.activation") == [False, True]
            page.wait_for_function(
                "() => resumeProbe.context.state === 'running'", timeout=3500
            )
        finally:
            browser.close()
