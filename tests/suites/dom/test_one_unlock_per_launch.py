"""Open the installed app, unlock it, and stay in the chat.

A real origin, service worker and pair of releases: the second unlock came from two
features that each passed alone, a reload that applies an update and a launch that
always locks.
"""

import json
from collections.abc import Iterator
from contextlib import suppress
from dataclasses import dataclass, field
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from shutil import copytree, ignore_patterns
from threading import Event, Thread
from urllib.parse import urlsplit

import pytest
from playwright.sync_api import Browser, BrowserContext, Page, expect

from tests.suites.dom.conftest import STATIC
from tests.suites.dom.harness import DEFAULT_API, wait_for_client
from therapy.server.shell_manifest import (
    MANIFEST_HEADER,
    ShellManifest,
    build_shell_manifest,
    split_shell_alias,
)

pytestmark = pytest.mark.dom

INSTALLED = "@media (display-mode: standalone), (display-mode: fullscreen), (display-mode: minimal-ui)"
UPDATE = '.toast.show[data-notice="app-update"]'
WAITING = "async () => Boolean((await navigator.serviceWorker.getRegistration())?.waiting)"


def _releases(root: Path, shell: str) -> tuple[ShellManifest, ShellManifest]:
    copytree(STATIC, root, ignore=ignore_patterns("vendor"))
    index = root / "index.html"
    html = index.read_text()
    if shell == "v61":
        for old, new in (
            ('src="/capture-v62/i18n.js', 'src="/ui/i18n.js'),
            ('src="/capture-v62/turn.js', 'src="/ui/turn.js'),
            ('<script src="/ui/cues.js"></script>',
             '<script src="/ui/voice-dock.js"></script>\n  <script src="/ui/cues.js"></script>'),
            ('<script type="module" src="/capture-v62/bootstrap.js"></script>',
             '<script src="/mic-capture-clock.js"></script>\n  <script src="/app.js"></script>'),
        ):
            assert old in html
            html = html.replace(old, new)
    # Chromium cannot emulate display-mode.
    index.write_text(html.replace(INSTALLED, "@media all"))
    styles = root / "styles.css"
    styles.write_text(styles.read_text().replace(INSTALLED, "@media all"))
    first = build_shell_manifest(root, accounts_enabled=True)
    styles.write_text(styles.read_text() + "\n/* The next release. */\n")
    return first, build_shell_manifest(root, accounts_enabled=True)


@dataclass
class Origin:
    releases: tuple[ShellManifest, ShellManifest]
    url: str = ""
    current: int = 0
    locked: bool = False
    unlocks: int = 0
    relocks: int = 0
    documents: list[str] = field(default_factory=list[str])
    worker_ready: Event = field(default_factory=Event)

    @property
    def shell(self) -> ShellManifest:
        return self.releases[self.current]

    def api(self, method: str, path: str) -> object:
        if path == "/api/auth/lock":
            self.relocks += 1
            self.locked = True
            return {"locked": True}
        if path == "/api/auth/unlock/pin":
            self.unlocks += 1
            self.locked = False
            return {"unlocked": True}
        if path in {"/api/auth/me", "/api/auth/presence"}:
            return {"mode": "required", "account_id": "qa", "signed_in": True,
                    "pin_set": True, "passkeys": 0, "locked": self.locked}
        if path == "/api/version":
            return {"shell": self.shell.cache_name}
        return DEFAULT_API.get(path, {})


@pytest.fixture(params=["v61", "v62"])
def origin(request: pytest.FixtureRequest, tmp_path: Path) -> Iterator[Origin]:
    state = Origin(_releases(tmp_path / "static", str(request.param)))
    state.worker_ready.set()

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: object) -> None:
            pass

        def do_GET(self) -> None:  # noqa: N802
            self.rfile.read(int(self.headers.get("Content-Length") or 0))
            path = urlsplit(self.path).path
            shell = state.shell
            if path.startswith("/api/"):
                body, mime = json.dumps(state.api(self.command, path)).encode(), "application/json"
            else:
                if path == "/sw.js":
                    state.worker_ready.wait(30)
                if alias := split_shell_alias(path):
                    shell = next(s for s in state.releases if s.version == alias[0])
                    path = alias[1]
                asset = shell.assets.get(path)
                if asset is None:
                    self.send_error(404)
                    return
                body, mime = asset.content, asset.media_type
            with suppress(OSError):
                self.send_response(200)
                self.send_header("Content-Type", mime)
                self.send_header("Content-Length", str(len(body)))
                self.send_header(MANIFEST_HEADER, shell.version)
                self.end_headers()
                self.wfile.write(body)

        do_POST = do_GET  # noqa: N815

    class Server(ThreadingHTTPServer):
        request_queue_size = 64

    with Server(("127.0.0.1", 0), Handler) as server:
        thread = Thread(target=server.serve_forever, daemon=True)
        thread.start()
        state.url = f"http://127.0.0.1:{server.server_port}/"
        try:
            yield state
        finally:
            state.worker_ready.set()
            server.shutdown()
            thread.join()


@pytest.fixture
def phone(dom_browser: Browser, origin: Origin) -> Iterator[BrowserContext]:
    """The first release, installed and closed."""
    with dom_browser.new_context(viewport={"width": 390, "height": 844}) as context:
        page = context.new_page()
        page.goto(origin.url)
        page.wait_for_function("navigator.serviceWorker.controller !== null", timeout=30000)
        page.close()
        origin.locked = False
        yield context


def _open(context: BrowserContext, origin: Origin, width: int = 390) -> Page:
    page = context.new_page()
    page.set_viewport_size({"width": width, "height": 844})
    page.on("domcontentloaded", lambda shown: origin.documents.append(shown.url))
    page.goto(origin.url + "?launch=installed")
    expect(page.locator("#therapy-lock")).to_be_visible()
    return page


def _unlock(page: Page) -> None:
    page.locator("#therapy-lock-pin input").fill("1234")
    page.locator("#therapy-lock-pin input").press("Enter")
    expect(page.locator("#mic")).to_be_visible()


@pytest.mark.parametrize(("update", "width"), [("none", 320), ("before PIN", 360), ("after PIN", 414)])
def test_one_unlock_opens_the_chat_and_keeps_it_open(
    phone: BrowserContext, origin: Origin, update: str, width: int,
) -> None:
    if update != "none":
        origin.current = 1
    if update == "after PIN":
        origin.worker_ready.clear()
    page = _open(phone, origin, width)
    wait_for_client(page)
    if update == "before PIN":
        page.wait_for_function(WAITING, timeout=20000)
    _unlock(page)
    if update == "after PIN":
        page.wait_for_timeout(1000)
        origin.worker_ready.set()
        page.wait_for_function(WAITING, timeout=20000)
    page.wait_for_timeout(10_000)

    assert len(origin.documents) == 1, "The page reloaded after the unlock"
    assert (origin.unlocks, origin.relocks) == (1, 1)
    expect(page.locator("#therapy-lock")).to_have_count(0)
    expect(page.locator("#mic")).to_be_visible()
    if update == "none":
        return

    assert page.evaluate("AppUpdate.isAvailable()")
    page.close()
    page = _open(phone, origin, width)
    assert page.locator('meta[name="therapy-shell-version"]').get_attribute("content") == origin.shell.cache_name
    _unlock(page)
    assert origin.unlocks == 2


def test_an_update_waits_while_the_app_comes_back_within_its_grace(
    phone: BrowserContext, origin: Origin,
) -> None:
    page = _open(phone, origin)
    _unlock(page)
    wait_for_client(page)
    origin.current = 1
    page.evaluate("async () => { await (await navigator.serviceWorker.getRegistration()).update(); }")
    page.wait_for_function(WAITING, timeout=20000)
    page.evaluate("""() => {
      const now = Date.now.bind(Date);
      Object.defineProperty(document, "visibilityState", {value: "hidden", configurable: true});
      document.dispatchEvent(new Event("visibilitychange"));
      Date.now = () => now() + 61_000;
      delete document.visibilityState;
      document.dispatchEvent(new Event("visibilitychange"));
    }""")
    expect(page.locator("#mic")).to_be_visible()
    page.wait_for_timeout(5000)
    assert len(origin.documents) == 1
    assert (origin.unlocks, origin.relocks) == (1, 1)
    expect(page.locator("#mic")).to_be_visible()


def test_the_owner_can_still_apply_the_update_and_a_relock_still_asks(
    phone: BrowserContext, origin: Origin,
) -> None:
    origin.current = 1
    page = _open(phone, origin)
    wait_for_client(page)
    page.wait_for_function(WAITING, timeout=20000)
    _unlock(page)
    expect(page.locator(UPDATE)).to_be_visible()

    origin.locked = True
    page.evaluate("""() => {
      Object.defineProperty(document, "visibilityState", {value: "hidden", configurable: true});
      document.dispatchEvent(new Event("visibilitychange"));
      delete document.visibilityState;
      document.dispatchEvent(new Event("visibilitychange"));
    }""")
    expect(page.locator("#therapy-lock")).to_be_visible()
    expect(page.locator("#mic")).to_be_hidden()
    _unlock(page)

    page.locator("#more").click()
    with page.expect_navigation(wait_until="domcontentloaded"):
        page.locator('.sheet [data-id="update"]').click()
    expect(page.locator("#therapy-lock")).to_be_visible()
    assert page.locator('meta[name="therapy-shell-version"]').get_attribute("content") == origin.shell.cache_name
