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
from playwright.sync_api import Browser, BrowserContext, Page, Route, expect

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
_SW_ACTIVATED_TELEMETRY = {"schema_version": 1, "events": [{"name": "sw_lifecycle", "outcome": "activated"}]}


def wait_for_installed_update(page: Page) -> None:
    # An async predicate returns a truthy Promise even while the worker is still installing.
    registration = page.evaluate_handle("navigator.serviceWorker.ready")
    page.wait_for_function("r => r.waiting?.state === 'installed'", arg=registration, timeout=20000)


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
    worker_activated: Event = field(default_factory=Event)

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
            raw = self.rfile.read(int(self.headers.get("Content-Length") or 0))
            path = urlsplit(self.path).path
            shell = state.shell
            activated_post = False
            if (
                self.command == "POST"
                and path == "/api/telemetry/client"
                and raw
                and "traceparent" not in {name.lower() for name in self.headers}
            ):
                with suppress(UnicodeDecodeError, json.JSONDecodeError):
                    activated_post = json.loads(raw.decode("utf-8")) == _SW_ACTIVATED_TELEMETRY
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
            if activated_post:
                state.worker_activated.set()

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
        wait_for_installed_update(page)
    _unlock(page)
    if update == "after PIN":
        page.wait_for_timeout(1000)
        origin.worker_ready.set()
        wait_for_installed_update(page)
    page.wait_for_timeout(10_000)

    assert len(origin.documents) == 1, "The page reloaded after the unlock"
    assert (origin.unlocks, origin.relocks) == (1, 1)
    expect(page.locator("#therapy-lock")).to_have_count(0)
    expect(page.locator("#mic")).to_be_visible()
    if update == "none":
        return

    assert page.evaluate("AppUpdate.isAvailable()")
    origin.worker_activated.clear()
    page.close()
    assert origin.worker_activated.wait(20), "the waiting worker did not activate after the last window closed"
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
    wait_for_installed_update(page)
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


def test_a_real_relock_still_asks(phone: BrowserContext, origin: Origin) -> None:
    origin.current = 1
    page = _open(phone, origin)
    wait_for_client(page)
    wait_for_installed_update(page)
    _unlock(page)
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
    page.wait_for_timeout(3000)
    assert len(origin.documents) == 1
    expect(page.locator("#therapy-lock")).to_have_count(0)


def _ready_to_refresh(phone: BrowserContext, origin: Origin) -> Page:
    origin.current = 1
    page = _open(phone, origin)
    wait_for_client(page)
    wait_for_installed_update(page)
    _unlock(page)
    expect(page.locator(UPDATE)).to_be_visible()
    return page


def _refresh(page: Page, control: str = UPDATE + " .undo") -> None:
    with page.expect_navigation(wait_until="commit"):
        page.locator(control).click()


@pytest.mark.parametrize("place", ["notice", "menu"])
def test_refresh_applies_the_update_without_another_unlock(
    phone: BrowserContext, origin: Origin, place: str,
) -> None:
    page = _ready_to_refresh(phone, origin)
    if place == "menu":
        page.locator("#more").click()
        _refresh(page, '.sheet [data-id="update"]')
    else:
        _refresh(page)
    expect(page.locator("#mic")).to_be_visible()
    expect(page.locator("#therapy-lock")).to_have_count(0)
    assert page.locator('meta[name="therapy-shell-version"]').get_attribute("content") == origin.shell.cache_name
    assert (origin.unlocks, origin.relocks) == (1, 1)
    assert "ownReload" not in (page.evaluate("history.state") or {})

    # Neither a later reload nor a new window inherits it.
    page.reload()
    expect(page.locator("#therapy-lock")).to_be_visible()
    _unlock(page)
    _open(phone, origin)
    assert origin.relocks == 3


def test_refresh_asks_when_the_server_has_locked_meanwhile(phone: BrowserContext, origin: Origin) -> None:
    page = _ready_to_refresh(phone, origin)
    phone.route("**/api/version", lambda route: (setattr(origin, "locked", True), route.continue_()))
    _refresh(page)
    expect(page.locator("#therapy-lock")).to_be_visible()
    expect(page.locator("#mic")).to_be_hidden()


@pytest.mark.parametrize("moment", ["account check", "opening glow"])
def test_a_lock_from_another_window_during_the_refresh_is_not_lost(
    phone: BrowserContext, origin: Origin, moment: str,
) -> None:
    page = _ready_to_refresh(phone, origin)
    held: list[Route] = []
    page.route("**/api/auth/me", lambda route: held.append(route))
    with page.expect_request("**/api/auth/me"):
        _refresh(page)
    page.wait_for_load_state("domcontentloaded")
    glow = page.evaluate_handle("""() => {
      const glow = document.querySelector('.launch').getAnimations({subtree: true})
        .find(a => a.animationName === 'launch-glow');
      glow.pause();
      return glow;
    }""")
    # Opened only now: the new worker does not take over while a second window is open.
    other = phone.new_page()
    other.goto(origin.url + "manifest.webmanifest")
    if moment == "opening glow":
        held[0].fulfill(json=origin.api("GET", "/api/auth/me"))
        page.wait_for_timeout(300)
    other.evaluate("new BroadcastChannel('therapy-lock').postMessage('locked')")
    page.wait_for_timeout(200)
    if moment == "account check":
        held[0].fulfill(json=origin.api("GET", "/api/auth/me"))
    glow.evaluate("glow => glow.play()")
    expect(page.locator("#therapy-lock")).to_be_visible()
    expect(page.locator("#mic")).to_be_hidden()


def test_installed_check_in_waits_for_the_pin_and_opens_on_the_first_unlock(
    phone: BrowserContext, origin: Origin,
) -> None:
    page = phone.new_page()
    page.route("**/api/graph*", lambda route: route.fulfill(status=503))
    page.route("**/api/proactivity/in-app*", lambda route: route.fulfill(json={
        "messages": [{"channel": "check_in", "id": "card", "job_id": "one", "about": "The move"}],
    }))
    page.on("domcontentloaded", lambda shown: origin.documents.append(shown.url))
    page.goto(origin.url + "?launch=installed#check-ins?job=one")
    expect(page.locator("#therapy-lock")).to_be_visible()
    wait_for_client(page)
    assert page.evaluate("location.hash") == "#check-ins?job=one"
    expect(page.locator("#model-workspace")).to_be_hidden()
    with page.expect_request("**/api/proactivity/jobs/one/opened", timeout=5000):
        pin = page.locator("#therapy-lock-pin input")
        pin.fill("1234")
        pin.press("Enter")
    expect(page.locator(".outreach-message")).to_contain_text("The move")
    expect(page.locator(".outreach-message")).to_be_in_viewport()
    assert len(origin.documents) == 1
    assert origin.unlocks == 1
    assert page.evaluate("location.search + location.hash") == "?launch=installed"
