from collections.abc import Iterator
from contextlib import suppress
from dataclasses import dataclass, field
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from json import dumps
from mimetypes import guess_type
from os import getenv
from pathlib import Path
from threading import Event, Thread
from time import monotonic
from urllib.parse import urlsplit

import pytest
from playwright.sync_api import Browser, Page, expect

from tests.suites.dom.harness import DEFAULT_API, wait_for_client
from tests.suites.dom.test_crisis_geo_display import dom_browser as dom_browser
from tests.suites.dom.test_crisis_prompt_recovery import (
    expect_inline_crisis_guidance,
    open_crisis_from_menu,
)

STATIC = Path(__file__).resolve().parents[3] / "src/therapy/server/static"
HELPER = "/ui/crisis-resources.js"


@dataclass
class Origin:
    root: Path
    url: str = ""
    offline: bool = False
    hold_helper: bool = False
    entered: Event = field(default_factory=Event)
    release: Event = field(default_factory=Event)


@pytest.fixture
def rollout_origin() -> Iterator[Origin]:
    live = getenv("THERAPY_CRISIS_LIVE_STATIC")
    if not live:
        pytest.skip("set THERAPY_CRISIS_LIVE_STATIC to the archived 7e93b19a static directory")
    origin = Origin(Path(live).resolve())
    assert 'const CACHE = "therapy-shell-v62"' in (origin.root / "sw.js").read_text()

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: object) -> None:
            pass

        def reply(self, status: int, content_type: str, body: bytes) -> None:
            with suppress(OSError):
                self.send_response(status)
                self.send_header("Content-Type", content_type)
                self.send_header("Content-Length", str(len(body)))
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                self.wfile.write(body)

        def do_GET(self) -> None:  # noqa: N802
            path = urlsplit(self.path).path
            if origin.offline:
                self.close_connection = True
                return
            if path.startswith("/api/"):
                self.reply(200, "application/json", dumps(DEFAULT_API.get(path, {})).encode())
                return
            if path == HELPER and origin.hold_helper:
                origin.entered.set()
                origin.release.wait(25)
                return
            target = (origin.root / (path.strip("/") or "index.html")).resolve()
            if not target.is_relative_to(origin.root) or not target.is_file():
                self.reply(404, "text/plain", b"missing")
                return
            body = target.read_bytes()
            if path == "/" and b"/capture-v62/bootstrap.js" in body and getenv("THERAPY_DOM_CAPTURE_V61"):
                for asset in (b"i18n.js", b"turn.js"):
                    body = body.replace(b'src="/capture-v62/' + asset, b'src="/ui/' + asset)
                body = body.replace(
                    b'<script src="/ui/cues.js"></script>',
                    b'<script src="/ui/voice-dock.js"></script><script src="/ui/cues.js"></script>',
                ).replace(
                    b'<script type="module" src="/capture-v62/bootstrap.js"></script>',
                    b'<script src="/mic-capture-clock.js"></script><script src="/app.js"></script>',
                )
            self.reply(200, guess_type(target.name)[0] or "application/octet-stream", body)

        def do_POST(self) -> None:  # noqa: N802
            self.do_GET()

    class Server(ThreadingHTTPServer):
        request_queue_size = 64

    with Server(("127.0.0.1", 0), Handler) as server:
        thread = Thread(target=server.serve_forever, daemon=True)
        thread.start()
        origin.url = f"http://127.0.0.1:{server.server_port}/"
        try:
            yield origin
        finally:
            origin.release.set()
            server.shutdown()
            thread.join()


def _offline_reload(page: Page, origin: Origin) -> None:
    origin.offline = True
    page.context.set_offline(True)
    response = page.reload(wait_until="domcontentloaded", timeout=15000)
    assert response is not None
    assert response.from_service_worker
    wait_for_client(page)


def test_live_service_worker_rollout_preserves_offline_crisis_guidance(
    dom_browser: Browser, rollout_origin: Origin,
) -> None:
    origin = rollout_origin
    with dom_browser.new_context() as context:
        page = context.new_page()
        page.goto(origin.url)
        wait_for_client(page)
        page.wait_for_function("navigator.serviceWorker.controller !== null")
        assert page.evaluate("caches.keys()") == ["therapy-shell-v62"]

        _offline_reload(page, origin)
        assert 'id: "crisis"' not in (origin.root / "app.js").read_text()
        expect(page.locator('button[data-id="crisis"]')).to_have_count(0)
        expect(page.locator("#crisis-resources")).to_have_count(0)
        print("Live v62 offline from service worker: Crisis resources absent")

        origin.root = STATIC
        origin.offline = False
        context.set_offline(False)
        page.reload(wait_until="domcontentloaded")
        wait_for_client(page)
        deadline = monotonic() + 12
        while page.evaluate("caches.keys()") != ["therapy-shell-v71"]:
            assert monotonic() < deadline, "v71 activation did not remove the live cache"
            page.wait_for_timeout(40)
        print("Updated cache keys:", page.evaluate("caches.keys()"))
        keys = page.evaluate(
            """async () => (await (await caches.open('therapy-shell-v71')).keys())
                .map(request => new URL(request.url).pathname)"""
        )
        assert {"/", "/app.js", "/capture-v62/app.js", HELPER} <= set(keys)
        print("v71 precache paths:", sorted(keys))

        _offline_reload(page, origin)
        page.wait_for_function("typeof window.CrisisResources === 'object'")
        open_crisis_from_menu(page)
        expect_inline_crisis_guidance(page)
        print("v71 offline from service worker: generic guidance with cached helper")

        assert page.evaluate(
            "async () => (await caches.open('therapy-shell-v71')).delete('/ui/crisis-resources.js')"
        )
        _offline_reload(page, origin)
        open_crisis_from_menu(page)
        expect_inline_crisis_guidance(page)
        expect(page.locator("#crisis-country")).to_be_hidden()
        print("v71 offline from service worker: generic guidance without cached helper")

        origin.offline = False
        origin.hold_helper = True
        context.set_offline(False)
        page.reload(wait_until="commit")
        page.wait_for_function("typeof startConversation === 'function'", timeout=4000)
        assert origin.entered.wait(2)
        open_crisis_from_menu(page)
        expect_inline_crisis_guidance(page)
        assert page.evaluate("typeof window.CrisisResources") == "undefined"
        print("v71 controls open generic guidance while the uncached helper request is pending")
