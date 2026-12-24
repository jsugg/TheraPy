"""An installed app opens whole after the server has dropped the release it was installed from.

The server keeps a few past releases. An app that was last opened before them opens the page it stored and
then needs that page's files. On 2026-12-23 every one of them came back "not found": no styles, no portrait.
"""

import json
from collections.abc import Iterator
from contextlib import suppress
from dataclasses import dataclass, field
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from shutil import copytree, ignore_patterns
from threading import Thread
from urllib.parse import urlsplit

import pytest
from playwright.sync_api import Browser, Page, expect

from tests.suites.dom.conftest import STATIC
from tests.suites.dom.harness import DEFAULT_API
from therapy.server.shell_manifest import (
    MANIFEST_HEADER,
    ShellManifest,
    build_shell_manifest,
    split_shell_alias,
)

pytestmark = pytest.mark.dom

STORED_COPY_FIRST = (
    ("    if (installedLaunch || publicFile) {\n", "    if (installedLaunch) {\n"),
    ('    if (!ASSET_DIGESTS && alias && (assetPath === "/styles.css" || assetPath === "/ui/tokens.css")) {\n',
     "    if (false) {\n"),
)


@dataclass
class Origin:
    installed: ShellManifest
    current: ShellManifest
    gone_release_gets: str
    url: str = ""
    serving: ShellManifest | None = None
    locked: bool = True
    answers: list[tuple[int, str]] = field(default_factory=list[tuple[int, str]])


def _serve(state: Origin) -> Iterator[Origin]:
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: object) -> None:
            pass

        def do_GET(self) -> None:  # noqa: N802
            self.rfile.read(int(self.headers.get("Content-Length") or 0))
            path = urlsplit(self.path).path
            shell = state.serving
            assert shell is not None
            if path.startswith("/api/"):
                answer: object = DEFAULT_API.get(path, {})
                if path == "/api/auth/lock":
                    state.locked = True
                    answer = {"locked": True}
                elif path == "/api/auth/unlock/pin":
                    state.locked = False
                    answer = {"unlocked": True}
                elif path in {"/api/auth/me", "/api/auth/presence"}:
                    answer = {"mode": "required", "account_id": "qa", "signed_in": True,
                              "pin_set": True, "passkeys": 0, "locked": state.locked}
                elif path == "/api/version":
                    answer = {"shell": shell.cache_name}
                body, mime = json.dumps(answer).encode(), "application/json"
            else:
                asset = shell.assets.get(path)
                if alias := split_shell_alias(path):
                    current = alias[0] == shell.version or state.gone_release_gets == "the current file"
                    asset = shell.assets.get(alias[1]) if current else None
                state.answers.append((200 if asset else 404, path))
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
            server.shutdown()
            thread.join()


def _origin(root: Path, *, worker: str, gone_release_gets: str) -> Iterator[Origin]:
    copytree(STATIC, root, ignore=ignore_patterns("vendor"))
    sw = root / "sw.js"
    shipped = sw.read_text()
    if worker == "in the field":
        # Apps installed before this repair ask the server for every file of their own release.
        asked = shipped
        for stored_first, server_first in STORED_COPY_FIRST:
            assert asked.count(stored_first) == 1
            asked = asked.replace(stored_first, server_first)
        sw.write_text(asked)
    installed = build_shell_manifest(root, accounts_enabled=True)
    sw.write_text(shipped)
    styles = root / "styles.css"
    styles.write_text(styles.read_text() + "\n/* The next release. */\n")
    current = build_shell_manifest(root, accounts_enabled=True)
    assert installed.version != current.version
    yield from _serve(Origin(installed, current, gone_release_gets))


@pytest.fixture
def field_app(tmp_path: Path) -> Iterator[Origin]:
    yield from _origin(tmp_path / "static", worker="in the field", gone_release_gets="the current file")


@pytest.fixture
def shipped_app(tmp_path: Path) -> Iterator[Origin]:
    yield from _origin(tmp_path / "static", worker="shipped", gone_release_gets="not found")


def _open_after_the_release_is_gone(browser: Browser, origin: Origin) -> Iterator[Page]:
    origin.serving = origin.installed
    with browser.new_context(viewport={"width": 390, "height": 844}) as context:
        page = context.new_page()
        page.goto(origin.url)
        page.wait_for_function("navigator.serviceWorker.controller !== null", timeout=30000)
        page.close()
        origin.locked = False
        origin.serving = origin.current
        origin.answers.clear()
        page = context.new_page()
        page.goto(origin.url + "?launch=installed")
        expect(page.locator("#therapy-lock")).to_be_visible()
        page.locator("#therapy-lock-pin input").fill("1234")
        page.locator("#therapy-lock-pin input").press("Enter")
        yield page


def _expect_the_whole_stored_app(page: Page, origin: Origin) -> None:
    expect(page.locator("#mic")).to_be_visible()
    expect(page.locator('meta[name="therapy-shell-version"]')).to_have_attribute(
        "content", origin.installed.cache_name
    )
    page.wait_for_function(
        """() => [...document.querySelectorAll('link[rel="stylesheet"]')]
            .every((link) => link.sheet?.cssRules.length > 0)"""
    )
    assert page.evaluate("getComputedStyle(document.body).backgroundColor") == "rgb(11, 15, 14)"
    page.wait_for_function('document.querySelector("#avatar-chip").naturalWidth > 0')
    assert [path for status, path in origin.answers if status == 404] == []


def test_an_app_already_in_the_field_opens_whole(dom_browser: Browser, field_app: Origin) -> None:
    """Its worker asks the server. The current file, labelled current, makes it use the copy it holds."""
    for page in _open_after_the_release_is_gone(dom_browser, field_app):
        _expect_the_whole_stored_app(page, field_app)


def test_the_installed_app_opens_from_the_files_it_holds(dom_browser: Browser, shipped_app: Origin) -> None:
    for page in _open_after_the_release_is_gone(dom_browser, shipped_app):
        _expect_the_whole_stored_app(page, shipped_app)
        gone = f"/_shell/{shipped_app.installed.version}/"
        assert [path for _, path in shipped_app.answers if path.startswith(gone)] == []
