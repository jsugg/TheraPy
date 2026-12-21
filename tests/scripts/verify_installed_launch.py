"""Closed-process PWA launch on a private Linux display.

    jnet-browser display -- .venv/bin/python -m tests.scripts.verify_installed_launch

Uses the actual account-enabled shell and worker with immediate synthetic auth.
OS capture starts before Chrome. Only frames between DOM readiness and PIN count.
"""

import json
import os
import re
import subprocess
import time
from collections import deque
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event, Thread
from typing import cast
from urllib.parse import urlsplit

from PIL import Image, ImageGrab, ImageStat
from playwright.sync_api import Playwright, sync_playwright

from tests.utils.type_contracts import CdpCommands
from therapy.server.shell_manifest import (
    MANIFEST_HEADER,
    build_shell_manifest,
    split_shell_alias,
)

STATIC = Path(__file__).resolve().parents[2] / "src/therapy/server/static"
SHELL = build_shell_manifest(STATIC, accounts_enabled=True)
REQUESTS: list[tuple[str, str]] = []


class Handler(BaseHTTPRequestHandler):
    locked = False

    def log_message(self, format: str, *args: object) -> None:
        pass

    def do_GET(self) -> None:
        path = urlsplit(self.path).path
        if path.startswith("/api/"):
            REQUESTS.append((self.command, path))
            account = dict(mode="required", signed_in=True, pin_set=True,
                           locked=self.locked, account_id="synthetic")
            body = json.dumps({
                "/api/auth/me": account,
                "/api/auth/lock": {"locked": True},
                "/api/version": {"shell": SHELL.cache_name},
            }.get(path, {})).encode()
            mime = "application/json"
        else:
            alias = split_shell_alias(path)
            asset = SHELL.assets.get(alias[1] if alias and alias[0] == SHELL.version else path)
            if not asset:
                return self.send_error(404)
            body, mime = asset.content, asset.media_type
        self.send_response(200)
        self.send_header("Content-Type", mime)
        self.send_header(MANIFEST_HEADER, SHELL.version)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    do_POST = do_GET


def verify(frames: deque[tuple[float, Image.Image]], x: int, y: int, ready: float) -> None:
    levels: list[tuple[float, float]] = []
    for at, image in frames:
        # The earlier loading animation can run while the OS still owns the screen.
        if at < ready:
            continue

        def mean(left: int, top: int, right: int, bottom: int, frame: Image.Image = image) -> float:
            return ImageStat.Stat(frame.crop((x + left, y + top, x + right, y + bottom))).mean[0]

        # Require the moon and wordmark together. Exclude blank and PIN frames.
        if 105 < mean(-48, -48, 48, 48) < 180 and 28 < mean(-115, 77, 115, 110) < 100:
            levels.append((at, mean(-40, -84, 40, -64)))
    assert levels, "No launch artwork painted before PIN"
    duration = levels[-1][0] - levels[0][0]
    peak, high = max(enumerate(v for _, v in levels), key=lambda pair: pair[1])
    rise = high - min(v for _, v in levels[:peak + 1])
    fall = high - min(v for _, v in levels[peak:])
    print(f"{len(levels)} splash frames in {duration:.3f}s, halo rise {rise:.1f}, fall {fall:.1f}")
    assert duration >= .9, "Splash disappeared before the pulse completed"
    assert rise > 15, "Missing pre-PIN glow"
    assert fall > 15, "PIN cut the glow short"


def check(pw: Playwright, base: str, work: Path, locked: bool) -> None:
    env = dict(os.environ)
    for key in ("HOME", "XDG_CONFIG_HOME", "XDG_CACHE_HOME", "XDG_DATA_HOME", "XDG_STATE_HOME", "XDG_DESKTOP_DIR"):
        (work / key).mkdir()
        env[key] = str(work / key)
    exe = env["JNET_BROWSER_EXECUTABLE"]
    profile = work / "profile"
    context = pw.chromium.launch_persistent_context(
        profile, executable_path=exe, headless=False, chromium_sandbox=True,
        args=["--disable-background-networking"], no_viewport=True, env={**env},
    )
    try:
        page = context.pages[0]
        page.goto(base + "/")
        page.wait_for_function("!!navigator.serviceWorker.controller", timeout=30000)
        assert context.browser
        cdp = cast(CdpCommands, context.browser.new_browser_cdp_session())
        app = {"manifestId": base + "/"}
        cdp.send("PWA.install", {**app, "installUrlOrBundleUrl": base + "/"})
        cdp.send("PWA.changeAppUserSettings", {**app, "displayMode": "standalone"})
    finally:
        context.close()
    assert not os.path.lexists(profile / "SingletonLock")
    ids = {m[1] for f in work.rglob("*.desktop")
           if (m := re.search(r"--app-id=([a-p]{32})", f.read_text()))}
    assert len(ids) == 1, ids

    stop = Event()
    frames: deque[tuple[float, Image.Image]] = deque(maxlen=160)

    def capture() -> None:
        while not stop.is_set():
            image = ImageGrab.grab(xdisplay=env["DISPLAY"]).crop((0, 0, 1100, 1050))
            frames.append((time.time(), image.convert("L")))
            stop.wait(.015)

    Handler.locked = locked
    REQUESTS.clear()
    port = profile / "DevToolsActivePort"
    port.unlink(missing_ok=True)
    thread = Thread(target=capture, daemon=True)
    thread.start()
    proc = subprocess.Popen([
        exe, f"--user-data-dir={profile}", "--profile-directory=Default", "--app-id=" + ids.pop(),
        "--no-first-run", "--no-default-browser-check", "--disable-background-networking",
        "--remote-debugging-port=0",
    ], env=env, stderr=subprocess.DEVNULL)
    try:
        deadline = time.monotonic() + 20
        while not port.exists():
            assert proc.poll() is None, "Chrome exited"
            assert time.monotonic() < deadline, "Chrome did not start"
            time.sleep(.03)
        browser = pw.chromium.connect_over_cdp("http://127.0.0.1:" + port.read_text().splitlines()[0])
        ctx = browser.contexts[0]
        window = ctx.pages[0] if ctx.pages else ctx.wait_for_event("page", timeout=10000)
        window.wait_for_url(base + "/?launch=installed", wait_until="commit", timeout=10000)
        window.locator("#therapy-lock-pin input").wait_for(timeout=10000)
        stop.set()
        thread.join()
        assert window.locator("#mic").is_hidden()
        assert window.evaluate("matchMedia('(display-mode: standalone)').matches && !!navigator.serviceWorker.controller")
        assert window.locator('meta[name="therapy-shell-version"]').get_attribute("content") == SHELL.cache_name
        assert ("GET", "/api/auth/me") in REQUESTS
        assert REQUESTS.count(("POST", "/api/auth/lock")) == int(not locked)
        assert not any(path in {"/api/preferences", "/api/sessions", "/api/resumable"} for _, path in REQUESTS)
        x, y = window.evaluate("[screenX + outerWidth / 2, screenY + outerHeight - innerHeight / 2]")
        ready = window.evaluate("performance.timeOrigin + performance.getEntriesByType('navigation')[0].domContentLoadedEventStart")
        verify(frames, round(x), round(y), ready / 1000)
    finally:
        stop.set()
        thread.join()
        proc.terminate()
        proc.wait(timeout=10)


if __name__ == "__main__":
    with ThreadingHTTPServer(("127.0.0.1", 0), Handler) as server, sync_playwright() as playwright:
        Thread(target=server.serve_forever, daemon=True).start()
        try:
            for already_locked in (False, True):
                with TemporaryDirectory() as directory:
                    print(f"{SHELL.cache_name} locked={already_locked}", flush=True)
                    check(playwright, f"http://127.0.0.1:{server.server_port}", Path(directory), already_locked)
        finally:
            server.shutdown()
