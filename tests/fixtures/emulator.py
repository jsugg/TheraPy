# adb helpers: background(), dumpsys_notifications(), etc

import json
import os
import re
import shutil
import subprocess
import time
from collections.abc import Generator
from pathlib import Path
from typing import Any, cast
from urllib.request import urlopen

import pytest
from playwright.sync_api import Page

from tests.utils.android_notification_evidence import (
    AnswerPost,
    NotificationEvent,
    NotificationTapUnresolved,
    active_answer_posts,
    answer_row_center,
    measured_answer_enqueue,
    notification_history,
    notification_log_checkpoint,
    observed_answer_click,
)


def app_port() -> str:
    return os.getenv("E2E_APP_PORT", "8000")


APP_PORT = app_port()
PROBE_PORT = os.getenv("E2E_PROBE_PORT", "9099")
SCRIPT = "tests/scripts/e2e_emulator_up.sh"


def _ensure_sdk_on_path() -> None:
    """Put the Android SDK tools on this process's PATH, as the boot script does.

    `e2e_emulator_up.sh` sources `ensure_android_env.sh`, which repairs PATH for
    the BASH it runs in -- and nothing carries that back. So the boot could
    succeed and the first `adb` call from Python still die
    `FileNotFoundError: 'adb'`, which is what made AC-8c/8d unprovable on a host
    that had the SDK installed all along. Same resolution order as the helper.
    """
    if shutil.which("adb"):
        return
    home = os.environ.get("ANDROID_HOME") or os.environ.get("ANDROID_SDK_ROOT")
    roots = [Path(home)] if home else []
    roots += [
        Path("/usr/local/share/android-commandlinetools"),
        Path("/opt/homebrew/share/android-commandlinetools"),
        Path.home() / "Library/Android/sdk",
    ]
    for root in roots:
        tools = root / "platform-tools"
        if (tools / "adb").is_file():
            os.environ.setdefault("ANDROID_HOME", str(root))
            os.environ["PATH"] = os.pathsep.join(
                [str(tools), str(root / "emulator"), os.environ.get("PATH", "")]
            )
            return


def adb(*args: str, timeout: int = 30) -> str:
    _ensure_sdk_on_path()
    r = subprocess.run(["adb", *args], capture_output=True, text=True, timeout=timeout)
    if r.returncode != 0:
        raise RuntimeError(f"adb {' '.join(args)} -> {r.returncode}\n{r.stderr}")
    return r.stdout


def assert_therapy_health(base_url: str) -> None:
    try:
        with urlopen(f"{base_url.rstrip('/')}/health", timeout=2) as response:
            payload = json.loads(response.read())
    except OSError as exc:
        raise RuntimeError(f"E2E target at {base_url} did not answer /health") from exc
    except ValueError as exc:
        raise RuntimeError(
            f"E2E target at {base_url} is not a TheraPy health response"
        ) from exc
    if not isinstance(payload, dict):
        raise RuntimeError(f"E2E target at {base_url} is not a TheraPy health response")
    health = cast(dict[str, object], payload)
    if (
        health.get("status") != "ok"
        or not isinstance(health.get("version"), str)
        or not health["version"]
    ):
        raise RuntimeError(f"E2E target at {base_url} is not a TheraPy health response")


@pytest.fixture(scope="session")
def emulator() -> str:
    """Boot-or-FAIL. Never skip: a skipped T2 test is an unproven AC."""
    r = subprocess.run(["bash", SCRIPT], capture_output=True, text=True, timeout=600)
    if r.returncode != 0:
        pytest.fail(
            f"T2 emulator unavailable — AC-8c/8d CANNOT be proven.\n"
            f"stdout:\n{r.stdout}\nstderr:\n{r.stderr}",
            pytrace=False,
        )
    return adb("get-serialno").strip()


@pytest.fixture(scope="session")
def android_cdp(emulator: str) -> Generator[str, None, None]:
    """Launch the emulator's Chrome with remote debugging, then forward its DevTools socket.

    Chrome-for-Android binds its browser DevTools endpoint unconditionally at
    deferred startup as the abstract socket ``@chrome_devtools_remote`` — no
    ``/data/local/tmp/chrome-command-line`` is needed for the socket itself. Two
    things keep it from appearing in practice, both fixed here:

    - A fresh profile parks the browser on ``FirstRunActivity`` (the onboarding
      wizard), and until that is dismissed the browser never reaches a drawn
      tab, so deferred startup never publishes the socket. The other socket that
      DOES appear, ``@webview_devtools_remote_<pid>``, is a WebView-holder's
      endpoint with a different server, not the browser's; latching onto it
      yields a forward that binds but answers no CDP. So we suppress first run
      with the command line ``chrome --disable-fre`` (chromedriver's exact
      format: program name ``chrome`` + switches, and the file is only read when
      the package is the debug app), then relaunch.

    - The disk that accepts the file must be the loader's own. We write the
      command line under ``/data/local/tmp/``, mark the app debug so Chrome
      reads it, then force-stop and relaunch. The socket is then polled for by
      name; only ``chrome_devtools_remote`` (or its per-pid fallback) is
      trusted — a stray ``webview_devtools_remote_*`` is explicitly ignored.
    """
    # Warm reuse first: if a browser DevTools socket is already live (an earlier
    # run or a manual launch left Chrome drawn), forward and connect to it
    # directly. The cold relaunch below — force-stop + am start through the GMS
    # sign-in overlay — is a foreground race on this headless emulator and is
    # the single most reliable thing we have to AVOID for repeated runs.
    existing = adb("shell", "cat", "/proc/net/unix")
    match = re.search(r"@*(chrome_devtools_remote(?:_\d+)?)", existing)
    if match:
        sock = match.group(1)
        adb("forward", "tcp:9222", f"localabstract:{sock}")
        yield "http://localhost:9222"
        subprocess.run(["adb", "forward", "--remove", "tcp:9222"], capture_output=True)
        return

    # One remote command string: `adb shell` re-joins argv with spaces, so a
    # separate `sh -c` argument ran a bare `echo` and wrote an empty file.
    adb("shell", "echo 'chrome --disable-fre' > /data/local/tmp/chrome-command-line")
    adb("shell", "am", "set-debug-app", "--persistent", "com.android.chrome")
    # A fresh google_apis profile puts a Google sign-in overlay (GMS
    # MinuteMaidActivity) over the browser launch; while it is foreground the
    # browser never reaches a drawn tab and no browser DevTools socket appears.
    adb("shell", "am", "force-stop", "com.google.android.gms")
    adb("shell", "am", "force-stop", "com.android.chrome")
    adb(
        "shell",
        "am",
        "start",
        "-a",
        "android.intent.action.VIEW",
        "-d",
        "http://example.com",
        "com.android.chrome",
    )
    # The observation window: the emulator's Chrome is cold-started right after
    # this fixture's own emulator boots (no warm tab exists to reuse). On this
    # headless swiftshader host a brand-new Chrome process can take well over a
    # minute to reach a drawn tab and publish the socket, and 40s misses it —
    # the same command yields the socket in ~9s once the browser is warm
    # (measured). 150s is the stated window for the cold first start.
    deadline = time.time() + 150.0
    unix = ""
    sock = ""
    while time.time() < deadline:
        unix = adb("shell", "cat", "/proc/net/unix")
        # The only socket that serves browser CDP. Prefer the plain name, fall
        # back to the per-pid variant; NEVER a webview socket, which binds but
        # answers nothing.
        match = re.search(r"@*(chrome_devtools_remote(?:_\d+)?)", unix)
        if match:
            sock = match.group(1)
            break
        # A cold boot on this loaded host can raise a SystemUI "not responding"
        # dialog that holds focus over the browser, so it never draws a tab.
        # The stalled SystemUI can also stall these calls past adb's timeout; the
        # 150s window, not one call, decides whether Chrome came up.
        try:
            focus = adb("shell", "dumpsys", "window", "windows")
            if "Application Not Responding" in focus:
                adb(
                    "shell",
                    "am",
                    "broadcast",
                    "-a",
                    "android.intent.action.CLOSE_SYSTEM_DIALOGS",
                )
                adb("shell", "input", "keyevent", "KEYCODE_ENTER")
        except subprocess.TimeoutExpired:
            pass
        time.sleep(2.0)
    if not sock:
        pytest.fail(
            "No chrome_devtools_remote socket appeared within 150s; Chrome did "
            "not reach a drawn browser tab (first-run UI or launch failure). "
            f"Sockets seen: {re.findall(r'(@?\\w*devtools_remote\\S*)', unix) or 'none'}",
            pytrace=False,
        )
    adb("forward", "tcp:9222", f"localabstract:{sock}")
    yield "http://localhost:9222"
    subprocess.run(["adb", "forward", "--remove", "tcp:9222"], capture_output=True)


@pytest.fixture
def android_page(
    android_cdp: str, real_voice_server: str
) -> Generator[Page, Any, Any]:
    """Connect to the first page in the Android Chrome DevTools Protocol."""
    from playwright.sync_api import Browser, BrowserContext, sync_playwright

    assert_therapy_health(real_voice_server)
    with sync_playwright() as p:
        browser: Browser = p.chromium.connect_over_cdp(android_cdp)
        ctx: BrowserContext = browser.contexts[0]
        yield ctx.pages[0] if ctx.pages else ctx.new_page()
        browser.close()


class Device:
    """Real backgrounding + real OS-notification evidence."""

    def background(self):
        adb("shell", "input", "keyevent", "KEYCODE_HOME")
        time.sleep(0.5)

    def top_package(self) -> str | None:
        """Package of the resumed activity after the last key-event.

        Discriminator for whether KEYCODE_HOME actually backgrounded Chrome on
        the headless emulator: if `com.android.chrome` (or a Chrome activity) is
        still recovered as resumed, the page never went through a hidden
        lifecycle and the app cannot run its owner-left path.
        """
        out = adb("shell", "dumpsys", "activity", "activities")
        m = re.search(r"(?:mResumedActivity|topResumedActivity)[^\n]*?([\w.]+)/", out)
        return m.group(1) if m else None

    def foreground(self, pkg: str = "com.android.chrome"):
        adb("shell", "monkey", "-p", pkg, "-c", "android.intent.category.LAUNCHER", "1")

    def notifications(self) -> str:
        return adb("shell", "dumpsys", "notification", "--noredact")

    def await_notification(self, needle: str, timeout: float = 30) -> float:
        t0 = time.time()
        while time.time() - t0 < timeout:
            if needle in self.notifications():
                return time.time() - t0
            time.sleep(0.5)
        raise AssertionError(
            f"AC-8c: no OS notification matching {needle!r} in {timeout}s"
        )

    def timed_notifications(self) -> tuple[int | None, str]:
        """Read Android time immediately before inspecting active notifications."""
        snapshot = adb("shell", "date +%s%N && dumpsys notification --noredact")
        stamp, _, dump = snapshot.partition("\n")
        stamp = stamp.strip()
        read_ns = (
            int(stamp)
            if len(stamp) == 19 and stamp.isascii() and stamp.isdecimal()
            else None
        )
        return read_ns, dump

    @staticmethod
    def _notification_event_log(*args: str) -> str:
        try:
            return adb(
                "logcat", "-b", "events", "-v", "epoch", "-v", "usec", *args, timeout=5
            )
        except (RuntimeError, subprocess.TimeoutExpired) as exc:
            raise NotificationTapUnresolved(
                "Android notification history could not be read"
            ) from exc

    def notification_checkpoint(self) -> str | None:
        try:
            return notification_log_checkpoint(self._notification_event_log("-t", "1"))
        except NotificationTapUnresolved:
            return None

    def tap_notification(
        self,
        post: AnswerPost,
        body: str,
        *,
        checkpoint: str | None,
        first_read_ns: int | None,
    ) -> int:
        if checkpoint is None or first_read_ns is None:
            raise NotificationTapUnresolved(
                "Android did not retain the pre-delivery checkpoint or the measured read time"
            )

        def verify_post() -> None:
            matching = tuple(
                active
                for active in active_answer_posts(self.notifications(), body)
                if active.origin == post.origin
            )
            if matching != (post,):
                raise NotificationTapUnresolved(
                    f"notification {post} changed before tap: {matching}"
                )

        def history(boundary: str) -> tuple[NotificationEvent, ...]:
            return notification_history(
                self._notification_event_log("-d"), post, boundary
            )

        verify_post()
        adb("shell", "cmd", "statusbar", "expand-notifications")
        time.sleep(1.5)
        adb("shell", "uiautomator", "dump", "/sdcard/notif.xml")
        xml = adb("shell", "cat", "/sdcard/notif.xml")
        try:
            x, y = answer_row_center(xml, post, body)
        except AssertionError as exc:
            raise NotificationTapUnresolved(str(exc)) from exc
        before = history(checkpoint)
        verify_post()
        enqueue = measured_answer_enqueue(post, before, first_read_ns)

        adb("shell", "input", "tap", str(x), str(y))
        deadline = time.monotonic() + 3.0
        while True:
            click_epoch_us = observed_answer_click(post, enqueue, history(checkpoint))
            if click_epoch_us is not None:
                return click_epoch_us
            if time.monotonic() >= deadline:
                raise NotificationTapUnresolved(f"Android recorded no click for {post}")
            time.sleep(0.1)

    def logcat_since(self, epoch: float) -> str:
        return adb("logcat", "-d", "-v", "epoch", "-t", f"{epoch:.0f}.0")

    def gcm_state(self) -> str:
        return adb(
            "shell",
            "dumpsys",
            "activity",
            "service",
            "com.google.android.gms/.gcm.GcmService",
        )


@pytest.fixture
def android_device(emulator: str) -> Device:
    """The attached Android emulator, as something to ask questions of.

    Named `android_device` and not `device` because `pytest-playwright` already
    ships a fixture called `device` — the descriptor its session-scoped
    `browser_context_args` reads to pick a phone profile. A function-scoped
    fixture of the same name shadows it, and every test that reaches
    `browser_context_args` then dies in setup with `ScopeMismatch` before it
    runs: 19 of them, across the whole browser lane, for a fixture the AC-8
    emulator work had not wired up to anything yet.
    """
    return Device()
