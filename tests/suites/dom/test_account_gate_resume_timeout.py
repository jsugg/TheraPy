"""Bounded timeout, single retry, and clean fallback for stalled account-gate checks.

On mobile (Android PWA / Tailscale), resuming an open tab or cold-launching on a
half-open HTTP/2 socket used to leave `.launch[data-launch="pending"]` glowing
indefinitely because `account-gate.js` had no fetch timeout, no retry, no
cancellation when a resume was superseded, and no pre-dialog timeout on
onboarding steps.
"""

from __future__ import annotations

from typing import cast

import pytest
from playwright.sync_api import Page, Route, expect

from tests.suites.dom.conftest import STATIC
from tests.suites.dom.harness import ORIGIN
from tests.suites.dom.test_holiday_portraits import dom_browser as dom_browser

pytestmark = pytest.mark.dom

_VISIBILITY_AND_REJECTIONS = """
(() => {
  let hidden = false;
  Object.defineProperty(document, "visibilityState", {
    configurable: true,
    get: () => (hidden ? "hidden" : "visible"),
  });
  Object.defineProperty(document, "hidden", {
    configurable: true,
    get: () => hidden,
  });
  window.__setHidden = (value) => {
    hidden = value;
    document.dispatchEvent(new Event("visibilitychange"));
  };
  window.__rejections = [];
  window.addEventListener("unhandledrejection", (event) => {
    window.__rejections.push(String(event.reason));
  });
})();
"""

_UNLOCKED: dict[str, object] = {
    "mode": "required",
    "account_id": "qa",
    "signed_in": True,
    "pin_set": True,
    "passkeys": 0,
    "locked": False,
    "recently_unlocked": True,
    "lock_after_seconds": 300,
}

_LOCKED: dict[str, object] = {
    **_UNLOCKED,
    "locked": True,
}


def _install_shell(page: Page, *, standalone: bool = False) -> None:
    css = (STATIC / "styles.css").read_text(encoding="utf-8").replace(
        "@media (display-mode: standalone), (display-mode: fullscreen), (display-mode: minimal-ui)",
        "@media all",
    )
    html = (
        (STATIC / "index.html")
        .read_text(encoding="utf-8")
        .split('<script src="/ui/toast.js">')[0]
    )
    html += '<script src="/ui/account-gate.js"></script></body></html>'
    page.add_init_script(_VISIBILITY_AND_REJECTIONS)
    if standalone:
        page.add_init_script(
            """
            const actualMatchMedia = window.matchMedia.bind(window);
            window.matchMedia = (query) =>
              query.includes("display-mode: standalone")
                ? { matches: true }
                : actualMatchMedia(query);
            """
        )
    page.route(
        ORIGIN,
        lambda route: route.fulfill(content_type="text/html; charset=utf-8", body=html),
    )
    page.route(
        "**/styles.css",
        lambda route: route.fulfill(content_type="text/css; charset=utf-8", body=css),
    )


def _assert_no_rejections(page: Page) -> None:
    rejections = cast("list[str]", page.evaluate("() => window.__rejections"))
    assert rejections == [], f"unhandled promise rejections: {rejections}"


def _assert_unreachable_layout_contained(page: Page) -> None:
    for width in (320, 360, 390, 414):
        page.set_viewport_size({"width": width, "height": 780})
        report = cast(
            "dict[str, object]",
            page.evaluate(
                """() => {
                  const dialog = document.getElementById("therapy-unreachable");
                  const retry = document.getElementById("therapy-retry");
                  if (!dialog || !retry) return { missing: true };
                  const d = dialog.getBoundingClientRect();
                  const issues = [];
                  const vw = document.documentElement.clientWidth;
                  if (document.documentElement.scrollWidth > vw + 1) {
                    issues.push(["viewport-overflow", document.documentElement.scrollWidth, vw]);
                  }
                  if (dialog.scrollWidth > dialog.clientWidth + 1) {
                    issues.push(["dialog-overflow", dialog.scrollWidth, dialog.clientWidth]);
                  }
                  for (const child of dialog.children) {
                    if (getComputedStyle(child).display === "none") continue;
                    const r = child.getBoundingClientRect();
                    if (r.width <= 0 || r.height <= 0) {
                      issues.push(["zero-size", child.tagName, child.id, r.width, r.height]);
                    }
                    if (r.left < d.left - 1 || r.right > d.right + 1) {
                      issues.push(["horizontal-overflow", child.tagName, child.id, r.left, r.right, d.left, d.right]);
                    }
                    if (r.top < d.top - 1 || r.bottom > d.bottom + 1) {
                      issues.push(["vertical-overflow", child.tagName, child.id, r.top, r.bottom, d.top, d.bottom]);
                    }
                    if (child.scrollWidth > child.clientWidth + 1) {
                      issues.push(["child-scroll-overflow", child.tagName, child.id, child.scrollWidth, child.clientWidth]);
                    }
                  }
                  return {
                    missing: false,
                    issues,
                    retryText: retry.textContent.trim(),
                  };
                }"""
            ),
        )
        assert not report["missing"], (width, report)
        assert report["issues"] == [], (width, report)
        assert report["retryText"] == "Try again", (width, report)


def test_resume_recovers_automatically_when_first_presence_stalls(
    static_page: Page,
) -> None:
    """First stalled returning presence times out, auto-retries, clears glow, uncovers."""
    page = static_page
    page.set_viewport_size({"width": 390, "height": 844})
    _install_shell(page)
    visible_attempts: list[Route] = []

    def presence(route: Route) -> None:
        body = cast("dict[str, object]", route.request.post_data_json)
        if not body.get("visible"):
            route.fulfill(json=_UNLOCKED)
            return
        visible_attempts.append(route)
        if len(visible_attempts) == 1:
            # Stalled half-open mobile socket: never answers.
            return
        route.fulfill(json=_UNLOCKED)

    page.route("**/api/auth/me", lambda route: route.fulfill(json=_UNLOCKED))
    page.route("**/api/auth/presence", presence)
    page.goto(ORIGIN)
    page.wait_for_function("() => window.TherapyAccountGate?.settled === true")
    expect(page.locator("#mic")).to_be_visible()
    expect(page.locator(".launch")).to_be_hidden()

    page.evaluate("() => window.__setHidden(true)")
    expect(page.locator("#mic")).to_be_hidden()
    page.evaluate("() => window.__setHidden(false)")

    # Stalled first attempt triggers the glowing splash after 250 ms.
    expect(page.locator('.launch[data-launch="pending"]')).to_have_count(1, timeout=1500)
    expect(page.locator(".launch-name")).to_be_visible(timeout=1500)

    # Automatic retry recovers without user intervention.
    expect(page.locator("#mic")).to_be_visible(timeout=8000)
    expect(page.locator('.launch[data-launch="pending"]')).to_have_count(0)
    expect(page.locator(".launch")).to_be_hidden()
    expect(page.locator("#therapy-unreachable")).to_have_count(0)
    assert len(visible_attempts) == 2
    _assert_no_rejections(page)


@pytest.mark.parametrize("locked", [False, True], ids=["unlocked", "locked"])
def test_cold_launch_recovers_automatically_when_first_me_stalls(
    static_page: Page, locked: bool
) -> None:
    """Cold launch retries a stalled GET /api/auth/me once and uncovers or shows PIN."""
    page = static_page
    page.set_viewport_size({"width": 390, "height": 844})
    _install_shell(page)
    attempts: list[Route] = []
    answer = _LOCKED if locked else _UNLOCKED

    def me(route: Route) -> None:
        attempts.append(route)
        if len(attempts) == 1:
            return
        route.fulfill(json=answer)

    page.route("**/api/auth/me", me)
    page.goto(ORIGIN)
    expect(page.locator('.launch[data-launch="pending"]')).to_have_count(1)
    expect(page.locator("#mic")).to_be_hidden()

    if locked:
        expect(page.locator("#therapy-lock")).to_be_visible(timeout=9000)
        expect(page.locator("#mic")).to_be_hidden()
    else:
        expect(page.locator("#mic")).to_be_visible(timeout=9000)
        expect(page.locator("#therapy-lock")).to_have_count(0)

    expect(page.locator('.launch[data-launch="pending"]')).to_have_count(0)
    expect(page.locator("#therapy-unreachable")).to_have_count(0)
    assert len(attempts) == 2
    _assert_no_rejections(page)


def test_installed_cold_launch_recovers_when_first_lock_post_stalls(
    static_page: Page,
) -> None:
    """Installed cold launch retries a stalled idempotent POST /api/auth/lock once."""
    page = static_page
    page.set_viewport_size({"width": 390, "height": 844})
    _install_shell(page, standalone=True)
    lock_attempts: list[Route] = []

    def lock(route: Route) -> None:
        lock_attempts.append(route)
        if len(lock_attempts) == 1:
            return
        route.fulfill(json={"locked": True})

    page.route("**/api/auth/me", lambda route: route.fulfill(json=_UNLOCKED))
    page.route("**/api/auth/lock", lock)
    page.goto(ORIGIN)

    expect(page.locator("#therapy-lock")).to_be_visible(timeout=8000)
    expect(page.locator('.launch[data-launch="pending"]')).to_have_count(0)
    expect(page.locator("#therapy-unreachable")).to_have_count(0)
    expect(page.locator("#mic")).to_be_hidden()
    assert len(lock_attempts) == 2
    _assert_no_rejections(page)


@pytest.mark.parametrize("flow", ["resume", "cold_launch"])
def test_stalling_both_attempts_shows_contained_unreachable_and_retry_recovers(
    static_page: Page, flow: str
) -> None:
    """When both attempts stall, glow clears to a contained #therapy-unreachable and retry recovers."""
    page = static_page
    page.set_viewport_size({"width": 390, "height": 844})
    _install_shell(page)
    stall = True
    me_attempts = 0
    presence_attempts = 0

    def me(route: Route) -> None:
        nonlocal me_attempts
        me_attempts += 1
        if flow == "cold_launch" and stall:
            return
        route.fulfill(json=_UNLOCKED)

    def presence(route: Route) -> None:
        nonlocal presence_attempts
        body = cast("dict[str, object]", route.request.post_data_json)
        if not body.get("visible"):
            route.fulfill(json=_UNLOCKED)
            return
        presence_attempts += 1
        if flow == "resume" and stall:
            return
        route.fulfill(json=_UNLOCKED)

    page.route("**/api/auth/me", me)
    page.route("**/api/auth/presence", presence)
    page.goto(ORIGIN)

    if flow == "resume":
        page.wait_for_function("() => window.TherapyAccountGate?.settled === true")
        expect(page.locator("#mic")).to_be_visible()
        page.evaluate("() => window.__setHidden(true)")
        page.evaluate("() => window.__setHidden(false)")
        expect(page.locator('.launch[data-launch="pending"]')).to_have_count(
            1, timeout=1500
        )

    expect(page.locator("#therapy-unreachable")).to_be_visible(timeout=13000)
    expect(page.locator("#therapy-retry")).to_be_visible()
    expect(page.locator('.launch[data-launch="pending"]')).to_have_count(0)
    expect(page.locator("#mic")).to_be_hidden()
    if flow == "resume":
        assert presence_attempts == 2
    else:
        assert me_attempts == 2

    _assert_unreachable_layout_contained(page)

    stall = False
    page.locator("#therapy-retry").click()
    expect(page.locator("#mic")).to_be_visible(timeout=5000)
    expect(page.locator("#therapy-unreachable")).to_have_count(0)
    expect(page.locator('.launch[data-launch="pending"]')).to_have_count(0)
    _assert_no_rejections(page)


def test_hiding_during_stalled_resume_aborts_without_background_unreachable(
    static_page: Page,
) -> None:
    """Hiding while a returning presence stalls aborts it immediately; no unreachable pops in background."""
    page = static_page
    page.set_viewport_size({"width": 390, "height": 844})
    _install_shell(page)
    visible_attempts: list[Route] = []
    failed_presence: list[str] = []
    stall_first = True

    def on_request_failed(request: object) -> None:
        url = getattr(request, "url", "")
        if isinstance(url, str) and "/api/auth/presence" in url:
            failed_presence.append(url)

    page.on("requestfailed", on_request_failed)

    def presence(route: Route) -> None:
        body = cast("dict[str, object]", route.request.post_data_json)
        if not body.get("visible"):
            route.fulfill(json=_UNLOCKED)
            return
        visible_attempts.append(route)
        if stall_first and len(visible_attempts) == 1:
            return
        route.fulfill(json=_UNLOCKED)

    page.route("**/api/auth/me", lambda route: route.fulfill(json=_UNLOCKED))
    page.route("**/api/auth/presence", presence)
    page.goto(ORIGIN)
    page.wait_for_function("() => window.TherapyAccountGate?.settled === true")
    expect(page.locator("#mic")).to_be_visible()

    # First resume stalls past the 250 ms glow threshold.
    page.evaluate("() => window.__setHidden(true)")
    page.evaluate("() => window.__setHidden(false)")
    expect(page.locator('.launch[data-launch="pending"]')).to_have_count(1, timeout=1500)
    assert len(visible_attempts) == 1

    # User switches away again before attempt 1 times out -> must abort in-flight request immediately.
    page.evaluate("() => window.__setHidden(true)")
    for _ in range(50):
        if failed_presence:
            break
        page.wait_for_timeout(20)
    assert len(failed_presence) == 1, "hiding did not abort the stalled returning presence request"
    expect(page.locator('.launch[data-launch="pending"]')).to_have_count(0, timeout=1000)

    # Wait past attempt 1's timeout window: aborted resume must NOT retry or show unreachable.
    page.wait_for_timeout(4200)
    assert len(visible_attempts) == 1
    expect(page.locator("#therapy-unreachable")).to_have_count(0)
    expect(page.locator("#mic")).to_be_hidden()

    # Next resume succeeds cleanly and uncovers.
    stall_first = False
    page.evaluate("() => window.__setHidden(false)")
    expect(page.locator("#mic")).to_be_visible(timeout=4000)
    expect(page.locator("#therapy-unreachable")).to_have_count(0)
    expect(page.locator('.launch[data-launch="pending"]')).to_have_count(0)
    assert len(visible_attempts) == 2
    _assert_no_rejections(page)


def test_http_errors_do_not_retry_on_cold_launch_or_resume(static_page: Page) -> None:
    """HTTP responses (503, 401) pass straight through with zero automatic retry."""
    page = static_page
    _install_shell(page)
    me_calls = 0
    presence_calls = 0
    fail_presence = False

    def me(route: Route) -> None:
        nonlocal me_calls
        me_calls += 1
        if me_calls == 1:
            route.fulfill(status=503, content_type="application/json", body="{}")
            return
        route.fulfill(json=_UNLOCKED)

    def presence(route: Route) -> None:
        nonlocal presence_calls
        body = cast("dict[str, object]", route.request.post_data_json)
        if not body.get("visible"):
            route.fulfill(json=_UNLOCKED)
            return
        presence_calls += 1
        if fail_presence:
            route.fulfill(status=503, content_type="application/json", body="{}")
            return
        route.fulfill(json=_UNLOCKED)

    page.route("**/api/auth/me", me)
    page.route("**/api/auth/presence", presence)
    page.goto(ORIGIN)

    expect(page.locator("#therapy-unreachable")).to_be_visible(timeout=3000)
    assert me_calls == 1

    page.locator("#therapy-retry").click()
    expect(page.locator("#mic")).to_be_visible(timeout=3000)
    assert me_calls == 2

    fail_presence = True
    page.evaluate("() => window.__setHidden(true)")
    page.evaluate("() => window.__setHidden(false)")
    expect(page.locator("#therapy-unreachable")).to_be_visible(timeout=3000)
    assert presence_calls == 1
    _assert_no_rejections(page)


def test_stalled_pre_dialog_onboarding_times_out_to_unreachable_and_recovers(
    static_page: Page,
) -> None:
    """An onboarding step that hangs before opening any dialog times out cleanly."""
    page = static_page
    page.set_viewport_size({"width": 390, "height": 844})
    _install_shell(page)
    page.add_init_script(
        """
        window.__onboardingCalls = 0;
        window.__onboardingAborts = 0;
        window.__stallOnboarding = true;
        document.addEventListener("therapy:account-changed", () => {
          window.TherapyAccountGate.registerOnboardingStep(({ signal }) => {
            window.__onboardingCalls += 1;
            if (!window.__stallOnboarding) return Promise.resolve();
            return new Promise((_resolve, reject) => {
              signal.addEventListener("abort", () => {
                window.__onboardingAborts += 1;
                reject(signal.reason || new DOMException("Aborted", "AbortError"));
              }, { once: true });
            });
          });
        }, { once: true });
        """
    )
    page.route("**/api/auth/me", lambda route: route.fulfill(json=_UNLOCKED))
    page.goto(ORIGIN)

    expect(page.locator('.launch[data-launch="pending"]')).to_have_count(1)
    expect(page.locator("#mic")).to_be_hidden()

    expect(page.locator("#therapy-unreachable")).to_be_visible(timeout=12000)
    expect(page.locator('.launch[data-launch="pending"]')).to_have_count(0)
    assert page.evaluate("() => [window.__onboardingCalls, window.__onboardingAborts]") == [1, 1]

    page.evaluate("() => { window.__stallOnboarding = false; }")
    page.locator("#therapy-retry").click()
    expect(page.locator("#mic")).to_be_visible(timeout=5000)
    expect(page.locator("#therapy-unreachable")).to_have_count(0)
    assert page.evaluate("() => window.__onboardingCalls") == 2
    _assert_no_rejections(page)


def test_open_onboarding_dialog_is_never_aborted_past_pre_dialog_timeout(
    static_page: Page,
) -> None:
    """An interactive dialog[data-therapy-onboarding][open] stays open past the pre-dialog timeout."""
    page = static_page
    page.set_viewport_size({"width": 390, "height": 844})
    _install_shell(page)
    page.add_init_script(
        """
        window.__onboardingAborted = false;
        document.addEventListener("therapy:account-changed", () => {
          window.TherapyAccountGate.registerOnboardingStep(async ({ signal }) => {
            signal.addEventListener("abort", () => { window.__onboardingAborted = true; }, { once: true });
            const dialog = document.createElement("dialog");
            dialog.id = "test-onboarding-pact";
            dialog.dataset.therapyOnboarding = "";
            const heading = document.createElement("h2");
            heading.textContent = "Before we start";
            const accept = document.createElement("button");
            accept.id = "accept-onboarding";
            accept.type = "button";
            accept.textContent = "Continue";
            accept.addEventListener("click", () => dialog.close());
            dialog.append(heading, accept);
            document.body.append(dialog);
            dialog.showModal();
            await new Promise((resolve) => {
              dialog.addEventListener("close", resolve, { once: true });
              signal.addEventListener("abort", resolve, { once: true });
            });
            dialog.remove();
          });
        }, { once: true });
        """
    )
    page.route("**/api/auth/me", lambda route: route.fulfill(json=_UNLOCKED))
    page.goto(ORIGIN)

    dialog = page.locator("#test-onboarding-pact")
    expect(dialog).to_be_visible(timeout=3000)

    # Leave the user reading the onboarding dialog past the 8 s pre-dialog timeout.
    page.wait_for_timeout(9000)
    expect(dialog).to_be_visible()
    assert page.evaluate("() => window.__onboardingAborted") is False
    expect(page.locator("#therapy-unreachable")).to_have_count(0)

    page.locator("#accept-onboarding").click()
    expect(dialog).to_have_count(0)
    expect(page.locator("#mic")).to_be_visible(timeout=3000)
    expect(page.locator('.launch[data-launch="pending"]')).to_have_count(0)
    _assert_no_rejections(page)


def test_resume_recovers_automatically_from_transient_400_and_502_with_monotonic_seq(
    static_page: Page,
) -> None:
    """Transient 400 (truncated body) / 502 on mobile resume auto-retries with backoff and monotonic seq."""
    page = static_page
    page.set_viewport_size({"width": 390, "height": 844})
    _install_shell(page)
    hide_seqs: list[object] = []
    visible_seqs: list[object] = []

    def presence(route: Route) -> None:
        body = cast("dict[str, object]", route.request.post_data_json)
        if not body.get("visible"):
            hide_seqs.append(body.get("seq"))
            route.fulfill(json=_UNLOCKED)
            return
        visible_seqs.append(body.get("seq"))
        if len(visible_seqs) == 1:
            route.fulfill(status=400, json={"detail": "There was an error parsing the body"})
            return
        if len(visible_seqs) == 2:
            route.fulfill(status=502, body="Bad Gateway")
            return
        route.fulfill(json=_UNLOCKED)

    page.route("**/api/auth/me", lambda route: route.fulfill(json=_UNLOCKED))
    page.route("**/api/auth/presence", presence)
    page.goto(ORIGIN)
    page.wait_for_function("() => window.TherapyAccountGate?.settled === true")
    expect(page.locator("#mic")).to_be_visible()

    page.evaluate("() => window.__setHidden(true)")
    page.evaluate("() => window.__setHidden(false)")

    expect(page.locator("#mic")).to_be_visible(timeout=5000)
    expect(page.locator("#therapy-unreachable")).to_have_count(0)
    assert len(visible_seqs) == 3
    assert len(hide_seqs) == 1
    assert isinstance(hide_seqs[0], int)
    assert isinstance(visible_seqs[0], int)
    assert hide_seqs[0] < visible_seqs[0]
    _assert_no_rejections(page)


def test_retry_after_unreachable_syncs_foreground_presence(static_page: Page) -> None:
    """Clicking Try again after unreachable clears stale server away_at by reporting visible presence."""
    page = static_page
    _install_shell(page)
    fail_presence = True
    visible_reports = 0

    def presence(route: Route) -> None:
        nonlocal visible_reports
        body = cast("dict[str, object]", route.request.post_data_json)
        if not body.get("visible"):
            route.fulfill(json=_UNLOCKED)
            return
        visible_reports += 1
        if fail_presence:
            route.fulfill(status=503, content_type="application/json", body="{}")
            return
        route.fulfill(json=_UNLOCKED)

    page.route("**/api/auth/me", lambda route: route.fulfill(json=_UNLOCKED))
    page.route("**/api/auth/presence", presence)
    page.goto(ORIGIN)
    page.wait_for_function("() => window.TherapyAccountGate?.settled === true")

    page.evaluate("() => window.__setHidden(true)")
    page.evaluate("() => window.__setHidden(false)")
    expect(page.locator("#therapy-unreachable")).to_be_visible(timeout=3000)
    before_retry = visible_reports

    fail_presence = False
    page.locator("#therapy-retry").click()
    expect(page.locator("#mic")).to_be_visible(timeout=3000)
    for _ in range(50):
        if visible_reports > before_retry:
            break
        page.wait_for_timeout(20)
    assert visible_reports > before_retry, "Try again did not sync foreground presence"
    _assert_no_rejections(page)
