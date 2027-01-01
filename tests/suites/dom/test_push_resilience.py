"""Push subscription auto-heal, opt-out respect, and diagnostic telemetry."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Generator
from pathlib import Path
from typing import cast

import pytest
from playwright.sync_api import Browser, expect, sync_playwright

from tests.suites.dom.harness import ORIGIN, AppHarness, wait_for_client
from tests.suites.dom.test_check_ins import (
    assert_check_in_card_layout,
    assert_past_check_in_status_pills_fit,
    open_check_ins,
    stub_check_ins,
)
from tests.utils import current_chrome

pytestmark = pytest.mark.dom

PUBLIC_KEY = "/api/push/public-key"
SUBSCRIPTIONS = "/api/push/subscriptions"
ENDPOINT = "https://example.test/push"


@pytest.fixture(scope="module", params=["chromium", "webkit"])
def dom_browser(request: pytest.FixtureRequest) -> Generator[Browser]:
    with sync_playwright() as play:
        if request.param == "chromium":
            browser = play.chromium.launch(
                executable_path=current_chrome.launch_options().get("executable_path"),
            )
            current_chrome.confirm(browser)
        else:
            if not Path(play.webkit.executable_path).is_file():
                pytest.skip("Playwright WebKit is not installed")
            browser = play.webkit.launch()
        try:
            yield browser
        finally:
            browser.close()


@pytest.fixture(params=["v61", "v62"])
def device(
    request: pytest.FixtureRequest,
    monkeypatch: pytest.MonkeyPatch,
    dom_browser: Browser,
) -> AppHarness:
    del dom_browser
    if request.param == "v61":
        monkeypatch.setenv("THERAPY_DOM_CAPTURE_V61", "1")
    else:
        monkeypatch.delenv("THERAPY_DOM_CAPTURE_V61", raising=False)
    app = cast(AppHarness, request.getfixturevalue("app"))
    stub_check_ins(app)
    app.api[SUBSCRIPTIONS] = {"subscription_id": "registered"}
    subscription_id = hashlib.sha256(ENDPOINT.encode()).hexdigest()
    app.api[f"{SUBSCRIPTIONS}/{subscription_id}"] = {"deleted": subscription_id}
    return app


def _install_push_stub(
    app: AppHarness,
    *,
    permission: str = "granted",
    subscribed: bool = False,
    foreign_key: list[int] | None = None,
    push_wanted: str | None = None,
    covered: bool = False,
    account_id: str | None = None,
    extra_storage: dict[str, str] | None = None,
    reject_subscribe: bool = False,
) -> None:
    """Install deterministic browser push + account-gate stubs before reload."""
    config_json = json.dumps(
        {
            "permission": permission,
            "subscribed": subscribed,
            "foreignKey": foreign_key,
            "pushWanted": push_wanted,
            "prefKey": f"acct:{account_id}:pushWanted" if account_id else "pushWanted",
            "covered": covered,
            "accountId": account_id,
            "extraStorage": extra_storage or {},
            "rejectSubscribe": reject_subscribe,
            "endpoint": ENDPOINT,
        }
    )
    app.page.add_init_script(
        f"""(() => {{
            const cfg = {config_json};
            try {{
                if (cfg.pushWanted !== null) localStorage.setItem(cfg.prefKey, cfg.pushWanted);
                else localStorage.removeItem(cfg.prefKey);
                for (const [k, v] of Object.entries(cfg.extraStorage || {{}})) {{
                    localStorage.setItem(k, v);
                }}
            }} catch (_) {{}}
            if (cfg.covered) {{
                const applyCover = () => {{
                    if (document.documentElement) {{
                        document.documentElement.classList.add("therapy-covered");
                        return true;
                    }}
                    return false;
                }};
                if (!applyCover()) {{
                    const observer = new MutationObserver(() => {{
                        if (applyCover()) observer.disconnect();
                    }});
                    observer.observe(document, {{ childList: true }});
                }}
            }}
            if (cfg.accountId !== null) {{
                window.TherapyAccountGate = {{
                    settled: true,
                    accountId: cfg.accountId,
                    accountReady: Promise.resolve(cfg.accountId),
                }};
            }}
            const state = window.pushResilience = {{
                permission: cfg.permission,
                subscribed: cfg.subscribed,
                prompts: 0,
                attempts: 0,
                unsubscribes: 0,
                reject: cfg.rejectSubscribe,
                writes: [],
                failures: [],
            }};
            window.addEventListener("unhandledrejection", (e) => state.failures.push(String(e.reason)));
            if (typeof window.Notification === "undefined") {{
                window.Notification = function Notification() {{}};
            }}
            if (!("PushManager" in window)) {{
                window.PushManager = function PushManager() {{}};
            }}
            Object.defineProperty(window.Notification, "permission", {{
                configurable: true,
                get: () => state.permission,
            }});
            window.Notification.requestPermission = async () => {{
                state.prompts += 1;
                return state.permission;
            }};
            const sub = {{
                endpoint: cfg.endpoint,
                options: cfg.foreignKey
                    ? {{ applicationServerKey: Uint8Array.from(cfg.foreignKey).buffer }}
                    : {{}},
                toJSON: () => ({{ endpoint: cfg.endpoint, keys: {{ p256dh: "p256-key", auth: "auth-key" }} }}),
                unsubscribe: async () => {{
                    state.unsubscribes += 1;
                    state.subscribed = false;
                    sub.options = {{}};
                    return true;
                }},
            }};
            const registration = {{
                active: {{ state: "activated" }},
                pushManager: {{
                    getSubscription: async () => (state.subscribed ? sub : null),
                    subscribe: async (options) => {{
                        state.attempts += 1;
                        if (state.reject || !options.userVisibleOnly || options.applicationServerKey.length !== 65) {{
                            throw new Error("subscription refused");
                        }}
                        if (state.subscribed) throw new DOMException("another key", "InvalidStateError");
                        state.subscribed = true;
                        sub.options = {{ applicationServerKey: options.applicationServerKey.buffer }};
                        return sub;
                    }},
                }},
            }};
            if (!("serviceWorker" in navigator) || !navigator.serviceWorker) {{
                const listeners = new Map();
                Object.defineProperty(navigator, "serviceWorker", {{
                    configurable: true,
                    value: {{
                        getRegistration: async () => registration,
                        ready: Promise.resolve(registration),
                        register: async () => registration,
                        addEventListener: (type, fn) => listeners.set(type, fn),
                        removeEventListener: (type) => listeners.delete(type),
                    }},
                }});
            }} else {{
                navigator.serviceWorker.getRegistration = async () => registration;
                Object.defineProperty(navigator.serviceWorker, "ready", {{
                    configurable: true,
                    value: Promise.resolve(registration),
                }});
            }}
            const realFetch = window.fetch.bind(window);
            window.fetch = (url, opts) => {{
                const target = url instanceof Request ? url.url : String(url);
                if (opts?.method && opts.method !== "GET" && /api\\/push/.test(target)) {{
                    state.writes.push(`${{opts.method}} ${{new URL(target, location.href).pathname}}`);
                }}
                return realFetch(url, opts);
            }};
        }})();"""
    )
    app.page.wait_for_load_state("networkidle")
    app.page.reload()
    wait_for_client(app.page)


def _push_lifecycle_outcomes(app: AppHarness) -> list[str]:
    app.page.evaluate("() => window.telemetry.flush()")
    return [
        str(event["outcome"])
        for event in app.telemetry_events
        if event.get("name") == "push_lifecycle"
    ]


def test_previously_enabled_device_auto_heals_on_unlock_and_on_memory_open(
    device: AppHarness,
) -> None:
    """A previously enabled device with granted permission heals silently after unlock."""
    _install_push_stub(
        device,
        permission="granted",
        subscribed=False,
        push_wanted="1",
        covered=True,
    )
    page = device.page
    page.wait_for_timeout(150)
    # While covered/locked, background push sync must not fire.
    assert page.evaluate("() => [pushResilience.prompts, pushResilience.attempts, pushResilience.writes]") == [
        0,
        0,
        [],
    ]

    # Unlock uncovers the app and dispatches therapy:uncovered -> silent auto-heal runs.
    page.evaluate(
        """() => {
            document.documentElement.classList.remove("therapy-covered");
            document.dispatchEvent(new Event("therapy:uncovered"));
        }"""
    )
    page.wait_for_function("() => pushResilience.subscribed === true", timeout=3000)
    expect(page.locator("#push-state")).to_have_text("On")
    assert page.evaluate(
        "() => [pushResilience.prompts, pushResilience.attempts, pushResilience.writes, pushResilience.failures]"
    ) == [0, 1, [f"POST {SUBSCRIPTIONS}"], []]
    assert _push_lifecycle_outcomes(device) == ["auto_healed"]

    # If the browser drops the subscription again later, opening Check-ins heals it too.
    page.evaluate("() => { pushResilience.subscribed = false; }")
    open_check_ins(device)
    expect(page.locator("#push-state")).to_have_text("On", timeout=3000)
    assert page.evaluate("() => [pushResilience.prompts, pushResilience.attempts, pushResilience.failures]") == [
        0,
        2,
        [],
    ]
    assert _push_lifecycle_outcomes(device) == ["auto_healed", "auto_healed"]


def test_previously_enabled_device_auto_heals_foreign_key_mismatch(
    device: AppHarness,
) -> None:
    """A previously enabled device replaces a foreign subscription silently on unlock."""
    _install_push_stub(
        device,
        permission="granted",
        subscribed=True,
        foreign_key=[4] + [9] * 64,
        push_wanted="1",
        covered=True,
    )
    page = device.page
    page.evaluate(
        """() => {
            document.documentElement.classList.remove("therapy-covered");
            document.dispatchEvent(new Event("therapy:uncovered"));
        }"""
    )
    page.wait_for_function("() => pushResilience.attempts === 1 && pushResilience.subscribed === true", timeout=3000)
    expect(page.locator("#push-state")).to_have_text("On")
    assert page.evaluate(
        "() => [pushResilience.prompts, pushResilience.unsubscribes, pushResilience.attempts, pushResilience.failures]"
    ) == [0, 1, 1, []]
    assert _push_lifecycle_outcomes(device) == ["auto_healed"]


def test_auto_heal_failure_degrades_silently_without_toast_and_keeps_panel_usable(
    device: AppHarness,
) -> None:
    """When background auto-heal fails, no error toast pops up and Check-ins stays usable."""
    _install_push_stub(
        device,
        permission="granted",
        subscribed=False,
        push_wanted="1",
        covered=True,
        reject_subscribe=True,
    )
    page = device.page
    page.evaluate(
        """() => {
            document.documentElement.classList.remove("therapy-covered");
            document.dispatchEvent(new Event("therapy:uncovered"));
        }"""
    )
    page.wait_for_function("() => pushResilience.attempts === 1", timeout=3000)
    assert page.locator(".toast").count() == 0
    assert _push_lifecycle_outcomes(device) == ["auto_heal_failed"]

    # Opening Check-ins paints Off with pushPermissionGranted copy and no layout overflow.
    open_check_ins(device)
    expect(page.locator("#push-state")).to_have_text("Off", timeout=3000)
    expect(page.locator("#push-consequence")).to_contain_text("finish setup")
    expect(page.locator("#push-subscribe")).to_be_enabled()
    assert page.locator(".toast").count() == 0
    assert page.evaluate("() => pushResilience.failures") == []
    for width in (320, 360, 414, 1280):
        page.set_viewport_size({"width": width, "height": 840})
        assert page.locator("#push-panel").evaluate(
            """panel => [...panel.querySelectorAll('span,p,button')].every(el => {
                const box = el.getBoundingClientRect(), parent = el.parentNode.getBoundingClientRect();
                return !box.width || (box.left >= parent.left - 1 && box.right <= parent.right + 1
                    && el.scrollWidth <= el.clientWidth + 1);
            })"""
        )


def test_explicit_turn_off_prevents_silent_resubscribe(device: AppHarness) -> None:
    """Once the user clicks Turn off, unlock and Check-ins reopen must never auto-resubscribe."""
    _install_push_stub(
        device,
        permission="granted",
        subscribed=True,
        push_wanted="1",
        covered=False,
    )
    page = device.page
    open_check_ins(device)
    expect(page.locator("#push-state")).to_have_text("On", timeout=3000)
    expect(page.locator("#push-unsubscribe")).to_be_visible()

    page.locator("#push-unsubscribe").click()
    expect(page.locator("#push-state")).to_have_text("Off", timeout=3000)
    expect(page.locator("#push-unsubscribe")).to_be_hidden()

    # Neither unlock nor reopening push settings may silently re-subscribe.
    page.evaluate(
        """() => {
            pushResilience.attempts = 0;
            pushResilience.writes = [];
            document.dispatchEvent(new Event("therapy:uncovered"));
        }"""
    )
    page.evaluate("() => renderPushState()")
    page.wait_for_timeout(150)
    expect(page.locator("#push-state")).to_have_text("Off")
    assert page.evaluate("() => [pushResilience.prompts, pushResilience.attempts, pushResilience.writes]") == [
        0,
        0,
        [],
    ]


def test_never_enabled_device_with_granted_permission_preserves_opt_in(
    device: AppHarness,
) -> None:
    """A fresh device that never enabled push stays Off even when permission is granted."""
    _install_push_stub(
        device,
        permission="granted",
        subscribed=False,
        push_wanted=None,
        covered=True,
    )
    page = device.page
    page.evaluate(
        """() => {
            document.documentElement.classList.remove("therapy-covered");
            document.dispatchEvent(new Event("therapy:uncovered"));
        }"""
    )
    page.wait_for_timeout(150)
    assert page.evaluate("() => [pushResilience.prompts, pushResilience.attempts, pushResilience.writes]") == [
        0,
        0,
        [],
    ]
    assert _push_lifecycle_outcomes(device) == []

    open_check_ins(device)
    expect(page.locator("#push-state")).to_have_text("Off", timeout=3000)
    expect(page.locator("#push-consequence")).to_contain_text("finish setup")
    expect(page.locator("#push-subscribe")).to_be_enabled()
    assert page.evaluate("() => [pushResilience.prompts, pushResilience.attempts, pushResilience.writes]") == [
        0,
        0,
        [],
    ]
    assert _push_lifecycle_outcomes(device) == ["granted_no_sub"]

    # Repeated renderPushState does not spam duplicate granted_no_sub telemetry.
    page.evaluate("() => renderPushState()")
    page.wait_for_timeout(100)
    assert _push_lifecycle_outcomes(device) == ["granted_no_sub"]


def test_never_enabled_device_with_foreign_subscription_emits_foreign_key(
    device: AppHarness,
) -> None:
    """A fresh device seeing another account's subscription stays Off and emits foreign_key."""
    _install_push_stub(
        device,
        permission="granted",
        subscribed=True,
        foreign_key=[4] + [7] * 64,
        push_wanted=None,
        covered=False,
    )
    page = device.page
    open_check_ins(device)
    expect(page.locator("#push-state")).to_have_text("Off", timeout=3000)
    expect(page.locator("#push-consequence")).to_contain_text("finish setup")
    assert page.evaluate("() => [pushResilience.prompts, pushResilience.attempts, pushResilience.writes]") == [
        0,
        0,
        [],
    ]
    assert _push_lifecycle_outcomes(device) == ["foreign_key"]


@pytest.mark.parametrize(
    ("permission", "expected_state", "expected_outcome"),
    [
        ("default", "Off", "permission_default"),
        ("denied", "Blocked", "permission_denied"),
    ],
)
def test_os_permission_reset_never_prompts_and_emits_deduplicated_diagnostic(
    device: AppHarness,
    permission: str,
    expected_state: str,
    expected_outcome: str,
) -> None:
    """When OS/Chrome resets permission on a previously enabled device, report it without prompting."""
    _install_push_stub(
        device,
        permission=permission,
        subscribed=False,
        push_wanted="1",
        covered=True,
    )
    page = device.page
    page.evaluate(
        """() => {
            document.documentElement.classList.remove("therapy-covered");
            document.dispatchEvent(new Event("therapy:uncovered"));
        }"""
    )
    page.wait_for_timeout(150)
    assert page.evaluate("() => [pushResilience.prompts, pushResilience.attempts, pushResilience.writes]") == [
        0,
        0,
        [],
    ]
    assert _push_lifecycle_outcomes(device) == [expected_outcome]

    # Opening Check-ins paints the honest state and does not duplicate the diagnostic event.
    open_check_ins(device)
    expect(page.locator("#push-state")).to_have_text(expected_state, timeout=3000)
    assert page.evaluate("() => [pushResilience.prompts, pushResilience.attempts]") == [0, 0]
    assert _push_lifecycle_outcomes(device) == [expected_outcome]


def test_push_wanted_preference_is_scoped_per_account(device: AppHarness) -> None:
    """Account A enabling push must not auto-subscribe Account B on the same browser."""
    _install_push_stub(
        device,
        permission="granted",
        subscribed=False,
        push_wanted=None,
        covered=True,
        account_id="acct-b",
        extra_storage={"acct:acct-a:pushWanted": "1"},
    )
    page = device.page
    page.evaluate(
        """() => {
            document.documentElement.classList.remove("therapy-covered");
            document.dispatchEvent(new Event("therapy:uncovered"));
        }"""
    )
    page.wait_for_timeout(150)
    assert page.evaluate("() => [pushResilience.prompts, pushResilience.attempts, pushResilience.writes]") == [
        0,
        0,
        [],
    ]
    open_check_ins(device)
    expect(page.locator("#push-state")).to_have_text("Off", timeout=3000)
    assert page.evaluate("() => [pushResilience.prompts, pushResilience.attempts]") == [0, 0]


def test_existing_subscribed_device_backfills_push_wanted_on_unlock_and_heals_later_drop(
    device: AppHarness,
) -> None:
    """An already-subscribed user upgrading to this release gets auto-heal without opening Check-ins."""
    _install_push_stub(
        device,
        permission="granted",
        subscribed=True,
        push_wanted=None,
        covered=True,
    )
    page = device.page
    page.evaluate(
        """() => {
            document.documentElement.classList.remove("therapy-covered");
            document.dispatchEvent(new Event("therapy:uncovered"));
        }"""
    )
    page.wait_for_function("() => localStorage.getItem('pushWanted') === '1'", timeout=3000)
    assert page.evaluate(
        "() => [pushResilience.prompts, pushResilience.attempts, pushResilience.writes, pushResilience.failures]"
    ) == [0, 0, [f"POST {SUBSCRIPTIONS}"], []]

    # When the browser later drops the subscription, a subsequent unlock heals it silently.
    page.evaluate(
        """() => {
            window.telemetry.flush();
            pushResilience.subscribed = false;
            document.dispatchEvent(new Event("therapy:uncovered"));
        }"""
    )
    page.wait_for_function(
        "() => pushResilience.attempts === 1 && pushResilience.subscribed === true"
        " && pushResilience.writes.length >= 2 && window.telemetry.size > 0",
        timeout=3000,
    )
    assert _push_lifecycle_outcomes(device) == ["auto_healed"]


def test_push_test_sends_for_current_device_confirms_on_tap_and_fits_phone_widths(
    device: AppHarness,
) -> None:
    """With push On, the user can send a real test push for this browser, confirm it
    when the notification is tapped, and every control stays inside #push-panel across
    320..1280 px in en, es, and pt.
    """
    sub_id = hashlib.sha256(ENDPOINT.encode()).hexdigest()
    device.api["/api/push/test"] = {"sent": True, "subscription_id": sub_id}
    _install_push_stub(device, permission="granted", subscribed=True, push_wanted="1")
    open_check_ins(device)
    page = device.page

    expect(page.locator("#push-state")).to_have_text("On", timeout=3000)
    test_btn = page.locator("#push-test")
    expect(test_btn).to_be_visible()
    expect(test_btn).to_be_enabled()

    with page.expect_request(
        lambda req: req.method == "POST" and req.url.endswith("/api/push/test")
    ) as req_info:
        test_btn.click()

    assert json.loads(req_info.value.post_data or "{}") == {"subscription_id": sub_id}
    status = page.locator("#push-test-status")
    expect(status).to_be_visible(timeout=2000)
    expect(status).to_contain_text("notification settings")

    # Layout containment check in en/es/pt across narrow phone widths and desktop.
    for locale in ("en", "es", "pt"):
        page.evaluate("(loc) => I18n.setLocale(loc)", locale)
        for width in (320, 360, 414, 1280):
            page.set_viewport_size({"width": width, "height": 840})
            overflow = page.locator("#push-panel").evaluate(
                """panel => {
                    const issues = [];
                    const panelBox = panel.getBoundingClientRect();
                    for (const el of panel.querySelectorAll('span,p,button')) {
                        const box = el.getBoundingClientRect();
                        if (!box.width) continue;
                        const parent = el.parentNode.getBoundingClientRect();
                        if (box.left < parent.left - 1 || box.right > parent.right + 1) {
                            issues.push(`${el.id || el.tagName} outside parent`);
                        }
                        if (box.right > panelBox.right + 1) {
                            issues.push(`${el.id || el.tagName} outside panel`);
                        }
                        if (el.scrollWidth > el.clientWidth + 1) {
                            issues.push(`${el.id || el.tagName} clips text`);
                        }
                    }
                    if (document.documentElement.scrollWidth > window.innerWidth + 1) {
                        issues.push('page horizontal overflow');
                    }
                    return issues;
                }"""
            )
            assert overflow == [], f"locale={locale} width={width}: {overflow}"

    page.evaluate("() => I18n.setLocale('en')")
    # Simulate SW notificationclick posting push_test_confirmed with a MessageChannel port.
    acked = page.evaluate(
        """() => new Promise(resolve => {
            const { port1, port2 } = new MessageChannel();
            port1.onmessage = (e) => resolve(e.data);
            setTimeout(() => resolve(false), 1000);
            navigator.serviceWorker.dispatchEvent(
                new MessageEvent("message", {
                    data: { type: "push_test_confirmed", hash: "#check-ins" },
                    ports: [port2],
                })
            );
        })"""
    )
    assert acked is True
    expect(status).to_contain_text("working on this device", timeout=2000)
    expect(status).to_have_attribute("data-tone", "ok")


@pytest.mark.parametrize("post_delivery_permission", ["default", "granted"])
def test_push_test_detects_os_block_when_delivery_revokes_permission(
    device: AppHarness, post_delivery_permission: str
) -> None:
    """When delivery drops the browser subscription (with permission reset to
    default or still transiently granted), the self-test repaints out of On
    without auto-healing back to On and explains App info settings.
    """
    sub_id = hashlib.sha256(ENDPOINT.encode()).hexdigest()
    device.api["/api/push/test"] = {"sent": True, "subscription_id": sub_id}
    _install_push_stub(device, permission="granted", subscribed=True, push_wanted="1")
    open_check_ins(device)
    page = device.page

    expect(page.locator("#push-state")).to_have_text("On", timeout=3000)
    page.evaluate("() => { pushResilience.writes = []; }")
    page.locator("#push-test").click()
    expect(page.locator("#push-test-status")).to_be_visible(timeout=2000)

    # Simulate OS-level block detected upon delivery: browser unsubscribes and
    # permission either resets to default or transiently stays granted.
    page.evaluate(
        """(perm) => {
            pushResilience.permission = perm;
            pushResilience.subscribed = false;
            navigator.serviceWorker.dispatchEvent(
                new MessageEvent("message", { data: { type: "push_test_received" } })
            );
        }""",
        post_delivery_permission,
    )
    expect(page.locator("#push-state")).to_have_text("Off", timeout=3000)
    expect(page.locator("#push-subscribe")).to_be_enabled()
    expect(page.locator("#push-test")).to_be_hidden()
    expect(page.locator("#push-test-status")).to_be_visible()
    expect(page.locator("#push-test-status")).to_have_attribute("data-tone", "warn")
    expect(page.locator("#push-test-status")).to_contain_text("App info")
    assert page.evaluate("() => [pushResilience.attempts, pushResilience.writes]") == [
        0,
        ["POST /api/push/test"],
    ]


@pytest.mark.parametrize(("status_code", "expected_fragment"), [(410, "expired"), (502, "try again")])
def test_push_test_reports_expired_and_transient_errors_honestly(
    device: AppHarness, status_code: int, expected_fragment: str
) -> None:
    """410 unsubscribes the dead browser subscription without resurrecting it in
    the server DB and transitions cleanly to Off; 502 keeps On and allows retry.
    """
    device.break_endpoint("/api/push/test", status=status_code)
    _install_push_stub(device, permission="granted", subscribed=True, push_wanted="1")
    open_check_ins(device)
    page = device.page

    expect(page.locator("#push-state")).to_have_text("On", timeout=3000)
    page.evaluate("() => { pushResilience.writes = []; }")
    page.locator("#push-test").click()
    status = page.locator("#push-test-status")
    expect(status).to_be_visible(timeout=2000)
    expect(status).to_have_attribute("data-tone", "warn")
    expect(status).to_contain_text(expected_fragment)
    if status_code == 502:
        expect(page.locator("#push-state")).to_have_text("On")
        expect(page.locator("#push-test")).to_be_enabled()
        assert page.evaluate("() => [pushResilience.unsubscribes, pushResilience.writes]") == [
            0,
            ["POST /api/push/test"],
        ]
    else:
        expect(page.locator("#push-state")).to_have_text("Off", timeout=3000)
        expect(page.locator("#push-subscribe")).to_be_enabled()
        assert page.evaluate(
            "() => [pushResilience.unsubscribes, pushResilience.attempts, pushResilience.subscribed, pushResilience.writes]"
        ) == [1, 0, False, ["POST /api/push/test"]]


def test_push_test_confirmation_reveals_check_ins_when_user_left_tab(
    device: AppHarness,
) -> None:
    """If the user leaves Check-ins while waiting for the test notification,
    tapping it opens Check-ins so the Confirmed status is actually visible.
    """
    sub_id = hashlib.sha256(ENDPOINT.encode()).hexdigest()
    device.api["/api/push/test"] = {"sent": True, "subscription_id": sub_id}
    _install_push_stub(device, permission="granted", subscribed=True, push_wanted="1")
    open_check_ins(device)
    page = device.page

    expect(page.locator("#push-state")).to_have_text("On", timeout=3000)
    page.locator("#push-test").click()
    expect(page.locator("#push-test-status")).to_be_visible(timeout=2000)

    # User switches back to Memories tab before tapping the OS notification.
    page.evaluate("() => window.MemorySurface.select('memories', { focus: false })")
    expect(page.locator('[data-memory-panel="outreach"]')).to_be_hidden()

    acked = page.evaluate(
        """() => new Promise(resolve => {
            const { port1, port2 } = new MessageChannel();
            port1.onmessage = (e) => resolve(e.data);
            setTimeout(() => resolve(false), 1000);
            navigator.serviceWorker.dispatchEvent(
                new MessageEvent("message", {
                    data: { type: "push_test_confirmed", hash: "#check-ins" },
                    ports: [port2],
                })
            );
        })"""
    )
    assert acked is True
    expect(page.locator('[data-memory-panel="outreach"]')).to_be_visible(timeout=2000)
    expect(page.locator("#push-test-status")).to_be_visible()
    expect(page.locator("#push-test-status")).to_contain_text("working on this device")
    expect(page.locator("#push-test-status")).to_have_attribute("data-tone", "ok")


def test_dismissed_healthy_push_test_does_not_block_later_unlock_auto_heal(
    device: AppHarness,
) -> None:
    """If the user sees a healthy test notification and dismisses it instead of
    tapping it, pendingTest clears after the post-test check so future unlock
    auto-heal keeps working.
    """
    sub_id = hashlib.sha256(ENDPOINT.encode()).hexdigest()
    device.api["/api/push/test"] = {"sent": True, "subscription_id": sub_id}
    _install_push_stub(device, permission="granted", subscribed=True, push_wanted="1")
    open_check_ins(device)
    page = device.page

    expect(page.locator("#push-state")).to_have_text("On", timeout=3000)
    page.locator("#push-test").click()
    expect(page.locator("#push-test-status")).to_be_visible(timeout=2000)

    # Wait past the 2.5s post-test verification window without tapping the notification.
    page.wait_for_timeout(2700)
    page.evaluate(
        """() => {
            window.telemetry.flush();
            pushResilience.writes = [];
            pushResilience.subscribed = false;
            document.dispatchEvent(new Event("therapy:uncovered"));
        }"""
    )
    page.wait_for_function(
        "() => pushResilience.attempts === 1 && pushResilience.subscribed === true"
        " && pushResilience.writes.includes('POST /api/push/subscriptions')"
        " && window.telemetry.size > 0",
        timeout=3000,
    )
    assert _push_lifecycle_outcomes(device) == ["auto_healed"]


def _waiting(about: str = "", *, message_id: str = "m1", job_id: str = "j1") -> dict[str, object]:
    return {"channel": "check_in", "about": about, "id": message_id, "job_id": job_id, "notified": True}


def _tap(app: AppHarness, kind: str, fragment: str, job: str | None = None) -> str:
    return str(app.page.evaluate(
        """([type, hash, jobId]) => new Promise(resolve => {
            const {port1, port2} = new MessageChannel();
            port1.onmessage = e => resolve(e.data === (hash === "#model" ? hash : true) ? saved : "no ack");
            setTimeout(() => resolve("timeout"), 1000);
            const post = port2.postMessage.bind(port2);
            let saved;
            port2.postMessage = value => { saved = location.hash; post(value); };
            navigator.serviceWorker.dispatchEvent(new MessageEvent("message", {
                data: {type, hash, jobId}, ports: [port2],
            }));
        })""",
        [kind, fragment, job],
    ))


def _unlock(app: AppHarness) -> None:
    app.page.evaluate("""() => {
        document.documentElement.classList.remove("therapy-covered");
        document.dispatchEvent(new Event("therapy:uncovered"));
    }""")


@pytest.mark.parametrize("cold", [True, False])
def test_locked_check_in_survives_until_unlock_and_opens_only_the_rendered_job(
    device: AppHarness, cold: bool,
) -> None:
    page = device.page
    stub_check_ins(device, messages=[_waiting(message_id="other"), _waiting(message_id="target", job_id="a+b")])
    opened = "/api/proactivity/jobs/a%2Bb/opened"
    device.api[opened] = {}
    device.api["/api/proactivity/jobs/a%2Bb/message"] = _waiting(message_id="target", job_id="a+b")
    page.add_init_script("""window.TherapyAccountGate = {settled: false};
        window.routes = [];
        const send = window.fetch;
        window.fetch = (url, options) => {
            if (/^\\/api\\/(graph|research|proactivity|resumable)/.test(url)) {
                routes.push([url, options?.method, document.querySelector('[data-message-id="target"]') != null]);
            }
            return send(url, options);
        };
        document.addEventListener("readystatechange", () => {
            if (document.readyState === "interactive") document.documentElement.classList.add("therapy-covered");
        });""")
    fragment = "#check-ins?job=a%2Bb"
    page.wait_for_load_state("networkidle")
    page.goto(ORIGIN + "?launch=installed" + (fragment if cold else ""))
    wait_for_client(page)
    if not cold:
        assert _tap(device, "open_hash", "#check-ins", "a+b") == fragment
    assert page.evaluate("location.hash") == fragment
    expect(page.locator("#model-workspace")).to_be_hidden()
    _unlock(device)
    assert page.evaluate("routes") == []
    assert page.evaluate("location.hash") == fragment
    with page.expect_request("**/jobs/*/opened", timeout=2000):
        page.evaluate("""() => {
            TherapyAccountGate.accountId = "owner";
            document.dispatchEvent(new Event("therapy:account-changed"));
        }""")
    expect(page.locator('[data-message-id="target"]')).to_be_in_viewport()
    assert page.evaluate("routes.filter(([path]) => path.endsWith('/opened'))") == [[opened, "POST", True]]
    assert page.evaluate("[location.search, location.hash]") == ["?launch=installed", ""]


def test_deferred_test_confirmation_and_model_hashchange_leave_extension_routes_alone(device: AppHarness) -> None:
    page = device.page
    page.evaluate("document.documentElement.classList.add('therapy-covered')")
    assert _tap(device, "push_test_confirmed", "#check-ins") == "#check-ins?test=confirmed"
    status = page.locator("#push-test-status")
    expect(status).to_be_hidden()
    expect(status).to_have_text("")
    _unlock(device)
    expect(status).to_be_visible(timeout=1500)
    expect(status).to_contain_text("working on this device")
    page.evaluate("() => { setWorkspaceVisible(false); location.hash = '#model'; }")
    expect(page.locator('[data-memory-panel="memories"]')).to_be_visible(timeout=1500)
    page.evaluate("() => { setWorkspaceVisible(false); }")
    assert _tap(device, "open_hash", "#care-visit") == "#care-visit"
    expect(page.locator("#model-workspace")).to_be_hidden()
    assert page.evaluate("location.hash") == "#care-visit"


def test_locked_answer_focus_never_restarts_the_current_call(device: AppHarness) -> None:
    page = device.page
    page.evaluate("""() => {
        document.documentElement.classList.add("therapy-covered");
        setOpenSession("live");
        peerConnectionId = "ongoing";
        window.calls = [];
        hangUpTheLivePeer = async () => calls.push("hangup");
        readConversation = async () => calls.push("restart");
        window.Sessions?.close();
        document.getElementById("model-workspace").hidden = false;
    }""")
    assert _tap(device, "open_answer", "#session/live") == "#session/live"
    assert page.evaluate("calls") == []
    _unlock(device)
    expect(page.locator("#model-workspace")).to_be_hidden(timeout=1000)
    assert page.evaluate("calls") == []


def test_waiting_card_and_local_retry_do_not_wait_for_graph_or_other_sections(device: AppHarness) -> None:
    page = device.page
    stub_check_ins(device, messages=[_waiting("Family")])
    device.hang("/api/graph")
    device.hang("/api/proactivity/digests")
    device.break_endpoint("/api/proactivity/jobs", 423)
    page.evaluate("() => { location.hash = '#check-ins'; }")
    card = page.locator(".outreach-message")
    expect(card).to_contain_text("Family", timeout=1500)
    expect(page.locator("#digest-list")).to_contain_text("Loading")
    retry = page.locator("#upcoming-check-in button")
    expect(retry).to_have_text("Try again")
    device.repair_endpoint("/api/proactivity/jobs")
    device.hang("/api/proactivity/in-app")
    retry.click()
    expect(page.locator("#upcoming-check-in")).to_contain_text("Nothing")
    expect(card).to_contain_text("Family")
    assert "/api/proactivity/in-app" not in device.held


def _hold_first_inbox(device: AppHarness) -> None:
    page = device.page
    device.hang("/api/proactivity/in-app")
    with page.expect_request("**/proactivity/in-app*"):
        page.evaluate("() => { location.hash = '#check-ins'; }")
    for _ in range(100):
        if "/api/proactivity/in-app" in device.held:
            break
        page.wait_for_timeout(10)
    assert "/api/proactivity/in-app" in device.held
    device.hung.discard("/api/proactivity/in-app")


def test_account_switch_clears_outreach_and_discards_a_late_response(device: AppHarness) -> None:
    page = device.page
    stub_check_ins(device, messages=[_waiting("New account")])
    _hold_first_inbox(device)
    assert page.evaluate("""() => {
        window.TherapyAccountGate = {accountId: undefined};
        const roots = ["proactivity-channels", "upcoming-check-in", "in-app-outreach", "digest-list",
                       "past-check-ins"].map(id => document.getElementById(id));
        for (const root of roots) root.textContent = "Old account";
        document.dispatchEvent(new Event("therapy:account-changed"));
        return roots.some(root => root.textContent !== "");
    }""") is False
    page.evaluate("""() => {
        TherapyAccountGate.accountId = "new";
        document.dispatchEvent(new Event("therapy:account-changed"));
    }""")
    card = page.locator(".outreach-message")
    expect(card).to_contain_text("New account", timeout=1500)
    device.answer_held("/api/proactivity/in-app", {"messages": [_waiting("Old account")]})
    page.wait_for_function("workspaceLoadsInFlight === 0")
    expect(card).to_contain_text("New account")


def test_unlock_retries_failed_open_workspace_and_ignores_missing_job(device: AppHarness) -> None:
    page = device.page
    stub_check_ins(device, messages=[_waiting("Other job")])
    page.evaluate("""() => {
        const send = window.fetch;
        window.openedJobs = [];
        window.fetch = (url, opts) => {
            if (String(url).endsWith("/opened")) openedJobs.push(url);
            return send(url, opts);
        };
    }""")
    device.break_endpoint("/api/proactivity/in-app", 423)
    page.evaluate("() => { location.hash = '#check-ins?job=absent'; }")
    expect(page.locator("#in-app-outreach button")).to_be_visible(timeout=1500)
    page.wait_for_function("workspaceLoadsInFlight === 0")
    device.repair_endpoint("/api/proactivity/in-app")
    _unlock(device)
    expect(page.locator(".outreach-message")).to_contain_text("Other job", timeout=1500)
    assert page.evaluate("openedJobs") == []


def test_reflections_loading_and_retry_fit_each_section_at_phone_widths(device: AppHarness) -> None:
    page = device.page
    for path in ("", "/in-app", "/jobs", "/digests"):
        device.break_endpoint("/api/proactivity" + path)
    roots = ("#in-app-outreach", "#proactivity-channels", "#upcoming-check-in", "#past-check-ins", "#digest-list")
    for locale, error, label in [
        ("en", "Couldn’t load", "Try again"),
        ("es", "No se pudo cargar", "Reintentar"),
        ("pt", "Não foi possível carregar", "Tentar de novo"),
    ]:
        page.evaluate("lang => { I18n.setLocale(lang); location.hash = '#check-ins'; }", locale)
        expect(page.locator("#in-app-outreach button")).to_have_text(label, timeout=1500)
        page.wait_for_function("workspaceLoadsInFlight === 0")
        for width in (320, 360, 390, 414, 1280):
            page.set_viewport_size({"width": width, "height": 844})
            problems = page.evaluate("""([roots, error, label]) => roots.filter(selector => {
                const box = document.querySelector(selector);
                const button = box.querySelector("button");
                if (box.textContent !== error + " — " + label || !button) return true;
                const outer = box.getBoundingClientRect();
                const inner = button.getBoundingClientRect();
                return outer.left < 0 || outer.right > innerWidth || box.scrollWidth > box.clientWidth + 1
                    || inner.left < outer.left - 1 || inner.right > outer.right + 1
                    || inner.top < outer.top - 1 || inner.bottom > outer.bottom + 1
                    || inner.width < 44 || inner.height < 44 || button.scrollWidth > button.clientWidth + 1;
            })""", [roots, error, label])
            assert problems == [], (locale, width, problems)


@pytest.mark.parametrize("change", ["load", "account"])
def test_superseded_outreach_cannot_paint_even_before_account_notification(
    device: AppHarness, change: str,
) -> None:
    page = device.page
    stub_check_ins(device, messages=[_waiting("Current")])
    _hold_first_inbox(device)
    if change == "load":
        page.evaluate("() => loadWorkspace()")
    else:
        page.evaluate("""() => {
            window.TherapyAccountGate = {accountId: "other"};
            document.querySelector('#in-app-outreach').textContent = "Current";
        }""")
    device.answer_held("/api/proactivity/in-app", {"messages": [_waiting("Stale")]})
    page.wait_for_function("workspaceLoadsInFlight === 0")
    expect(page.locator("#in-app-outreach")).to_contain_text("Current", timeout=500)


def test_locked_resume_does_not_retry_a_423_or_display_a_connection_failure(device: AppHarness) -> None:
    device.break_endpoint("/api/resumable", 423)
    assert device.page.evaluate("""async () => {
        let retries = 0;
        const failed = arrivalPatience.failed;
        arrivalPatience.failed = () => { retries++; return true; };
        await refreshConnectLabel({autoResume: true});
        arrivalPatience.failed = failed;
        return retries;
    }""") == 0
    device.repair_endpoint("/api/resumable")
    device.api["/api/resumable"] = {"session_id": "resumed", "landing": None}
    with device.page.expect_request("**/api/resumable", timeout=1600):
        _unlock(device)
    device.page.wait_for_function("resumableSessionId === 'resumed'", timeout=1600)
    assert device.page.evaluate("arrivalPending") is False


def test_locked_plain_check_in_preserves_sign_in_return_route(device: AppHarness) -> None:
    page = device.page
    assert page.evaluate("""() => {
        document.documentElement.classList.add("therapy-covered");
        history.replaceState(null, "", "/?launch=installed#check-ins");
        dispatchEvent(new HashChangeEvent("hashchange"));
        return location.search + location.hash;
    }""") == "?launch=installed#check-ins"
    expect(page.locator("#model-workspace")).to_be_hidden()
    _unlock(device)
    expect(page.locator('[data-memory-panel="outreach"]')).to_be_visible(timeout=1500)


def test_warm_digest_waits_for_unlock_and_keeps_model_route(device: AppHarness) -> None:
    page = device.page
    path = "/api/proactivity/jobs/digest/opened"
    device.api[path] = {}
    device.api["/api/proactivity/jobs"] = {"jobs": [{"id": "digest", "channel": "digest"}]}
    page.evaluate("""() => {
        document.documentElement.classList.add("therapy-covered");
        window.receipts = [];
        const send = window.fetch;
        window.fetch = (url, opts) => {
            if (String(url).endsWith("/opened")) receipts.push([url, opts.method,
                !document.querySelector('[data-memory-panel="memories"]').hidden]);
            return send(url, opts);
        };
    }""")
    assert _tap(device, "open_hash", "#model", "digest") == "#model"
    assert page.evaluate("receipts") == []
    _unlock(device)
    expect(page.locator('[data-memory-panel="memories"]')).to_be_visible()
    page.wait_for_function("workspaceLoadsInFlight === 0")
    assert page.evaluate("receipts") == [[path, "POST", True]]


def test_graph_retry_keeps_visible_card_and_its_controls(device: AppHarness) -> None:
    page = device.page
    stub_check_ins(device, messages=[_waiting("Family")])
    device.break_endpoint("/api/graph", 503)
    page.evaluate("location.hash = '#check-ins'")
    card = page.locator(".outreach-message")
    expect(card).to_contain_text("Family")
    page.wait_for_function("workspaceLoadsInFlight === 0")
    card.evaluate("node => window.originalCard = node")
    device.hang("/api/proactivity/in-app")
    device.repair_endpoint("/api/graph")
    with page.expect_response("**/api/graph*", timeout=4000):
        device.let_attempts_run(6)
    assert page.evaluate("originalCard.isConnected")
    assert "/api/proactivity/in-app" not in device.held
    expect(card).to_contain_text("Family")


def test_pending_care_route_preserves_unlock_recovery(device: AppHarness) -> None:
    page = device.page
    stub_check_ins(device, messages=[_waiting("Family")])
    device.break_endpoint("/api/proactivity/in-app", 423)
    page.evaluate("location.hash = '#check-ins'")
    expect(page.locator("#in-app-outreach button")).to_be_visible()
    page.wait_for_function("workspaceLoadsInFlight === 0")
    device.repair_endpoint("/api/proactivity/in-app")
    page.evaluate("document.documentElement.classList.add('therapy-covered')")
    assert _tap(device, "open_hash", "#care-alert/42") == "#care-alert/42"
    page.wait_for_function("routePending")
    _unlock(device)
    expect(page.locator(".outreach-message")).to_contain_text("Family", timeout=1800)
    assert page.evaluate("location.hash") == "#care-alert/42"


@pytest.mark.parametrize("model", [True, False])
def test_delayed_receipt_follows_the_visible_tab(device: AppHarness, model: bool) -> None:
    page = device.page
    path = "/api/proactivity/jobs" if model else "/api/proactivity/in-app"
    panel, other = ("memories", "outreach") if model else ("outreach", "memories")
    device.hang(path)
    if not model:
        device.hang("/api/proactivity/jobs/j1/message")
    device.api["/api/proactivity/jobs/j1/opened"] = {}
    page.evaluate("""() => {
        window.opened = [];
        const send = window.fetch;
        window.fetch = (url, options) => {
            if (String(url).endsWith('/opened')) opened.push(url);
            return send(url, options);
        };
    }""")
    with page.expect_request("**" + path + "*"):
        _tap(device, "open_hash", "#model" if model else "#check-ins", "j1")
    page.locator(f'[data-memory-tab="{other}"]').click()
    if not model:
        device.answer_held("/api/proactivity/jobs/j1/message", _waiting("Family"))
    device.answer_held(path, {"jobs": [{"id": "j1", "channel": "digest"}]} if model else {
        "messages": [_waiting("Family")],
    })
    page.wait_for_function("workspaceLoadsInFlight === 0")
    assert page.evaluate("opened") == []
    with page.expect_request("**/jobs/j1/opened", timeout=2000):
        page.locator(f'[data-memory-tab="{panel}"]').click()
    if not model:
        expect(page.locator(".outreach-message")).to_be_in_viewport()
    assert page.evaluate("opened") == ["/api/proactivity/jobs/j1/opened"]


def test_legacy_home_tab_opens_memories_in_a_fresh_document(device: AppHarness) -> None:
    page = device.page
    worker = Path(__file__).parents[3] / "src/therapy/server/static/sw.js"
    assert page.evaluate("location.pathname + location.search") == "/"
    # The deployed page accepts any hash but visits Memories only at startup.
    with page.expect_popup(timeout=3000) as opened:
        page.evaluate("""async source => {
            window.addEventListener("hashchange", e => e.stopImmediatePropagation(), true);
            const client = {
                url: location.href, focus() {},
                postMessage(data, ports) {
                    if (data.type !== "open_hash") return;
                    location.hash = data.hash;
                    ports[0].postMessage(true);
                },
                async navigate(url) { location.assign(url); return client; },
            };
            const clients = {matchAll: async () => [client], openWindow: url => { window.open(url); }};
            const handlers = {};
            new Function("self", source)({location, clients, addEventListener: (k, fn) => handlers[k] = fn});
            await new Promise(resolve => handlers.notificationclick({
                notification: {close() {}, data: {url: "/#model"}}, waitUntil: resolve,
            }));
        }""", worker.read_text())
    destination = opened.value
    expect(destination.locator('[data-memory-panel="memories"]')).to_be_visible(timeout=3000)
    assert destination is not page


@pytest.mark.parametrize(("locale", "actions", "start"), [
    ("en", ["Talk about this", "Not now", "Skip this one", "Not this topic"], "Start talking"),
    ("es", ["Hablar de esto", "Ahora no", "Omitir este", "No este tema"], "Empezar a hablar"),
    ("pt", ["Falar sobre isso", "Agora não", "Pular este", "Não este tema"], "Começar a falar"),
])
def test_check_in_card_choices_fit_and_read_in_order(
    device: AppHarness, locale: str, actions: list[str], start: str,
) -> None:
    assert_check_in_card_layout(device, locale, actions, start)


def test_past_check_in_waited_status_pill_fits_both_browsers_and_shells(
    device: AppHarness,
) -> None:
    assert_past_check_in_status_pills_fit(device)
