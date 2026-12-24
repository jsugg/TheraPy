"""Permission, device subscription and server registration are separate steps."""

import base64
from typing import cast

import pytest
from playwright.sync_api import expect

from tests.suites.dom.harness import AppHarness
from tests.suites.dom.test_check_ins import open_check_ins, stub_check_ins

pytestmark = pytest.mark.dom
PUBLIC_KEY = "/api/push/public-key"
SUBSCRIPTIONS = "/api/push/subscriptions"


@pytest.fixture(params=["v61", "v62"])
def device(request: pytest.FixtureRequest, monkeypatch: pytest.MonkeyPatch) -> AppHarness:
    if request.param == "v61":
        monkeypatch.setenv("THERAPY_DOM_CAPTURE_V61", "1")
    else:
        monkeypatch.delenv("THERAPY_DOM_CAPTURE_V61", raising=False)
    app = cast(AppHarness, request.getfixturevalue("app"))
    stub_check_ins(app)
    channels = cast(list[dict[str, object]], app.api["/api/proactivity"]["channels"])
    channels[0]["channel"] = "push"
    app.api[SUBSCRIPTIONS] = {"subscription_id": "registered"}
    return app


def _browser(app: AppHarness, permission: str = "default") -> None:
    app.page.evaluate(
        r"""permission => {
            const state = window.pushTest = {
                permission, answer: "granted", prompts: 0, attempts: 0, subscribed: false,
                leftBy: key => {
                    state.subscribed = true;
                    sub.options.applicationServerKey = Uint8Array.from(key).buffer;
                },
                userGesture: false, failures: [], writes: [],
            };
            window.addEventListener("unhandledrejection", e => state.failures.push(String(e.reason)));
            Object.defineProperty(Notification, "permission", {
                configurable: true, get: () => state.permission,
            });
            Notification.requestPermission = async () => {
                state.prompts++;
                state.userGesture = navigator.userActivation.isActive;
                return state.permission = state.answer;
            };
            const sub = {
                options: {},
                toJSON: () => ({endpoint: "https://example.test/push", keys: {p256dh:"x",auth:"y"}}),
                unsubscribe: async () => { state.subscribed = false; return true; },
            };
            const registration = { active: { state: "activated" }, pushManager: {
                getSubscription: async () => state.subscribed ? sub : null,
                subscribe: async options => {
                    state.attempts++;
                    if (state.reject || !options.userVisibleOnly || options.applicationServerKey.length !== 65)
                        throw new Error("subscription refused");
                    if (state.subscribed) throw new DOMException("another key", "InvalidStateError");
                    state.subscribed = true;
                    sub.options.applicationServerKey = options.applicationServerKey.buffer;
                    return sub;
                },
            }};
            navigator.serviceWorker.getRegistration = async () => registration;
            Object.defineProperty(navigator.serviceWorker, "ready", { value: Promise.resolve(registration) });
            const send = window.fetch;
            window.fetch = (url, opts) => {
                if (opts?.method && opts.method !== "GET" && /api\/(push|proactivity)/.test(url))
                    state.writes.push(url);
                return send(url, opts);
            };
        }""",
        permission,
    )


def test_server_refusal_never_prompts_even_after_allow_and_reopen(device: AppHarness) -> None:
    device.break_endpoint(PUBLIC_KEY, status=403)
    for permission in ("default", "granted"):
        if permission == "granted":
            device.reopen()
        _browser(device, permission)
        open_check_ins(device)
        page = device.page
        page.locator("#push-subscribe").evaluate("button => button.dispatchEvent(new MouseEvent('click'))")
        expected = "Unavailable" if permission == "default" else "No disponibles"
        expect(page.locator("#push-state")).to_have_text(expected, timeout=1800)
        expect(page.locator("#push-subscribe")).to_be_disabled()
        expect(page.locator("#push-recheck")).to_be_visible()
        assert page.evaluate("() => [pushTest.prompts, pushTest.attempts, pushTest.failures, pushTest.writes]") == [
            0, 0, [], [],
        ]
        for locale, phrase in [
            ("en", "unavailable on this server"),
            ("pt", "indisponíveis neste servidor"),
            ("es", "no están disponibles en este servidor"),
        ]:
            page.evaluate("(locale) => I18n.setLocale(locale)", locale)
            expect(page.locator("#push-consequence")).to_contain_text(phrase)
            for width in (320, 360, 414, 1280):
                page.set_viewport_size({"width": width, "height": 840})
                assert page.locator("#push-panel").evaluate(
                    """panel => [...panel.querySelectorAll('span,p,button')].every(el => {
                      const box = el.getBoundingClientRect(), parent = el.parentNode.getBoundingClientRect();
                      return !box.width || (box.left >= parent.left - 1 && box.right <= parent.right + 1
                          && el.scrollWidth <= el.clientWidth + 1);
                    })"""
                )


def test_recheck_preserves_consent_and_subscribes_from_a_fresh_tap(device: AppHarness) -> None:
    _browser(device)
    device.break_endpoint(PUBLIC_KEY)
    open_check_ins(device)
    page = device.page
    expect(page.locator("#push-recheck")).to_be_visible(timeout=1800)
    device.repair_endpoint(PUBLIC_KEY)
    page.locator("#push-recheck").click()
    button = page.locator("#push-subscribe")
    expect(button).to_be_enabled()
    assert page.evaluate("() => pushTest.prompts") == 0
    button.click()
    expect(page.locator("#push-state")).to_have_text("On")
    assert page.evaluate("() => [pushTest.userGesture, pushTest.prompts, pushTest.attempts, pushTest.writes]") == [
        True, 1, 1, [SUBSCRIPTIONS],
    ]
    expect(page.locator("#proactivity-channels [data-cadence='off'].filter-chip")).to_have_attribute(
        "aria-pressed", "true",
    )


@pytest.mark.parametrize("fail_at", ["browser", "server"])
def test_granted_without_registration_can_retry(device: AppHarness, fail_at: str) -> None:
    _browser(device, "granted")
    page = device.page
    if fail_at == "server":
        device.break_endpoint(SUBSCRIPTIONS)
    else:
        page.evaluate("() => pushTest.reject = true")
    open_check_ins(device)
    button = page.locator("#push-subscribe")
    expect(page.locator("#push-consequence")).to_contain_text("finish setup", timeout=1200)
    button.click()
    expect(page.locator("#push-consequence")).to_contain_text("try again", timeout=1800)
    assert page.evaluate("() => [pushTest.prompts, pushTest.subscribed, pushTest.failures]") == [0, False, []]
    page.evaluate("() => renderPushState()")
    expect(page.locator("#push-state")).to_have_text("Off")
    device.repair_endpoint(SUBSCRIPTIONS)
    page.evaluate("() => pushTest.reject = false")
    button.click()
    expect(page.locator("#push-state")).to_have_text("On")
    assert page.evaluate("() => [pushTest.prompts, pushTest.attempts, pushTest.failures]") == [0, 2, []]


def test_denied_prompt_cannot_be_repeated_by_rechecking(device: AppHarness) -> None:
    _browser(device)
    page = device.page
    page.evaluate("() => pushTest.answer = 'denied'")
    open_check_ins(device)
    page.locator("#push-subscribe").click()
    expect(page.locator("#push-state")).to_have_text("Blocked")
    page.locator("#push-recheck").click(timeout=1800)
    assert page.evaluate("() => [pushTest.prompts, pushTest.attempts, pushTest.writes]") == [1, 0, []]


@pytest.mark.parametrize("initial", ["missing", "installing"])
def test_push_repairs_a_missing_or_installing_worker_before_the_tap(device: AppHarness, initial: str) -> None:
    _browser(device, "granted")
    page = device.page
    page.evaluate(
        """async initial => {
            const ready = await navigator.serviceWorker.getRegistration();
            const pending = { active: null, installing: {}, pushManager: ready.pushManager };
            navigator.serviceWorker.getRegistration = async () => initial === "missing" ? undefined : pending;
            window.AppUpdate = { ...AppUpdate, ensureRegistration: async () => {
                if (pushTest.offline) throw new Error("worker unavailable");
                return ready;
            }};
            pushTest.offline = true;
        }""",
        initial,
    )
    open_check_ins(device)
    expect(page.locator("#push-subscribe")).to_be_hidden(timeout=1500)
    expect(page.locator("#push-recheck")).to_be_visible()
    expect(page.locator("#push-consequence")).to_contain_text("Check again")
    page.evaluate("() => pushTest.offline = false")
    if initial == "missing":
        page.locator("#push-recheck").click()
    else:
        page.evaluate("() => navigator.serviceWorker.dispatchEvent(new Event('controllerchange'))")
    expect(page.locator("#push-subscribe")).to_be_enabled()
    assert page.evaluate("() => [pushTest.prompts, pushTest.attempts, pushTest.writes]") == [0, 0, []]
    page.locator("#push-subscribe").click()
    expect(page.locator("#push-state")).to_have_text("On")
    assert page.evaluate("() => [pushTest.prompts, pushTest.attempts, pushTest.writes]") == [0, 1, [SUBSCRIPTIONS]]


def test_worker_setup_leaves_schedule_usable_and_permission_on_the_tap(device: AppHarness) -> None:
    _browser(device)
    page = device.page
    page.evaluate(
        """async () => {
            const ready = await navigator.serviceWorker.getRegistration();
            navigator.serviceWorker.getRegistration = async () => undefined;
            window.AppUpdate = { ...AppUpdate, ensureRegistration: () => new Promise(resolve => {
                pushTest.activate = () => resolve(ready);
            }) };
        }"""
    )
    open_check_ins(device)
    expect(page.locator("#push-state")).to_have_text("Preparing")
    expect(page.locator("#proactivity-channels [data-cadence='off'].filter-chip")).to_be_enabled()
    page.evaluate("() => pushTest.activate()")
    expect(page.locator("#push-subscribe")).to_be_enabled()
    assert page.evaluate("() => [pushTest.prompts, pushTest.attempts, pushTest.writes]") == [0, 0, []]
    page.locator("#push-subscribe").click()
    expect(page.locator("#push-state")).to_have_text("On")
    assert page.evaluate("() => [pushTest.userGesture, pushTest.prompts, pushTest.attempts]") == [True, 1, 1]


def _server_key(app: AppHarness) -> list[int]:
    text = str(app.api[PUBLIC_KEY]["public_key"])
    return list(base64.urlsafe_b64decode(text + "=" * (-len(text) % 4)))


def test_a_device_the_server_lost_is_registered_again_before_it_reads_on(device: AppHarness) -> None:
    _browser(device, "granted")
    page = device.page
    page.evaluate("key => pushTest.leftBy(key)", _server_key(device))
    device.break_endpoint(SUBSCRIPTIONS)
    open_check_ins(device)
    expect(page.locator("#push-recheck")).to_be_visible(timeout=1800)
    expect(page.locator("#push-state")).to_have_text("Unavailable")

    device.repair_endpoint(SUBSCRIPTIONS)
    page.locator("#push-recheck").click()
    expect(page.locator("#push-state")).to_have_text("On")
    assert page.evaluate("() => [pushTest.prompts, pushTest.attempts, pushTest.writes]") == [
        0, 0, [SUBSCRIPTIONS, SUBSCRIPTIONS],
    ]


def test_a_subscription_of_another_account_is_not_on_and_one_tap_replaces_it(device: AppHarness) -> None:
    _browser(device, "granted")
    page = device.page
    page.evaluate("key => pushTest.leftBy(key)", [4] + [7] * 64)
    open_check_ins(device)
    expect(page.locator("#push-consequence")).to_contain_text("finish setup", timeout=1800)
    expect(page.locator("#push-state")).to_have_text("Off")
    assert page.evaluate("() => pushTest.writes") == []

    page.locator("#push-subscribe").click()
    expect(page.locator("#push-state")).to_have_text("On")
    assert page.evaluate("() => [pushTest.prompts, pushTest.attempts, pushTest.writes, pushTest.failures]") == [
        0, 1, [SUBSCRIPTIONS], [],
    ]
