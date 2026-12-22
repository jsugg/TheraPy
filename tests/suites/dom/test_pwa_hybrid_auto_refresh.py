import re
from dataclasses import dataclass, field
from os import getenv
from pathlib import Path
from typing import cast

import pytest
from playwright.sync_api import Page, Route, expect

from tests.suites.dom.harness import ORIGIN, AppHarness, wait_for_client
from tests.suites.dom.test_check_ins import open_check_ins, stub_check_ins

STATIC = Path(__file__).resolve().parents[3] / "src/therapy/server/static"
VERSION = re.search(r'const CACHE = "([^"]+)"', (STATIC / "sw.js").read_text())
assert VERSION is not None
CURRENT = VERSION[1]
NEXT = "therapy-shell-test-next"
LEGACY = bool(getenv("THERAPY_DOM_CAPTURE_V61"))
UPDATE = '.toast.show[data-notice="app-update"]'
ROW = '.sheet [data-id="update"]'

WORKER = """
({ current, cold, startsHidden }) => {
  const clock = Date.now.bind(Date);
  let elapsed = 0;
  Date.now = () => clock() + elapsed;
  let version = current;
  const controller = {
    postMessage(message, [port]) {
      if (message.type === 'sw_version') {
        probe.currentPage = message.pageVersion;
        port.postMessage({version});
      }
    },
  };
  const sw = Object.assign(new EventTarget(), {
    controller: cold ? null : controller,
    register() {
      // A first install can claim before the registration promise resolves.
      sw.controller = controller;
      return Promise.resolve(probe.registration);
    },
  });
  Object.defineProperty(navigator, 'serviceWorker', {configurable: true, value: sw});
  let hidden = startsHidden;
  Object.defineProperties(document, {
    hidden: {get: () => hidden || Reflect.get(Document.prototype, 'hidden', document)},
    visibilityState: {get: () => document.hidden ? 'hidden' : 'visible'},
  });
  const probe = window.updateFixture = {
    checks: 0,
    registration: Object.assign(new EventTarget(), {update: async () => { probe.checks += 1; }}),
    install(next) {
      probe.currentPage = null;
      const worker = Object.assign(new EventTarget(), {
        state: 'installing',
        postMessage(message, [port]) {
          if (!("firstWaitingPage" in probe)) probe.firstWaitingPage = probe.currentPage;
          if (message.type === 'sw_version') port.postMessage({version: next});
          if (message.type === 'SKIP_WAITING') {
            worker.state = 'activated';
            port.postMessage({accepted: true});
          }
        },
      });
      probe.registration.installing = worker;
      probe.registration.dispatchEvent(new Event('updatefound'));
      worker.state = 'installed';
      probe.registration.installing = null;
      probe.registration.waiting = worker;
      worker.dispatchEvent(new Event('statechange'));
    },
    setVersion(next, announce = true) {
      version = next;
      if (announce) sw.dispatchEvent(new MessageEvent('message', {
        data: {type: 'sw_activated', version}, source: null,
      }));
    },
    changeController(next) {
      version = next;
      sw.dispatchEvent(new Event('controllerchange'));
    },
    hide() {
      hidden = true;
      document.dispatchEvent(new Event('visibilitychange'));
    },
    show(ms = 61000, persisted = false) {
      elapsed += ms;
      hidden = false;
      if (persisted) window.dispatchEvent(new PageTransitionEvent('pageshow', {persisted}));
      else document.dispatchEvent(new Event('visibilitychange'));
    },
  };
  const fetchPage = window.fetch.bind(window);
  window.fetch = (input, init) => {
    if (input === '/api/version') probe.preflight = {cache: init.cache, signal: !!init.signal};
    return fetchPage(input, init);
  };
}
"""


@dataclass
class UpdateApp:
    page: Page
    navigations: list[bool] = field(default_factory=list[bool])
    calls: list[Route] = field(default_factory=list[Route])
    status: int = 200
    server_shell: str = NEXT
    hold: bool = False

    def preflight(self, route: Route) -> None:
        assert route.request.method == "GET"
        self.calls.append(route)
        if not self.hold:
            self.reply(route)

    def reply(self, route: Route) -> None:
        route.fulfill(status=self.status, json={"shell": self.server_shell})

    def wake(
        self, *, version: str = NEXT, announce: bool = False, persisted: bool = False,
        elapsed: int = 61000,
    ) -> None:
        self.page.evaluate(
            """({version, announce, persisted, elapsed}) => {
              updateFixture.hide();
              updateFixture.setVersion(version, announce);
              updateFixture.show(elapsed, persisted);
            }""",
            {"version": version, "announce": announce, "persisted": persisted, "elapsed": elapsed},
        )

    def idle(self) -> None:
        self.page.evaluate("() => new Promise(resolve => setTimeout(resolve, 100))")
        assert self.navigations == []

    def state(self, expression: str) -> None:
        self.page.evaluate("expression => updateFixture.inApp(expression)", expression)


@pytest.fixture
def update_app(app: AppHarness, request: pytest.FixtureRequest) -> UpdateApp:
    page = app.page
    update = UpdateApp(page)
    boot = getattr(request, "param", None)
    cold = boot == "cold"
    starts_hidden = boot == "hidden"
    version = NEXT if boot == "mismatched" else CURRENT
    toast = (STATIC / "ui/toast.js").read_text()
    # Replace only the browser SW boundary, after the shared fixture's init script.
    worker = (
        f"({WORKER})({{current: {version!r}, cold: {str(cold).lower()}, "
        f"startsHidden: {str(starts_hidden).lower()}}});"
    )
    page.route(
        "**/ui/toast.js",
        lambda route: route.fulfill(content_type="text/javascript", body=worker + toast),
    )

    script = "app.js" if LEGACY else "capture-v62/app.js"
    source = (STATIC / script).read_text()
    page.route(
        ORIGIN + script,
        lambda route: route.fulfill(
            content_type="text/javascript",
            body=source + "\nupdateFixture.inApp = expression => eval(expression);",
        ),
    )
    page.route("**/api/version", update.preflight)
    webkit = page.context.browser and page.context.browser.browser_type.name == "webkit"
    if webkit:
        page.evaluate("Companion.init()")
        page.wait_for_load_state("networkidle")
    page.reload()
    wait_for_client(page)
    if not LEGACY:
        page.wait_for_function("() => updateFixture.inApp('captureRuntime?.hydrated')")
    if webkit:
        page.evaluate("Companion.init()")
        page.wait_for_load_state("networkidle")
    # Track full document navigations/reloads, not same-document history.pushState entries.
    page.on("domcontentloaded", lambda _page: update.navigations.append(True))
    return update


@pytest.mark.parametrize("update_app", ["cold"], indirect=True)
def test_first_install_claim_does_not_offer_or_reload(update_app: UpdateApp) -> None:
    update_app.wake(announce=True)
    update_app.idle()
    assert update_app.calls == []
    expect(update_app.page.locator(UPDATE)).to_have_count(0)


@pytest.mark.parametrize("update_app", ["mismatched"], indirect=True)
def test_already_active_worker_is_discovered_at_boot_without_reload(update_app: UpdateApp) -> None:
    expect(update_app.page.locator(UPDATE)).to_be_visible(timeout=1500)
    update_app.idle()
    assert update_app.calls == []


def test_controllerchange_offers_an_update_while_visible(update_app: UpdateApp) -> None:
    update_app.page.evaluate("(next) => updateFixture.changeController(next)", NEXT)
    expect(update_app.page.locator(UPDATE)).to_be_visible(timeout=1500)
    update_app.idle()
    assert update_app.calls == []


@pytest.mark.parametrize("update_app", ["hidden"], indirect=True)
def test_a_page_first_loaded_hidden_checks_the_worker_when_opened(update_app: UpdateApp) -> None:
    with update_app.page.expect_navigation(timeout=2500):
        update_app.page.evaluate(
            "(next) => { updateFixture.setVersion(next, false); updateFixture.show(); }",
            NEXT,
        )


def test_a_short_wake_keeps_the_resumable_conversation_on_screen(update_app: UpdateApp) -> None:
    page = update_app.page
    page.evaluate("() => updateFixture.hide()")
    update_app.state("openSessionId = resumableSessionId = 'resumable'")
    page.evaluate("(next) => { updateFixture.setVersion(next, false); updateFixture.show(1000, true); }", NEXT)
    expect(page.locator(UPDATE)).to_be_visible(timeout=1500)
    update_app.idle()
    assert update_app.calls == []
    with page.expect_navigation(timeout=2500):
        update_app.wake(persisted=True)


def test_a_short_wake_refreshes_the_untouched_home(update_app: UpdateApp) -> None:
    with update_app.page.expect_navigation(timeout=2500):
        update_app.page.evaluate(
            "(next) => { updateFixture.hide(); updateFixture.setVersion(next, false); updateFixture.show(1000); }",
            NEXT,
        )


@pytest.mark.parametrize("locked", [False, True])
def test_home_applies_a_worker_that_finishes_installing_after_wake(
    update_app: UpdateApp, locked: bool,
) -> None:
    page = update_app.page
    if locked:
        page.evaluate("document.documentElement.classList.add('therapy-covered')")
    update_app.wake(version=CURRENT)
    update_app.idle()
    if locked:
        page.evaluate("next => updateFixture.install(next)", NEXT)
        page.wait_for_function("AppUpdate.isAvailable()")
        update_app.idle()
        assert update_app.calls == []
    with page.expect_navigation(timeout=2500):
        if locked:
            page.evaluate("""() => {
              document.documentElement.classList.remove('therapy-covered');
              document.dispatchEvent(new Event('therapy:uncovered'));
            }""")
        else:
            page.evaluate("next => updateFixture.install(next)", NEXT)
    assert len(update_app.calls) == 1


def test_delayed_install_does_not_interrupt_a_turn_started_after_wake(update_app: UpdateApp) -> None:
    update_app.wake(version=CURRENT)
    update_app.idle()
    update_app.state("Turn.capture()")
    update_app.page.evaluate("next => updateFixture.install(next)", NEXT)
    expect(update_app.page.locator(UPDATE)).to_be_visible()
    assert update_app.page.evaluate("updateFixture.firstWaitingPage") == CURRENT
    update_app.idle()
    assert update_app.calls == []


def test_worker_checks_wait_for_connect_and_are_rate_limited(update_app: UpdateApp) -> None:
    page = update_app.page
    update_app.state("connectionAttempt = {promise: new Promise(resolve => { window.finishConnect = resolve; })}")
    update_app.wake(version=CURRENT, persisted=True)
    update_app.idle()
    assert page.evaluate("updateFixture.checks") == 0
    update_app.state("connectionAttempt = null; finishConnect()")
    page.wait_for_function("updateFixture.checks === 1", timeout=1500)
    update_app.wake(version=CURRENT)
    update_app.idle()
    assert page.evaluate("updateFixture.checks") == 1
    page.evaluate("() => { updateFixture.hide(); updateFixture.show(300001); }")
    page.wait_for_function("updateFixture.checks === 2", timeout=1500)


@pytest.mark.parametrize("mode", ["offline", "save-data"])
def test_worker_check_respects_network_preferences(update_app: UpdateApp, mode: str) -> None:
    update_app.page.evaluate(
        """mode => {
          if (mode === 'offline') Object.defineProperty(navigator, 'onLine', {value: false});
          else Object.defineProperty(navigator, 'connection', {value: {saveData: true}});
        }""",
        mode,
    )
    update_app.wake(version=CURRENT)
    update_app.idle()
    assert update_app.page.evaluate("updateFixture.checks") == 0


def test_refresh_waits_for_the_account_presence_check(update_app: UpdateApp) -> None:
    page = update_app.page
    signed_in = {"mode": "required", "signed_in": True, "locked": False, "pin_set": True}
    page.route("**/api/auth/me", lambda route: route.fulfill(json=signed_in))
    presence: list[Route] = []

    def hold_presence(route: Route) -> None:
        body = route.request.post_data_json
        assert isinstance(body, dict)
        if cast(dict[str, object], body).get("visible"):
            presence.append(route)
        else:
            route.fulfill(json=signed_in)

    page.route("**/api/auth/presence", hold_presence)
    page.add_script_tag(url="/ui/account-gate.js")
    page.wait_for_function("TherapyAccountGate.settled", timeout=1500)
    update_app.wake()
    update_app.idle()
    expect(page.locator("html")).to_have_class(re.compile("therapy-covered"))
    assert update_app.calls == []
    assert len(presence) == 1
    with page.expect_navigation(timeout=2500):
        presence[0].fulfill(json=signed_in)


@pytest.mark.parametrize("width", [390, 1280])
def test_frozen_wake_applies_a_new_worker_after_a_completed_turn(
    update_app: UpdateApp, width: int
) -> None:
    page = update_app.page
    page.set_viewport_size({"width": width, "height": 844})
    if width == 1280:
        expect(page.locator("html")).to_have_class(re.compile("sessions-docked"))
        assert page.evaluate("Sessions.isOpen()")
    page.evaluate("() => updateFixture.hide()")
    page.wait_for_function("updateFixture.inApp('hiddenPageDisconnect === null')", timeout=1500)
    page.evaluate("() => { Turn.send(); Turn.complete(); }")
    assert page.evaluate("Turn.state") == "complete"
    with page.expect_navigation(timeout=2500):
        page.evaluate(
            """({next, persisted}) => {
              updateFixture.setVersion(next, false);
              updateFixture.show(61000, persisted);
            }""",
            {"next": NEXT, "persisted": width == 1280},
        )
    assert len(update_app.navigations) == len(update_app.calls) == 1
    expect(page.locator(UPDATE)).to_have_count(0)


def test_visible_discovery_and_ending_a_conversation_keep_the_page_open(
    update_app: UpdateApp,
) -> None:
    page = update_app.page
    page.evaluate("(next) => updateFixture.setVersion(next)", NEXT)
    expect(page.locator(UPDATE)).to_contain_text("Update ready", timeout=1500)
    update_app.state("void endConversation()")
    update_app.idle()
    assert update_app.calls == []
    page.evaluate("() => Toast.dismiss()")
    page.evaluate("(next) => updateFixture.setVersion(next)", NEXT)
    update_app.idle()
    expect(page.locator(UPDATE)).to_have_count(0)
    page.locator("#more").click()
    expect(page.locator(ROW)).to_be_visible()
    page.keyboard.press("Escape")
    with page.expect_navigation(timeout=2500):
        update_app.wake()


@pytest.mark.parametrize(
    "blocker",
    [
        pytest.param("peerConnectionId = 'live'", id="call"),
        pytest.param("connectionAttempt = {}", id="connecting"),
        pytest.param("disconnectAttempt = {}", id="disconnecting"),
        pytest.param("hiddenPageDisconnect = new Promise(() => {})", id="hide-disconnect"),
        pytest.param("pushToTalk = false", id="hands-free"),
        pytest.param("voiceInputRequested = true", id="voice-request"),
        pytest.param("Turn.capture()", id="active-turn"),
        pytest.param("audioTurnOutbox.set('saved', {turnId: 'saved', messages: []})", id="voice-outbox"),
        pytest.param("pendingDurableAudioTurns.set('saved', {})", id="durable-turn"),
        pytest.param("unsentAudioTurnDrafts.set('draft', {record: {}})", id="unsent-audio"),
        pytest.param("Object.defineProperty(botAudio, 'paused', {value: false})", id="playing"),
        pytest.param("$('text').value = 'Draft text'", id="draft"),
        pytest.param("queuedMessages.push('queued')", id="queued-text"),
        pytest.param("pendingTypedEchoes.push({})", id="unacked-text"),
        pytest.param("$('composer').classList.add('typing')", id="typing"),
        pytest.param("$('session-search').value = 'search'", id="session-search"),
        pytest.param("document.body.insertAdjacentHTML('beforeend', '<div class=session-card data-renaming></div>')", id="renaming"),
        pytest.param("document.body.appendChild(document.createElement('input')).focus()", id="active-input"),
        pytest.param("Sheet.open({title: 'Busy', cancelLabel: 'Cancel', options: [{id: 'x', label: 'X'}]})", id="sheet"),
        pytest.param("document.body.appendChild(document.createElement('dialog')).showModal()", id="dialog"),
        pytest.param("document.documentElement.classList.add('focus-active')", id="focus"),
        pytest.param("document.documentElement.classList.add('sessions-open')", id="sessions"),
        pytest.param("document.documentElement.classList.add('memory-open')", id="memory"),
        pytest.param("settingsSavesInFlight = 1", id="saving"),
        pytest.param("workspaceLoadsInFlight = 1", id="workspace-loading"),
        pytest.param("landingsAwaitingView.set('answer', {})", id="unseen-answer"),
        pytest.param("openSessionId = 'older'", id="reading-older"),
        pytest.param("freshConversationWanted = true", id="new-conversation"),
        pytest.param("document.documentElement.classList.add('therapy-covered')", id="covered"),
        pytest.param("window.TherapyAccountGate = {settled: false}", id="auth-check"),
        pytest.param("document.body.insertAdjacentHTML('beforeend', '<div data-therapy-gate></div>')", id="gate"),
        *(
            [pytest.param("captureActive = true", id="legacy-capture")]
            if LEGACY else [
                pytest.param("conversationInterruptedByHide = true", id="interrupted"),
                pytest.param("conversationWaitsForUnlock = true", id="waiting-unlock"),
                pytest.param("nativeGesture = {}", id="native-capture"),
                pytest.param("nativeRows.set('row', {})", id="native-rows"),
                pytest.param("waitingAudioTurnBubbles.set('bubble', {})", id="waiting-bubble"),
                pytest.param("Object.defineProperty(captureRuntime, 'hydrated', {value: false})", id="hydrating"),
                pytest.param("captureRecoveryStore = {items: () => [{}]}", id="recovered-draft"),
                pytest.param("Object.defineProperty(captureRecoveryStore, 'discardPending', {value: true})", id="discarding"),
                pytest.param("voiceOutbox = {hasPending: () => true}", id="sending-voice"),
                pytest.param("pendingSettingsFlushes.add(() => {})", id="scheduled-save"),
            ]
        ),
    ],
)
def test_busy_foreground_offers_update_without_preflighting(
    update_app: UpdateApp, blocker: str
) -> None:
    page = update_app.page
    page.evaluate("() => updateFixture.hide()")
    update_app.state(f"void ({blocker})")
    page.evaluate("(next) => { updateFixture.setVersion(next, false); updateFixture.show(61000, true); }", NEXT)
    update_app.idle()
    assert update_app.calls == []
    # Reveal the More controls while leaving capture, draft and outbox state alone.
    page.evaluate(
        """() => {
          if (Sheet.isOpen()) Sheet.close();
          document.querySelectorAll('dialog[open]').forEach(dialog => dialog.close());
          document.querySelectorAll('[data-therapy-gate]').forEach(gate => gate.remove());
          document.documentElement.classList.remove('focus-active', 'sessions-open', 'memory-open', 'therapy-covered');
          if (window.TherapyAccountGate) window.TherapyAccountGate.settled = true;
          document.dispatchEvent(new Event('therapy:uncovered'));
        }"""
    )
    expect(page.locator(UPDATE)).to_contain_text("Update ready", timeout=1500)
    page.locator("#more").click()
    expect(page.locator(ROW)).to_be_visible(timeout=1500)


def test_draft_starting_during_preflight_prevents_reload(update_app: UpdateApp) -> None:
    page = update_app.page
    update_app.hold = True
    with page.expect_request("**/api/version", timeout=2000):
        update_app.wake()
    assert page.evaluate("updateFixture.preflight") == {"cache": "no-store", "signal": True}
    page.locator("#text-toggle").click()
    page.locator("#text").fill("Writing while the version check runs")
    update_app.reply(update_app.calls[0])
    expect(page.locator(UPDATE)).to_be_visible()
    update_app.idle()
    expect(page.locator("#text")).to_have_value("Writing while the version check runs")


def test_manual_refresh_during_a_draft_reports_why_it_cannot_reload(update_app: UpdateApp) -> None:
    page = update_app.page
    page.evaluate("(next) => updateFixture.setVersion(next)", NEXT)
    page.locator("#text-toggle").click()
    page.locator("#text").fill("Keep this draft")
    page.locator(".toast .undo").click()
    expect(page.locator('.toast.show[data-notice="app-update-busy"]')).to_have_text(
        "Finish your current message or call before refreshing."
    )
    expect(page.locator("#text")).to_have_value("Keep this draft")
    update_app.idle()
    assert update_app.calls == []


def test_manual_refresh_allowed_while_browsing_memories_without_edits(update_app: UpdateApp) -> None:
    page = update_app.page
    page.evaluate(
        """(next) => {
          document.documentElement.classList.add("memory-open");
          updateFixture.setVersion(next);
        }""",
        NEXT,
    )
    expect(page.locator(UPDATE)).to_be_visible(timeout=1500)
    with page.expect_navigation(timeout=4000):
        page.locator(".toast .undo").click()
    assert len(update_app.calls) == 1
    assert len(update_app.navigations) == 1


@pytest.mark.parametrize("callback", ["onUndo", "onExpire"])
def test_update_yields_to_deferred_undo_and_its_async_action(
    update_app: UpdateApp, callback: str
) -> None:
    page = update_app.page
    page.evaluate("(next) => updateFixture.setVersion(next)", NEXT)
    expect(page.locator(UPDATE)).to_be_visible(timeout=1500)
    page.evaluate(
        """(callback) => Toast.show({
          message: 'Conversation deleted', undoLabel: 'Undo',
          duration: callback === 'onExpire' ? 400 : 60000,
          onExpire: () => {}, onUndo: () => {},
          [callback]: () => new Promise(resolve => { window.finishUndo = resolve; }),
        })""",
        callback,
    )
    expect(page.locator(".toast.show")).to_contain_text("Conversation deleted")
    page.evaluate("(next) => updateFixture.setVersion(next)", NEXT)
    if callback == "onUndo":
        update_app.wake()
        update_app.idle()
        assert update_app.calls == []
        expect(page.locator(".toast.show")).to_contain_text("Conversation deleted")
        page.locator(".toast .undo").click()
    page.wait_for_function("typeof finishUndo === 'function'")
    expect(page.locator(UPDATE)).to_be_visible()
    update_app.wake()
    update_app.idle()
    assert update_app.calls == []
    page.evaluate("() => finishUndo()")
    with page.expect_navigation(timeout=2500):
        update_app.wake()


def test_same_build_cannot_reload_twice(update_app: UpdateApp) -> None:
    with update_app.page.expect_navigation(timeout=2500):
        update_app.wake()
    wait_for_client(update_app.page)
    update_app.navigations.clear()
    update_app.wake(elapsed=122000)
    expect(update_app.page.locator(UPDATE)).to_be_visible()
    update_app.idle()
    assert len(update_app.calls) == 1


def test_recent_auto_reload_also_blocks_a_different_version(update_app: UpdateApp) -> None:
    page = update_app.page
    page.evaluate(
        """next => {
          sessionStorage.setItem('therapy.sw.autoReload', JSON.stringify({target: 'another-shell', at: Date.now()}));
          updateFixture.hide();
          updateFixture.setVersion(next, false);
          updateFixture.show(1000);
        }""",
        NEXT,
    )
    expect(page.locator(UPDATE)).to_be_visible(timeout=1500)
    update_app.idle()
    assert update_app.calls == []


def test_a_settings_put_outlives_closing_its_workspace(app: AppHarness, update_app: UpdateApp) -> None:
    page = update_app.page
    stub_check_ins(app)
    open_check_ins(app)
    pending: list[Route] = []
    page.route("**/api/proactivity/check_in", lambda route: pending.append(route))
    with page.expect_request("**/api/proactivity/check_in", timeout=1500) as save:
        update_app.state(
            """const form = document.querySelector('.channel-settings');
            if (form.querySelector('button[type=submit]')) form.requestSubmit();
            else form.querySelector('input[type=time]').dispatchEvent(new Event('change'));"""
        )
    assert save.value.method == "PUT"
    update_app.state("setWorkspaceVisible(false)")
    update_app.wake()
    expect(page.locator(UPDATE)).to_be_visible(timeout=1500)
    update_app.idle()
    assert update_app.calls == []
    assert len(pending) == 1
    pending[0].fulfill(json={})
    page.wait_for_function("updateFixture.inApp('settingsSavesInFlight === 0')", timeout=2000)
    with page.expect_navigation(timeout=2500):
        update_app.wake()


@pytest.mark.parametrize("storage_method", ["getItem", "setItem"])
def test_storage_failure_blocks_auto_but_allows_manual_refresh(
    update_app: UpdateApp, storage_method: str
) -> None:
    page = update_app.page
    page.evaluate(
        "(method) => { Storage.prototype[method] = () => { throw new Error('blocked'); }; }",
        storage_method,
    )
    update_app.wake()
    expect(page.locator(UPDATE)).to_be_visible(timeout=1500)
    update_app.idle()
    page.locator("#more").click()
    with page.expect_navigation(timeout=2500):
        page.locator(ROW).click()


@pytest.mark.parametrize("failure", ["offline", "503", "same-shell", "missing-shell"])
def test_unsafe_server_preflight_leaves_page_open_and_manual_refresh_reports_failure(
    update_app: UpdateApp, failure: str
) -> None:
    page = update_app.page
    if failure == "offline":
        page.evaluate("Object.defineProperty(navigator, 'onLine', {value: false})")
    elif failure == "503":
        update_app.status = 503
    else:
        update_app.server_shell = CURRENT if failure == "same-shell" else ""
    update_app.wake()
    expect(page.locator(UPDATE)).to_be_visible(timeout=1500)
    page.locator(".toast .undo").click()
    expect(page.locator('.toast.show[data-notice="request-failed-update"]')).to_have_text(
        "That action did not finish. Try again."
    )
    update_app.idle()
    assert len(update_app.calls) == (0 if failure == "offline" else 2)


def test_rollback_is_applied(update_app: UpdateApp) -> None:
    update_app.server_shell = "therapy-shell-v97"
    with update_app.page.expect_navigation(timeout=2500):
        update_app.wake(version=update_app.server_shell)
    assert len(update_app.navigations) == 1


@pytest.mark.parametrize("width", [320, 360, 390, 414, 1280])
@pytest.mark.parametrize(
    ("locale", "label", "refresh"),
    [
        ("en", "Update ready", "Refresh"),
        ("es", "Actualización lista", "Recargar"),
        ("pt", "Atualização pronta", "Recarregar"),
    ],
)
def test_update_copy_fits_toast_and_menu_at_each_width(
    update_app: UpdateApp, width: int, locale: str, label: str, refresh: str
) -> None:
    page = update_app.page
    page.set_viewport_size({"width": width, "height": 844})
    page.emulate_media(reduced_motion="reduce")
    page.evaluate("I18n.setLocale", locale)
    page.evaluate("(next) => updateFixture.setVersion(next)", NEXT)
    toast = page.locator(UPDATE)
    expect(toast.locator(".msg")).to_have_text(label, timeout=1500)
    expect(toast.locator(".undo")).to_have_text(refresh)
    expect(toast.locator(".undo")).to_have_css("white-space", "nowrap")
    expect(toast.locator(".undo")).to_have_css("flex-shrink", "0")
    for container, children in ((UPDATE, [".msg", ".undo"]), (ROW, [".ot", ".ov"])):
        if container == ROW:
            page.locator("#more").click()
            row = page.locator(ROW)
            expect(row.locator(".ot")).to_have_text(label)
            expect(row.locator(".ov")).to_have_text(refresh)
            assert row.evaluate("(row) => getComputedStyle(row, '::after').display") == "none"
            assert row.evaluate("(row) => row.parentElement.querySelector('button') === row")
        for child in children:
            sizes = page.locator(container).evaluate(
                """(container, child) => {
                  const element = container.querySelector(child);
                  const inner = element.getBoundingClientRect(), outer = container.getBoundingClientRect();
                  return {
                    fits: inner.left > outer.left && inner.right < outer.right
                       && inner.top > outer.top && inner.bottom < outer.bottom,
                    overflow: element.scrollWidth > element.clientWidth
                           || container.scrollWidth > container.clientWidth,
                  };
                }""",
                child,
            )
            assert sizes == {"fits": True, "overflow": False}, (width, locale, child, sizes)


def test_open_dialog_defers_notice_and_manual_refresh_until_close(update_app: UpdateApp) -> None:
    page = update_app.page
    page.evaluate("""(next) => {
      const dialog = document.createElement("dialog");
      dialog.id = "update-blocking-dialog";
      document.body.append(dialog);
      dialog.showModal();
      updateFixture.setVersion(next);
    }""", NEXT)
    expect(page.locator(UPDATE)).to_have_count(0)
    page.evaluate("AppUpdate.applyManualRefresh()")
    assert update_app.calls == []
    page.evaluate("document.getElementById('update-blocking-dialog').close()")
    expect(page.locator(UPDATE)).to_be_visible()


def test_extension_can_defer_refresh_for_its_own_pending_view(update_app: UpdateApp) -> None:
    page = update_app.page
    page.evaluate("""(next) => {
      AppUpdate.registerGuard(() => location.hash === "#extension/pending");
      location.hash = "#extension/pending";
      updateFixture.setVersion(next);
    }""", NEXT)
    expect(page.locator(UPDATE)).to_have_count(0)
    page.evaluate("AppUpdate.applyManualRefresh()")
    assert update_app.calls == []
    page.evaluate("location.hash = ''")
    expect(page.locator(UPDATE)).to_be_visible()


def test_legacy_controller_behind_manifest_hashed_page_does_not_offer_false_update(
    app: AppHarness,
) -> None:
    """A pre-manifest legacy SW serving a manifest-hashed page must not show a broken Refresh prompt."""
    page = app.page
    hashed_shell = "therapy-shell-" + ("a" * 64)
    newer_hashed_shell = "therapy-shell-" + ("b" * 64)
    legacy_controller = "therapy-shell-v106"
    server_shell = [hashed_shell]
    version_calls: list[str] = []

    toast = (STATIC / "ui/toast.js").read_text()
    worker = (
        f"({WORKER})({{current: {legacy_controller!r}, cold: false, startsHidden: false}});"
    )
    page.route(
        "**/ui/toast.js",
        lambda route: route.fulfill(content_type="text/javascript", body=worker + toast),
    )

    def serve_hashed_index(route: Route) -> None:
        html = (STATIC / "index.html").read_text()
        body = re.sub(
            r'(<meta\s+name="therapy-shell-version"\s+content=")[^"]+(")',
            rf"\g<1>{hashed_shell}\g<2>",
            html,
        )
        route.fulfill(status=200, content_type="text/html; charset=utf-8", body=body)

    page.route(ORIGIN, serve_hashed_index)
    page.route(
        "**/api/version",
        lambda route: (
            version_calls.append(route.request.url),
            route.fulfill(status=200, json={"shell": server_shell[0]}),
        ),
    )
    page.reload()
    wait_for_client(page)
    page.wait_for_timeout(300)

    # No false-positive "Update ready" toast, no failed refresh error, and SW update check triggered.
    expect(page.locator(UPDATE)).to_have_count(0)
    expect(page.locator('.toast.show[data-notice="request-failed-update"]')).to_have_count(0)
    assert page.evaluate("() => AppUpdate.isAvailable()") is False
    assert page.evaluate("() => updateFixture.checks") >= 1
    assert version_calls == []

    # When a genuinely newer manifest-hashed worker later activates, update still works normally.
    server_shell[0] = newer_hashed_shell
    page.evaluate("(next) => updateFixture.setVersion(next)", newer_hashed_shell)
    expect(page.locator(UPDATE)).to_be_visible(timeout=1500)
    with page.expect_navigation(timeout=2500):
        page.locator(".toast .undo").click()


def test_manual_refresh_succeeds_with_idle_standby_peer_in_open_conversation(
    update_app: UpdateApp,
) -> None:
    """Manual Refresh must work in an idle open conversation with a standby PTT peer, but still block during hands-free calls."""
    page = update_app.page
    update_app.state("openSessionId = 'open-conv'; peerConnectionId = 'standby-pc'; pushToTalk = true;")
    page.evaluate("(next) => updateFixture.setVersion(next)", NEXT)
    expect(page.locator(UPDATE)).to_be_visible(timeout=1500)

    # Hands-free call active must still block manual refresh.
    update_app.state("pushToTalk = false;")
    page.locator(".toast .undo").click()
    expect(page.locator('.toast.show[data-notice="app-update-busy"]')).to_have_text(
        "Finish your current message or call before refreshing."
    )
    assert update_app.navigations == []

    # Back to idle push-to-talk with standby peer: manual refresh from More menu must reload cleanly.
    update_app.state("pushToTalk = true;")
    page.locator("#more").click()
    with page.expect_navigation(timeout=2500):
        page.locator(ROW).click()
    assert len(update_app.navigations) == 1
