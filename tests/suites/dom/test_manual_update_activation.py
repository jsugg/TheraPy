from pathlib import Path

import pytest
from playwright.sync_api import BrowserContext, expect

from tests.suites.dom.harness import AppHarness, wait_for_client
from tests.suites.dom.test_holiday_portraits import dom_browser as dom_browser
from tests.suites.dom.test_one_unlock_per_launch import (
    Origin,
    _open,  # pyright: ignore[reportPrivateUsage]
    _unlock,  # pyright: ignore[reportPrivateUsage]
    wait_for_installed_update,
)
from tests.suites.dom.test_one_unlock_per_launch import origin as origin
from tests.suites.dom.test_one_unlock_per_launch import phone as phone
from tests.suites.dom.test_pwa_hybrid_auto_refresh import NEXT, ROW, UPDATE, UpdateApp
from tests.suites.dom.test_pwa_hybrid_auto_refresh import update_app as update_app
from therapy.server.shell_manifest import build_shell_manifest

pytestmark = pytest.mark.dom


def waiting_update(app: UpdateApp, scenario: str) -> None:
    app.state("openSessionId = 'reading'")
    app.page.evaluate("""([version, scenario]) => {
      updateFixture.install(version);
      const worker = updateFixture.registration.waiting;
      const original = worker.postMessage;
      worker.postMessage = (message, ports) => {
        if (scenario === 'slow-version' && message.type === 'sw_version') {
          return setTimeout(() => original(message, ports), 650);
        }
        if (message.type !== 'SKIP_WAITING') return original(message, ports);
        if (scenario === 'slow-other-tabs') {
          return setTimeout(() => ports[0].postMessage({accepted: false, reason: 'other_tabs'}), 3400);
        }
        const finish = () => {
          worker.state = scenario === 'replaced' ? 'redundant' : 'activated';
          worker.dispatchEvent(new Event('statechange'));
        };
        if (scenario !== 'lost-reply') ports[0].postMessage({accepted: true});
        if (scenario === 'draft') updateFixture.finish = finish;
        else setTimeout(finish, scenario === 'slow' ? 3400 : 20);
      };
    }""", [NEXT, scenario])
    expect(app.page.locator(UPDATE)).to_be_visible()


def test_slow_waiting_worker_still_offers_refresh(update_app: UpdateApp) -> None:
    waiting_update(update_app, "slow-version")
    page = update_app.page
    expect(page.locator(UPDATE + " .msg")).to_have_text("Update ready")
    expect(page.locator(UPDATE + " .undo")).to_be_visible()
    page.locator("#more").click()
    expect(page.locator(ROW)).to_be_visible()
    update_app.idle()


def test_late_other_tabs_reply_explains_why_refresh_stopped(update_app: UpdateApp) -> None:
    waiting_update(update_app, "slow-other-tabs")
    page = update_app.page
    page.locator(UPDATE + " .undo").click()
    expect(page.locator(".toast.show .msg")).to_have_text(
        "Close other TheraPy tabs to finish updating.", timeout=7500,
    )
    update_app.idle()


@pytest.mark.parametrize("scenario", ["slow", "lost-reply"])
def test_manual_refresh_waits_for_actual_activation(update_app: UpdateApp, scenario: str) -> None:
    waiting_update(update_app, scenario)
    page = update_app.page
    with page.expect_navigation(wait_until="commit", timeout=7500):
        page.locator(".toast .undo").click()
        if scenario == "slow":
            expect(page.locator(".toast.show .msg")).to_have_text("Updating TheraPy…", timeout=2000)
    wait_for_client(page)
    page.wait_for_load_state("networkidle")
    assert len(update_app.calls) == len(update_app.navigations) == 1


def test_replaced_worker_never_reports_a_call_and_a_second_tap_can_refresh(update_app: UpdateApp) -> None:
    waiting_update(update_app, "replaced")
    page = update_app.page
    page.locator(".toast .undo").click()
    expect(page.locator(".toast.show .msg")).to_have_text("The update couldn’t finish. Close and reopen TheraPy to try again.")
    update_app.idle()
    page.evaluate("next => updateFixture.install(next)", NEXT)
    page.locator("#more").click()
    with page.expect_navigation(wait_until="commit", timeout=3000):
        page.locator(ROW).click()
    wait_for_client(page)
    page.wait_for_load_state("networkidle")
    assert len(update_app.calls) == 2


def test_draft_started_during_activation_survives(update_app: UpdateApp) -> None:
    waiting_update(update_app, "draft")
    page = update_app.page
    page.locator(".toast .undo").click()
    page.wait_for_function("!!updateFixture.finish")
    page.locator("#text-toggle").click()
    page.locator("#text").fill("Keep this draft")
    page.evaluate("updateFixture.finish()")
    expect(page.locator(".toast.show .msg")).to_have_text("Finish your current message or call before refreshing.")
    expect(page.locator("#text")).to_have_value("Keep this draft")
    update_app.idle()


@pytest.mark.parametrize("phase", ["answering", "speaking"])
def test_standby_track_allows_refresh_only_after_answer_finishes(
    app: AppHarness, update_app: UpdateApp, phase: str,
) -> None:
    page = update_app.page
    page.evaluate("async () => { await startConversation(); }")
    app.drive("connected")
    app.open_channel()
    page.evaluate("() => window.__rtc.deliverReplyTrack()")
    page.wait_for_function("!document.getElementById('bot-audio').paused", timeout=3000)
    if phase == "answering":
        page.evaluate("Turn.send(); Turn.report('answering')")
    else:
        page.evaluate("Companion.setServerPresence('speaking')")
    page.evaluate("next => updateFixture.setVersion(next)", NEXT)
    page.locator(".toast .undo").click()
    expect(page.locator(".toast.show .msg")).to_have_text("Finish your current message or call before refreshing.")
    assert update_app.calls == []
    if phase == "answering":
        page.evaluate("Turn.complete()")
    else:
        page.evaluate("Companion.setServerPresence('listening')")
    page.locator("#more").click()
    with page.expect_navigation(wait_until="commit", timeout=3000):
        page.locator(ROW).click()
    wait_for_client(page)
    page.wait_for_load_state("networkidle")
    assert len(update_app.calls) == 1


def test_a_lost_registration_reinstalls_once_and_waits_for_activation(update_app: UpdateApp) -> None:
    page = update_app.page
    result = page.evaluate("""async () => {
      const sw = navigator.serviceWorker;
      const candidate = Object.assign(new EventTarget(), {state: "installing"});
      const replacement = Object.assign(new EventTarget(), {installing: candidate});
      let registrations = 0;
      sw.getRegistration = async () => undefined;
      sw.register = async () => { registrations++; return replacement; };
      let settled = false;
      const ready = Promise.all([AppUpdate.ensureRegistration(), AppUpdate.ensureRegistration()])
        .then(results => { settled = true; return results.every(r => r === replacement); });
      await new Promise(resolve => setTimeout(resolve, 20));
      const premature = settled;
      replacement.active = candidate;
      replacement.installing = null;
      candidate.state = 'activated';
      candidate.dispatchEvent(new Event("statechange"));
      return [registrations, premature, await ready];
    }""")
    assert result == [1, False, True]


def test_stale_waiting_worker_catches_up_to_latest_server_shell_in_one_tap(
    update_app: UpdateApp,
) -> None:
    """When two deploys land between opens, one Refresh tap skips the stale worker and activates latest."""
    stale = "therapy-shell-test-intermediate"
    update_app.server_shell = NEXT
    update_app.state("openSessionId = 'reading'")
    page = update_app.page
    page.evaluate(
        """([stale, latest]) => {
          sessionStorage.removeItem('test.sw.activations');
          const record = (who) => {
            const list = JSON.parse(sessionStorage.getItem('test.sw.activations') || '[]');
            list.push(who);
            sessionStorage.setItem('test.sw.activations', JSON.stringify(list));
          };
          updateFixture.install(stale);
          const staleWorker = updateFixture.registration.waiting;
          const origStalePost = staleWorker.postMessage;
          staleWorker.postMessage = (msg, ports) => {
            if (msg.type === 'SKIP_WAITING') record('stale');
            return origStalePost(msg, ports);
          };
          updateFixture.registration.update = async () => {
            updateFixture.checks += 1;
            const latestWorker = Object.assign(new EventTarget(), {
              state: 'installing',
              postMessage(msg, ports) {
                if (msg.type === 'sw_version') ports[0].postMessage({version: latest});
                if (msg.type === 'SKIP_WAITING') {
                  record('latest');
                  latestWorker.state = 'activated';
                  ports[0].postMessage({accepted: true});
                  latestWorker.dispatchEvent(new Event('statechange'));
                }
              },
            });
            updateFixture.registration.installing = latestWorker;
            updateFixture.registration.dispatchEvent(new Event('updatefound'));
            setTimeout(() => {
              latestWorker.state = 'installed';
              updateFixture.registration.installing = null;
              updateFixture.registration.waiting = latestWorker;
              latestWorker.dispatchEvent(new Event('statechange'));
            }, 40);
          };
        }""",
        [stale, NEXT],
    )
    expect(page.locator(UPDATE)).to_be_visible(timeout=1500)
    with page.expect_navigation(wait_until="commit", timeout=5000):
        page.locator(".toast .undo").click()
    wait_for_client(page)
    page.wait_for_load_state("networkidle")
    activations = page.evaluate("() => JSON.parse(sessionStorage.getItem('test.sw.activations') || '[]')")
    assert activations == ["latest"], f"expected only latest worker to activate, got {activations}"
    assert len(update_app.calls) == 1
    assert len(update_app.navigations) == 1


def test_waiting_worker_does_not_block_foreground_update_checks(update_app: UpdateApp) -> None:
    """A stale waiting worker must not silence subsequent foreground registration.update() checks."""
    stale = "therapy-shell-test-intermediate"
    update_app.state("openSessionId = 'reading'")
    page = update_app.page
    page.evaluate("v => updateFixture.install(v)", stale)
    expect(page.locator(UPDATE)).to_be_visible(timeout=1500)
    before = page.evaluate("updateFixture.checks")
    page.evaluate("() => { updateFixture.hide(); updateFixture.show(300001); }")
    page.wait_for_function("b => updateFixture.checks > b", arg=before, timeout=2000)


def test_explicit_browser_reload_promotes_waiting_worker_even_when_lock_holds_update(
    update_app: UpdateApp,
) -> None:
    """An explicit browser reload (not app's own reload) promotes a waiting worker on an idle home."""
    page = update_app.page
    page.evaluate(
        """() => {
          window.TherapyAccountGate = {
            settled: true,
            holdsUpdate: () => true,
            isOwnReload: () => false,
            reload: () => location.reload(),
          };
        }""",
    )
    with page.expect_navigation(wait_until="commit", timeout=4000):
        page.evaluate("next => updateFixture.install(next)", NEXT)
    wait_for_client(page)
    assert len(update_app.calls) == 1
    assert len(update_app.navigations) == 1


@pytest.mark.parametrize("origin", ["v62"], indirect=True)
def test_refresh_after_unlock_follows_install_during_version_check(
    phone: BrowserContext, origin: Origin, tmp_path: Path,
) -> None:
    page = _open(phone, origin, 1280)
    wait_for_client(page)
    _unlock(page)
    origin.current = 1
    page.evaluate("async () => { await (await navigator.serviceWorker.getRegistration()).update(); }")
    wait_for_installed_update(page)
    expect(page.locator(UPDATE)).to_be_visible()
    root = tmp_path / "static"
    styles = root / "styles.css"
    styles.write_text(styles.read_text() + "\n/* A third release. */\n")
    latest = build_shell_manifest(root, accounts_enabled=True)

    def publish_during_check() -> None:
        origin.releases = origin.releases[0], latest

    page.expose_function("publishDuringCheck", publish_during_check)  # pyright: ignore[reportUnknownMemberType]
    page.evaluate("""() => {
      const fetch = window.fetch;
      window.fetch = async (...args) => {
        if (args[0] !== '/api/version') return fetch(...args);
        await window.publishDuringCheck();
        const response = await fetch(...args);
        await new Promise(resolve => { window.returnVersion = resolve; });
        return response;
      };
    }""")
    registration = page.evaluate_handle("navigator.serviceWorker.ready")
    previous = registration.evaluate_handle("r => r.waiting")
    page.locator(UPDATE + " .undo").click()
    page.wait_for_function("() => !!window.returnVersion", timeout=5000)
    registration.evaluate("r => r.update()")
    page.wait_for_function(
        "([r, old]) => r.waiting?.state === 'installed' && r.waiting !== old",
        arg=[registration, previous], timeout=15000,
    )
    page.evaluate("window.returnVersion()")
    expect(page.locator('meta[name="therapy-shell-version"]')).to_have_attribute(
        "content", latest.cache_name, timeout=15000,
    )
    page.wait_for_load_state("domcontentloaded")
    page.wait_for_function("TherapyAccountGate.settled")
    expect(page.locator("#mic")).to_be_visible()
    assert len(origin.documents) == 2
    assert (origin.unlocks, origin.relocks) == (1, 1)


@pytest.mark.parametrize("phase", ["waiting", "activating", "active"])
def test_refresh_follows_a_replacement_worker(update_app: UpdateApp, phase: str) -> None:
    update_app.state("openSessionId = 'reading'")
    page = update_app.page
    page.evaluate("""([phase, latest]) => {
      updateFixture.install('therapy-shell-test-intermediate');
      const {registration} = updateFixture;
      const old = registration.waiting;
      const post = old.postMessage;
      const replace = () => {
        if (phase === 'active') {
          registration.waiting = null;
          updateFixture.changeController(latest);
        } else {
          updateFixture.install(latest);
          const worker = registration.waiting;
          const send = worker.postMessage;
          worker.postMessage = (message, ports) => {
            if (message.type === 'SKIP_WAITING') sessionStorage.setItem('activated', latest);
            send(message, ports);
          };
        }
        old.state = 'redundant';
        old.dispatchEvent(new Event('statechange'));
      };
      if (phase === 'waiting') {
        const fetch = window.fetch;
        window.fetch = async (...args) => {
          const response = await fetch(...args);
          if (args[0] === '/api/version') replace();
          return response;
        };
      } else {
        old.postMessage = (message, ports) => {
          if (message.type === 'SKIP_WAITING') replace();
          else post(message, ports);
        };
      }
    }""", [phase, NEXT])
    with page.expect_navigation(wait_until="commit", timeout=5000):
        page.locator(UPDATE + " .undo").click()
    wait_for_client(page)
    if phase != "active":
        assert page.evaluate("sessionStorage.getItem('activated')") == NEXT
    assert len(update_app.calls) == len(update_app.navigations) == 1
