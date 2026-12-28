import pytest
from playwright.sync_api import expect

from tests.suites.dom.harness import AppHarness, wait_for_client
from tests.suites.dom.test_holiday_portraits import dom_browser as dom_browser
from tests.suites.dom.test_pwa_hybrid_auto_refresh import NEXT, ROW, UPDATE, UpdateApp
from tests.suites.dom.test_pwa_hybrid_auto_refresh import update_app as update_app

pytestmark = pytest.mark.dom


def waiting_update(app: UpdateApp, scenario: str) -> None:
    app.state("openSessionId = 'reading'")
    app.page.evaluate("""([version, scenario]) => {
      updateFixture.install(version);
      const worker = updateFixture.registration.waiting;
      const original = worker.postMessage;
      worker.postMessage = (message, ports) => {
        if (message.type !== 'SKIP_WAITING') return original(message, ports);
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

