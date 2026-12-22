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
