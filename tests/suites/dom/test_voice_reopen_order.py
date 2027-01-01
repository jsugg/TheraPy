"""An earlier upload may still be waiting for its channel when a later draft reopens."""

import pytest
from playwright.sync_api import Browser, BrowserContext, Page, Route

from tests.suites.dom.harness import AppHarness
from tests.suites.dom.test_mobile_settings_and_crisis import dom_browser as dom_browser

pytestmark = [pytest.mark.dom, pytest.mark.fake_clock]


@pytest.fixture(autouse=True)
def observe_webkit_workers(dom_browser: Browser, monkeypatch: pytest.MonkeyPatch) -> None:
    if dom_browser.browser_type.name != "webkit":
        return
    new_page = BrowserContext.new_page

    def observed(context: BrowserContext) -> Page:
        page = new_page(context)
        page.add_init_script("""{
          const ready = window.readyCaptureWorkers = new WeakSet();
          window.Worker = class extends Worker {
            constructor(...args) {
              super(...args);
              this.addEventListener("message", ({data}) => {
                if (data?.type === "effect" && data.effect?.type === "ready") ready.add(this);
              });
            }
          };
        }""")
        return page

    monkeypatch.setattr(BrowserContext, "new_page", observed)


def _wait_for_capture(app: AppHarness) -> None:
    # Storage readiness does not cover module loads interrupted by navigation or the 26s jump.
    browser = app.page.context.browser
    if browser and browser.browser_type.name == "webkit":
        app.page.wait_for_function(
            """() => [captureGraph, captureStandbyGraph].every(graph =>
                graph?.ledger?.renderNode && window.readyCaptureWorkers.has(graph.worker))""",
            timeout=5000,
        )


@pytest.mark.parametrize("receipt", ["history", "http"])
def test_reopening_keeps_a_released_draft_behind_an_unconfirmed_upload(
    app: AppHarness, receipt: str
) -> None:
    app.page.evaluate("""async () => {
      await captureRuntime.ready;
      const {RecoveryStore} = await import('/capture-v62/recovery-store.js');
      const store = new RecoveryStore();
      await store.ready;
      const route = {owner:'past', session:'previous', rate:16000};
      const first = await store.stagePublication({...route, id:'first', ordinal:1, revision:1,
        createdAt:Date.now()-500, pcm:Int16Array.of(57,8)});
      if (!first || !await store.markPublicationAttempted('first',1,first.digest)) throw Error('No upload');
      const draft = {...route, type:'draft', granted:true, captureMode:'manual',
        disposition:'unsent-incomplete', reason:'producer_drop'};
      store.retain({...draft, id:'second', pcm:Int16Array.of(-7,-8)});
      store.retain({...draft, id:'third', session:'elsewhere', pcm:Int16Array.of(1,2)});
      await store.flush();
      if (store.items().filter(e=>e.durable).length !== 2) throw Error('Missing drafts');
      store.close();
    }""")
    requests: list[tuple[str, bytes]] = []

    def receive(route: Route) -> None:
        path = route.request.url.split("/api/sessions/")[1].split("?")[0]
        requests.append((path, route.request.post_data_buffer or b""))
        route.fulfill(status=202, json={})

    app.page.route("**/api/sessions/*/voice-turns/*", receive)
    _wait_for_capture(app)
    app.reopen()
    assert app.page.evaluate("() => captureRuntime.ready")
    app.page.wait_for_function(
        "() => !captureRecoveryStore.items().some(e => e.record.id === 'third')",
        timeout=5000,
    )
    other: tuple[str, bytes] = ("elsewhere/voice-turns/third", b"\x01\x00\x02\x00")
    assert requests == [other]
    expected: list[tuple[str, bytes]] = [other]
    _wait_for_capture(app)
    if receipt == "history":
        assert app.page.evaluate("() => captureRuntime.intake('previous', 'first')")
    else:
        app.fast_forward(26)
        expected.append(("previous/voice-turns/first", b"9\x00\x08\x00"))
    app.page.wait_for_function(
        "() => !audioTurnOutbox.has('first') && !captureRecoveryStore.items().length",
        timeout=5000,
    )
    assert requests == [*expected, ("previous/voice-turns/second", b"\xf9\xff\xf8\xff")]
