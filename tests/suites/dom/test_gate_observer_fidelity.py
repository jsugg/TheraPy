from typing import cast

import pytest
from playwright.sync_api import Page

from tests.suites.dom.harness import CAPTURE_KIND_PARAMS, AppHarness
from tests.suites.dom.test_capture_v62_hide_timer_edges import (
    _edge,  # pyright: ignore[reportPrivateUsage]
)
from tests.suites.e2e.test_reply_language_follows_each_utterance_when_the_language_changes_mid_conversation import (
    INSTRUMENT,
)
from tests.utils.type_contracts import PointerDispatcher

pytestmark = pytest.mark.dom


def test_language_carrier_observes_the_shipped_dock(static_page: Page):
    static_page.set_content('<div id="composer"><button id="mic" aria-pressed="false"></button><textarea id="text"></textarea></div>')
    static_page.evaluate("() => { window.Worker = class extends EventTarget { postMessage() {} }; }")
    static_page.evaluate(INSTRUMENT)
    static_page.evaluate('''async () => {
      const {mountVoiceDock} = await import('/capture-v62/voice-dock.js');
      window.inputs = [];
      const worker = new Worker('/capture-v62/mic-capture-worker.js');
      window.dock = mountVoiceDock({input: event => {
        inputs.push(event);
        worker.postMessage(event);
      }});
    }''')
    pointer: dict[str, object] = {"pointerId": 19, "isPrimary": True, "button": 0, "buttons": 1}
    cast(PointerDispatcher, static_page.locator('#mic')).dispatch_event('pointerdown', pointer)
    static_page.wait_for_function("() => inputs.some(e => e.type === 'promote')")
    assert static_page.evaluate("() => window.__voiceGestures.map(e => e.type)") == ['arm', 'promote']
    assert static_page.evaluate("() => window.__voiceHoldStarted(0) === inputs[0].id")
    release_after = static_page.evaluate("() => window.__voiceGestures.length")
    cast(PointerDispatcher, static_page.locator('#mic')).dispatch_event('pointerup', {**pointer, 'buttons': 0})
    assert static_page.evaluate("() => window.__voiceGestures.map(e => e.type)") == ['arm', 'promote', 'pointer-up', 'release']
    assert static_page.evaluate("after => window.__voiceHoldReleased(0, inputs[0].id, 19, after)", release_after)
    assert static_page.evaluate("() => inputs.at(-1).type") == 'release'


@pytest.mark.parametrize("producer", CAPTURE_KIND_PARAMS)
def test_hide_clock_observer_excludes_event_preparation(app: AppHarness, producer: str):
    app.page.add_init_script('''(() => {
      const now = Date.now;
      Date.now = () => {
        if (window.__hideEdge?.active && !window.__hideEdge.prepared) {
          window.__hideEdge.prepared = true;
          const until = performance.now() + 20;
          while (performance.now() < until) {}
        }
        return now();
      };
    })()''')
    report = _edge(app, producer, 'negative')
    assert report['prepared'] is True
    assert 200 <= report['due'] <= 250, report
    assert 200 <= report['elapsed'] <= 255, report
