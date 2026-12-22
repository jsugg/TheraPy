import json
from pathlib import Path

import pytest

from tests.suites.dom.capture_input_observer import observe_capture_input
from tests.suites.dom.harness import AppHarness
from tests.suites.dom.ramp_microphone import (
    go_live,
    hold,
    open_ramp_microphone,
    play,
    release,
    wait_for_phase,
    wire_turns,
)
from tests.suites.dom.test_capture_graph_failure_recovery import (
    _Deliveries,  # pyright: ignore[reportPrivateUsage]
    _spy_on_retained_drafts,  # pyright: ignore[reportPrivateUsage]
)

pytestmark = pytest.mark.dom


@pytest.mark.mstp
def test_a_rejected_relay_clock_keeps_the_hold_and_recovers_within_its_bound(app: AppHarness) -> None:
    observe_capture_input(app)
    clock = (Path(__file__).resolve().parents[3] / 'src/therapy/server/static/capture-v62/mic-capture-clock.js').read_text()
    clock += """
      NativeCaptureClock.Provider.prototype.ensure = function () {
        return new Promise((resolve, reject) => {
          window.__rejectCaptureClock = () => reject(new Error('fixture_clock_rejection'));
        });
      };
    """
    app.page.context.route('**/capture-v62/mic-capture-clock.js', lambda route: route.fulfill(
        content_type='application/javascript', body=clock))
    open_ramp_microphone(app)
    go_live(app)
    app.page.evaluate("""() => {
      if (typeof window.__rejectCaptureClock !== 'function') captureGraph.worker.dispatchEvent(
        new MessageEvent('message', {data:{type:'effect',effect:{
          type:'native-relay-clock-needed',source:captureGraph.source.id}}}));
    }""")
    app.page.wait_for_function("() => typeof window.__rejectCaptureClock === 'function'", timeout=5000)
    _spy_on_retained_drafts(app)
    deliveries = _Deliveries(app)
    hold(app)
    wait_for_phase(app, 'begin')
    turn_id = app.page.evaluate("() => nativeGesture ?? externalNativeId")
    play(app, 4000, 2000)
    app.page.evaluate("() => window.__rejectCaptureClock()")
    release(app)
    app.page.wait_for_function("""id => !nativeRows.has(id)
      && __retained.some(effect => effect.id === id) && captureRecoveryStore.items().length === 0
      && captureGraph?.kind === 'worklet'""", arg=turn_id, timeout=5000)
    result = app.page.evaluate("""id => ({kind:captureGraph.kind,
      effects:__captureInputObservation.effects.filter(e => e.id === id).map(({type,reason,disposition})=>({type,reason,disposition})),
      draft:__retained.map(({id,type,reason,disposition,pcm})=>({id,type,reason,disposition,length:pcm.length})),
      nativeRows:nativeRows.size})""", turn_id)
    print('REJECTED_RELAY_CLOCK_RECOVERY',json.dumps(result),flush=True)
    assert result['kind'] == 'worklet', result
    assert result['nativeRows'] == 0, result
    assert any(effect['type'] in ['draft','not-recorded'] for effect in result['effects']), result
    assert any(draft['id'] == turn_id and draft['type'] == 'draft' and draft['length'] > 0
               for draft in result['draft']), result
    assert not wire_turns(app), 'an unproved relay clock was sent as complete'
    assert deliveries.posted == [], 'a fragment the release did not finish was sent'
