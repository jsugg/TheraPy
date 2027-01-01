"""A hide owns its stop deadline; earlier lifecycle events and foreign clocks do not."""

import json

import pytest

from tests.suites.dom.harness import (
    CAPTURE_KIND_PARAMS,
    MSTP_WITH_WORKLET_TWIN,
    AppHarness,
)
from tests.suites.dom.test_capture_v62_a_released_turn_drains_only_on_proof import (
    _held_and_released,  # pyright: ignore[reportPrivateUsage]
)
from tests.suites.dom.test_capture_v62_timed_render_stop import (
    _observe_timed_stop,  # pyright: ignore[reportPrivateUsage]
)

pytestmark = pytest.mark.dom

_OBSERVE = r"""(() => {
  const state = window.__hideEdge = {active: false, timers: [], longTasks: []};
  new PerformanceObserver(list => state.longTasks.push(...list.getEntries()
    .map(({startTime, duration}) => ({startTime, duration})))).observe({type: 'longtask'});
  document.addEventListener('visibilitychange', event => {
    if (state.active && state.delayListener) {
      const end = performance.now() + state.delayListener;
      while (performance.now() < end) {}
    }
  }, true);
  // Suppress the first event after the graph's old capture-phase listener has seen it.
  document.addEventListener('visibilitychange', event => {
    if (state.suppressBubble) {
      state.suppressBubble = false;
      event.stopImmediatePropagation();
    }
  });
  const schedule = window.setTimeout;
  window.setTimeout = function(callback, delay, ...args) {
    const at = performance.now();
    const caller = new Error().stack.split('\n')[2] ?? '';
    if (state.active && /\/capture-graph\.js:/.test(caller)) {
      const timer = {at, delay: Number(delay), entered: null};
      const run = callback;
      callback = (...given) => {
        timer.entered = performance.now();
        return run(...given);
      };
      state.timers.push(timer);
    }
    return Reflect.apply(schedule, this, [callback, delay, ...args]);
  };
})();"""

_SCENARIO = r"""
  const state = window.__hideEdge;
  const setHidden = value => {
    Object.defineProperty(document, 'hidden', {configurable: true, value});
    Object.defineProperty(document, 'visibilityState',
      {configurable: true, value: value ? 'hidden' : 'visible'});
  };
  const busy = ms => {
    const end = performance.now() + ms;
    while (performance.now() < end) {}
  };
  const scenario = SCENARIO;
  if (scenario === 'missed-visible' || scenario === 'visible-park-stale') {
    setHidden(true);
    state.suppressBubble = true;
    document.dispatchEvent(new Event('visibilitychange'));
    setHidden(false);
    busy(300);
  }
  if (GRAPH_HANDLER) {
    disconnectConversationForHiddenPage = () => Promise.resolve();
    if (typeof parkVoiceCaptureForHiddenPage === 'function') parkVoiceCaptureForHiddenPage = () => {};
  }
  state.active = true;
  state.begin = performance.now();
  if (scenario.startsWith('visible-park')) {
    captureGraph.ledger.renderNode?.port.postMessage({harnessStall: true});
    captureGraph.park(null, true);
  } else {
    setHidden(true);
    const event = new Event('visibilitychange');
    const stamps = {
      epoch: Date.now(), future: performance.now() + 5, zero: 0,
      nan: NaN, infinity: Infinity, negative: -1, string: 'foreign clock',
      symbol: Symbol('hide'), bigint: 1n,
      overdue: performance.now() - 300,
    };
    if (Object.hasOwn(stamps, scenario)) {
      Object.defineProperty(event, 'timeStamp', {configurable: true, value: stamps[scenario]});
    }
    state.eventTime = ['symbol', 'bigint'].includes(typeof event.timeStamp)
      ? String(event.timeStamp) : event.timeStamp;
    state.delayListener = scenario === 'long-block' ? 1100
      : scenario === 'delayed-valid' ? 80 : 0;
    state.dispatchBegin = performance.now();
    const origin = event.timeStamp;
    const validAt = at => typeof origin === 'number' && Number.isFinite(origin)
      && origin > 0 && origin <= at;
    if (validAt(state.dispatchBegin)) {
      state.begin = origin;
      document.dispatchEvent(event);
      state.dispatchEnd = performance.now();
    } else {
      const now = performance.now;
      const nowDescriptor = Object.getOwnPropertyDescriptor(performance, 'now');
      const restoreNow = () => {
        if (nowDescriptor) Object.defineProperty(performance, 'now', nowDescriptor);
        else delete performance.now;
      };
      // Both hide handlers sample performance.now() immediately after reading timeStamp.
      Object.defineProperty(event, 'timeStamp', {
        get() {
          if (state.observedAt === undefined) {
            performance.now = function() {
              const observedAt = now.call(this);
              state.observedAt = observedAt;
              restoreNow();
              return observedAt;
            };
          }
          return origin;
        },
      });
      try {
        document.dispatchEvent(event);
        state.dispatchEnd = now.call(performance);
      } finally {
        if (performance.now !== now) restoreNow();
      }
      if (state.observedAt === undefined) throw new Error('Missing hide handler clock sample');
      state.begin = validAt(state.observedAt) ? origin : state.observedAt;
    }
  }
"""


def _edge(app: AppHarness, producer: str, scenario: str, *, graph_handler: bool = False):
    app.page.add_init_script(_OBSERVE)
    if producer == "worklet":
        _observe_timed_stop(app, stall_at_hide=True)
    _held_and_released(
        app, hide=False, stall_ms=3000, producer=producer,
        in_capture_context=producer == "worklet",
        then=_SCENARIO.replace("SCENARIO", json.dumps(scenario)).replace(
            "GRAPH_HANDLER", json.dumps(graph_handler)
        ),
    )
    app.page.wait_for_function("window.__drain.clone.readyState === 'ended'", timeout=6000)
    report = app.page.evaluate("""() => {
      const state = window.__hideEdge, drain = window.__drain;
      const stops = drain.stops.filter(stop => stop.id === drain.clone.id);
      const timer = state.timers[0];
      const due = timer ? timer.at + timer.delay : null;
      // With the page idle, a timer that starts late is the machine's delay.
      const busy = state.longTasks.some(({startTime, duration}) => startTime + duration > due - 50 && startTime < stops[0]?.at);
      return {...state, late: busy || !timer?.entered ? 0 : Math.max(0, timer.entered - due), stops, delay: timer?.delay,
        due: timer ? timer.at + timer.delay - state.begin : null,
        elapsed: stops[0]?.at - state.begin,
        fromDispatch: stops[0]?.at - state.dispatchBegin,
        afterDispatch: stops[0]?.at - state.dispatchEnd};
    }""")
    print("HIDE_EDGE", producer, scenario, json.dumps(report), flush=True)
    assert len(report["stops"]) == 1, report
    assert report["timers"], report
    return report


@pytest.mark.parametrize("producer", CAPTURE_KIND_PARAMS)
@pytest.mark.parametrize("scenario", ["missed-visible", "visible-park-stale", "visible-park"])
def test_stop_deadline_belongs_to_the_current_lifecycle(
    app: AppHarness, producer: str, scenario: str,
) -> None:
    report = _edge(app, producer, scenario)
    if scenario.startswith("visible-park"):
        assert report["delay"] == 250, report
        assert 200 <= report["elapsed"] <= 300 + report["late"], report
    else:
        assert 200 <= report["due"] <= 250, report
        assert 200 <= report["elapsed"] <= 255 + report["late"], report


@pytest.mark.parametrize(("producer", "graph_handler"), [
    pytest.param("mstp", False, marks=MSTP_WITH_WORKLET_TWIN),
    ("worklet", False), ("worklet", True),
])
@pytest.mark.parametrize("scenario", [
    "epoch", "future", "zero", "nan", "infinity", "negative", "string",
    "symbol", "bigint", "long-block", "overdue", "delayed-valid",
])
def test_hide_timer_validates_the_event_clock(
    app: AppHarness, producer: str, graph_handler: bool, scenario: str,
) -> None:
    report = _edge(app, producer, scenario, graph_handler=graph_handler)
    assert 0 <= report["delay"] <= 249, report
    if scenario == "long-block":
        assert report["delay"] == 0, report
        assert 0 <= report["afterDispatch"] < 100, report
    elif scenario == "overdue":
        assert report["delay"] == 0, report
        assert 0 <= report["fromDispatch"] < 100, report
    else:
        assert 200 <= report["due"] <= 250, report
        assert 200 <= report["elapsed"] <= 255 + report["late"], report
