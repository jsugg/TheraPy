import json
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any, cast

import pytest

from tests.suites.dom.capture_stop_timer import (
    _OBSERVE,  # pyright: ignore[reportPrivateUsage]
    _callback_order,  # pyright: ignore[reportPrivateUsage]
    _TraceSession,  # pyright: ignore[reportPrivateUsage]
)
from tests.suites.dom.harness import AppHarness


@pytest.fixture
def natural_stop_timing(app: AppHarness, tmp_path: Path) -> Iterator[Callable[[], dict[str, Any]]]:
    page = app.page
    page.add_init_script(_OBSERVE)
    page.add_init_script(_NOTICE)
    events: list[dict[str, Any]] = []
    complete: list[dict[str, Any]] = []
    trace = cast(_TraceSession, page.context.new_cdp_session(page))
    trace.on('Tracing.dataCollected', lambda event: events.extend(event['value']))
    trace.on('Tracing.tracingComplete', lambda event: complete.append(event))
    trace.send('Tracing.start', {'categories':
        'toplevel,devtools.timeline,disabled-by-default-devtools.timeline,blink.user_timing'})
    result: dict[str, Any] | None = None
    ended = False

    def read() -> dict[str, Any]:
        nonlocal result, ended
        if result is not None:
            return result
        result = cast(dict[str, Any], page.evaluate(_READ))
        trace.send('Tracing.end')
        ended = True
        for _ in range(50):
            if complete:
                break
            page.wait_for_timeout(20)
        assert complete, 'natural stop task trace did not finish'
        if result['trigger'] and result['stop']:
            result['order'] = _callback_order(events, result['trigger']['mark'], result['stop']['mark'])
        (tmp_path / 'natural-stop-timing.json').write_text(json.dumps(result, indent=2))
        return result

    try:
        yield read
    finally:
        if not ended:
            trace.send('Tracing.end')
            for _ in range(50):
                if complete:
                    break
                page.wait_for_timeout(20)
        trace.detach()


def assert_natural_stop(timing: dict[str, Any], audio: dict[str, Any]) -> None:
    assert timing['stopCount'] == 1, timing
    assert timing['timer'] is not None, ('no hidden capture stop timer', timing)
    assert timing['dueAfterHide'] <= 250, ('capture stop timer due too late', timing)
    assert timing['trigger'] is not None, ('no stop callback observed', timing)
    order = timing.get('order')
    assert order, ('clone stop missed the first callback task', timing)
    assert order['callbackBeforeStop'], ('clone stop missed the first callback task', timing)
    assert order['interveningTasks'] == 0, ('clone stop missed the first callback task', timing)
    if not timing['longTasks']:
        # With the page idle, a timer that starts late — or sits overdue until a
        # post-due natural notice beats it and clears it — is the machine's delay.
        timer = timing['timer']
        if timer['entered'] is not None:
            late = max(0, timer['entered'] - timer['due'])
        elif (
            timer['cleared'] is not None
            and timer['cleared'] >= timing['trigger']['at']
        ):
            late = max(0, timing['trigger']['at'] - timer['due'])
        else:
            late = 0
        assert timing['elapsed'] <= 255 + late, ('capture clone stopped too late', timing)
    assert audio['stopCount'] == timing['stopCount'], (audio, timing)


_NOTICE = r"""(() => {
  const notices = window.__naturalStopNotices = [];
  window.addEventListener('visibilitychange', () => {
    if (document.hidden) window.__naturalHideNotice = {type:'hide-after-settle',
      mark:'fixture-natural-hide',at:performance.mark('fixture-natural-hide').startTime};
  }, true);
  const record = data => {
    const mark = 'fixture-natural-stop-notice-' + notices.length;
    notices.push({type:data.type,source:data.source,id:data.id,ids:data.ids,
      mark,at:performance.mark(mark).startTime});
  };
  const Node = window.AudioWorkletNode;
  window.AudioWorkletNode = new Proxy(Node, {construct(target,args) {
    const node = Reflect.construct(target,args);
    if (args[1] === 'capture-render') node.port.addEventListener('message', ({data}) => {
      if (data.type === 'render-source-ended') record(data);
    });
    return node;
  }});
  const Worker = window.Worker;
  window.Worker = new Proxy(Worker, {construct(target,args) {
    const worker = Reflect.construct(target,args);
    if (String(args[0]).includes('mic-capture-worker')) worker.addEventListener('message', ({data}) => {
      const e = data.effect;
      if (e && ['release-source','source-ended','sealed','draft','discarded','overlap',
        'not-recorded','refused'].includes(e.type)) record(e);
    });
    return worker;
  }});
})();"""

_READ = r"""() => {
  const state = __captureStopTimer, audio = __timedStop.snapshot();
  const stops = state.stops.filter(row => row.id === __timedStop.cloneId);
  const stop = stops[0] ?? null;
  const timers = state.timers.filter(row => stop && row.registered <= stop.at);
  const timer = timers.sort((a,b) => a.due - b.due)[0] ?? null;
  const notices = __naturalStopNotices.filter(row => row.at >= state.hide &&
    (row.source === audio.source || row.id === audio.turnId || row.ids?.includes(audio.turnId)));
  const settledBeforeHide = audio.closedAfterSeal && __naturalStopNotices.some(row =>
    row.type === 'sealed' && row.id === audio.turnId && row.at <= state.hide);
  const triggers = [...(settledBeforeHide && window.__naturalHideNotice
      ? [__naturalHideNotice] : []), ...notices, ...timers.filter(row => row.entered !== null)
    .map(row => ({...row,type:'timer',at:row.entered}))];
  const trigger = triggers.sort((a,b) => a.at - b.at)[0] ?? null;
  const records = state.observer.takeRecords().map(({startTime,duration}) => ({startTime,duration}));
  return {hide:state.hide,stop,stopCount:stops.length,timer,
    dueAfterHide:timer ? timer.due-state.hide : null,trigger,notices,timers,
    elapsed:stop ? stop.at-state.hide : null,
    longTasks:[...state.longTasks,...records].filter(task => stop &&
      task.startTime < stop.at && task.startTime+task.duration > state.hide)};
}"""
