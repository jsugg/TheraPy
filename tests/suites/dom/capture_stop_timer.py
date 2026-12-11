"""Observe the deadline and task that stop a hidden capture clone (rules amendment 12a)."""

import json
from collections.abc import Callable, Generator
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Protocol, cast

from tests.suites.dom.harness import AppHarness

STOP_TIMER_MS = 250
NO_LONG_TASK_STOP_MS = 255


class _TraceSession(Protocol):
    def on(self, event: str, f: Callable[[dict[str, Any]], None]) -> None: ...

    def send(self, method: str, params: dict[str, object] | None = None) -> dict[str, object]: ...

    def detach(self) -> None: ...


@contextmanager
def observe_stop_timer(app: AppHarness, tmp_path: Path) -> Generator[dict[str, Any]]:
    page = app.page
    page.add_init_script(_OBSERVE)
    events: list[dict[str, Any]] = []
    complete: list[dict[str, Any]] = []
    trace = cast(_TraceSession, page.context.new_cdp_session(page))
    trace.on("Tracing.dataCollected", lambda event: events.extend(event["value"]))
    trace.on("Tracing.tracingComplete", lambda event: complete.append(event))
    trace.send("Tracing.start", {
        "categories": "toplevel,devtools.timeline,disabled-by-default-devtools.timeline,blink.user_timing",
    })
    timing: dict[str, Any] = {}
    try:
        yield timing
        timing.update(app.page.evaluate(_READ))
    finally:
        trace.send("Tracing.end")
        for _ in range(50):
            if complete:
                break
            app.page.wait_for_timeout(20)
        trace.detach()
        if timing.get("callback") is not None and timing.get("stop") is not None:
            timing["order"] = _callback_order(events, timing["callback"]["mark"], timing["stop"]["mark"])
        (tmp_path / "stop-timer.json").write_text(json.dumps(timing, indent=2))
    assert complete, "Chromium stop timer trace did not finish"


def assert_stop_timer(timing: dict[str, Any]) -> None:
    """The stop timer is due within 250 ms of the hide event's timestamp, the clone stops once in the
    first page task after the timer's callback, and by 255 ms when no long task was observed."""
    assert timing["stopCount"] == 1, ("the clone was not stopped exactly once", timing)
    assert timing["stopTimer"] is not None, ("no capture-graph timer was running or pending at the stop", timing)
    failures: list[str] = []
    if timing["dueAfterHide"] > STOP_TIMER_MS:
        failures.append("capture stop timer due too late")
    order = timing.get("order")
    if order is None or not order["callbackBeforeStop"] or order["interveningTasks"]:
        failures.append("clone stop missed the first task after the timer callback")
    if not timing["longTasks"] and timing["elapsed"] > NO_LONG_TASK_STOP_MS:
        failures.append("capture clone stopped too late")
    assert not failures, (failures, timing)


def _callback_order(events: list[dict[str, Any]], callback_name: str, stop_name: str) -> dict[str, Any]:
    marks = {event["name"]: event for event in events if event.get("name") in {callback_name, stop_name}}
    assert set(marks) == {callback_name, stop_name}, ("stop timer marks missing from the trace", marks)
    callback, stop = marks[callback_name], marks[stop_name]
    assert (callback["pid"], callback["tid"]) == (stop["pid"], stop["tid"]), marks
    tasks = [event for event in events if event.get("name") == "RunTask" and event.get("ph") == "X"
             and (event["pid"], event["tid"]) == (callback["pid"], callback["tid"])]

    def task_for(mark: dict[str, Any]) -> dict[str, Any]:
        return max((task for task in tasks if task["ts"] <= mark["ts"] < task["ts"] + task["dur"]),
                   key=lambda task: task["dur"])

    first, last = task_for(callback), task_for(stop)
    return {
        "callbackBeforeStop": callback["ts"] <= stop["ts"],
        "sameTask": first is last,
        "interveningTasks": sum(first["ts"] + first["dur"] <= task["ts"] < last["ts"] for task in tasks),
    }


_OBSERVE = r"""(() => {
  const state = window.__captureStopTimer = {hide: null, timers: [], stops: [], longTasks: [], running: null};
  const observer = new PerformanceObserver(list => {
    state.longTasks.push(...list.getEntries().map(({startTime, duration}) => ({startTime, duration})));
  });
  observer.observe({type: "longtask", buffered: true});
  state.observer = observer;
  window.addEventListener("visibilitychange", event => {
    if (document.hidden) state.hide ??= event.timeStamp;
  }, true);
  // Every timer capture-graph.js registers after the hide, whatever its delay or function name.
  const schedule = window.setTimeout, cancel = window.clearTimeout, byId = new Map();
  window.setTimeout = function(callback, delay, ...args) {
    const registered = performance.now();
    const caller = new Error().stack.split("\n")[2] ?? "";
    if (state.hide === null || typeof callback !== "function" || !/\/capture-graph\.js:/.test(caller)) {
      return Reflect.apply(schedule, this, [callback, delay, ...args]);
    }
    const mark = "fixture-stop-timer-" + state.timers.length;
    const wait = Math.max(0, Number(delay) || 0);
    const timer = {mark, caller, delay: wait, registered, due: registered + wait, entered: null, cleared: null};
    state.timers.push(timer);
    const id = Reflect.apply(schedule, this, [function(...callArgs) {
      timer.entered = performance.mark(mark).startTime;
      state.running = mark;
      try {
        return Reflect.apply(callback, this, callArgs);
      } finally {
        state.running = null;
      }
    }, delay, ...args]);
    byId.set(id, timer);
    return id;
  };
  window.clearTimeout = function(id) {
    const timer = byId.get(id);
    if (timer && timer.entered === null) timer.cleared ??= performance.now();
    return Reflect.apply(cancel, this, [id]);
  };
  const stop = MediaStreamTrack.prototype.stop;
  MediaStreamTrack.prototype.stop = function(...args) {
    if (state.hide !== null) {
      const mark = "fixture-capture-stop-" + state.stops.length;
      state.stops.push({id: this.id, mark, inTimer: state.running, at: performance.mark(mark).startTime});
    }
    return Reflect.apply(stop, this, args);
  };
})();"""


_READ = """() => {
  const state = window.__captureStopTimer;
  const stops = state.stops.filter(stop => stop.id === window.__drain.clone.id);
  const [stop] = stops;
  // The stop timer: the capture-graph timer whose callback was running at the stop, else the
  // earliest-due one still pending then.
  const running = stop?.inTimer ? state.timers.find(timer => timer.mark === stop.inTimer) : null;
  const pending = stop ? state.timers.filter(timer => timer.registered <= stop.at
    && (timer.entered === null || timer.entered > stop.at) && (timer.cleared === null || timer.cleared > stop.at))
    .sort((a, b) => a.due - b.due) : [];
  const timer = running ?? pending[0] ?? null;
  const records = state.observer.takeRecords().map(({startTime, duration}) => ({startTime, duration}));
  return {
    hide: state.hide, stop: stop ?? null, stopCount: stops.length, elapsed: stop ? stop.at - state.hide : null,
    timers: state.timers, stopTimer: timer, stopTimerBasis: running ? "running" : timer ? "pending" : null,
    callback: running ?? null, dueAfterHide: timer ? timer.due - state.hide : null,
    longTasks: [...state.longTasks, ...records].filter(task =>
      stop && task.startTime < stop.at && task.startTime + task.duration > state.hide),
  };
}"""
