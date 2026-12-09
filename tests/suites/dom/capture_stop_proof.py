"""Optional pre-terminal worker proof and page stop timing for hide families."""
from __future__ import annotations

import hashlib
import json
from collections.abc import Generator
from pathlib import Path
from typing import Any, Protocol, cast

import pytest

from tests.suites.dom import ledger_diag
from tests.suites.dom.harness import AppHarness

_FAMILIES = {
    "test_natural_worklet_hides_reach_their_rendered_tail",
    "test_a_release_then_a_hide_sends_the_turn_whole",
    "test_a_release_then_a_hide_soon_after_sends_the_turn_whole",
    "test_worklet_hidden_page_stops_the_released_clone_on_render_end",
}

_PAGE = """(() => {
  if (window.__captureStopProof) return;
  const state = window.__captureStopProof = {hiddenAt:null,cloneId:null,stops:[],timers:[],longTasks:[],workers:[],port:[]};
  const hide = () => {
    if (state.hiddenAt !== null) return;
    state.hiddenAt = performance.now();
    state.cloneId = (window.__drain?.clone ?? window.__rampMic?.input?.track ?? window.__captureLedger?.clones?.at(-1))?.id ?? null;
  };
  document.addEventListener('visibilitychange', () => {if(document.hidden)hide();}, true);
  window.addEventListener('pagehide', hide, true);
  const stop = MediaStreamTrack.prototype.stop;
  MediaStreamTrack.prototype.stop = function(...args) {
    state.stops.push({id:this.id,at:performance.now()});return Reflect.apply(stop,this,args);
  };
  const timeout = window.setTimeout;
  window.setTimeout = (fn,delay,...args) => {
    if (delay !== 250) return timeout(fn,delay,...args);
    const row = {scheduled:performance.now(),delay};state.timers.push(row);
    return timeout(() => {row.fired=performance.now();fn(...args);row.ended=performance.now();},delay);
  };
  new PerformanceObserver(list => state.longTasks.push(...list.getEntries().map(e=>({start:e.startTime,duration:e.duration})))).observe({entryTypes:['longtask']});
  const Worker = window.Worker;
  window.Worker = new Proxy(Worker,{construct(target,args) {
    const worker = Reflect.construct(target,args);
    worker.addEventListener('message',({data}) => {
      if (data?.type === '__ledgerDiag') state.workers.push({arrived:performance.now(),diag:data.diag});
    });return worker;
  }});
  const Node = window.AudioWorkletNode;
  window.AudioWorkletNode = new Proxy(Node,{construct(target,args) {
    const node = Reflect.construct(target,args);
    if (args[1] !== 'capture-render') return node;
    const post = node.port.postMessage.bind(node.port);
    node.port.postMessage = (data,...rest) => {
      if (!data.port) state.port.push({direction:'page-to-worklet',at:performance.now(),...data});
      return post(data,...rest);
    };
    node.port.addEventListener('message',({data}) => {
      if (['frame-mark','render-source-ended','render-graph-closed'].includes(data?.type))
        state.port.push({direction:'worklet-to-page',at:performance.now(),...data});
    });node.port.start();return node;
  }});
})()"""


class _NodeRequest(Protocol):
    @property
    def node(self) -> Any: ...


def pytest_addoption(parser: pytest.Parser) -> None:
    parser.addoption("--capture-stop-proof-dir", type=Path, default=None)


@pytest.fixture(autouse=True)
def capture_stop_proof(request: pytest.FixtureRequest, monkeypatch: pytest.MonkeyPatch) -> Generator[None]:
    node = cast(_NodeRequest, request).node
    if not request.config.getoption("--capture-stop-proof-dir") or node.originalname not in _FAMILIES:
        yield
        return
    original = AppHarness.reopen

    def reopen(app: AppHarness, *args: Any, **kwargs: Any) -> None:
        node._stop_proof_app = app
        ledger_diag.install_ledger_diag(app)
        app.page.add_init_script(_PAGE)
        return original(app, *args, **kwargs)

    monkeypatch.setattr(AppHarness, "reopen", reopen)
    yield


@pytest.hookimpl(hookwrapper=True)
def pytest_runtest_call(item: pytest.Item) -> Generator[None]:
    yield
    app: AppHarness | None = getattr(item, "_stop_proof_app", None)
    if app is None:
        return
    row: dict[str, Any] = {"test": item.nodeid}
    try:
        row["state"] = app.page.evaluate("() => window.__captureStopProof")
        state: dict[str, Any] = row["state"] or {}
        stop = next((s["at"] for s in state.get("stops", []) if s["id"] == state.get("cloneId")), None)
        row["lifetimeMs"] = stop - state["hiddenAt"] if stop is not None and state.get("hiddenAt") is not None else None
    except Exception as error:
        row["diagnosticError"] = str(error)
    folder = cast(Path, item.config.getoption("--capture-stop-proof-dir"))
    folder.mkdir(parents=True, exist_ok=True)
    (folder / (hashlib.sha256(item.nodeid.encode()).hexdigest() + ".json")).write_text(json.dumps(row))


def pytest_terminal_summary(terminalreporter: pytest.TerminalReporter, config: pytest.Config) -> None:
    folder = cast(Path | None, config.getoption("--capture-stop-proof-dir"))
    if not folder or hasattr(config, "workerinput"):
        return
    rows: list[dict[str, Any]] = []
    for file in folder.glob("*.json"):
        row = json.loads(file.read_text())
        if row.get("lifetimeMs") is not None:
            rows.append({"test": row["test"], "lifetimeMs": row["lifetimeMs"], "file": str(file.resolve())})
    summary = {"runsWithLifetime": len(rows), "maxCloneLifetimeMs": max((r["lifetimeMs"] for r in rows), default=None),
               "past250ms": [r for r in rows if r["lifetimeMs"] > 250]}
    terminalreporter.write_line("CAPTURE_STOP_PROOF " + json.dumps(summary))
