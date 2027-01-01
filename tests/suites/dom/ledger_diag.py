"""Test-only instrumentation of the processor's cut, for classifying a composer draft that ends
short of the click (pwa-035 §13).

`turn-ledger.js` is served as a subclass of the shipped ledger that records every input it
accepts (each frame's timestamp, first sample index and sample runs; the clock evidence; the
gestures) and the cuts it makes, and posts them as a `__ledgerDiag` worker message, a type the
page's session ignores. A page poller records when the ramp's own context advances its
`currentTime`, i.e. when each render quantum of the ramp had been rendered, in page time.
"""

from __future__ import annotations

from typing import cast

from playwright.sync_api import Route

from tests.suites.dom.harness import AppHarness

_WRAPPER = """import {TurnLedger as Shipped} from "./turn-ledger.js?shipped";
export * from "./turn-ledger.js?shipped";
const wall = () => (performance.timeOrigin + performance.now()) * 1000;
function runs(pcm) {
  const out = [];
  let s = 0;
  let step = null;
  for (let i = 1; i <= pcm.length; i++) {
    const d = i < pcm.length ? pcm[i] - pcm[i - 1] : NaN;
    if (step === null && (d === -1 || d === 0)) { step = d; continue; }
    if (d === step) continue;
    out.push([s, pcm[s], i - s, step ?? 0]);
    s = i;
    step = null;
  }
  return out;
}
const CUTS = new Set(["draft", "sealed", "publication", "overlap", "not-recorded"]);
const diag = {reads: [], inputs: [], cuts: []};
const counts = new Map();
export class TurnLedger extends Shipped {
  accept(event) {
    const at = wall();
    const effects = super.accept(event);
    if (event.type === "read") {
      const first = counts.get(event.source) ?? 0;
      if (!effects.some(e => e.type === "fault")) counts.set(event.source, first + event.pcm.length);
      const recovered = Array.isArray(event.recoveredPcm) && event.recoveredPcm.length
        ? event.recoveredPcm.map(part => ({at: first + part.at, first: part.first, n: part.pcm.length,
            runs: part.pcm instanceof Int16Array ? runs(part.pcm) : null}))
        : null;
      diag.reads.push({source: event.source, ts: event.timestampUs, first, n: event.pcm.length,
        rate: event.rate, renderUs: event.renderUs ?? null, frameBlocks: event.frameBlocks ?? null,
        frameEpoch: event.frameEpoch ?? null, sourceEpoch: event.sourceEpoch ?? null, wall: at,
        runs: event.pcm instanceof Int16Array ? runs(event.pcm) : null,
        ...(recovered ? {recovered} : {})});
    } else {
      const {type, id, source, atUs, nativeUs, lowerUs, upperUs, revision, frameMapping, pressUs} = event;
      diag.inputs.push({type, id: id ?? null, source: source ?? null, atUs: atUs ?? null,
        nativeUs: nativeUs ?? null, lowerUs: lowerUs ?? null, upperUs: upperUs ?? null,
        revision: revision ?? null, frameMapping: frameMapping ?? null, pressUs: pressUs ?? null, wall: at});
    }
    const cuts = effects.filter(e => CUTS.has(e.type));
    for (const e of cuts) {
      diag.cuts.push({type: e.type, id: e.id ?? null, ids: e.ids ?? null, first: e.first ?? null,
        end: e.end ?? null, width: e.width ?? null, continuity: e.continuity ?? null,
        reason: e.reason ?? null, n: e.pcm?.length ?? null, wall: at});
    }
    if (cuts.length && typeof WorkerGlobalScope !== "undefined") {
      self.postMessage({type: "__ledgerDiag", diag});
    }
    return effects;
  }
}
"""

_PAGE = """(() => {
  window.__ledgerDiag = null;
  window.Worker = new Proxy(window.Worker, {
    construct(target, args) {
      const worker = Reflect.construct(target, args, target);
      worker.addEventListener("message", ({data}) => {
        if (data?.type === "__ledgerDiag") window.__ledgerDiag = data.diag;
      });
      return worker;
    },
  });
  const nowUs = () => (performance.timeOrigin + performance.now()) * 1000;
  // Each change of the ramp context's currentTime: [first poll that saw it, the poll before, it].
  const poll = {changes: [], polls: 0, running: false};
  window.__renderPoll = poll;
  poll.run = (ms, mark) => {
    const until = performance.now() + ms;
    if (poll.running) return;
    poll.running = true;
    const channel = new MessageChannel();
    let last = null;
    let previous = nowUs();
    channel.port1.onmessage = () => {
      const context = window.__rampMic?.context;
      const seen = nowUs();
      const time = context?.currentTime;
      if (time !== undefined && time !== last) {
        poll.changes.push([seen, previous, time]);
        last = time;
      }
      previous = seen;
      poll.polls += 1;
      const marked = window[mark];
      if (performance.now() < until && !(marked && seen > marked.t1 + 80_000)) {
        channel.port2.postMessage(0);
      } else {
        poll.running = false;
        channel.port1.close();
      }
    };
    channel.port2.postMessage(0);
  };
})();"""

#: Statements for a gesture's own task: what the oracle and the page clock read at it.
MARK = """const mark = {t0: (performance.timeOrigin + performance.now()) * 1000,
      currentTime: window.__rampMic.context.currentTime, startedAt: window.__rampMic.startedAt,
      output: window.__rampMic.context.getOutputTimestamp(),
      baseLatency: window.__rampMic.context.baseLatency};"""
#: Closes the mark after the gesture ran: `window[NAME] = {...mark, at, t1}`.
CLOSE = "window.NAME = {...mark, at, t1: (performance.timeOrigin + performance.now()) * 1000};"


def install_ledger_diag(app: AppHarness, *, anchor_ramp: bool = False) -> None:
    wrapper = _WRAPPER
    if anchor_ramp:
        wrapper = wrapper.replace(
            'const counts = new Map();',
            'const counts = new Map(), anchored = new Set();',
        ).replace(
            'diag.reads.push(',
            """if ((event.frameBlocks || event.renderUs) && !anchored.has(event.source)) {
          const at = event.pcm.findIndex(value => value < 0);
          if (at >= 0) {
            anchored.add(event.source);
            self.postMessage({type: "__rampAnchor", source: event.source,
              offset: -event.pcm[at] - (first + at + 1)});
          }
        }
        diag.reads.push(""",
        )
        app.page.add_init_script("""(() => {
          const Worker = window.Worker;
          window.__rampAnchors = new Map();
          window.Worker = new Proxy(Worker, {construct(target, args) {
            const worker = Reflect.construct(target, args);
            worker.addEventListener("message", ({data}) => {
              if (data.type === "__rampAnchor") {
                window.__rampAnchors.set(worker, data);
              }
            });
            return worker;
          }});
        })()""")
    def serve(route: Route) -> None:
        if "?" in route.request.url:
            route.fallback()
            return
        route.fulfill(status=200, content_type="text/javascript", body=wrapper)

    app.page.context.route(
        lambda url: url.split("?", 1)[0].endswith("/capture-v62/turn-ledger.js"), serve
    )
    app.page.add_init_script(_PAGE)


def poll_render(app: AppHarness, mark: str, ms: int = 3_000) -> None:
    app.page.evaluate("([ms, mark]) => window.__renderPoll.run(ms, mark)", [ms, mark])


def ledger_diag(app: AppHarness) -> dict[str, object]:
    return cast(
        "dict[str, object]",
        app.page.evaluate(
            """() => ({ledger: window.__ledgerDiag, click: window.__clickDiag ?? null,
                release: window.__releaseDiag ?? null, render: window.__renderPoll.changes,
                polls: window.__renderPoll.polls, kind: window.__therapyCaptureKind})"""
        ),
    )
