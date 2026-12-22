"""DOM proof that only time inside MSTP construction extends AC-1 startup."""

from __future__ import annotations

import json
import math
from typing import Literal, cast

import pytest
from playwright.sync_api import TimeoutError as PlaywrightTimeoutError

from tests.suites.dom.harness import AppHarness
from tests.suites.e2e.test_press_at_t0_delivers_exact_audio import AC1_PROBE
from tests.utils.capture_boundary_probe import CAPTURE_BOUNDARY_PROBE
from tests.utils.ramp_clips import (
    decode_pcm,
    mstp_startup_extension,
    ramp_wav,
    startup_oracle,
)

type StallPosition = Literal["browser_hold", "before_construction"]

pytestmark = pytest.mark.dom

_WAIT_MS = 15_000
_A_SAMPLES = 16_000
_B_OFFSET = 20_000
_B_SAMPLES = 8_064
# The old bound, 100 samples, over the slowest normal construction seen (15 samples, 0.9 ms, in 19
# passing runs, `.e2e-tmp/cap4/E10-*.log`): what it allowed beyond the construction itself.
_CONSTRUCTION_SLACK_SAMPLES = 85

_STALL_PROBE = r"""
((arm) => {
  window.__mstpHoldCalls = [];
  window.__heldClockOutcomes = [];
  const busyWait = () => {
    const end = performance.now() + 100;
    while (performance.now() < end) {}
  };
  if (arm === "browser_hold") {
    const NativeTrackProcessor = window.MediaStreamTrackProcessor;
    if (!NativeTrackProcessor) throw new Error("MediaStreamTrackProcessor is unavailable");
    window.MediaStreamTrackProcessor = new Proxy(NativeTrackProcessor, {
      construct(target, args) {
        const before = performance.now();
        const stack = new Error('MSTP hold observation').stack;
        // The microphone's own reader. The marked track's and the clock's come after it.
        if (!window.__mstpHoldCalls.length) busyWait();
        const processor = Reflect.construct(target, args, target);
        const provider = window.NativeCaptureClock?.forPage();
        window.__mstpHoldCalls.push({before, after: performance.now(), stack,
          trackId: args[0]?.track?.id ?? null, providerStatus: provider?.status ?? null});
        if (provider?.status === 'measuring') provider.pending?.then(
          evidence => window.__heldClockOutcomes.push({ok:true,evidence}),
          error => window.__heldClockOutcomes.push({ok:false,error:error.message}),
        );
        return processor;
      },
    });
    return;
  }
  const nativeClone = MediaStreamTrack.prototype.clone;
  MediaStreamTrack.prototype.clone = function (...args) {
    const clone = Reflect.apply(nativeClone, this, args);
    busyWait();
    return clone;
  };
})(__AC1_STALL_POSITION__);
"""

_LEDGER_OBSERVER = """
(() => {
  const sources = new WeakMap();
  const runs = [];
  const events = [];
  const Processor = MediaStreamTrackProcessor;
  const NativeWorker = Worker;
  window.MediaStreamTrackProcessor = new Proxy(Processor, {
    construct(target, args) {
      const before = performance.now();
      const result = Reflect.construct(target, args);
      sources.set(result.readable, performance.now() - before);
      return result;
    },
  });
  window.Worker = new Proxy(NativeWorker, {
    construct(target, args) {
      const worker = Reflect.construct(target, args);
      if (!String(args[0]).includes('/capture-v62/mic-capture-worker.js')) return worker;
      const src = new Map(), gestures = new Map(), pending = new Map();
      const send = worker.postMessage.bind(worker);
      worker.postMessage = (message, ...rest) => {
        // The relay reads the microphone itself. The second processor reads what the graph rendered.
        const {type, id, source, readable: rendered, relayReadable: readable = rendered} = message;
        if (type === 'attach') {
          const sourceId = 'ledger-source-' + events.length;
          src.set(source, sourceId);
          events.push({kind:'source-created',sourceId,constructionMs:sources.get(readable) ?? null});
        } else if (type === 'arm') gestures.set(id, {pressUs:message.pressUs});
        else if (type === 'release' && gestures.has(id)) gestures.get(id).releaseUs = message.atUs;
        return send(message, ...rest);
      };
      worker.addEventListener('message', ({data}) => {
        if (data.type === 'effect-start' && data.effect?.type === 'publication') {
          const e = data.effect;
          const gesture = gestures.get(e.id);
          if (!gesture || !(gesture.pressUs <= gesture.releaseUs)) return;
          pending.set(data.id,{effect:e,frames:new Int16Array(e.pcm.length),sampleCount:0});
        } else if (data.type === 'pcm' && pending.has(data.id)) {
          const record = pending.get(data.id);
          record.frames.set(data.pcm,data.offset);
          record.sampleCount += data.pcm.length;
        } else if (data.type === 'effect-end' && pending.has(data.id)) {
          const {effect:e,frames,sampleCount} = pending.get(data.id);
          pending.delete(data.id);
          if (sampleCount !== frames.length) throw Error('startup PCM witness lost a packet');
          let binary = '';
          for (const byte of new Uint8Array(frames.buffer)) binary += String.fromCharCode(byte);
          const firstTimestampUs = e.rawCapture?.firstTimestampUs ?? e.sourceFirstTimestampUs;
          runs.push({sourceIdsAtStart:[src.get(e.source)], pcm:btoa(binary), first:e.first,
            startReport:{droppedAtStart:e.first,
              firstRecord:e.first===0 ? {timestampUs:firstTimestampUs} : null,
              sourceFirstTimestampsUs:[firstTimestampUs]}});
        }
      });
      return worker;
    },
  });
  window.__ledgerCaptureBoundary = {events,runs};
})();
"""


def _dict(value: object, label: str) -> dict[str, object]:
    assert isinstance(value, dict), f"{label} is not an object"
    raw = cast("dict[object, object]", value)
    assert all(isinstance(key, str) for key in raw), f"{label} has a non-string key"
    return cast("dict[str, object]", raw)


def _list(value: object, label: str) -> list[object]:
    assert isinstance(value, list), f"{label} is not a list"
    return cast("list[object]", value)


def _prepare_source(app: AppHarness) -> None:
    clips = [ramp_wav(_A_SAMPLES, 0), ramp_wav(_B_SAMPLES, _B_OFFSET)]
    app.page.evaluate("clips => window.__ac1BeginPrepare(clips)", clips)
    app.page.wait_for_function(
        "() => window.__ac1Probe.preparation.done", timeout=_WAIT_MS
    )
    preparation = _dict(
        app.page.evaluate("() => window.__ac1Probe.preparation"),
        "source preparation",
    )
    assert preparation.get("error") is None, preparation
    app.page.evaluate("() => window.__ac1ReleaseOffers()")


# Needs the track processor: the extension covers its construction only.
@pytest.mark.mstp
@pytest.mark.parametrize("stall_position", ["browser_hold", "before_construction"])
def test_mstp_startup_extension_only_covers_browser_construction(
    app: AppHarness, stall_position: StallPosition
) -> None:
    """The same 100 ms hold passes inside MSTP construction and fails before it."""
    stall_probe = _STALL_PROBE.replace(
        "__AC1_STALL_POSITION__", json.dumps(stall_position)
    )
    app.page.add_init_script(
        stall_probe + "\n" + AC1_PROBE + "\n" + CAPTURE_BOUNDARY_PROBE + "\n" + _LEDGER_OBSERVER
    )
    app.reopen()
    try:
        app.hang("/api/offer")
        _prepare_source(app)
        app.page.evaluate(
            """(arm) => {
              window.__ac1CaptureBoundaryOpen(arm);
              window.__ac1StartSourceReleaseContract();
              window.__ac1TrackBoundaryConnection(
                startConversation({ newSession: true }),
              );
              window.__ac1CaptureBoundaryPointerDown();
            }""",
            stall_position,
        )
        try:
            app.page.wait_for_function(
                """() => window.__ac1CaptureBoundarySnapshot().pointerReleaseOrdinal !== null
                  && window.__ledgerCaptureBoundary.runs.length > 0""",
                timeout=_WAIT_MS,
            )
        except PlaywrightTimeoutError:
            diagnostic = app.page.evaluate("""() => ({
              calls:window.__mstpHoldCalls,clockOutcomes:window.__heldClockOutcomes,
              activeKind:captureGraph?.kind??null,standbyKind:captureStandbyGraph?.kind??null,
              workletPinned:captureWorkletPinned,turnState:Turn.state,
              boundary:window.__ac1CaptureBoundarySnapshot(),
            })""")
            print(
                "STARTUP_CLOCK_INTERACTION " + json.dumps(diagnostic, sort_keys=True),
                flush=True,
            )
            raise
        print(
            "STARTUP_CLOCK_INTERACTION "
            + json.dumps(
                app.page.evaluate("""() => ({
          calls:window.__mstpHoldCalls,clockOutcomes:window.__heldClockOutcomes,
          workletPinned:captureWorkletPinned,activeKind:captureGraph?.kind??null,
        })"""),
                sort_keys=True,
            ),
            flush=True,
        )
        boundary = _dict(
            app.page.evaluate("() => window.__ac1CaptureBoundarySnapshot()"),
            "capture boundary",
        )
        ledger_boundary = _dict(
            app.page.evaluate("() => window.__ledgerCaptureBoundary"), "ledger trace",
        )
        runs = _list(ledger_boundary.get("runs"), "ledger runs")
        assert len(runs) == 1, runs
        run = _dict(runs[0], "ledger run")
        events = _list(ledger_boundary.get("events"), "ledger source events")
        assert run is not None, boundary
        assert app.page.evaluate("() => window.__therapyCaptureKind") == "mstp"
        extension = mstp_startup_extension(events, run)
        encoded = run.get("pcm")
        assert isinstance(encoded, str), "selected capture run has no PCM"
        reading = startup_oracle(
            decode_pcm(encoded),
            _A_SAMPLES,
            _B_OFFSET,
            _B_SAMPLES,
            startup_extension_samples=extension["samples"],
        )
        print(
            "AC1_STARTUP_EXTENSION_DOM "
            + json.dumps(
                {"stall_position": stall_position, **extension, "oracle": reading},
                sort_keys=True,
            ),
            flush=True,
        )

        prefix_lost = reading["prefix_lost"]
        assert isinstance(prefix_lost, int)
        assert not isinstance(prefix_lost, bool)
        assert prefix_lost > 800, reading
        assert reading["startup_extension_samples"] == extension["samples"]
        if stall_position == "browser_hold":
            assert extension["samples"] >= 1_600, extension
            assert reading["passed"] is True, reading
        else:
            # Only the construction the test measured, never the stall before it.
            construction = math.ceil(cast("float", extension["construction_ms"]) * 16)
            assert extension["samples"] <= construction + _CONSTRUCTION_SLACK_SAMPLES, extension
            conjuncts = _dict(reading["conjuncts"], "oracle conjuncts")
            assert conjuncts["prefix_within_startup"] is False, reading
            assert reading["passed"] is False, reading
    finally:
        app.page.evaluate("() => disconnectVoice()")
