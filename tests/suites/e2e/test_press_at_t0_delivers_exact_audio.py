"""AC-1: a press at conversation T+0 delivers its exact captured PCM.

The delivering press lands as soon as the microphone attaches. A press made before
the microphone exists is kept only as an unsent `late_source` draft (R138c).
"""

from __future__ import annotations

import base64
import binascii
import hashlib
import io
import json
import os
import struct
import uuid
import wave
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Protocol, TypedDict, cast

import pytest
from playwright.sync_api import Page
from playwright.sync_api import TimeoutError as PlaywrightTimeoutError

from tests.utils import container_files
from tests.utils.ac1_release import (
    MONITOR_UNMATCHED,
    print_release_witness,
    release_drain_checks,
    release_witness,
)
from tests.utils.capture_attribution import attribute_capture_loss
from tests.utils.gate_void import declare_void
from tests.utils.ramp_clips import (
    SOURCE_BUFFER_SAMPLES,
    STARTUP_WINDOW_SAMPLES,
    locate_with_whole_buffer_inserts,
    producer_exactness,
)
from tests.utils.source_delivery_witness import (
    SOURCE_DELIVERY_WITNESS_JS,
    SourceDeliveryVerdict,
    declare_void_stimulus,
    judge_source_delivery,
)

pytestmark = pytest.mark.e2e

_AUDIO_DIR = Path(__file__).resolve().parents[2] / "data" / "audio"
_RATE = 16_000
#: Conjuncts read from the producer's own PCM; not applicable where the probe cannot observe it.
_PRODUCER_CONJUNCTS = (
    "mic_worklet_built",
    "mic_worklet_started",
    "mic_worklet_emitted_pcm",
    "app_observed_b_tail",
    "worklet_provenance",
    "wire_matches_worklet",
    "worklet_contains_exact_source",
    "worklet_has_only_boundary_quiet",
)
_FRAME_SAMPLES = 160
_GAP_SAMPLES = 1_600
_TERMINATION_CEILING_MS = 120_000
_GATE_MAX_CHARS = 16_384
_VOID_STIMULUS_DIR = Path(__file__).parents[3] / ".e2e-tmp" / "void-stimulus"
#: The producer's PCM over the judged span, kept per run so a verdict can be replayed.
_PRODUCER_PCM_DIR = Path(__file__).parents[3] / ".e2e-tmp" / "ac1-producer-pcm"
# What an upstream loss can explain (spec ruling 2026-11-08 (1)): the conjuncts
# that compare captured audio with a source that never arrived whole. Any other
# conjunct already false when the void is declared makes the run RED.
_UPSTREAM_LOSS_EXPLAINS = {
    "app_observed_b_tail": (
        "upstream_loss: the source lost B's samples before the app could match them"
    ),
    "worklet_contains_exact_source": (
        "upstream_loss: the worklet captured a source that was never delivered whole"
    ),
    "wire_contains_exact_source": (
        "upstream_loss: the wire carries the worklet's capture of that source"
    ),
}


class _CarrierPair(TypedDict):
    """Privacy-safe identity and relay evidence for the selected ICE pair."""

    local_type: str
    remote_type: str
    local_protocol: str
    remote_protocol: str


class _Transmission(TypedDict):
    """One complete observed-order audio_turn transmission."""

    turn_id: str
    phases: list[str]
    seq: list[int]
    pcm: bytes
    chunk_count: int
    worklet_chunk_count: int
    peer_index: int
    channel_index: int
    carrier_pairs: list[_CarrierPair]


class _GateState(TypedDict):
    """Whether valid source input reached the AC assertion window."""

    evaluated: bool


class _ProtocolError(ValueError):
    """The raw ordered wire did not satisfy the audio-turn protocol."""


class _GateAssertionFailure(AssertionError):
    """The binding assertion failed after its evidence marker was emitted."""


class _WaitUntil(Protocol):
    def __call__(self, predicate: Callable[[], bool], timeout: float = 3.0) -> None: ...


_PROBE = r"""
(() => {
  const RATE = 16000;
  const FRAME = 160;
  const GAP = 1600;
  const SOURCE_BUFFER_SAMPLES = 160;
  const MAX_INSERT_BUFFERS = 2;
  // One dropped source buffer is reportable (spec Decisions 2026-10-29).
  const MAX_REPORTED_DROPS = 1;
  const STARTUP_WINDOW_SAMPLES = 800;
  const ANCHOR_SAMPLES = 320;
  const MONITOR_DRAIN_SAMPLES = 4096;
  const MAX_MONITOR_PCM_SAMPLES = 256000;
  const MAX_MONITOR_POSITIONS = 64;
  const LIMITS = Object.freeze({
    sent: 512,
    received: 256,
    workletNodes: 16,
    workletRuns: 16,
    workletChunks: 2048,
    workletCommands: 64,
    ledgerInputs: 32,
    ledgerTimeline: 256,
    peers: 16,
    channels: 32,
    voiceEvents: 16,
    voiceErrors: 16,
    mutations: 2048,
    monitorPcmSamples: MAX_MONITOR_PCM_SAMPLES,
  });
  const AudioContextClass = window.AudioContext || window.webkitAudioContext;
  if (!AudioContextClass) throw new Error("Web Audio is unavailable");

  const sourceContext = new AudioContextClass({ sampleRate: RATE });
  const destination = sourceContext.createMediaStreamDestination();
  const NativeAudioWorkletNode = window.AudioWorkletNode;
  const NativeInt16Array = window.Int16Array;
  const NativeUint8Array = window.Uint8Array;
  const nativeInt16Set = NativeInt16Array.prototype.set;
  const nativeBtoa = window.btoa.bind(window);
  const workletObjects = new WeakSet();
  const derivedBuffers = new WeakMap();
  const pendingDerivedBinaries = new Map();
  const workletEncodedPayloads = new Map();
  const sentChunkProvenance = new Map();
  const mediaSourcesByContext = new WeakMap();
  const captureSourceContexts = new WeakSet();
  const peerConnections = [];
  const peerIndexes = new WeakMap();
  let offerHoldArmed = true;
  let releaseOffers = [];
  let observer = null;
  let expected = null;
  let expectedA = null;
  let expectedAPrefix = null;
  let expectedB = null;
  let expectedBPrefix = null;
  let monitorPcm = null;
  let monitorPcmWritten = 0;
  // KMP state for one online match, plus the sink glitches it tolerated.
  const newMatch = (dropBudget, reportDropsAfter) => ({
    matched: 0,
    insertZeros: 0,
    inserts: 0,
    heldZeros: 0,
    drops: [],
    // Expected-index positions of the tolerated inserts (with their zero runs) and drops.
    insertAt: [],
    dropAt: [],
    dropBudget,
    reportDropsAfter,
  });
  const appDropBudget = { reported: 0 };
  const appAMatch = newMatch(appDropBudget, STARTUP_WINDOW_SAMPLES);
  const appBMatch = newMatch(appDropBudget, -1);
  const advanceMatch = (state, sample, target, prefix, onBreak, run) => {
    while (state.matched > 0 && sample !== target[state.matched]) {
      if (onBreak) onBreak(state.matched, sample, run);
      state.matched = prefix[state.matched - 1];
    }
    if (sample === target[state.matched]) state.matched += 1;
    if (state.matched !== target.length) return false;
    state.matched = prefix[state.matched - 1];
    return true;
  };
  // One or two whole 10 ms source buffers of zeros mid-match are browser sink
  // underrun inserts (spec Decisions 2026-10-27): count them and keep matching.
  // Any other zero run is replayed through the plain match and breaks it.
  const stepMatch = (state, sample, target, prefix, onBreak) => {
    if (state.matched > 0 && sample === 0 && target[state.matched] !== 0
        && state.insertZeros < MAX_INSERT_BUFFERS * SOURCE_BUFFER_SAMPLES) {
      state.insertZeros += 1;
      return false;
    }
    if (state.insertZeros > 0) {
      const held = state.insertZeros;
      state.insertZeros = 0;
      if (held <= MAX_INSERT_BUFFERS * SOURCE_BUFFER_SAMPLES
          && held % SOURCE_BUFFER_SAMPLES === 0
          && sample === target[state.matched]) {
        state.inserts += held / SOURCE_BUFFER_SAMPLES;
        state.insertAt.push({ at: state.matched, held });
      } else {
        state.heldZeros = held;
        for (let index = 0; index < held; index += 1) {
          if (advanceMatch(state, 0, target, prefix, onBreak, index + 1)) return true;
        }
      }
    }
    // A drop only where the sample breaks the match, as the ruled offline matcher takes one:
    // a sample that also continues the match is not a drop (B's opening silence, run 6).
    if (state.matched > state.reportDropsAfter
        && sample !== target[state.matched]
        && state.dropBudget.reported < MAX_REPORTED_DROPS
        && state.matched + SOURCE_BUFFER_SAMPLES < target.length
        && sample === target[state.matched + SOURCE_BUFFER_SAMPLES]) {
      state.drops.push(`drop${SOURCE_BUFFER_SAMPLES}@${state.matched}`);
      state.dropAt.push(state.matched);
      state.matched += SOURCE_BUFFER_SAMPLES;
      state.dropBudget.reported += 1;
    }
    return advanceMatch(state, sample, target, prefix, onBreak, 0);
  };
  let source = null;
  let releasePointer = null;
  let releaseScheduled = false;
  let observerCalibrationActive = false;
  let observationOrdinal = 0;
  const markObservation = () => {
    observationOrdinal += 1;
    return observationOrdinal;
  };
  // A press held for the capture source runs once the page's task that handed the source over
  // has returned: the first moment a user could press a microphone already attached.
  let pressOnAttach = null;
  let renderInputDelayMs = 0;
  const noteSourceAttached = (count = 1) => {
    probe.capture.sourceAttachments += count;
    if (probe.scenario.started && probe.scenario.sourceAttachedAtMs === null) {
      probe.scenario.sourceAttachedAtMs = performance.now();
    }
    const press = pressOnAttach;
    pressOnAttach = null;
    if (press) queueMicrotask(press);
  };

  const probe = {
    sourceStartFrame: null,
    offerHeldCount: 0,
    offerReleased: false,
    channels: [],
    peers: [],
    sent: [],
    audioTurnSendAttempts: 0,
    audioTurnNativeSendFailures: 0,
    audioTurnObservationErrors: 0,
    received: [],
    workletNodes: [],
    workletRuns: [],
    ledgerInputs: [],
    ledgerTimeline: [],
    capture: {
      mediaRequests: 0,
      mediaResolved: 0,
      liveAudioTracks: 0,
      sourceAttachments: 0,
      renderAttachedAtMs: [],
      ledgerHosts: [],
      inputBarriers: 0,
      lastInputBarrierAt: null,
      // The page-read protocol's per-frame traffic: counted, not listed in the timeline.
      pageRead: {
        frame: 0, idle: 0, "discard-counter": 0, "frame-ack": 0,
        "native-block": 0, "frame-mapping": 0,
      },
      workerErrors: [],
    },
    monitor: {
      chunks: 0,
      samples: 0,
      // Monitor sample count when the scenario started: the fast-fail bound's origin.
      startSamples: null,
      anchorAt: null,
      // The first exact-anchor reset after progress: where the monitor broke the anchor.
      anchorBreak: null,
      silenceSamples: 0,
      silenceWitnessed: false,
      fullMatchAt: null,
      // Monitor sample count when the tolerant full match completed: the stimulus's end.
      fullMatchCompletedAt: null,
      insertPositions: [],
      dropPositions: [],
      positionsOmitted: 0,
      unmatchedAt: null,
      // Where the stream diverged when no full match came: the longest run of
      // expected samples seen, and the first sample that broke it.
      expectedSamples: null,
      longestPartialMatch: 0,
      longestPartialBrokeAt: null,
      // The raw samples around that break, so a hole proves what broke it.
      breakWindow: null,
      reportedInserts: 0,
      reportedDrops: [],
      tailQuietSamples: 0,
      drainComplete: false,
    },
    scenario: {
      started: false,
      appReportedInserts: 0,
      appReportedDrops: [],
      pointerDown: false,
      captureKindAtPress: null,
      sourceAttachedAtMs: null,
      renderInputDelayMs: null,
      sourceAStarted: false,
      sourceBScheduled: false,
      sourceBEnded: false,
      appSamples: 0,
      appAMatchAt: null,
      appBMatchAt: null,
      releaseBoundary: null,
      appSamplesAtRelease: null,
      monitorSamplesAtRelease: null,
      releaseTargetSamples: null,
      pointerReleased: false,
      voiceEnded: false,
      cancelled: null,
      client: null,
      pressAtMs: null,
      error: null,
    },
    window: {
      openedAt: null,
      sessionNewAt: null,
      pointerDownAt: null,
      sourceAAt: null,
      sourceBAt: null,
      sourceBEndedAt: null,
      appACompleteAt: null,
      monitorCompleteAt: null,
      appBCompleteAt: null,
      pointerReleasedAt: null,
      offersReleasedAt: null,
      terminalAt: null,
    },
    voiceEvents: [],
    voiceErrors: [],
    sourceReleasePointerUps: 0,
    preparation: { done: false, error: null, result: null },
    observerCalibration: null,
    mutations: [],
    overflow: Object.fromEntries(Object.keys(LIMITS).map((key) => [key, 0])),
  };
  window.__ac1Probe = probe;
  const appendBounded = (items, value, key) => {
    if (items.length < LIMITS[key]) items.push(value);
    else probe.overflow[key] += 1;
  };
  window.__ac1AnyOverflow = () => Object.values(probe.overflow).some((value) => value > 0);
  const recordVoiceError = (value) => {
    appendBounded(
      probe.voiceErrors,
      String(value?.message || value?.reason?.message || value?.reason || value).slice(0, 240),
      "voiceErrors",
    );
  };
  window.addEventListener("error", recordVoiceError);
  window.addEventListener("unhandledrejection", recordVoiceError);

  const fullWorkletCoverage = (record) => {
    if (!record || !record.allWorklet) return false;
    const ranges = [...record.ranges].sort((left, right) => left[0] - right[0]);
    let cursor = 0;
    for (const [start, end] of ranges) {
      if (start !== cursor || end <= start) return false;
      cursor = end;
    }
    return cursor === record.totalSamples;
  };

  NativeInt16Array.prototype.set = function (source, offset = 0) {
    const result = nativeInt16Set.call(this, source, offset);
    const fromWorklet = workletObjects.has(source);
    let record = derivedBuffers.get(this.buffer);
    if (fromWorklet || record) {
      record ||= {
        allWorklet: true,
        ranges: [],
        totalSamples: this.buffer.byteLength / NativeInt16Array.BYTES_PER_ELEMENT,
      };
      record.allWorklet = record.allWorklet && fromWorklet;
      const start = this.byteOffset / NativeInt16Array.BYTES_PER_ELEMENT + offset;
      record.ranges.push([start, start + source.length]);
      derivedBuffers.set(this.buffer, record);
    }
    return result;
  };

  window.Uint8Array = new Proxy(NativeUint8Array, {
    construct(target, args) {
      const view = Reflect.construct(target, args, target);
      const record = args[0] instanceof ArrayBuffer
        ? derivedBuffers.get(args[0])
        : null;
      if (fullWorkletCoverage(record)) {
        let binary = "";
        for (let index = 0; index < view.length; index += 1) {
          binary += String.fromCharCode(view[index]);
        }
        pendingDerivedBinaries.set(
          binary,
          (pendingDerivedBinaries.get(binary) || 0) + 1,
        );
      }
      return view;
    },
  });

  window.btoa = (binary) => {
    const encoded = nativeBtoa(binary);
    const pending = pendingDerivedBinaries.get(binary) || 0;
    if (pending === 1) pendingDerivedBinaries.delete(binary);
    else if (pending > 1) pendingDerivedBinaries.set(binary, pending - 1);
    if (pending > 0) {
      workletEncodedPayloads.set(
        encoded,
        (workletEncodedPayloads.get(encoded) || 0) + 1,
      );
    }
    return encoded;
  };

  const prefixFor = (samples) => {
    const prefix = new Uint32Array(samples.length);
    for (let index = 1, matched = 0; index < samples.length; index += 1) {
      while (matched > 0 && samples[index] !== samples[matched]) matched = prefix[matched - 1];
      if (samples[index] === samples[matched]) matched += 1;
      prefix[index] = matched;
    }
    return prefix;
  };
  // The stimulus's end in monitor samples: where the insert-tolerant full match
  // completed (inserts and drops already counted), else the exact anchor's nominal
  // end; the full match stays reported, never required, while the anchor stands.
  const releaseBasis = () => {
    const monitor = probe.monitor;
    if (monitor.fullMatchCompletedAt !== null) {
      return {
        end: monitor.fullMatchCompletedAt,
        boundary: monitor.anchorAt === null
          ? "monitor_count_drain_tolerant"
          : "monitor_count_drain",
      };
    }
    if (monitor.anchorAt !== null) {
      return { end: monitor.anchorAt + expected.length, boundary: "monitor_count_drain" };
    }
    return null;
  };
  const maybeReleasePointer = () => {
    if (releaseScheduled || !releasePointer) return;
    if (!probe.scenario.sourceBEnded || probe.scenario.error !== null) return;
    const basis = releaseBasis();
    if (basis === null) {
      // Neither match two drains past the stimulus's length: the monitor cannot time it.
      if (probe.monitor.samples >= probe.monitor.startSamples
          + expected.length + 2 * MONITOR_DRAIN_SAMPLES) {
        probe.scenario.error = "monitor_unmatched";
        probe.monitor.unmatchedAt = probe.monitor.samples;
      }
      return;
    }
    if (probe.monitor.samples < basis.end + MONITOR_DRAIN_SAMPLES) return;
    releaseScheduled = true;
    queueMicrotask(() => {
      releasePointer();
      probe.scenario.releaseBoundary = basis.boundary;
      probe.scenario.appSamplesAtRelease = probe.scenario.appSamples;
      probe.scenario.monitorSamplesAtRelease = probe.monitor.samples;
      probe.scenario.releaseTargetSamples = MONITOR_DRAIN_SAMPLES;
      probe.scenario.pointerReleased = true;
      probe.window.pointerReleasedAt = markObservation();
    });
  };
  const noteAppPcm = (chunk) => {
    if (!probe.scenario.started) return;
    if (!expectedA || !expectedAPrefix || !expectedB || !expectedBPrefix) return;
    for (const sample of chunk) {
      probe.scenario.appSamples += 1;
      if (probe.scenario.appAMatchAt === null
          && stepMatch(appAMatch, sample, expectedA, expectedAPrefix)) {
        probe.scenario.appAMatchAt = probe.scenario.appSamples - expectedA.length
          - SOURCE_BUFFER_SAMPLES * appAMatch.inserts
          + SOURCE_BUFFER_SAMPLES * appAMatch.drops.length;
        probe.scenario.appReportedInserts += appAMatch.inserts;
        probe.scenario.appReportedDrops.push(...appAMatch.drops);
        probe.window.appACompleteAt = markObservation();
      }
      if (probe.scenario.appBMatchAt === null
          && stepMatch(appBMatch, sample, expectedB, expectedBPrefix)) {
        probe.scenario.appBMatchAt = probe.scenario.appSamples - expectedB.length
          - SOURCE_BUFFER_SAMPLES * appBMatch.inserts
          + SOURCE_BUFFER_SAMPLES * appBMatch.drops.length;
        probe.scenario.appReportedInserts += appBMatch.inserts;
        probe.scenario.appReportedDrops.push(...appBMatch.drops);
        probe.window.appBCompleteAt = markObservation();
      }
    }
  };

  const createMediaStreamSource = AudioContextClass.prototype.createMediaStreamSource;
  AudioContextClass.prototype.createMediaStreamSource = function (stream) {
    const source = createMediaStreamSource.call(this, stream);
    if (captureSourceContexts.has(this)) noteSourceAttached();
    const records = mediaSourcesByContext.get(this) || [];
    records.push({ stream });
    mediaSourcesByContext.set(this, records);
    return source;
  };

  // The page records the capture v62 worklet's port handoff. PCM is observed in the worker.
  const observeRenderNode = (node, context) => {
    captureSourceContexts.add(context);
    const nodeRecord = {
      processor: "capture-render",
      sampleRate: context?.sampleRate,
      contextState: context?.state || null,
      commands: [],
    };
    appendBounded(probe.workletNodes, nodeRecord, "workletNodes");
    const post = node.port.postMessage.bind(node.port);
    let delayedCommands = null;
    node.port.postMessage = (message, transfer) => {
      const handoff = message?.port instanceof MessagePort;
      const command = handoff ? "port" : message?.end ? "end" : message?.flush ? "flush"
        : String(message).slice(0, 40);
      appendBounded(nodeRecord.commands, command, "workletCommands");
      if (handoff && renderInputDelayMs && !delayedCommands) {
        const requestedAt = performance.now();
        const delayMs = renderInputDelayMs;
        renderInputDelayMs = 0;
        // A quiet room still has nonzero input when the late source opens.
        const floor = sourceContext.createConstantSource();
        floor.offset.value = -2 / 0x8000;
        floor.connect(destination);
        floor.start();
        delayedCommands = [];
        setTimeout(() => {
          const commands = delayedCommands;
          delayedCommands = null;
          const attachedAt = performance.now();
          probe.capture.renderAttachedAtMs.push(attachedAt);
          probe.scenario.renderInputDelayMs = attachedAt - requestedAt;
          for (const [queued, transfers] of commands) post(queued, transfers);
          startSources();
          floor.stop(sourceContext.currentTime + 0.02);
        }, delayMs);
      }
      if (delayedCommands) {
        delayedCommands.push([message, transfer]);
        return;
      }
      if (handoff) probe.capture.renderAttachedAtMs.push(performance.now());
      return post(message, transfer);
    };
    return node;
  };
  // Install before the v62 worker module runs so both render paths report PCM before the ledger.
  const V62_WORKER_OBSERVER = [
    "const portHandler = Object.getOwnPropertyDescriptor(MessagePort.prototype, 'onmessage');",
    "let scope = self;",
    "while (!Object.getOwnPropertyDescriptor(scope, 'onmessage')) scope = Object.getPrototypeOf(scope);",
    "const scopeHandler = Object.getOwnPropertyDescriptor(scope, 'onmessage');",
    "let runs = 0;",
    // Native blocks carry positions. Their PCM reaches the ledger after the worker joins
    // those positions with the native stream, before the ledger cuts it into turns.
    "const nativeRuns = new Map();",
    "const accept = TurnLedger.prototype.accept;",
    "TurnLedger.prototype.accept = function (event) {",
    "  const {type, source} = event;",
    "  if (type === 'attach' && event.nativeFrames) nativeRuns.set(source, runs++);",
    "  const run = nativeRuns.get(source);",
    "  if (run !== undefined && type === 'read') {",
    "    const pcm = event.pcm.slice();",
    "    self.postMessage({type: 'probe-render-batch', run, lastStampMs: null, pcm}, [pcm.buffer]);",
    "  } else if (run !== undefined && type === 'eof') {",
    "    nativeRuns.delete(source);",
    "    self.postMessage({type: 'probe-render-end', run});",
    "  }",
    "  return accept.call(this, event);",
    "};",
    "const observePort = (port) => {",
    "  const run = runs++;",
    "  Object.defineProperty(port, 'onmessage', {configurable: true,",
    "    get() { return portHandler.get.call(port); },",
    "    set(handler) {",
    "      portHandler.set.call(port, handler && ((event) => {",
    "        const data = event.data;",
    "        if (data && data.type === 'render-batch') {",
    "          const pcm = data.pcm.slice(0, data.protocolVersion === 4 ? data.samples : data.filled * 128);",
    "          self.postMessage({type: 'probe-render-batch', run, arrivedAtMs: Date.now(),",
    "            lastStampMs: data.protocolVersion === 4 ? null : data.stamps[data.filled - 1], pcm}, [pcm.buffer]);",
    "        } else if (data && data.type === 'render-end') self.postMessage({type: 'probe-render-end', run});",
    "        return handler.call(port, event);",
    "      }));",
    "    }});",
    "};",
    "Object.defineProperty(self, 'onmessage', {configurable: true,",
    "  get() { return scopeHandler.get.call(self); },",
    "  set(handler) {",
    "    scopeHandler.set.call(self, handler && ((event) => {",
    "      if (event.data && event.data.type === 'attach' && event.data.port instanceof MessagePort) observePort(event.data.port);",
    "      return handler.call(self, event);",
    "    }));",
    "  }});",
  ].join("\n");
  const observedV62Worker = (target, args) => {
    const moduleUrl = (source) => URL.createObjectURL(new Blob([source], { type: "text/javascript" }));
    const real = new URL(String(args[0]), location.href).href;
    const ledger = new URL("turn-ledger.js", real).href;
    const observer = "import {TurnLedger} from " + JSON.stringify(ledger) + ";\n" + V62_WORKER_OBSERVER;
    const shim = moduleUrl("import " + JSON.stringify(moduleUrl(observer)) + ";\nimport "
      + JSON.stringify(real) + ";\n");
    const worker = Reflect.construct(target, [shim, ...args.slice(1)], target);
    const runs = new Map();
    // Which host ran the capture core, as the core itself reports it.
    worker.addEventListener("error", (event) => {
      probe.capture.workerErrors.push(String(event.message ?? "error").slice(0, 120));
    });
    worker.addEventListener("message", ({ data }) => {
      const effect = data?.type === "effect" || data?.type === "effect-start" ? data.effect : null;
      if (effect?.type === "frame-ack") probe.capture.pageRead["frame-ack"] += 1;
      else if (effect && !["level", "detector", "capture-live", "checkpoint"].includes(effect.type)) {
        appendBounded(probe.ledgerTimeline, {
          at: performance.now(), dir: "out", type: effect.type, id: effect.id ?? null,
          reason: effect.reason ?? effect.name ?? null,
        }, "ledgerTimeline");
      }
      if (data?.type === "effect" && data.effect?.type === "diagnostic"
        && data.effect.name === "capture.ledger_host") {
        probe.capture.ledgerHosts.push(String(data.effect.host));
      }
      if (data?.type !== "probe-render-batch" && data?.type !== "probe-render-end") return;
      let run = runs.get(data.run);
      if (!run) {
        run = { chunks: [], done: false, pcmMessages: 0, arrivalLagMs: [] };
        runs.set(data.run, run);
        appendBounded(probe.workletRuns, run, "workletRuns");
      }
      if (data.type === "probe-render-end") {
        run.done = true;
        return;
      }
      appendBounded(run.chunks, data.pcm, "workletChunks");
      // Frame positions in protocol 4 are not wall-clock timestamps.
      if (data.lastStampMs !== null) {
        appendBounded(run.arrivalLagMs, data.arrivedAtMs - data.lastStampMs, "workletChunks");
      }
      run.pcmMessages += 1;
      noteAppPcm(data.pcm);
    });
    return observeLedgerWorker(worker);
  };
  // The v62 capture worker: the gesture inputs the page posts to its ledger, in order.
  const observeLedgerWorker = (worker) => {
    const post = worker.postMessage.bind(worker);
    worker.postMessage = (message, ...rest) => {
      if (Object.hasOwn(probe.capture.pageRead, message?.type)
          && !(message.type === "frame-mapping" && message.id != null)) {
        probe.capture.pageRead[message.type] += 1;
      }
      else if (message?.type && ![
            "read", "give-back", "pcm-accepted", "level-accepted", "input-barrier", "checkpoint-ack",
          ].includes(message.type)) {
        appendBounded(probe.ledgerTimeline, {
          at: performance.now(), dir: "in", type: message.type, id: message.id ?? null,
          granted: message.granted ?? null,
        }, "ledgerTimeline");
      }
      // The input barrier advances once per frame: counted, with its last time, not listed.
      if (message?.type === "input-barrier") {
        probe.capture.inputBarriers += 1;
        probe.capture.lastInputBarrierAt = performance.now();
      }
      // A source handed to the v62 worker: a track-processor stream or a render port.
      if (message?.type === "attach" && (message.readable || message.port)) {
        noteSourceAttached();
      }
      if (["arm", "late-input", "promote", "release", "cancel"].includes(message?.type)) {
        appendBounded(probe.ledgerInputs, {
          type: message.type,
          id: message.id ?? null,
          mode: message.mode ?? null,
          replayed: message.replayed === true,
        }, "ledgerInputs");
        if (probe.scenario.started && (message.type === "release" || message.type === "cancel")) {
          probe.scenario.voiceEnded = true;
          probe.scenario.cancelled = message.type === "cancel";
        }
      }
      return post(message, ...rest);
    };
    return worker;
  };

  window.AudioWorkletNode = new Proxy(NativeAudioWorkletNode, {
    construct(target, args) {
      const node = Reflect.construct(target, args, target);
      if (args[1] === "capture-render") return observeRenderNode(node, args[0]);
      if (args[1] !== "mic-capture") return node;
      const context = args[0];
      const sources = mediaSourcesByContext.get(context) || [];
      if (!captureSourceContexts.has(context)) {
        captureSourceContexts.add(context);
        if (sources.length) noteSourceAttached(sources.length);
      }
      const nodeRecord = {
        processor: args[1],
        sampleRate: context?.sampleRate,
        contextState: context?.state || null,
        commands: [],
      };
      appendBounded(probe.workletNodes, nodeRecord, "workletNodes");
      let activeRun = null;
      const postMessage = node.port.postMessage.bind(node.port);
      node.port.postMessage = (message, ...rest) => {
        const command = String(message).slice(0, 40);
        appendBounded(nodeRecord.commands, command, "workletCommands");
        if (message === "start") {
          activeRun = { chunks: [], done: false, pcmMessages: 0 };
          appendBounded(probe.workletRuns, activeRun, "workletRuns");
        }
        return postMessage(message, ...rest);
      };
      node.port.addEventListener("message", (event) => {
        if (event.data instanceof NativeInt16Array) {
          workletObjects.add(event.data);
          if (activeRun) {
            appendBounded(activeRun.chunks, event.data, "workletChunks");
            activeRun.pcmMessages += 1;
            noteAppPcm(event.data);
          }
        } else if (event.data?.done && activeRun) {
          activeRun.done = true;
          activeRun = null;
        }
      });
      return node;
    },
  });

  // The track-processor producer reports into the same records: its worker is
  // the capture node (emitting 16 kHz PCM), each `start` opens a run, and its
  // batches are the app's PCM, provenance included.
  const cloneOrigins = new WeakMap();
  const readableTracks = new WeakMap();
  // A page that reads its own processor posts `attach` without a stream, in
  // the block that built it.
  let unattachedReadable = null;
  const nativeClone = MediaStreamTrack.prototype.clone;
  MediaStreamTrack.prototype.clone = function (...args) {
    const clone = Reflect.apply(nativeClone, this, args);
    cloneOrigins.set(clone, cloneOrigins.get(this) || this);
    return clone;
  };
  if (window.MediaStreamTrackProcessor) {
    window.MediaStreamTrackProcessor = new Proxy(window.MediaStreamTrackProcessor, {
      construct(target, args) {
        const processor = Reflect.construct(target, args, target);
        if (args[0]?.track) readableTracks.set(processor.readable, args[0].track);
        unattachedReadable = processor.readable;
        return processor;
      },
    });
  }
  window.Worker = new Proxy(window.Worker, {
    construct(target, args) {
      if (String(args[0] ?? "").includes("/capture-v62/mic-capture-worker.js")) {
        return observedV62Worker(target, args);
      }
      const worker = Reflect.construct(target, args, target);
      if (!String(args[0] ?? "").includes("mic-capture-worker.js")) return worker;
      const nodeRecord = {
        processor: "mic-capture",
        sampleRate: RATE,
        contextState: null,
        commands: [],
      };
      appendBounded(probe.workletNodes, nodeRecord, "workletNodes");
      const runsByProducerRun = new Map();
      const postMessage = worker.postMessage.bind(worker);
      worker.postMessage = (message, ...rest) => {
        const command = String(message?.cmd ?? "").slice(0, 40);
        if (command === "attach") {
          const clone = readableTracks.get(
            message.readable || (message.ended ? null : unattachedReadable),
          );
          unattachedReadable = null;
          const origin = clone ? cloneOrigins.get(clone) || clone : null;
          if (destination.stream.getAudioTracks().includes(origin)) {
            noteSourceAttached();
          }
        } else if (command && command !== "frame" && command !== "idle") {
          // Not the page's own frames and idle reports: the gesture's commands.
          appendBounded(nodeRecord.commands, command, "workletCommands");
        }
        if (command === "start") {
          const run = { chunks: [], done: false, pcmMessages: 0 };
          appendBounded(probe.workletRuns, run, "workletRuns");
          runsByProducerRun.set(message.run, run);
        }
        return postMessage(message, ...rest);
      };
      worker.addEventListener("message", (event) => {
        const data = event.data;
        const run = runsByProducerRun.get(data?.run) || null;
        if (data?.pcm instanceof NativeInt16Array) {
          workletObjects.add(data.pcm);
          if (run && !run.done) {
            appendBounded(run.chunks, data.pcm, "workletChunks");
            run.pcmMessages += 1;
            noteAppPcm(data.pcm);
          }
        } else if (data?.done && run) {
          run.done = true;
        }
      });
      return worker;
    },
  });

  navigator.mediaDevices.getUserMedia = async () => {
    probe.capture.mediaRequests += 1;
    const stream = destination.stream;
    probe.capture.mediaResolved += 1;
    probe.capture.liveAudioTracks = stream.getAudioTracks()
      .filter((track) => track.readyState === "live").length;
    return stream;
  };

  const nativeFetch = window.fetch.bind(window);
  window.fetch = (...args) => {
    const url = args[0]?.url || args[0] || "";
    if (!offerHoldArmed || typeof url !== "string" || !url.includes("/api/offer")) {
      return nativeFetch(...args);
    }
    probe.offerHeldCount += 1;
    return new Promise((resolve, reject) => {
      releaseOffers.push(() => nativeFetch(...args).then(resolve, reject));
    });
  };
  window.__ac1ReleaseOffers = () => {
    offerHoldArmed = false;
    probe.offerReleased = true;
    probe.window.offersReleasedAt = markObservation();
    const held = releaseOffers;
    releaseOffers = [];
    for (const release of held) release();
  };

  const NativePeerConnection = window.RTCPeerConnection;
  window.RTCPeerConnection = new Proxy(NativePeerConnection, {
    construct(target, args) {
      const configuration = {
        ...(args[0] || {}),
        iceTransportPolicy: "relay",
      };
      const peer = Reflect.construct(
        target,
        [configuration, ...args.slice(1)],
        target,
      );
      const peerIndex = peerConnections.length;
      peerConnections.push(peer);
      peerIndexes.set(peer, peerIndex);
      appendBounded(probe.peers, {
        index: peerIndex,
        iceTransportPolicy: peer.getConfiguration().iceTransportPolicy,
      }, "peers");
      return peer;
    },
  });
  const selectedPair = (peerIndex) => {
    const peer = peerConnections[peerIndex];
    const pair = peer?.sctp?.transport?.iceTransport?.getSelectedCandidatePair?.();
    if (!pair?.local || !pair?.remote) return null;
    return {
      localType: pair.local.type || null,
      remoteType: pair.remote.type || null,
      localProtocol: pair.local.protocol || null,
      remoteProtocol: pair.remote.protocol || null,
    };
  };
  const createDataChannel = NativePeerConnection.prototype.createDataChannel;
  NativePeerConnection.prototype.createDataChannel = function (...args) {
    const channel = createDataChannel.apply(this, args);
    const peerIndex = peerIndexes.get(this);
    const channelIndex = probe.channels.length;
    const channelRecord = {
      peerIndex,
      channelIndex,
      label: channel.label,
      ordered: channel.ordered,
      opened: false,
    };
    appendBounded(probe.channels, channelRecord, "channels");
    channel.addEventListener("open", () => {
      channelRecord.opened = true;
      // The ledger timeline's reference for the wait until the channel's session frame.
      appendBounded(probe.ledgerTimeline, { at: performance.now(), dir: "page", type: "channel-open" },
        "ledgerTimeline");
    });
    channel.addEventListener("message", (event) => {
      try {
        const message = JSON.parse(event.data);
        if (typeof message?.text === "string" && message.text.length > 1000) {
          probe.overflow.received += 1;
        }
        if (typeof message?.turn_id === "string" && message.turn_id.length > 128) {
          probe.overflow.received += 1;
        }
        if (String(message?.session_id || "").length > 128) {
          probe.overflow.received += 1;
        }
        appendBounded(probe.received, {
          type: String(message?.type || "").slice(0, 40),
          status: String(message?.status || "").slice(0, 40),
          turn_id: typeof message?.turn_id === "string"
            ? message.turn_id.slice(0, 128)
            : null,
          role: String(message?.role || "").slice(0, 40),
          text: typeof message?.text === "string" ? message.text.slice(0, 1000) : null,
          session_id: message?.session_id == null
            ? null
            : String(message.session_id).slice(0, 128),
          id: typeof message?.id === "number"
            ? message.id
            : typeof message?.id === "string" ? message.id.slice(0, 128) : null,
          resumed: message?.resumed === true
            ? true
            : message?.resumed === false ? false : null,
          turns: Array.isArray(message?.turns)
            ? (message.turns.length === 0 ? [] : ["nonempty"])
            : null,
          __observedAt: markObservation(),
        }, "received");
      } catch {}
    });
    const send = channel.send.bind(channel);
    channel.send = (data) => {
      let message;
      try {
        message = JSON.parse(data);
      } catch {
        return send(data);
      }
      if (message?.type === "audio_turn") {
        probe.audioTurnSendAttempts += 1;
        let record = null;
        try {
          let workletEncoded = false;
          if (message.phase === "chunk" && atob(message.pcm).length > 0) {
            const key = `${message.turn_id}:${message.seq}:${message.pcm}`;
            if (sentChunkProvenance.has(key)) {
              workletEncoded = sentChunkProvenance.get(key);
            } else {
              const available = workletEncodedPayloads.get(message.pcm) || 0;
              workletEncoded = available > 0;
              if (available === 1) workletEncodedPayloads.delete(message.pcm);
              else if (available > 1) {
                workletEncodedPayloads.set(message.pcm, available - 1);
              }
              sentChunkProvenance.set(key, workletEncoded);
            }
          }
          record = {
            type: message.type,
            phase: message.phase,
            rate: message.rate,
            seq: message.seq,
            turn_id: message.turn_id,
            pcm: message.phase === "chunk" ? message.pcm : null,
            peerIndex,
            channelIndex,
            carrierPair: selectedPair(peerIndex),
            workletEncoded: message.phase === "chunk" ? Boolean(workletEncoded) : null,
          };
        } catch {
          probe.audioTurnObservationErrors += 1;
        }
        let result;
        try {
          result = send(data);
        } catch (error) {
          probe.audioTurnNativeSendFailures += 1;
          throw error;
        }
        if (record !== null) {
          try {
            appendBounded(probe.sent, record, "sent");
          } catch {
            probe.audioTurnObservationErrors += 1;
          }
        }
        return result;
      }
      return send(data);
    };
    return channel;
  };

  for (const name of ["therapy:voice-arm", "therapy:voice-start", "therapy:voice-end"]) {
    document.addEventListener(name, (event) => {
      appendBounded(probe.voiceEvents, {
        name,
        mode: event.detail?.mode || null,
        cancelled: event.detail?.cancelled ?? null,
        observedAt: markObservation(),
      }, "voiceEvents");
    });
  }
  document.addEventListener("therapy:voice-end", (event) => {
    if (!probe.scenario.started) return;
    probe.scenario.voiceEnded = true;
    probe.scenario.cancelled = Boolean(event.detail?.cancelled);
  });

  const textOf = (node) => (node?.textContent || "").trim();
  const pendingOwner = (node) => {
    if (node instanceof Element) return node.closest("[data-voice-pending]");
    return node?.parentElement?.closest("[data-voice-pending]") || null;
  };
  const installMutationObserver = () => {
    if (!window.I18n || typeof window.I18n.t !== "function") {
      throw new Error("the shipped runtime translator is unavailable");
    }
    const waitingCopy = window.I18n.t("voiceMessageWaiting").trim();
    // Durable acceptance (92bf98d) adds "received, transcribing": progress after
    // the server's ACK, not the forbidden waiting-for-connection state.
    const allowedPendingCopy = new Set([
      window.I18n.t("voiceMessageSending").trim(),
      window.I18n.t("voiceMessageTranscribing").trim(),
      window.I18n.t("voiceMessageHeard").trim(),
    ]);
    observer = new MutationObserver((records) => {
      for (const record of records) {
        const added = [...record.addedNodes];
        const removed = [...record.removedNodes];
        const pending = new Set();
        for (const node of [...added, ...removed]) {
          if (!(node instanceof Element)) continue;
          if (node.matches("[data-voice-pending]")) pending.add(node);
          for (const bubble of node.querySelectorAll("[data-voice-pending]")) pending.add(bubble);
        }
        const owner = pendingOwner(record.target);
        if (owner) pending.add(owner);
        const pendingStates = [];
        const recordPendingCopy = (rawCopy, origin) => {
          const copy = String(rawCopy || "").trim();
          if (!copy) return;
          pendingStates.push({
            copy: copy.slice(0, 180),
            forbidden: Boolean(copy) && !allowedPendingCopy.has(copy),
            reason: allowedPendingCopy.has(copy)
              ? "allowed"
              : copy === waitingCopy ? "waiting" : "unknown_pending_copy",
            origin,
          });
        };
        for (const bubble of pending) recordPendingCopy(textOf(bubble), "current");
        if (owner) {
          for (const node of added) recordPendingCopy(textOf(node), "added");
          for (const node of removed) recordPendingCopy(textOf(node), "removed");
          if (record.type === "characterData") {
            recordPendingCopy(record.oldValue, "old_value");
            recordPendingCopy(textOf(record.target), "new_value");
          }
        }
        const changedText = [
          textOf(record.target),
          ...added.map(textOf),
          ...removed.map(textOf),
        ].join(" ");
        const sentinel = changedText.includes("ac1-observer-sentinel");
        appendBounded(probe.mutations, {
          kind: record.type,
          sentinel,
          product: !sentinel,
          waiting: pendingStates.some((state) => state.forbidden),
          pendingStates,
          text: changedText.slice(0, 180),
        }, "mutations");
      }
      if (observerCalibrationActive) {
        const states = probe.mutations.flatMap((record) => record.pendingStates);
        probe.observerCalibration = {
          sending: states.some((state) => (
            state.copy === window.I18n.t("voiceMessageSending")
            && state.reason === "allowed"
          )),
          waiting: states.some((state) => (
            state.copy === window.I18n.t("voiceMessageWaiting")
            && state.reason === "waiting"
            && state.forbidden
          )),
          heard: states.some((state) => (
            state.copy === window.I18n.t("voiceMessageHeard")
            && state.reason === "allowed"
          )),
        };
        probe.mutations.length = 0;
        observerCalibrationActive = false;
      }
    });
    observer.observe(document.body, {
      attributes: true,
      childList: true,
      characterData: true,
      characterDataOldValue: true,
      subtree: true,
    });
  };
  window.__ac1BeginObserverCalibration = () => {
    installMutationObserver();
    observerCalibrationActive = true;
    const bubble = document.createElement("div");
    bubble.hidden = true;
    bubble.dataset.voicePending = "true";
    bubble.textContent = window.I18n.t("voiceMessageSending");
    document.body.appendChild(bubble);
    bubble.textContent = window.I18n.t("voiceMessageWaiting");
    bubble.textContent = window.I18n.t("voiceMessageHeard");
    bubble.remove();
  };

  const bytesToBase64 = (pcm) => {
    const bytes = new NativeUint8Array(pcm.buffer, pcm.byteOffset, pcm.byteLength);
    let binary = "";
    for (let index = 0; index < bytes.length; index += 1) {
      binary += String.fromCharCode(bytes[index]);
    }
    return nativeBtoa(binary);
  };
  const concatenate = (chunks) => {
    const length = chunks.reduce((total, chunk) => total + chunk.length, 0);
    const joined = new NativeInt16Array(length);
    let offset = 0;
    for (const chunk of chunks) {
      nativeInt16Set.call(joined, chunk, offset);
      offset += chunk.length;
    }
    return joined;
  };
  const quantize = (samples, paddedLength) => {
    const pcm = new NativeInt16Array(paddedLength);
    for (let index = 0; index < samples.length; index += 1) {
      const sample = Math.max(-1, Math.min(1, samples[index]));
      pcm[index] = sample < 0 ? sample * 0x8000 : sample * 0x7fff;
    }
    return pcm;
  };
  const paddedBuffer = (decoded) => {
    const length = Math.ceil(decoded.length / FRAME) * FRAME;
    const buffer = sourceContext.createBuffer(1, length, RATE);
    buffer.copyToChannel(decoded.getChannelData(0), 0);
    return { buffer, pcm: quantize(buffer.getChannelData(0), length) };
  };
  const decode = async (encoded) => {
    const bytes = NativeUint8Array.from(atob(encoded), (value) => value.charCodeAt(0));
    return sourceContext.decodeAudioData(bytes.buffer);
  };
  const pointer = (mic, type, buttons) => {
    const box = mic.getBoundingClientRect();
    mic.dispatchEvent(new PointerEvent(type, {
      bubbles: true,
      cancelable: true,
      pointerId: 71,
      pointerType: "mouse",
      isPrimary: true,
      button: 0,
      buttons,
      clientX: box.left + box.width / 2,
      clientY: box.top + box.height / 2,
    }));
  };
  const startSources = () => {
    const startAt = sourceContext.currentTime;
    probe.sourceStartFrame = Math.round(startAt * RATE);
    probe.window.sourceAAt = markObservation();
    // One node plays A, the gap and B: a start time the render thread has
    // already passed delays the whole clip, never just A against B's gap.
    source.start(startAt);
    probe.scenario.sourceAStarted = true;
    probe.window.sourceBAt = markObservation();
    probe.scenario.sourceBScheduled = true;
  };

  window.__ac1Prepare = async (clips) => {
    await sourceContext.resume();
    const monitorContext = new AudioContextClass({ sampleRate: RATE });
    await monitorContext.resume();
    const monitorCode = `
      class ExactMonitor extends AudioWorkletProcessor {
        process(inputs) {
          const channel = inputs[0] && inputs[0][0];
          if (channel && channel.length) {
            const pcm = new Int16Array(channel.length);
            for (let i = 0; i < channel.length; i += 1) {
              const sample = Math.max(-1, Math.min(1, channel[i]));
              pcm[i] = sample < 0 ? sample * 0x8000 : sample * 0x7fff;
            }
            this.port.postMessage(pcm, [pcm.buffer]);
          }
          return true;
        }
      }
      registerProcessor("ac1-exact-monitor", ExactMonitor);
    `;
    const moduleUrl = URL.createObjectURL(new Blob([monitorCode], { type: "text/javascript" }));
    await monitorContext.audioWorklet.addModule(moduleUrl);
    URL.revokeObjectURL(moduleUrl);
    const monitorSource = monitorContext.createMediaStreamSource(destination.stream);
    const monitorNode = new NativeAudioWorkletNode(monitorContext, "ac1-exact-monitor");
    monitorSource.connect(monitorNode).connect(monitorContext.destination);

    const decoded = await Promise.all(clips.map(decode));
    const first = paddedBuffer(decoded[0]);
    const second = paddedBuffer(decoded[1]);
    expectedA = first.pcm;
    expectedAPrefix = prefixFor(expectedA);
    expectedB = second.pcm;
    expectedBPrefix = prefixFor(expectedB);
    expected = new NativeInt16Array(expectedA.length + GAP + expectedB.length);
    nativeInt16Set.call(expected, expectedA, 0);
    nativeInt16Set.call(expected, expectedB, expectedA.length + GAP);
    const clip = sourceContext.createBuffer(1, expected.length, RATE);
    clip.copyToChannel(first.buffer.getChannelData(0), 0);
    clip.copyToChannel(second.buffer.getChannelData(0), 0, expectedA.length + GAP);
    source = sourceContext.createBufferSource();
    source.buffer = clip;
    source.connect(destination);
    source.onended = () => {
      probe.scenario.sourceBEnded = true;
      probe.window.sourceBEndedAt = markObservation();
      maybeReleasePointer();
    };

    const prefix = prefixFor(expected);
    probe.monitor.expectedSamples = expected.length;
    const firstNonzero = expected.findIndex((sample) => sample !== 0);
    if (firstNonzero < 0 || firstNonzero + ANCHOR_SAMPLES > expected.length) {
      throw new Error("source monitor anchor is unavailable");
    }
    const anchorExpected = expected.slice(
      firstNonzero, firstNonzero + ANCHOR_SAMPLES,
    );
    const anchorPrefix = prefixFor(anchorExpected);
    let anchorMatched = 0;
    const monitorWindowSamples = expected.length + MONITOR_DRAIN_SAMPLES;
    if (monitorWindowSamples > MAX_MONITOR_PCM_SAMPLES) {
      throw new Error("source monitor PCM window exceeds its fixed bound");
    }
    const monitorRecent = new NativeInt16Array(monitorWindowSamples);
    const monitorMatch = newMatch({ reported: 0 }, STARTUP_WINDOW_SAMPLES);
    let monitorInsertsKept = 0;
    let monitorDropsKept = 0;
    const keepPosition = (positions, position) => {
      if (positions.length < MAX_MONITOR_POSITIONS) positions.push(position);
      else probe.monitor.positionsOmitted += 1;
    };
    const BREAK_BEFORE = 480;
    const BREAK_AFTER = 640;
    const recent = new Int16Array(BREAK_BEFORE);
    let recentCount = 0;
    const recentSamples = () => {
      const kept = Math.min(recentCount, BREAK_BEFORE);
      return Array.from({ length: kept }, (_, offset) => (
        recent[(recentCount - kept + offset) % BREAK_BEFORE]));
    };
    let zeroRun = 0;
    let resolveSilence;
    const silence = new Promise((resolve) => { resolveSilence = resolve; });
    monitorNode.port.onmessage = (event) => {
      const chunk = event.data;
      probe.monitor.chunks += 1;
      for (const sample of chunk) {
        probe.monitor.samples += 1;
        const monitorIndex = probe.monitor.samples - 1;
        const brokeAt = probe.monitor.breakWindow;
        if (brokeAt && brokeAt.after.length < BREAK_AFTER) brokeAt.after.push(sample);
        recent[recentCount % BREAK_BEFORE] = sample;
        recentCount += 1;
        zeroRun = sample === 0 ? zeroRun + 1 : 0;
        probe.monitor.silenceSamples = Math.max(probe.monitor.silenceSamples, zeroRun);
        if (!probe.scenario.started && !probe.monitor.silenceWitnessed && zeroRun >= GAP) {
          probe.monitor.silenceWitnessed = true;
          resolveSilence();
        }
        if (!probe.scenario.started) continue;
        monitorRecent[monitorIndex % monitorRecent.length] = sample;
        if (probe.monitor.anchorAt === null) {
          while (anchorMatched > 0 && sample !== anchorExpected[anchorMatched]) {
            probe.monitor.anchorBreak ??= {
              monitorAt: monitorIndex,
              anchorProgress: anchorMatched,
              got: sample,
              expected: anchorExpected[anchorMatched],
            };
            anchorMatched = anchorPrefix[anchorMatched - 1];
          }
          if (sample === anchorExpected[anchorMatched]) anchorMatched += 1;
          if (anchorMatched === anchorExpected.length) {
            probe.monitor.anchorAt = probe.monitor.samples
              - ANCHOR_SAMPLES - firstNonzero;
            monitorPcm = new NativeInt16Array(monitorWindowSamples);
            const backfillEnd = Math.min(
              probe.monitor.samples,
              probe.monitor.anchorAt + monitorWindowSamples,
            );
            for (let index = probe.monitor.anchorAt; index < backfillEnd; index += 1) {
              monitorPcm[index - probe.monitor.anchorAt] = (
                monitorRecent[index % monitorRecent.length]
              );
            }
            monitorPcmWritten = backfillEnd - probe.monitor.anchorAt;
          }
        } else if (monitorIndex < probe.monitor.anchorAt + monitorWindowSamples) {
          monitorPcm[monitorIndex - probe.monitor.anchorAt] = sample;
          monitorPcmWritten = Math.max(
            monitorPcmWritten, monitorIndex - probe.monitor.anchorAt + 1,
          );
        }
        const wasFullMatched = probe.monitor.fullMatchAt !== null;
        if (!wasFullMatched) {
          const complete = stepMatch(monitorMatch, sample, expected, prefix, (at, got, run) => {
            if (at === probe.monitor.longestPartialMatch) {
              probe.monitor.longestPartialBrokeAt = {
                expectedIndex: at,
                monitorSample: probe.monitor.samples,
                got,
                expected: expected[at],
                zeroRun: run || zeroRun,
                // How many zeros the insert check held before giving up (cap two buffers).
                heldZeros: monitorMatch.heldZeros,
              };
              probe.monitor.breakWindow = {
                expectedIndex: at,
                monitorSample: probe.monitor.samples,
                before: recentSamples(),
                after: [],
                expected: Array.from(expected.slice(
                  Math.max(0, at - SOURCE_BUFFER_SAMPLES), at + BREAK_AFTER,
                )),
              };
            }
          });
          probe.monitor.reportedInserts = monitorMatch.inserts;
          probe.monitor.reportedDrops = monitorMatch.drops;
          // An insert is accepted on the sample after its zero run; a drop on the sample
          // that resumes past it.
          for (; monitorInsertsKept < monitorMatch.insertAt.length; monitorInsertsKept += 1) {
            const { at, held } = monitorMatch.insertAt[monitorInsertsKept];
            keepPosition(probe.monitor.insertPositions, {
              buffers: held / SOURCE_BUFFER_SAMPLES,
              expectedAt: at,
              monitorAt: monitorIndex - held,
            });
          }
          for (; monitorDropsKept < monitorMatch.dropAt.length; monitorDropsKept += 1) {
            keepPosition(probe.monitor.dropPositions, {
              expectedAt: monitorMatch.dropAt[monitorDropsKept],
              monitorAt: monitorIndex,
            });
          }
          probe.monitor.longestPartialMatch = Math.max(
            probe.monitor.longestPartialMatch,
            complete ? expected.length : monitorMatch.matched,
          );
          if (complete) {
            probe.monitor.fullMatchAt = probe.monitor.samples - expected.length
              - SOURCE_BUFFER_SAMPLES * monitorMatch.inserts
              + SOURCE_BUFFER_SAMPLES * monitorMatch.drops.length;
            probe.monitor.fullMatchCompletedAt = probe.monitor.samples;
            probe.window.monitorCompleteAt = markObservation();
          }
        } else {
          probe.monitor.tailQuietSamples = Math.abs(sample) <= 2
            ? probe.monitor.tailQuietSamples + 1
            : 0;
          probe.monitor.drainComplete = (
            probe.monitor.tailQuietSamples >= MONITOR_DRAIN_SAMPLES
          );
        }
        maybeReleasePointer();
      }
    };

    const silentDriver = sourceContext.createConstantSource();
    const silentGain = sourceContext.createGain();
    silentGain.gain.value = 0;
    silentDriver.connect(silentGain).connect(destination);
    silentDriver.start();
    const sourceDeliveryWitness = installSourceDeliveryWitness(
      sourceContext, silentGain, NativeAudioWorkletNode,
    );
    window.__sourceDeliveryWitness = () => sourceDeliveryWitness.snapshot();
    await sourceDeliveryWitness.ready;
    await silence;
    return {
      rate: sourceContext.sampleRate,
      monitorRate: monitorContext.sampleRate,
      aSamples: expectedA.length,
      bSamples: expectedB.length,
      expectedSamples: expected.length,
    };
  };

  window.__ac1BeginPrepare = (clips) => {
    void window.__ac1Prepare(clips).then((result) => {
      probe.preparation.result = result;
      probe.preparation.done = true;
    }).catch((error) => {
      probe.preparation.error = `${error?.name || "Error"}: ${error?.message || error}`;
      probe.preparation.done = true;
    });
  };

  const startScenario = () => {
    probe.scenario.started = true;
    probe.monitor.startSamples = probe.monitor.samples;
  };

  window.__ac1StartSourceReleaseContract = () => {
    const target = document.createElement("button");
    target.hidden = true;
    target.addEventListener("pointerup", () => {
      probe.sourceReleasePointerUps += 1;
    });
    document.body.appendChild(target);
    releasePointer = () => pointer(target, "pointerup", 0);
    startScenario();
    startSources();
  };

  // `pressAfterAttach: false` presses in the click's own task, before the microphone exists.
  window.__ac1Start = ({ pressAfterAttach = true, delayMs = 0 } = {}) => {
    renderInputDelayMs = delayMs;
    if (!probe.monitor.silenceWitnessed) throw new Error("monitor was not live on silence");
    const sessionNew = document.getElementById("session-new");
    const mic = document.getElementById("mic");
    if (!sessionNew || !mic) throw new Error("the shipped conversation controls are missing");
    if (!observer || !probe.observerCalibration?.waiting) {
      throw new Error("the pending-state observer was not calibrated");
    }
    const sentinel = document.createElement("span");
    sentinel.hidden = true;
    sentinel.textContent = "ac1-observer-sentinel";
    document.body.appendChild(sentinel);
    sentinel.remove();
    releasePointer = () => pointer(mic, "pointerup", 0);
    startScenario();
    probe.window.openedAt = markObservation();
    probe.window.sessionNewAt = markObservation();
    const press = () => {
      probe.window.pointerDownAt = markObservation();
      // Which client is under observation: the v62 bootstrap's global, read from the page.
      probe.scenario.client = window.CaptureV62 ? "v62" : "v61";
      probe.scenario.pressAtMs = performance.now();
      pointer(mic, "pointerdown", 1);
      probe.scenario.captureKindAtPress = window.__therapyCaptureKind ?? null;
      probe.scenario.pointerDown = true;
      if (!delayMs) startSources();
    };
    if (pressAfterAttach) pressOnAttach = press;
    sessionNew.click();
    if (pressAfterAttach) void startVoiceInput();
    if (!pressAfterAttach) press();
  };

  const terminalChain = () => {
    const wireTurnIds = [...new Set(probe.sent
      .filter((message) => message?.type === "audio_turn" && message.turn_id)
      .map((message) => String(message.turn_id)))];
    const turnId = wireTurnIds.length === 1 ? wireTurnIds[0] : null;
    const freshSessions = probe.received.filter((message) => (
      message?.type === "session"
      && message.resumed === false
      && message.session_id != null
      && String(message.session_id).trim()
      && message.__observedAt > probe.window.sessionNewAt
    ));
    const sessionIds = [...new Set(freshSessions.map((message) => String(message.session_id)))];
    const sessionId = sessionIds.length === 1 ? sessionIds[0] : null;
    const accepted = probe.received.filter((message) => (
      message?.type === "audio_turn_ack"
      && message.status === "accepted"
      && message.turn_id === turnId
      && message.__observedAt > probe.window.sessionNewAt
    ));
    const userTranscripts = probe.received.filter((message) => (
      message?.type === "transcript"
      && message.role === "user"
      && message.turn_id === turnId
      && String(message.session_id) === sessionId
      && message.id != null
      && typeof message.text === "string"
      && message.text.trim()
      && message.__observedAt > probe.window.sessionNewAt
    ));
    const visible = [...document.querySelectorAll(
      ".msg.user:not([data-voice-pending]):not([data-voice-unheard]):not([data-voice-unsent])"
    )].map((node) => ({
      persistedId: node.dataset.turnId || null,
      sessionId: node.dataset.sessionId || null,
      text: (node.dataset.transcript || node.textContent || "").trim(),
    })).filter((message) => message.text);
    const transcript = userTranscripts.length === 1 ? userTranscripts[0] : null;
    const matchingVisible = transcript ? visible.filter((message) => (
      message.persistedId === String(transcript.id)
      && message.sessionId === String(transcript.session_id)
      && message.text === transcript.text.trim()
    )) : [];
    const freshSessionIsEmpty = freshSessions.length > 0
      && freshSessions.every((message) => Array.isArray(message.turns) && message.turns.length === 0);
    const complete = turnId !== null
        && sessionId !== null
        && freshSessionIsEmpty
        && userTranscripts.length === 1
        && visible.length === 1
        && matchingVisible.length === 1;
    if (complete && probe.window.terminalAt === null) {
      probe.window.terminalAt = markObservation();
    }
    return {
      complete,
      wireTurnIds,
      sessionIds,
      freshSessionFrames: freshSessions.length,
      freshSessionIsEmpty,
      acceptedCount: accepted.length,
      transcriptCount: userTranscripts.length,
      transcriptPersistedIds: userTranscripts.map((message) => String(message.id)),
      visibleCount: visible.length,
      matchingVisibleCount: matchingVisible.length,
      visiblePersistedIds: visible.map((message) => message.persistedId),
      visibleSessionIds: visible.map((message) => message.sessionId),
      window: probe.window,
    };
  };
  window.__ac1TerminalChain = terminalChain;

  window.__ac1Snapshot = () => ({
    sourceStartFrame: probe.sourceStartFrame,
    offerHeldCount: probe.offerHeldCount,
    offerReleased: probe.offerReleased,
    channels: probe.channels,
    peers: probe.peers,
    peerCount: probe.peers.length,
    received: probe.received,
    workletNodes: probe.workletNodes.map((node) => ({
      processor: node.processor,
      sampleRate: node.sampleRate,
      contextState: node.contextState,
      commands: node.commands,
    })),
    workletRuns: probe.workletRuns.map((run) => ({
      done: run.done,
      pcmMessages: run.pcmMessages,
      samples: run.chunks.reduce((total, chunk) => total + chunk.length, 0),
    })),
    capture: probe.capture,
    ledgerInputs: probe.ledgerInputs,
    ledgerTimeline: probe.ledgerTimeline,
    monitor: probe.monitor,
    preparation: probe.preparation,
    observerCalibration: probe.observerCalibration,
    scenario: probe.scenario,
    window: probe.window,
    voiceEvents: probe.voiceEvents,
    voiceErrors: probe.voiceErrors,
    sourceReleasePointerUps: probe.sourceReleasePointerUps,
    overflow: probe.overflow,
    mutations: {
      count: probe.mutations.length,
      sentinelCount: probe.mutations.filter((record) => record.sentinel).length,
      productCount: probe.mutations.filter((record) => record.product).length,
      pendingCount: probe.mutations.reduce(
        (total, record) => total + record.pendingStates.length,
        0,
      ),
      waiting: probe.mutations.filter((record) => record.waiting),
    },
    terminal: terminalChain(),
  });

  window.__ac1WireEvidence = () => ({
    attempts: probe.audioTurnSendAttempts,
    nativeSendFailures: probe.audioTurnNativeSendFailures,
    observationErrors: probe.audioTurnObservationErrors,
    messages: probe.sent,
  });
  window.__ac1ExactAudio = () => ({
    expected: bytesToBase64(expected),
    a: bytesToBase64(expectedA),
    b: bytesToBase64(expectedB),
    runs: probe.workletRuns.map((run) => ({
      done: run.done,
      pcmMessages: run.pcmMessages,
      pcm: bytesToBase64(concatenate(run.chunks)),
    })),
  });
  window.__ac1RecoveryRecords = () => (window.CaptureV62 && captureRecoveryStore
    ? captureRecoveryStore.items().map(({ record }) => ({
      type: record.effect.type,
      reason: record.effect.reason ?? null,
      disposition: record.effect.disposition ?? null,
      rate: record.effect.rate ?? null,
      pcm: record.effect.pcm ? bytesToBase64(record.effect.pcm) : null,
    }))
    : null);
  window.__ac1MonitorPcm = () => monitorPcm === null
    ? null
    : bytesToBase64(monitorPcm.subarray(0, monitorPcmWritten));
})();
"""
AC1_PROBE = SOURCE_DELIVERY_WITNESS_JS + "\n" + _PROBE


def producer_observed_b_tail(producer: Sequence[int], b: Sequence[int]) -> bool:
    """Whether the producer's own PCM holds B whole under the ruled AC-1 matcher."""
    return locate_with_whole_buffer_inserts(producer, b)["mismatch"] is None


def _keep_producer_pcm(producer: bytes, location: int, length: int) -> str | None:
    """Write the producer's PCM over the judged span, with one gap's margin, for replay."""
    if not producer:
        return None
    start = max(0, location - _GAP_SAMPLES) * 2 if location >= 0 else 0
    end = (
        min(len(producer), start + (length + 2 * _GAP_SAMPLES) * 2)
        if location >= 0
        else len(producer)
    )
    _PRODUCER_PCM_DIR.mkdir(parents=True, exist_ok=True)
    path = _PRODUCER_PCM_DIR / f"{uuid.uuid4().hex}.s16le"
    path.write_bytes(producer[start:end])
    return str(path)


def ac1_fixture(name: str) -> str:
    """Return a manifest WAV as browser-decodable base64."""
    path = _AUDIO_DIR / name
    assert path.is_file(), f"the AC-1 source fixture is missing: {path}"
    return base64.b64encode(path.read_bytes()).decode("ascii")


def _snapshot(page: Page) -> dict[str, object]:
    """Read bounded evidence from the browser probe."""
    return cast("dict[str, object]", page.evaluate("() => window.__ac1Snapshot()"))


def _failure_summary(page: Page) -> dict[str, object]:
    """Read a fixed-shape failure snapshot without transcript or PCM payloads."""
    try:
        return cast(
            "dict[str, object]",
            page.evaluate(
                """() => {
                  const probe = window.__ac1Probe;
                  if (!probe) return { started: false, probe: "missing" };
                  const chain = typeof window.__ac1TerminalChain === "function"
                    ? window.__ac1TerminalChain()
                    : {};
                  const workletRuns = probe.workletRuns || [];
                  return {
                    started: probe.scenario?.started === true,
                    offerHeldCount: probe.offerHeldCount || 0,
                    peers: (probe.peers || []).map((peer) => ({
                      index: peer.index,
                      iceTransportPolicy: peer.iceTransportPolicy || null,
                    })),
                    capture: {
                      workletNodeCount: probe.workletNodes?.length || 0,
                      workletRunCount: workletRuns.length,
                      pcmMessages: workletRuns.reduce(
                        (total, run) => total + (run.pcmMessages || 0),
                        0,
                      ),
                      pcmSamples: workletRuns.reduce(
                        (total, run) => total + (run.chunks || []).reduce(
                          (samples, chunk) => samples + (chunk.length || 0),
                          0,
                        ),
                        0,
                      ),
                      mediaRequests: probe.capture?.mediaRequests || 0,
                      mediaResolved: probe.capture?.mediaResolved || 0,
                      liveAudioTracks: probe.capture?.liveAudioTracks || 0,
                      captureSourceAttachments: probe.capture?.sourceAttachments || 0,
                      voiceErrors: probe.voiceErrors || [],
                    },
                    preparation: probe.preparation || null,
                    scenario: {
                      pointerDown: probe.scenario?.pointerDown === true,
                      sourceAStarted: probe.scenario?.sourceAStarted === true,
                      sourceBScheduled: probe.scenario?.sourceBScheduled === true,
                      sourceBEnded: probe.scenario?.sourceBEnded === true,
                      releaseBoundary: probe.scenario?.releaseBoundary || null,
                      appSamplesAtRelease: probe.scenario?.appSamplesAtRelease ?? null,
                      monitorSamplesAtRelease: probe.scenario?.monitorSamplesAtRelease ?? null,
                      releaseTargetSamples: probe.scenario?.releaseTargetSamples ?? null,
                      pointerReleased: probe.scenario?.pointerReleased === true,
                      voiceEnded: probe.scenario?.voiceEnded === true,
                      error: probe.scenario?.error ?? null,
                    },
                    monitor: {
                      chunks: probe.monitor?.chunks || 0,
                      samples: probe.monitor?.samples || 0,
                      startSamples: probe.monitor?.startSamples ?? null,
                      silenceWitnessed: probe.monitor?.silenceWitnessed === true,
                      anchorAt: probe.monitor?.anchorAt ?? null,
                      anchorBreak: probe.monitor?.anchorBreak ?? null,
                      fullMatched: probe.monitor?.fullMatchAt !== null,
                      fullMatchAt: probe.monitor?.fullMatchAt ?? null,
                      fullMatchCompletedAt: probe.monitor?.fullMatchCompletedAt ?? null,
                      reportedInserts: probe.monitor?.reportedInserts || 0,
                      reportedDrops: probe.monitor?.reportedDrops || [],
                      insertPositions: probe.monitor?.insertPositions || [],
                      dropPositions: probe.monitor?.dropPositions || [],
                      positionsOmitted: probe.monitor?.positionsOmitted || 0,
                      unmatchedAt: probe.monitor?.unmatchedAt ?? null,
                      tailQuietSamples: probe.monitor?.tailQuietSamples || 0,
                      drainComplete: probe.monitor?.drainComplete === true,
                    },
                    sentCount: probe.sent?.length || 0,
                    receivedCount: probe.received?.length || 0,
                    channelCount: probe.channels?.length || 0,
                    peerCount: probe.peers?.length || 0,
                    voiceEventCount: probe.voiceEvents?.length || 0,
                    mutationCount: probe.mutations?.length || 0,
                    waitingCount: probe.mutations?.filter(record => record.waiting).length || 0,
                    overflow: probe.overflow || {},
                    terminal: {
                      complete: chain.complete === true,
                      freshSessionFrames: chain.freshSessionFrames || 0,
                      acceptedCount: chain.acceptedCount || 0,
                      transcriptCount: chain.transcriptCount || 0,
                      visibleCount: chain.visibleCount || 0,
                      matchingVisibleCount: chain.matchingVisibleCount || 0,
                    },
                  };
                }"""
            ),
        )
    except Exception as exc:
        return {
            "started": False,
            "probe": "unreadable",
            "error": f"{type(exc).__name__}:{str(exc)[:240]}",
        }


def _current_node_id() -> str:
    """Return pytest's current node id without its phase suffix."""
    return os.environ.get("PYTEST_CURRENT_TEST", "unknown-e2e-node").rsplit(" (", 1)[0]


def report_source_delivery(page: Page) -> SourceDeliveryVerdict | None:
    """Print the independent source witness as non-binding reported evidence."""
    try:
        raw = page.evaluate(
            """async (timeoutMs) => {
              const probe = window.__ac1Probe;
              if (!probe || probe.monitor?.fullMatchAt !== null) {
                return { fullMatched: true };
              }
              const witness = window.__sourceDeliveryWitness;
              if (typeof witness !== "function") throw new Error("witness unavailable");
              const snapshot = await Promise.race([
                witness(),
                new Promise((_, reject) => setTimeout(
                  () => reject(new Error("witness snapshot deadline")), timeoutMs,
                )),
              ]);
              return {
                fullMatched: false,
                snapshot,
                sourceStartFrame: probe.sourceStartFrame,
                brokeAt: probe.monitor.longestPartialBrokeAt,
              };
            }""",
            5_000,
        )
    except Exception:
        return None
    if not isinstance(raw, dict):
        return None
    result = cast("dict[str, object]", raw)
    if result.get("fullMatched") is not False:
        return None
    source_start = result.get("sourceStartFrame")
    broke_at = result.get("brokeAt")
    expected_index = (
        cast("dict[object, object]", broke_at).get("expectedIndex")
        if isinstance(broke_at, dict)
        else None
    )
    break_frame = (
        source_start + expected_index
        if isinstance(source_start, int)
        and not isinstance(source_start, bool)
        and isinstance(expected_index, int)
        and not isinstance(expected_index, bool)
        else None
    )
    snapshot = result.get("snapshot")
    if not isinstance(snapshot, dict):
        return None
    verdict = judge_source_delivery(
        cast("dict[str, object]", snapshot), rate=_RATE, break_frame=break_frame
    )
    node_id = _current_node_id()
    print(
        "SOURCE_DELIVERY_VERDICT "
        + json.dumps(
            {
                "node": node_id,
                "void": verdict.void,
                "reason": verdict.reason,
                "evidence": verdict.evidence,
            },
            sort_keys=True,
            separators=(",", ":"),
        ),
        flush=True,
    )
    return verdict


def _emit_gate(payload: dict[str, object]) -> None:
    """Emit the harness's one machine-readable assertion record."""
    encoded = json.dumps(payload, separators=(",", ":"), default=str)
    if len(encoded) > _GATE_MAX_CHARS:
        raise ValueError(
            f"AC-1 assertion evidence exceeded {_GATE_MAX_CHARS} characters: {len(encoded)}"
        )
    print("GATE_ASSERTION " + encoded, flush=True)


def _emit_failure_gate(
    *,
    evaluated: bool,
    exc: Exception,
    summary: dict[str, object],
) -> None:
    """Emit a minimal non-raising marker for an interrupted observation."""
    payload: dict[str, object] = {
        "ac": "AC-1",
        "evaluated": evaluated,
        "failure": {
            "type": type(exc).__name__[:80],
            "message": str(exc)[:500],
            "summary": summary,
        },
        "passed": False,
    }
    encoded = json.dumps(payload, separators=(",", ":"), default=str)
    if len(encoded) > _GATE_MAX_CHARS:
        encoded = json.dumps(
            {
                "ac": "AC-1",
                "evaluated": evaluated,
                "failure": {
                    "type": type(exc).__name__[:80],
                    "summary": "failure evidence exceeded the marker bound",
                },
                "passed": False,
            },
            separators=(",", ":"),
        )
    print("GATE_ASSERTION " + encoded, flush=True)


def _wait(page: Page, predicate: str, failure: str) -> None:
    """Bound termination with a product or instrumentation event."""
    try:
        page.wait_for_function(predicate, timeout=_TERMINATION_CEILING_MS)
    except PlaywrightTimeoutError:
        raise AssertionError(f"{failure}: {_failure_summary(page)!r}") from None


def _wait_for(page: Page, predicate: str) -> bool:
    """Wait for a product outcome while preserving a full failed assertion."""
    try:
        page.wait_for_function(predicate, timeout=_TERMINATION_CEILING_MS)
    except PlaywrightTimeoutError:
        return False
    return True


def _wait_until_or_false(
    wait_until: _WaitUntil,
    predicate: Callable[[], bool],
    timeout: float,
) -> bool:
    """Return whether a host-side diagnostic became available before timeout."""
    try:
        wait_until(predicate, timeout)
    except AssertionError:
        return False
    return True


def _wire_message_summary(value: object) -> str:
    """Return bounded protocol diagnostics without embedding base64 PCM."""
    if not isinstance(value, dict):
        return f"type={type(value).__name__},value={str(value)[:120]!r}"
    message = cast("dict[object, object]", value)
    encoded = message.get("pcm")
    summary = {
        "type": str(message.get("type", ""))[:40],
        "phase": str(message.get("phase", ""))[:40],
        "turn_id": str(message.get("turn_id", ""))[:80],
        "seq": message.get("seq"),
        "rate": message.get("rate"),
        "peer_index": message.get("peerIndex"),
        "channel_index": message.get("channelIndex"),
        "carrier_pair": message.get("carrierPair"),
        "pcm_chars": len(encoded) if isinstance(encoded, str) else None,
        "worklet_encoded": message.get("workletEncoded"),
    }
    return json.dumps(summary, separators=(",", ":"), default=str)


def _transmission_summary(transmission: _Transmission) -> dict[str, object]:
    """Return bounded exactness and ordering evidence for one transmission."""
    sequence = transmission["seq"]
    phases = transmission["phases"]
    return {
        "turn_token": hashlib.sha256(
            transmission["turn_id"].encode("utf-8")
        ).hexdigest(),
        "phase_count": len(phases),
        "phase_head": phases[:4],
        "phase_tail": phases[-4:],
        "seq_count": len(sequence),
        "seq_first": sequence[0] if sequence else None,
        "seq_last": sequence[-1] if sequence else None,
        "pcm_samples": len(transmission["pcm"]) // 2,
        "pcm_sha256": hashlib.sha256(transmission["pcm"]).hexdigest(),
        "chunk_count": transmission["chunk_count"],
        "worklet_chunk_count": transmission["worklet_chunk_count"],
        "peer_index": transmission["peer_index"],
        "channel_index": transmission["channel_index"],
        "carrier_pair_count": len(transmission["carrier_pairs"]),
        "carrier_pair_head": transmission["carrier_pairs"][:2],
    }


def _carrier_pair(value: object, *, source: str) -> _CarrierPair:
    """Validate one synchronous selected-pair snapshot."""
    if not isinstance(value, dict):
        raise _ProtocolError(f"{source} had no selected ICE carrier pair")
    raw = cast("dict[object, object]", value)
    fields = {
        "local_type": raw.get("localType"),
        "remote_type": raw.get("remoteType"),
        "local_protocol": raw.get("localProtocol"),
        "remote_protocol": raw.get("remoteProtocol"),
    }
    if not all(isinstance(item, str) and item for item in fields.values()):
        raise _ProtocolError(f"{source} had an incomplete ICE carrier pair: {fields!r}")
    return cast("_CarrierPair", fields)


def _uses_relay(pair: _CarrierPair) -> bool:
    """Return whether either selected ICE candidate is a TURN relay."""
    return pair["local_type"] == "relay" or pair["remote_type"] == "relay"


def _transmissions(raw: object) -> tuple[list[_Transmission], list[_Transmission]]:
    """Validate per-channel wire order and retain interrupted retransmissions."""
    if not isinstance(raw, list):
        raise _ProtocolError(
            f"browser wire probe was not an ordered list: type={type(raw).__name__}"
        )
    messages = cast("list[object]", raw)
    transmissions: list[_Transmission] = []
    partials: list[_Transmission] = []
    active: dict[tuple[int, int], _Transmission] = {}
    for wire_index, value in enumerate(messages):
        if not isinstance(value, dict):
            raise _ProtocolError(
                f"wire message {wire_index} was invalid: {_wire_message_summary(value)}"
            )
        message = cast("dict[object, object]", value)
        phase = message.get("phase")
        turn_id = message.get("turn_id")
        seq = message.get("seq")
        rate = message.get("rate")
        peer_index = message.get("peerIndex")
        channel_index = message.get("channelIndex")
        summary = _wire_message_summary(message)
        if not isinstance(phase, str) or phase not in {"begin", "chunk", "end"}:
            raise _ProtocolError(
                f"wire message {wire_index} had an invalid phase: {summary}"
            )
        if not isinstance(turn_id, str) or not turn_id:
            raise _ProtocolError(
                f"wire message {wire_index} had an invalid turn ID: {summary}"
            )
        if not isinstance(seq, int) or isinstance(seq, bool):
            raise _ProtocolError(
                f"wire message {wire_index} had an invalid sequence: {summary}"
            )
        if rate != _RATE:
            raise _ProtocolError(
                f"wire message {wire_index} had an invalid sample rate: {summary}"
            )
        if not isinstance(peer_index, int) or isinstance(peer_index, bool):
            raise _ProtocolError(
                f"wire message {wire_index} had no owning peer: {summary}"
            )
        if not isinstance(channel_index, int) or isinstance(channel_index, bool):
            raise _ProtocolError(
                f"wire message {wire_index} had no owning channel: {summary}"
            )
        carrier_pair = _carrier_pair(
            message.get("carrierPair"), source=f"wire message {wire_index}"
        )
        channel_key = (peer_index, channel_index)
        if phase == "begin":
            interrupted = active.get(channel_key)
            if interrupted is not None:
                partials.append(interrupted)
            active[channel_key] = {
                "turn_id": turn_id,
                "phases": [],
                "seq": [],
                "pcm": b"",
                "chunk_count": 0,
                "worklet_chunk_count": 0,
                "peer_index": peer_index,
                "channel_index": channel_index,
                "carrier_pairs": [],
            }
        current = active.get(channel_key)
        if current is None:
            raise _ProtocolError(
                f"wire phase arrived outside a transmission at {wire_index}: {summary}"
            )
        if turn_id != current["turn_id"]:
            raise _ProtocolError(
                "a foreign turn interleaved one transmission: "
                f"wire_index={wire_index},expected={current['turn_id'][:80]!r},"
                f"observed={turn_id[:80]!r}"
            )
        if seq != len(current["seq"]):
            raise _ProtocolError(
                "wire sequence was not contiguous in observed order: "
                f"wire_index={wire_index},expected={len(current['seq'])},observed={seq}"
            )
        current["phases"].append(phase)
        current["seq"].append(seq)
        current["carrier_pairs"].append(carrier_pair)
        if phase == "chunk":
            encoded = message.get("pcm")
            if not isinstance(encoded, str):
                raise _ProtocolError(
                    f"wire chunk {wire_index} carried no PCM: {summary}"
                )
            try:
                decoded = base64.b64decode(encoded, validate=True)
            except (binascii.Error, ValueError) as exc:
                raise _ProtocolError(
                    f"wire chunk {wire_index} carried invalid base64: {summary}"
                ) from exc
            if not decoded or len(decoded) % 2:
                raise _ProtocolError(
                    f"wire chunk {wire_index} carried invalid PCM16: {summary}"
                )
            current["pcm"] += decoded
            current["chunk_count"] += 1
            if message.get("workletEncoded") is True:
                current["worklet_chunk_count"] += 1
        elif phase == "end":
            if current["phases"][0] != "begin":
                raise _ProtocolError(
                    f"transmission did not start with begin: {_transmission_summary(current)}"
                )
            if current["chunk_count"] == 0:
                raise _ProtocolError(
                    f"transmission ended without PCM: {_transmission_summary(current)}"
                )
            if current["phases"].count("begin") != 1:
                raise _ProtocolError(
                    f"transmission repeated begin: {_transmission_summary(current)}"
                )
            if current["phases"].count("end") != 1:
                raise _ProtocolError(
                    f"transmission repeated end: {_transmission_summary(current)}"
                )
            transmissions.append(current)
            del active[channel_key]
    partials.extend(active.values())
    if not transmissions:
        raise _ProtocolError("the ordered data channel carried no complete audio turn")
    return transmissions, partials


def _pcm_samples(pcm: bytes) -> list[int]:
    return [sample for (sample,) in struct.iter_unpack("<h", pcm[: len(pcm) // 2 * 2])]


def _pcm_location(haystack: bytes, needle: bytes) -> int:
    """Return the first sample-aligned exact PCM location."""
    offset = haystack.find(needle)
    while offset >= 0 and offset % 2:
        offset = haystack.find(needle, offset + 1)
    return -1 if offset < 0 else offset // 2


def _outside_exact_source_is_quiet(
    captured: bytes,
    source: bytes,
    start_sample: int,
    length_adjustment_samples: int = 0,
) -> bool:
    """Allow only harness-defined quiet PCM around the located source span."""
    if start_sample < 0 or len(captured) % 2:
        return False
    start_byte = start_sample * 2
    end_byte = start_byte + len(source) + length_adjustment_samples * 2
    return (
        end_byte <= len(captured)
        and all(
            abs(sample) <= 2
            for (sample,) in struct.iter_unpack("<h", captured[:start_byte])
        )
        and all(
            abs(sample) <= 2
            for (sample,) in struct.iter_unpack("<h", captured[end_byte:])
        )
    )


def _observation_window_is_ordered(window: dict[str, object]) -> bool:
    """Prove the binding events occurred inside one ordinal window."""
    keys = (
        "openedAt",
        "sessionNewAt",
        "pointerDownAt",
        "sourceAAt",
        "sourceBAt",
        "pointerReleasedAt",
        "offersReleasedAt",
        "terminalAt",
    )
    if not all(
        isinstance(window.get(key), int) and not isinstance(window.get(key), bool)
        for key in keys
    ):
        return False
    values = cast("dict[str, int]", window)
    optional_app_marks: list[int] = []
    # The monitor's full match is reported, never required (spec 2026-10-28).
    for key in (
        "sourceBEndedAt",
        "appACompleteAt",
        "appBCompleteAt",
        "monitorCompleteAt",
    ):
        value = window.get(key)
        if value is None:
            continue
        if not isinstance(value, int) or isinstance(value, bool):
            return False
        optional_app_marks.append(value)
    return values["openedAt"] < values["sessionNewAt"] < values[
        "pointerDownAt"
    ] < values["sourceAAt"] < values["sourceBAt"] < values[
        "pointerReleasedAt"
    ] < values["offersReleasedAt"] < values["terminalAt"] and all(
        values["sourceBAt"] < value < values["terminalAt"]
        for value in optional_app_marks
    )


def _mismatch(
    expected: bytes, observed: bytes, start_sample: int
) -> dict[str, int | None]:
    """Describe the first sample mismatch from the strongest available alignment."""
    start_byte = max(0, start_sample) * 2
    compared = min(len(expected), max(0, len(observed) - start_byte))
    mismatch_byte = next(
        (
            index
            for index in range(0, compared, 2)
            if expected[index : index + 2]
            != observed[start_byte + index : start_byte + index + 2]
        ),
        compared if compared != len(expected) else -1,
    )
    if mismatch_byte < 0:
        return {"sample": None, "expected": None, "observed": None}
    expected_sample = (
        int.from_bytes(
            expected[mismatch_byte : mismatch_byte + 2], "little", signed=True
        )
        if mismatch_byte + 2 <= len(expected)
        else None
    )
    observed_offset = start_byte + mismatch_byte
    observed_sample = (
        int.from_bytes(
            observed[observed_offset : observed_offset + 2], "little", signed=True
        )
        if observed_offset + 2 <= len(observed)
        else None
    )
    return {
        "sample": mismatch_byte // 2,
        "expected": expected_sample,
        "observed": observed_sample,
    }


def _prepare_ac1_page(
    page: Page, exact_audio_server: str, *, pin_worklet: bool, render_at_fixture_rate: bool = False
) -> dict[str, int]:
    """Load the page with the probe, a live-silent source and a calibrated observer."""
    backend = "window.__therapyCaptureBackend = 'worklet';\n" if pin_worklet else ""
    rate = f"""
      window.AudioContext = class extends window.AudioContext {{
        constructor(options) {{ super({{sampleRate: {_RATE}, ...options}}); }}
      }};
    """ if render_at_fixture_rate else ""
    page.add_init_script(backend + rate + AC1_PROBE)
    page.goto(f"{exact_audio_server}/")
    page.evaluate(
        "clips => window.__ac1BeginPrepare(clips)",
        [ac1_fixture("como-estas.wav"), ac1_fixture("dia-largo.wav")],
    )
    _wait(
        page,
        "() => window.__ac1Probe.preparation.done",
        "source-to-monitor boundary never produced its live-silence preparation witness",
    )
    prepared_snapshot = _snapshot(page)
    preparation = cast("dict[str, object]", prepared_snapshot["preparation"])
    assert preparation["error"] is None, (
        f"source-to-monitor preparation boundary failed: {preparation!r}"
    )
    raw_prepared = preparation["result"]
    assert isinstance(raw_prepared, dict), (
        f"source-to-monitor preparation returned no metadata: {preparation!r}"
    )
    prepared = cast("dict[str, int]", raw_prepared)
    assert prepared["rate"] == _RATE, f"source context was not 16 kHz: {prepared!r}"
    assert prepared["monitorRate"] == _RATE, (
        f"independent monitor context was not 16 kHz: {prepared!r}"
    )
    prepared_monitor = cast("dict[str, object]", prepared_snapshot["monitor"])
    assert prepared_monitor["silenceWitnessed"] is True, (
        f"independent monitor did not observe live-stream silence: {prepared_monitor!r}"
    )
    assert cast("int", prepared_monitor["chunks"]) > 0, (
        f"independent monitor worklet emitted no PCM event: {prepared_monitor!r}"
    )
    page.evaluate("() => window.__ac1BeginObserverCalibration()")
    _wait(
        page,
        "() => window.__ac1Probe.observerCalibration !== null",
        "pending-state observer calibration never completed",
    )
    observer_calibration = cast(
        "dict[str, bool]", _snapshot(page)["observerCalibration"]
    )
    assert all(observer_calibration.values()), (
        f"pending-state observer missed a coalesced transition: {observer_calibration!r}"
    )
    return prepared


def _exercise_press_at_t0_delivers_exact_audio(
    webrtc_page: Page,
    exact_audio_server: str,
    exact_audio_server_held_turn_dump_dir: Path,
    wait_until: _WaitUntil,
    gate_state: _GateState,
    *,
    pin_worklet: bool = False,
) -> None:
    """Exercise a warm server while shipped offer/channel stay unready."""
    page = webrtc_page
    prepared = _prepare_ac1_page(page, exact_audio_server, pin_worklet=pin_worklet)

    # Observation window: this synchronous click opens it; the correlated
    # persisted fresh-session user node closes it. No fixed-time wait occurs.
    # The press lands once the page's handler that attached the microphone returns.
    page.evaluate("() => window.__ac1Start()")
    _wait(
        page,
        "() => window.__ac1Probe.scenario.pointerDown"
        " || window.__ac1Probe.scenario.error !== null"
        " || window.__ac1AnyOverflow()",
        "no capture source attached after the session-new click, so the press never came",
    )
    try:
        _wait(
            page,
            "() => window.__ac1Probe.scenario.pointerReleased"
            " || window.__ac1Probe.scenario.error !== null"
            " || window.__ac1AnyOverflow()",
            "the source monitor reached neither its count-drain boundary nor a named failure",
        )
        released = _snapshot(page)
        released_scenario = cast("dict[str, object]", released["scenario"])
        print_release_witness(
            _current_node_id(),
            release_witness(
                released_scenario,
                cast("dict[str, object]", released["monitor"]),
                prepared["expectedSamples"],
            ),
        )
        if released_scenario["error"] == MONITOR_UNMATCHED:
            raise AssertionError(f"{MONITOR_UNMATCHED}: {_failure_summary(page)!r}")
    except AssertionError:
        report_source_delivery(page)
        raise
    channels = cast("list[dict[str, object]]", released["channels"])
    peers = cast("list[dict[str, object]]", released["peers"])
    page.evaluate("() => window.__ac1ReleaseOffers()")
    _wait_for(
        page,
        "() => window.__ac1TerminalChain().complete || window.__ac1AnyOverflow()",
    )

    terminal = _snapshot(page)
    scenario = cast("dict[str, object]", terminal["scenario"])
    monitor = cast("dict[str, object]", terminal["monitor"])
    capture = cast("dict[str, object]", terminal["capture"])
    worklet_nodes = cast("list[dict[str, object]]", terminal["workletNodes"])
    worklet_run_records = cast("list[dict[str, object]]", terminal["workletRuns"])
    client = scenario["client"]
    # The rebuilt client's worklet producer, its batches observed inside the capture worker.
    render = any(node.get("processor") == "capture-render" for node in worklet_nodes)
    ledger_inputs = cast("list[dict[str, object]]", terminal["ledgerInputs"])
    # On v62 a press that found no graph is held and replayed with `replayed` on its arm; judged
    # after the fact from what the ledger was given, so a run whose press never reached it is VOID.
    press_inputs = [
        entry for entry in ledger_inputs if entry.get("type") in ("arm", "late-input")
    ]
    # The v62 core runs in the worker unless the worker failed; a run on the page host is not
    # the path AC-1 judges, and the probe's own worker shim is one way to cause it.
    ledger_hosts = cast("list[str]", capture["ledgerHosts"])
    if client == "v62" and (not ledger_hosts or set(ledger_hosts) != {"worker"}):
        declare_void(
            "precondition",
            "the v62 capture core did not run in the worker",
            {"ledger_hosts": ledger_hosts, "worker_errors": capture["workerErrors"]},
            pending={},
            explains={},
        )
    if client == "v62" and not press_inputs:
        declare_void(
            "precondition",
            "no press reached the v62 ledger, so whether it was held cannot be judged",
            {"client": client, "ledger_inputs": ledger_inputs},
            pending={},
            explains={},
        )
    press_held = any(entry.get("replayed") for entry in press_inputs)
    press_at = scenario["pressAtMs"]
    attached_at = cast("list[float]", capture["renderAttachedAtMs"])
    attach_order = {
        "client": client,
        "render_producer": render,
        "source_attached_before_press_ms": [
            round(cast("float", press_at) - at, 1) for at in attached_at
        ]
        if isinstance(press_at, (int, float))
        else None,
        "press_held": press_held,
        "ledger_hosts": ledger_hosts,
        "render_arrival_lag_ms": [
            cast("list[float]", run.get("arrivalLagMs", []))
            for run in worklet_run_records
        ],
    }
    print("AC1_ATTACH_ORDER " + json.dumps(attach_order, sort_keys=True), flush=True)
    # What the v62 page itself made of the turn: its kept records and its turn state.
    v62_outcome = page.evaluate(
        """() => window.CaptureV62 ? {
            turn: Turn.state, reason: Turn.reason ?? null,
            records: captureRecoveryStore.items().map(({record}) => ({
              type: record.effect.type, reason: record.effect.reason ?? null,
              disposition: record.effect.disposition ?? null,
              samples: record.effect.pcm?.length ?? 0}))} : null"""
    )
    print("AC1_V62_OUTCOME " + json.dumps(v62_outcome, sort_keys=True), flush=True)
    # The ledger's inputs and outcomes in order, in ms from the press.
    timeline = (
        [
            {
                **entry,
                "at": round(cast("float", entry["at"]) - cast("float", press_at), 1),
            }
            for entry in cast(
                "list[dict[str, object]]", terminal.get("ledgerTimeline", [])
            )
        ]
        if isinstance(press_at, (int, float))
        else []
    )
    print("AC1_V62_TIMELINE " + json.dumps(timeline), flush=True)
    last_barrier = capture.get("lastInputBarrierAt")
    print(
        "AC1_V62_INPUT_BARRIERS "
        + json.dumps(
            {
                "count": capture.get("inputBarriers"),
                "last_at_ms_from_press": round(
                    cast("float", last_barrier) - cast("float", press_at), 1
                )
                if isinstance(last_barrier, (int, float))
                and isinstance(press_at, (int, float))
                else None,
            }
        ),
        flush=True,
    )
    print("AC1_V62_PAGE_READ " + json.dumps(capture.get("pageRead")), flush=True)
    # The producer the page holds, read from the page; the probe must have seen that one.
    page_producer = page.evaluate(
        """() => window.CaptureV62
            ? (captureGraph?.ledger?.renderNode ? "render"
              : captureGraph?.kind === "mstp" ? "mstp" : null)
            : ((typeof captureNode !== "undefined" && captureNode) ? "worklet"
              : captureGraph?.kind === "mstp" ? "mstp" : null)"""
    )
    # v62's track-processor path has no producer this probe can observe: its frames are read
    # inside the worker from a transferred stream. Its verdict rests on the wire and the server.
    processor_path_not_applicable = client == "v62" and page_producer == "mstp"
    if (page_producer == "render" and not render) or (
        page_producer in ("worklet", "mstp")
        and not worklet_nodes
        and not processor_path_not_applicable
    ):
        declare_void(
            "precondition",
            "the probe recorded no capture producer while the page holds one",
            {
                "client": client,
                "page_producer": page_producer,
                "capture_kind": scenario["captureKindAtPress"],
            },
            pending={},
            explains={},
        )
    voice_errors = cast("list[str]", terminal["voiceErrors"])
    voice_events = cast("list[dict[str, object]]", terminal["voiceEvents"])
    raw_wire_evidence = page.evaluate("() => window.__ac1WireEvidence()")
    if isinstance(raw_wire_evidence, dict):
        wire_evidence = cast("dict[object, object]", raw_wire_evidence)
        raw_sent = wire_evidence.get("messages")
        wire_attempts = wire_evidence.get("attempts")
        wire_native_failures = wire_evidence.get("nativeSendFailures")
        wire_observation_errors = wire_evidence.get("observationErrors")
    else:
        raw_sent = None
        wire_attempts = None
        wire_native_failures = None
        wire_observation_errors = None
    protocol_error: str | None = None
    try:
        transmissions, partial_transmissions = _transmissions(raw_sent)
    except _ProtocolError as exc:
        transmissions = []
        partial_transmissions = []
        protocol_error = str(exc)
    observed_transmissions = [*transmissions, *partial_transmissions]
    turn_ids = {transmission["turn_id"] for transmission in observed_transmissions}
    turn_id = next(iter(turn_ids)) if len(turn_ids) == 1 else None
    provenance_exact = bool(transmissions) and all(
        transmission["worklet_chunk_count"] == transmission["chunk_count"]
        for transmission in observed_transmissions
    )
    retransmissions_exact = bool(transmissions) and all(
        transmission["pcm"] == transmissions[0]["pcm"] for transmission in transmissions
    )
    carrier_channels = {
        (transmission["peer_index"], transmission["channel_index"])
        for transmission in observed_transmissions
    }
    wire_pcm = transmissions[0]["pcm"] if transmissions else b""

    exact = cast("dict[str, object]", page.evaluate("() => window.__ac1ExactAudio()"))
    expected_pcm = base64.b64decode(cast("str", exact["expected"]), validate=True)
    a_pcm = base64.b64decode(cast("str", exact["a"]), validate=True)
    b_pcm = base64.b64decode(cast("str", exact["b"]), validate=True)
    raw_runs = cast("list[dict[str, object]]", exact["runs"])
    runs = [
        base64.b64decode(cast("str", run["pcm"]), validate=True) for run in raw_runs
    ]
    matching_run_indexes = [
        index for index, pcm in enumerate(runs) if wire_pcm and pcm == wire_pcm
    ]
    if render:
        # The render stream runs from its handoff to its end; the wire turn is the ledger's cut
        # of it: one sample-aligned slice, nothing added, dropped or reordered.
        def holds_wire(pcm: bytes) -> bool:
            at = pcm.find(wire_pcm)
            while at != -1 and at % 2:
                at = pcm.find(wire_pcm, at + 1)
            return bool(wire_pcm) and at != -1

        matching_run_indexes = [
            index for index, pcm in enumerate(runs) if holds_wire(pcm)
        ]
        provenance_exact = bool(transmissions) and bool(matching_run_indexes)
    selected_run_index = matching_run_indexes[0] if matching_run_indexes else 0
    worklet_pcm = runs[selected_run_index] if runs else b""
    raw_monitor_pcm = page.evaluate("() => window.__ac1MonitorPcm()")
    monitor_pcm = (
        base64.b64decode(raw_monitor_pcm, validate=True)
        if isinstance(raw_monitor_pcm, str)
        else None
    )
    # Judged from the first sample the browser delivers (spec Decisions
    # 2026-10-09, AC-1): the sink's start-up window may lose or pad its first
    # samples, which here are the fixture's own lead silence; from there on the
    # capture must satisfy the ruled insert and single-drop allowances.
    startup_bytes = STARTUP_WINDOW_SAMPLES * 2
    assert not any(expected_pcm[:startup_bytes]), (
        "the fixture's start-up window is not silence, so trimming it would hide speech"
    )
    judged_pcm = expected_pcm[startup_bytes:]
    full_location = _pcm_location(worklet_pcm, judged_pcm)
    # Ruled 10 ms inserts and one 10 ms drop are reported; `full_location`
    # stays the strict, glitch-free reading.
    worklet_exact = locate_with_whole_buffer_inserts(
        _pcm_samples(worklet_pcm), _pcm_samples(judged_pcm)
    )
    wire_exact = locate_with_whole_buffer_inserts(
        _pcm_samples(wire_pcm), _pcm_samples(judged_pcm)
    )
    producer_pcm_path = _keep_producer_pcm(
        worklet_pcm, worklet_exact["location"], len(judged_pcm) // 2
    )
    print(
        "AC1_PRODUCER_PCM "
        + json.dumps(
            {"path": producer_pcm_path, "location": worklet_exact["location"]}
        ),
        flush=True,
    )
    a_location = _pcm_location(worklet_pcm, a_pcm)
    b_location = _pcm_location(worklet_pcm, b_pcm)
    wire_full_location = _pcm_location(wire_pcm, judged_pcm)
    wire_a_location = _pcm_location(wire_pcm, a_pcm)
    wire_b_location = _pcm_location(wire_pcm, b_pcm)
    worklet_boundary_quiet = _outside_exact_source_is_quiet(
        worklet_pcm,
        judged_pcm,
        worklet_exact["location"],
        SOURCE_BUFFER_SAMPLES
        * (len(worklet_exact["inserts"]) - len(worklet_exact["drops"])),
    )
    wire_boundary_quiet = _outside_exact_source_is_quiet(
        wire_pcm,
        judged_pcm,
        wire_exact["location"],
        SOURCE_BUFFER_SAMPLES * (len(wire_exact["inserts"]) - len(wire_exact["drops"])),
    )
    b_expected_offset = len(a_pcm) // 2 + _GAP_SAMPLES
    missing_prefix_samples = (
        b_expected_offset - b_location
        if full_location < 0 and b_location >= 0 and b_location < b_expected_offset
        else 0
    )
    diagnostic_start = (
        full_location
        if full_location >= 0
        else a_location
        if a_location >= 0
        else max(0, b_location - b_expected_offset)
    )
    first_mismatch = _mismatch(expected_pcm, worklet_pcm, diagnostic_start)

    observation_window = cast("dict[str, object]", terminal["window"])
    raw_session_new_at = observation_window.get("sessionNewAt")
    session_new_at = (
        raw_session_new_at
        if isinstance(raw_session_new_at, int)
        and not isinstance(raw_session_new_at, bool)
        else None
    )

    def inside_window(message: dict[str, object]) -> bool:
        observed_at = message.get("__observedAt")
        return (
            session_new_at is not None
            and isinstance(observed_at, int)
            and not isinstance(observed_at, bool)
            and observed_at > session_new_at
        )

    messages = cast("list[dict[str, object]]", terminal["received"])
    accepted = [
        message
        for message in messages
        if message.get("type") == "audio_turn_ack"
        and message.get("status") == "accepted"
        and message.get("turn_id") == turn_id
        and inside_window(message)
    ]
    all_user_transcripts = [
        message
        for message in messages
        if message.get("type") == "transcript"
        and message.get("role") == "user"
        and str(message.get("text", "")).strip()
        and inside_window(message)
    ]
    fresh_sessions = [
        message
        for message in messages
        if message.get("type") == "session"
        and message.get("resumed") is False
        and message.get("session_id") is not None
        and str(message.get("session_id")).strip()
        and inside_window(message)
    ]
    session_ids = {str(message["session_id"]) for message in fresh_sessions}
    session_id = next(iter(session_ids)) if len(session_ids) == 1 else None
    user_transcripts = [
        message
        for message in messages
        if message.get("type") == "transcript"
        and message.get("role") == "user"
        and message.get("turn_id") == turn_id
        and str(message.get("session_id")) == session_id
        and message.get("id") is not None
        and str(message.get("text", "")).strip()
        and inside_window(message)
    ]
    visible_users = cast(
        "list[dict[str, str | None]]",
        page.locator(
            ".msg.user:not([data-voice-pending]):not([data-voice-unheard]):not([data-voice-unsent])"
        ).evaluate_all(
            """nodes => nodes.map(node => ({
              persistedId: node.dataset.turnId || null,
              sessionId: node.dataset.sessionId || null,
              text: (node.dataset.transcript || node.textContent || "").trim(),
            })).filter(message => message.text)"""
        ),
    )
    transcript = user_transcripts[0] if len(user_transcripts) == 1 else None
    matching_visible_users = (
        [
            message
            for message in visible_users
            if message.get("persistedId") == str(transcript["id"])
            and message.get("sessionId") == str(transcript["session_id"])
            and message.get("text") == str(transcript["text"]).strip()
        ]
        if transcript is not None
        else []
    )
    sent_carrier_pairs = [
        pair
        for transmission in observed_transmissions
        for pair in transmission["carrier_pairs"]
    ]
    sent_message_count = sum(
        len(transmission["phases"]) for transmission in observed_transmissions
    )
    observed_message_count = (
        len(cast("list[object]", raw_sent)) if isinstance(raw_sent, list) else -1
    )
    wire_probe_complete = (
        isinstance(wire_attempts, int)
        and not isinstance(wire_attempts, bool)
        and isinstance(wire_native_failures, int)
        and not isinstance(wire_native_failures, bool)
        and isinstance(wire_observation_errors, int)
        and not isinstance(wire_observation_errors, bool)
        and wire_attempts == observed_message_count + wire_native_failures
        and wire_observation_errors == 0
    )
    mutations = cast("dict[str, object]", terminal["mutations"])
    overflow = cast("dict[str, int]", terminal["overflow"])

    dump_token = hashlib.sha256(turn_id.encode("utf-8")).hexdigest() if turn_id else ""
    dump_available = (
        bool(dump_token)
        and not any(overflow.values())
        and (
            _wait_until_or_false(
                wait_until,
                lambda: any(
                    exact_audio_server_held_turn_dump_dir.glob(
                        f"held-{dump_token}-*.wav"
                    )
                ),
                _TERMINATION_CEILING_MS / 1000,
            )
        )
    )
    dump_paths = (
        sorted(exact_audio_server_held_turn_dump_dir.glob(f"held-{dump_token}-*.wav"))
        if dump_token
        else []
    )
    dump_frames: list[int] = []
    dump_exact: list[bool] = []
    dump_hashes: list[str] = []
    dump_formats: list[tuple[int, int, int]] = []
    dump_locations: list[dict[str, int]] = []
    dump_errors: list[str] = []
    for dump_path in dump_paths:
        try:
            dump_bytes = container_files.read_bytes(dump_path)
            with wave.open(io.BytesIO(dump_bytes), "rb") as dump:
                dump_formats.append(
                    (dump.getnchannels(), dump.getsampwidth(), dump.getframerate())
                )
                dump_frames.append(dump.getnframes())
                dump_pcm = dump.readframes(dump.getnframes())
        except (OSError, EOFError, wave.Error) as exc:
            dump_errors.append(f"{dump_path.name}:{type(exc).__name__}")
            continue
        dump_exact.append(dump_pcm == wire_pcm)
        dump_hashes.append(hashlib.sha256(dump_pcm).hexdigest())
        dump_locations.append(
            {
                "full": _pcm_location(dump_pcm, expected_pcm),
                "a": _pcm_location(dump_pcm, a_pcm),
                "b": _pcm_location(dump_pcm, b_pcm),
            }
        )
    waiting_records = cast("list[dict[str, object]]", mutations["waiting"])
    terminal_chain = cast("dict[str, object]", terminal["terminal"])
    terminal_marker = {
        key: terminal_chain.get(key)
        for key in (
            "complete",
            "freshSessionFrames",
            "freshSessionIsEmpty",
            "acceptedCount",
            "transcriptCount",
            "visibleCount",
            "matchingVisibleCount",
        )
    }
    voice_event_names = [event.get("name") for event in voice_events]
    # On v62 the dock hands gestures to the ledger, not as `therapy:voice-*` events.
    gesture_inputs = [
        entry
        for entry in ledger_inputs
        if turn_id is None or entry.get("id") == turn_id
    ]
    release_boundary = scenario["releaseBoundary"]
    release_samples = scenario["appSamplesAtRelease"]
    monitor_release_samples = scenario["monitorSamplesAtRelease"]
    release_target = scenario["releaseTargetSamples"]
    source_evidence = {
        "source_exact": monitor["fullMatchAt"] is not None,
        "monitor_drain_complete": monitor["drainComplete"] is True
        and cast("int", monitor["tailQuietSamples"]) >= 4096,
    }
    release_checks = release_drain_checks(scenario, monitor, len(expected_pcm) // 2)
    # The tolerant boundary binds only through its own named margin conjunct.
    source_checks = {
        "source_live_witness": monitor["silenceWitnessed"] is True,
        "source_b_ended": scenario["sourceBEnded"] is True,
        "release_on_source_drain": release_checks["release_on_source_drain"],
        "exact_anchor_release_margin": release_checks["exact_anchor_release_margin"],
        "tolerant_match_release_margin": release_checks[
            "tolerant_match_release_margin"
        ],
    }
    instrumentation_checks = {
        "microphone_requested": capture["mediaRequests"] == 1,
        "microphone_resolved": capture["mediaResolved"] == 1,
        "live_microphone_track": capture["liveAudioTracks"] == 1,
        "capture_source_attached": cast("int", capture["sourceAttachments"]) >= 1,
        "mic_worklet_built": bool(worklet_nodes),
        "mic_worklet_started": bool(worklet_run_records)
        and any(
            ("port" if node.get("processor") == "capture-render" else "start")
            in cast("list[str]", node.get("commands", []))
            for node in worklet_nodes
        ),
        "mic_worklet_emitted_pcm": any(
            cast("int", run.get("pcmMessages", 0)) > 0
            and cast("int", run.get("samples", 0)) > 0
            for run in worklet_run_records
        ),
        "pending_observer_live": cast("int", mutations["pendingCount"]) > 0,
        "mutation_observer_live": cast("int", mutations["sentinelCount"]) > 0,
        "probe_not_overflowed": all(value == 0 for value in overflow.values()),
        "wire_probe_complete": wire_probe_complete,
    }
    attached_at_ms = scenario["sourceAttachedAtMs"]
    setup_checks = {
        "press_after_source_attach": isinstance(attached_at_ms, (int, float))
        and isinstance(press_at, (int, float))
        and press_at >= attached_at_ms,
        "offer_was_held": cast("int", released["offerHeldCount"]) > 0,
        "pre_release_channel_observed": bool(channels),
        "channel_not_open_before_release": bool(channels)
        and not any(channel.get("opened") is True for channel in channels),
        "relay_policy_forced": bool(peers)
        and all(peer.get("iceTransportPolicy") == "relay" for peer in peers),
        "carrier_observed_at_every_send": bool(sent_carrier_pairs)
        and len(sent_carrier_pairs) == sent_message_count,
        "selected_pair_uses_relay": bool(sent_carrier_pairs)
        and all(_uses_relay(pair) for pair in sent_carrier_pairs),
    }
    checks = {
        # Judged offline by the ruled matcher on the producer's own PCM; the in-page match is
        # reported only (it spent its one drop on B's opening silence, run 6).
        "app_observed_b_tail": producer_observed_b_tail(
            _pcm_samples(worklet_pcm), _pcm_samples(b_pcm)
        ),
        "gesture_not_cancelled": scenario["cancelled"] is False,
        "gesture_event_order": [entry.get("type") for entry in gesture_inputs]
        == ["arm", "promote", "release"]
        if client == "v62"
        else voice_event_names
        == ["therapy:voice-arm", "therapy:voice-start", "therapy:voice-end"],
        "gesture_hold_mode": any(
            entry.get("type") == "promote" and entry.get("mode") == "hold"
            for entry in gesture_inputs
        )
        if client == "v62"
        else len(voice_events) == 3 and voice_events[1].get("mode") == "hold",
        "press_not_held": not press_held,
        "protocol_valid": protocol_error is None,
        "single_turn_id": turn_id is not None,
        "worklet_provenance": provenance_exact,
        "retransmissions_exact": retransmissions_exact,
        "wire_matches_worklet": bool(matching_run_indexes),
        "worklet_contains_exact_source": worklet_exact["location"] >= 0,
        "worklet_has_only_boundary_quiet": worklet_exact["location"] < 0
        or worklet_boundary_quiet,
        "wire_contains_exact_source": wire_exact["location"] >= 0,
        "wire_has_only_boundary_quiet": wire_exact["location"] < 0
        or wire_boundary_quiet,
        "fresh_session_unique_and_empty": bool(fresh_sessions)
        and len(session_ids) == 1
        and all(session.get("turns") == [] for session in fresh_sessions),
        "one_correlated_user_transcript": len(all_user_transcripts) == 1
        and len(user_transcripts) == 1,
        "one_correlated_visible_user": len(visible_users) == 1
        and len(matching_visible_users) == 1,
        "terminal_chain": terminal_chain.get("complete") is True,
        "observation_window_ordered": _observation_window_is_ordered(
            observation_window
        ),
        "server_dump_present": dump_available and bool(dump_paths),
        "server_dump_readable": not dump_errors
        and len(dump_formats) == len(dump_paths),
        "server_dump_format": bool(dump_formats)
        and all(item == (1, 2, _RATE) for item in dump_formats),
        "server_dump_exact": bool(dump_exact) and all(dump_exact),
        "product_mutation_seen": cast("int", mutations["productCount"]) > 0,
        "never_waiting": not waiting_records,
    }
    # The ruled inserts and single drop are the worklet sink's; on the track
    # processor any one of them is a loss (spec Decisions 2026-10-30). Judged by
    # the offline locators, from the first delivered sample on: the in-page
    # matcher's B match may report a drop at its first sample, where leading
    # silence in B matches the gap, so its counts are printed, not gated.
    # The producer that recorded is the one current at the press.
    capture_kind = scenario["captureKindAtPress"]
    capture_kind_at_end = page.evaluate("() => window.__therapyCaptureKind")
    reported_glitches = {
        "worklet_inserts": len(worklet_exact["inserts"]),
        "worklet_drops": len(worklet_exact["drops"]),
        "wire_inserts": len(wire_exact["inserts"]),
        "wire_drops": len(wire_exact["drops"]),
    }
    checks.update(
        producer_exactness(
            capture_kind,
            capture_kind_at_end=capture_kind_at_end,
            reported_inserts=reported_glitches["worklet_inserts"]
            + reported_glitches["wire_inserts"],
            reported_drops=reported_glitches["worklet_drops"]
            + reported_glitches["wire_drops"],
        )
    )
    not_applicable: dict[str, str] = {}
    if processor_path_not_applicable:
        reason = (
            "v62 reads track-processor frames inside the worker from a transferred stream "
            "(until the native branch's page-read change merges)"
        )
        for name in _PRODUCER_CONJUNCTS:
            for group in (instrumentation_checks, checks):
                if name in group:
                    del group[name]
                    not_applicable[name] = reason
        print(
            "AC1_NOT_APPLICABLE " + json.dumps(not_applicable, sort_keys=True),
            flush=True,
        )
    capture_attribution = None
    if not processor_path_not_applicable and (
        not checks["app_observed_b_tail"] or worklet_exact["mismatch"] is not None
    ):
        capture_attribution = attribute_capture_loss(
            _pcm_samples(judged_pcm),
            _pcm_samples(worklet_pcm),
            _pcm_samples(monitor_pcm) if monitor_pcm is not None else None,
        )
        attribution_payload = {
            "node": _current_node_id(),
            "kind": capture_attribution.kind,
            "evidence": capture_attribution.evidence,
        }
        print(
            "CAPTURE_ATTRIBUTION "
            + json.dumps(attribution_payload, sort_keys=True, separators=(",", ":")),
            flush=True,
        )
        if capture_attribution.kind == "upstream_loss":
            source_verdict = report_source_delivery(page)
            void_evidence: dict[str, object] = {
                "capture_attribution": capture_attribution.evidence,
                "source_witness": None,
            }
            if source_verdict is not None:
                void_evidence["source_witness"] = {
                    "void": source_verdict.void,
                    "reason": source_verdict.reason,
                    "evidence": source_verdict.evidence,
                }
            declare_void_stimulus(
                _current_node_id(),
                SourceDeliveryVerdict(True, "upstream_loss", void_evidence),
                _VOID_STIMULUS_DIR,
                pending=checks,
                explains=_UPSTREAM_LOSS_EXPLAINS,
            )
    gate_state["evaluated"] = (
        all(source_checks.values())
        and all(instrumentation_checks.values())
        and all(setup_checks.values())
    )
    passed = (
        gate_state["evaluated"]
        and all(source_checks.values())
        and all(instrumentation_checks.values())
        and all(setup_checks.values())
        and all(checks.values())
    )
    _emit_gate(
        {
            "ac": "AC-1",
            "evaluated": gate_state["evaluated"],
            "not_applicable": not_applicable,
            "producer": {
                "capture_kind": capture_kind,
                "capture_kind_at_end": capture_kind_at_end,
                "reported_glitches": reported_glitches,
            },
            "source": {
                "a_samples": len(a_pcm) // 2,
                "b_samples": len(b_pcm) // 2,
                "a_location": 0,
                "b_location": b_expected_offset,
                "gap_samples": _GAP_SAMPLES,
                "expected_samples": len(expected_pcm) // 2,
                "monitor_full_location": monitor["fullMatchAt"],
                "monitor_full_match_completed_at": monitor["fullMatchCompletedAt"],
                "monitor_anchor_at": monitor["anchorAt"],
                "app_samples_at_release": release_samples,
                "monitor_samples_at_release": monitor_release_samples,
                "release_target_samples": release_target,
                "release_boundary": release_boundary,
                "window": observation_window,
            },
            "source_evidence": source_evidence,
            "worklet": {
                "run_count": len(runs),
                "selected_run": selected_run_index,
                "samples": len(worklet_pcm) // 2,
                "full_location": full_location,
                "exact_with_reported_inserts": worklet_exact,
                "a_location": a_location,
                "b_location": b_location,
                "missing_prefix_samples": missing_prefix_samples,
                "first_mismatch": first_mismatch,
                "boundary_quiet_only": worklet_boundary_quiet,
                "node_count": len(worklet_nodes),
                "run_count_observed": len(worklet_run_records),
                "pcm_message_count": sum(
                    cast("int", run.get("pcmMessages", 0))
                    for run in worklet_run_records
                ),
            },
            "wire": {
                "samples": len(wire_pcm) // 2,
                "full_location": wire_full_location,
                "exact_with_reported_inserts": wire_exact,
                "a_location": wire_a_location,
                "b_location": wire_b_location,
                "boundary_quiet_only": wire_boundary_quiet,
                "transmission_count": len(transmissions),
                "transmission_head": list(
                    map(_transmission_summary, transmissions[:8])
                ),
                "partial_transmission_count": len(partial_transmissions),
                "partial_transmission_head": list(
                    map(_transmission_summary, partial_transmissions[:8])
                ),
                "turn_token": dump_token or None,
                "protocol_error": protocol_error[:500]
                if protocol_error is not None
                else None,
                "provenance_exact": provenance_exact,
                "retransmissions_exact": retransmissions_exact,
            },
            "server": {
                "dump_count": len(dump_paths),
                "frames": dump_frames[:8],
                "sha256": dump_hashes[:8],
                "locations": dump_locations[:8],
                "errors": dump_errors[:8],
            },
            "terminal": {
                "accepted_ack": len(accepted),
                "fresh_sessions": len(fresh_sessions),
                "session_tokens": sorted(
                    hashlib.sha256(value.encode("utf-8")).hexdigest()
                    for value in session_ids
                )[:8],
                "user_transcripts": len(user_transcripts),
                "visible_users": len(visible_users),
                "matching_visible_users": len(matching_visible_users),
                "chain": terminal_marker,
            },
            "observer": {
                "mutations": mutations["count"],
                "product": mutations["productCount"],
                "sentinel": mutations["sentinelCount"],
                "pending": mutations["pendingCount"],
                "waiting": len(waiting_records),
                # Names the forbidden copy, so a red never needs a rerun to read.
                "waiting_copies": sorted(
                    {
                        (
                            str(state.get("copy")),
                            str(state.get("reason")),
                            str(state.get("origin")),
                        )
                        for record in waiting_records
                        for state in cast(
                            "list[dict[str, object]]", record.get("pendingStates") or []
                        )
                        if state.get("forbidden")
                    }
                )[:8],
                "overflow": overflow,
            },
            "capture": {
                "media_requests": capture["mediaRequests"],
                "media_resolved": capture["mediaResolved"],
                "live_audio_tracks": capture["liveAudioTracks"],
                "source_attachments": capture["sourceAttachments"],
                "voice_errors": voice_errors[:8],
            },
            "voice_event_count": len(voice_events),
            "voice_event_head": [
                {
                    "name": str(event.get("name", ""))[:40],
                    "mode": str(event.get("mode", ""))[:40],
                    "cancelled": event.get("cancelled"),
                    "observed_at": event.get("observedAt"),
                }
                for event in voice_events[:8]
            ],
            "transport": {
                "carrier_channel_count": len(carrier_channels),
                "pre_release_channel_count": len(channels),
                "peer_count": released["peerCount"],
                "audio_turn_send_attempts": wire_attempts,
                "audio_turn_native_send_failures": wire_native_failures,
                "audio_turn_observation_errors": wire_observation_errors,
                "observed_message_count": observed_message_count,
                "send_pair_count": len(sent_carrier_pairs),
                "send_pair_head": sent_carrier_pairs[:4],
            },
            "source_checks": source_checks,
            "instrumentation_checks": instrumentation_checks,
            "setup_checks": setup_checks,
            "checks": checks,
            "passed": passed,
        }
    )
    if not passed:
        raise _GateAssertionFailure(
            "AC-1 binding failed; see GATE_ASSERTION: "
            + json.dumps(
                {
                    "source_checks": source_checks,
                    "source_evidence": source_evidence,
                    "instrumentation_checks": instrumentation_checks,
                    "setup_checks": setup_checks,
                    "checks": checks,
                    "protocol_error": protocol_error,
                },
                separators=(",", ":"),
            )
        )


def _exercise_press_before_the_microphone(
    page: Page, exact_audio_server: str, exact_audio_server_held_turn_dump_dir: Path
) -> None:
    """Press in the session-new click's own task, before `getUserMedia` can resolve."""
    _prepare_ac1_page(page, exact_audio_server, pin_worklet=True, render_at_fixture_rate=True)
    # The dump directory is the session's: only a dump made by this press counts.
    earlier_dumps = set(exact_audio_server_held_turn_dump_dir.glob("held-*.wav"))
    # Delay the first render quantum past the 50 ms startup tolerance after grant.
    delay_ms = 160
    page.evaluate("delayMs => window.__ac1Start({pressAfterAttach: false, delayMs})", delay_ms)
    _wait(
        page,
        "() => window.__ac1Probe.scenario.pointerReleased"
        " || window.__ac1Probe.scenario.error !== null"
        " || window.__ac1AnyOverflow()",
        "the source monitor reached neither its count-drain boundary nor a named failure",
    )
    early = _snapshot(page)
    early_scenario = cast("dict[str, object]", early["scenario"])
    press_at = early_scenario["pressAtMs"]
    attached_at = early_scenario["sourceAttachedAtMs"]
    if early_scenario["client"] != "v62" or not (
        isinstance(press_at, (int, float))
        and isinstance(attached_at, (int, float))
        and press_at < attached_at
    ):
        declare_void(
            "precondition",
            "the v62 microphone did not attach after the press",
            {
                "client": early_scenario["client"],
                "press_at_ms": press_at,
                "source_attached_at_ms": attached_at,
            },
            pending={},
            explains={},
        )
    render_delay = early_scenario["renderInputDelayMs"]
    assert isinstance(render_delay, (int, float)), "the delayed source never connected"
    assert render_delay >= delay_ms - 1, (
        f"the fixture did not delay render input past the startup window: {render_delay}"
    )
    # With the transport free to open, nothing but the ledger's ruling keeps audio off the wire.
    page.evaluate("() => window.__ac1ReleaseOffers()")
    _wait(
        page,
        "() => (window.__ac1RecoveryRecords() || []).length > 0"
        " || window.__ac1TerminalChain().complete"
        " || window.__ac1AnyOverflow()",
        "the press before the microphone left neither a kept record nor a delivered turn",
    )
    records = cast(
        "list[dict[str, object]]", page.evaluate("() => window.__ac1RecoveryRecords()")
    )
    kept = [
        {key: value for key, value in record.items() if key != "pcm"}
        for record in records
    ]
    assert len(records) == 1, f"one press must keep exactly one record: {kept!r}"
    draft = records[0]
    assert (draft["type"], draft["reason"]) == ("draft", "late_source"), (
        f"a press before its microphone must stay an unsent late_source draft: {kept!r}"
    )
    assert str(draft["disposition"]).startswith("unsent-"), kept
    assert draft["rate"] == _RATE, kept
    wire = cast("dict[str, object]", page.evaluate("() => window.__ac1WireEvidence()"))
    wire_audio = [
        message
        for message in cast("list[dict[str, object]]", wire["messages"])
        if message.get("phase") == "chunk"
    ]
    assert not wire_audio, (
        f"a late_source draft put {len(wire_audio)} audio chunks on the wire"
    )
    assert (
        set(exact_audio_server_held_turn_dump_dir.glob("held-*.wav")) <= earlier_dumps
    ), "the server held audio from a press made before its microphone"
    exact = cast("dict[str, object]", page.evaluate("() => window.__ac1ExactAudio()"))
    expected_pcm = base64.b64decode(cast("str", exact["expected"]), validate=True)
    judged_pcm = expected_pcm[STARTUP_WINDOW_SAMPLES * 2 :]
    draft_pcm = base64.b64decode(cast("str", draft["pcm"]), validate=True)
    located = locate_with_whole_buffer_inserts(
        _pcm_samples(draft_pcm), _pcm_samples(judged_pcm)
    )
    assert located["location"] >= 0, (
        f"the draft does not hold the post-press source exactly: {located!r}"
    )
    assert _outside_exact_source_is_quiet(
        draft_pcm,
        judged_pcm,
        located["location"],
        SOURCE_BUFFER_SAMPLES * (len(located["inserts"]) - len(located["drops"])),
    ), "the draft holds sound outside the post-press source"


@pytest.mark.browser_process_isolated
def test_press_at_t0_delivers_exact_audio(
    webrtc_page: Page,
    exact_audio_server: str,
    exact_audio_server_held_turn_dump_dir: Path,
    wait_until: _WaitUntil,
) -> None:
    """A press as soon as the microphone attaches keeps exact PCM before transport is ready."""
    gate_state = _GateState(evaluated=False)
    try:
        _exercise_press_at_t0_delivers_exact_audio(
            webrtc_page,
            exact_audio_server,
            exact_audio_server_held_turn_dump_dir,
            wait_until,
            gate_state,
        )
    except _GateAssertionFailure:
        raise
    except Exception as exc:
        summary = _failure_summary(webrtc_page)
        _emit_failure_gate(
            evaluated=gate_state["evaluated"],
            exc=exc,
            summary=summary,
        )
        raise


@pytest.mark.browser_process_isolated
def test_press_at_t0_delivers_exact_audio_on_the_worklet(
    webrtc_page: Page,
    exact_audio_server: str,
    exact_audio_server_held_turn_dump_dir: Path,
    wait_until: _WaitUntil,
) -> None:
    """The same carrier and matchers with the AudioWorklet producer pinned.

    The path WebKit, Firefox and a failed native check run. The matchers already judge each
    producer by its own rules (`producer_exactness`); only the producer differs, and the
    capture must have run on it.
    """
    webrtc_page.add_init_script(
        """(() => {
          const Native = window.AudioContext;
          // Model a 16 kHz device so this byte-exact carrier has no rate conversion.
          window.AudioContext = class extends Native {
            constructor(options) { super({sampleRate: 16000, ...options}); }
          };
        })()"""
    )
    gate_state = _GateState(evaluated=False)
    try:
        _exercise_press_at_t0_delivers_exact_audio(
            webrtc_page,
            exact_audio_server,
            exact_audio_server_held_turn_dump_dir,
            wait_until,
            gate_state,
            pin_worklet=True,
        )
    except _GateAssertionFailure:
        raise
    except Exception as exc:
        summary = _failure_summary(webrtc_page)
        _emit_failure_gate(
            evaluated=gate_state["evaluated"],
            exc=exc,
            summary=summary,
        )
        raise
    assert webrtc_page.evaluate("() => window.__therapyCaptureKind") == "worklet", (
        "the worklet pin did not take: the capture ran on another producer"
    )


@pytest.mark.browser_process_isolated
def test_a_press_before_the_microphone_is_kept_only_as_a_late_source_draft(
    webrtc_page: Page,
    exact_audio_server: str,
    exact_audio_server_held_turn_dump_dir: Path,
) -> None:
    """R138c: a T+0 press before `getUserMedia` resolves saves its exact post-press PCM unsent."""
    _exercise_press_before_the_microphone(
        webrtc_page, exact_audio_server, exact_audio_server_held_turn_dump_dir
    )
