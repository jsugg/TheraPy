"""Replay the 2026-07-28 field session as one continuous real T1 e2e.

Real Chrome, the container server, the capture worklet, STT, reply generation,
TTS, FCM, and the service worker stay in the path.  The test exercises every AC
claim the session can reach and emits one ``GATE_ASSERTION`` per claim.  Claims
that need a different stimulus or lane remain owned by ``RESIDUAL_COVERAGE``.
"""

from __future__ import annotations

import asyncio
import base64
import dataclasses
import json
import math
import re
import subprocess
import sys
import time
import urllib.request
import wave
from collections import Counter
from collections.abc import Iterator, Mapping, Sequence
from contextlib import ExitStack, nullcontext
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from threading import Event
from typing import Any, Never, cast
from uuid import uuid4

import pytest
from playwright.sync_api import Page
from playwright.sync_api import TimeoutError as PlaywrightTimeoutError

from tests.scripts.push_probe_server import ProbeHTTPServer, serve
from tests.suites.e2e.spoken import SPOKEN_SENTENCE
from tests.suites.e2e.transcript_identity import (
    IDENTITY_FLOOR,
    IDENTITY_MARGIN,
    identity_scores,
    is_the_utterance,
    transcripts_identify,
    word_recall,
)
from tests.suites.e2e.voice_helpers import (
    V62_CAPTURE_PROBE,
    assert_v62_capture_probe_clean,
)
from tests.utils.deadline import fail_after
from tests.utils.gate_void import declare_void
from tests.utils.mic_keep_alive import MIC_KEEP_ALIVE_JS, assert_mic_keep_alive_is_exact
from tests.utils.page_visibility import hide_page, show_page
from tests.utils.page_waits import BROWSER_COMMAND_TIMEOUT_S
from tests.utils.push_correlation import (
    install_push_correlation as _install_push_correlation,
)
from tests.utils.push_correlation import subscribe_and_witness
from tests.utils.reply_boundaries import _analyse_reply_window, _wait_for_reply_window
from tests.utils.server_events import ServerEvent, ServerEventCursor
from therapy.dialogue.language_choice import label_language
from therapy.voice import unheard

pytestmark = [
    pytest.mark.e2e,
    pytest.mark.t1,
    pytest.mark.browser_process_isolated,
    pytest.mark.field_session,
]

RESIDUAL_COVERAGE: dict[str, str] = {
    "AC-1": (
        "tests/suites/e2e/test_press_at_t0_delivers_exact_audio.py::"
        "test_press_at_t0_delivers_exact_audio; T3 physical-device five-second check"
    ),
    "AC-2": (
        "tests/suites/e2e/test_a_held_utterance_is_not_ended_by_silence_before_i_release_it.py::"
        "test_a_held_utterance_is_not_ended_by_silence_before_i_release_it; "
        "tests/suites/e2e/test_backgrounding_while_holding_preserves_an_unsent_partial.py"
    ),
    "AC-3": (
        "tests/suites/e2e/test_two_utterances_sent_less_than_two_seconds_apart_both_arrive_in_order.py::"
        "test_two_utterances_sent_less_than_two_seconds_apart_both_arrive_in_order; "
        "tests/suites/e2e/test_my_reconnection_stalls_while_my_message_is_being_understood.py"
    ),
    "AC-4": (
        "tests/suites/e2e/test_voice_real_pipeline.py::"
        "test_both_voice_messages_have_working_playback_live_and_after_returning"
    ),
    "AC-5": ("tests/suites/e2e/test_a_pending_voice_turn_does_not_survive_a_reload.py"),
    "AC-6": (
        "tests/suites/e2e/test_a_transcribed_utterance_is_never_answered_with_a_failure_reply.py::"
        "test_one_real_unheard_turn_produces_at_most_one_unheard_reply"
    ),
    "AC-8": (
        "tests/suites/e2e/test_an_answer_lands_as_a_real_os_notification_that_a_tap_opens.py; "
        "T3 physical-device Doze and Apple web-push matrix"
    ),
    "AC-9": "Model adherence is record-only under the AC-9 owner ruling",
    "AC-10": (
        "tests/suites/e2e/test_backgrounding_while_holding_preserves_an_unsent_partial.py; "
        "tests/suites/e2e/test_backgrounding_unmounting_and_switching_conversations_leave_no_voice_resources_behind.py"
    ),
    "AC-11": (
        "tests/suites/e2e/test_voice_messaging_still_works_in_the_foreground_when_push_cannot.py; "
        "T3 no-push device matrix"
    ),
    "AC-12": (
        "tests/suites/e2e/test_my_reconnection_stalls_while_my_message_is_being_understood.py"
    ),
    "AC-13": (
        "tests/suites/e2e/test_no_speech_model_is_loaded_while_a_caller_is_waiting_to_connect.py::"
        "test_no_speech_model_is_loaded_while_a_caller_is_waiting_to_connect"
    ),
    "AC-14": (
        "tests/suites/integration/test_the_per_connection_voice_build_fits_its_budget.py"
    ),
    "AC-15": (
        "tests/suites/e2e/test_a_failed_request_says_where_it_failed_and_which_path_it_was_on.py"
    ),
    "AC-16": (
        "tests/suites/e2e/test_a_server_that_says_its_models_are_ready_has_loaded_the_voice_it_speaks_with.py::"
        "test_a_server_that_reports_ready_models_has_warmed_the_voice; "
        "tests/suites/e2e/test_an_inference_service_that_cannot_answer_is_never_reported_ready.py::"
        "test_ready_never_claims_the_speech_models_while_the_inference_service_cannot_answer; "
        "tests/suites/e2e/test_two_conversation_workers_are_warm_before_admission.py::"
        "test_two_conversation_workers_are_warm_before_admission; "
        "tests/suites/integration/test_readiness_answers_while_models_import.py"
    ),
}

_REPO = Path(__file__).resolve().parents[3]
_AUDIO_DIR = _REPO / "tests" / "data" / "audio"
_DIAGNOSTIC_ROOT = _REPO / ".e2e-tmp"
_PROBE_PORT = 9099
_ANSWER_TAG = "therapy-answer-available"
_SILENCE_SECONDS = 3.0
_SILENCE_SLACK_SECONDS = 0.25
_RATE = 16_000
_SILENT_SAMPLE_CEILING = 2
_RESIDUE_RATIO = 1_000
_CONTROL_BUDGET_MS = 2_000.0
_CONNECT_CEILING_MS = 60_000
_GESTURE_CEILING_MS = 30_000
_TURN_CEILING_MS = 180_000
_DETACHED_ANSWER_CEILING_S = 240.0
_PUSH_BUDGET_S = 30.0
_BACKGROUND_DWELL_S = 60.0
_SCENARIO_BODY_BUDGET_S = 690.0
_CLEANUP_BUDGET_S = 5.0
_ALLOWLIST = frozenset({"tts.voice.load"})
_UNHEARD_REPLIES = frozenset(
    {unheard.what_to_say(language) for language in ("en", "es", "pt")}
)


@dataclass(frozen=True, slots=True)
class _ScenarioDeadline:
    """One monotonic body deadline that preserves time for later stimuli."""

    expires_at: float

    @classmethod
    def start(cls) -> _ScenarioDeadline:
        """Start the field scenario's bounded body budget."""
        return cls(time.monotonic() + _SCENARIO_BODY_BUDGET_S)

    def seconds(
        self,
        ceiling: float,
        *,
        reserve: float = 0.0,
        pending: Mapping[str, bool] | None = None,
    ) -> float:
        """Return a positive phase budget after reserving later windows.

        `pending`: AC conjuncts the caller computed but has not gated yet. An
        exhausted budget is a void only if none of them is false (ruling 1);
        every conjunct already gated was printed, and the certifier reads it.
        """
        available = self.expires_at - time.monotonic() - reserve
        if available <= 0:
            _scenario_never_formed(
                "shared scenario deadline exhausted before reserved windows",
                {"ceiling": ceiling, "reserve": reserve, "available": available},
                pending=pending or {},
            )
        return min(ceiling, available)

    def milliseconds(
        self,
        ceiling: int,
        *,
        reserve: float = 0.0,
        pending: Mapping[str, bool] | None = None,
    ) -> int:
        """Return a Playwright timeout derived from the shared deadline."""
        granted = self.seconds(ceiling / 1_000, reserve=reserve, pending=pending)
        return max(1, round(granted * 1_000))


_FIELD_PROBE = r"""
(() => {
  const NativeAudioContext = window.AudioContext || window.webkitAudioContext;
  const NativeWorklet = window.AudioWorkletNode;
  const NativeInt16Array = window.Int16Array;
  const NativeUint8Array = window.Uint8Array;
  const nativeInt16Set = NativeInt16Array.prototype.set;
  const nativeBtoa = window.btoa.bind(window);
  const fixtureContext = new NativeAudioContext();
  let fixtureDestination = null;
  let startOnSourceAttach = null;
  let lastEncoding = null;
  const workletObjects = new WeakSet();
  const derivedBuffers = new WeakMap();
  const pendingDerivedBinaries = new Map();

  const probe = {
    createdAt: performance.now(),
    creationAt: null,
    preparedFirstTwoAt: null,
    status: [],
    mutations: 0,
    pending: [],
    gestures: [],
    sent: [],
    received: [],
    workletNodes: [],
    workletRuns: [],
    peers: [],
    contexts: [],
    micHandouts: [],
    micStops: [],
    visibility: [],
    lifecycleListenerAdds: 0,
    lifecycleExecutions: [],
    playback: [],
    mediaPlays: [],
    // RCA-only: capture PCM the run ledger did not keep (no open run, or after `done`).
    unkeptCapture: { chunks: 0, samples: 0, lastAt: null },
    scenario: {
      firstTwo: { started: false, finished: false, error: null, turns: [] },
      third: { started: false, finished: false, error: null, turns: [] },
    },
  };
  window.__fieldProbe = probe;

  const stamp = () => performance.now();
  const DIAGNOSTIC_ARRAY_LIMIT = 16;
  const openCaptureRun = (kind, producerRun = null, startMeta = null) => ({
    startedAt: stamp(), stopAt: null, doneAt: null, chunks: [],
    kind, producerRun, startMeta, stopMeta: null, doneMeta: null, doneCount: 0,
  });
  const noteUnkeptCapture = (samples) => {
    probe.unkeptCapture.chunks += 1;
    probe.unkeptCapture.samples += samples;
    probe.unkeptCapture.lastAt = stamp();
  };
  const boundedMeta = (data) => {
    const meta = {};
    for (const [key, value] of Object.entries(data ?? {})) {
      if (key === "pcm" || key === "done") continue;
      if (Array.isArray(value)) {
        meta[key] = value.slice(0, DIAGNOSTIC_ARRAY_LIMIT);
        if (value.length > DIAGNOSTIC_ARRAY_LIMIT) meta[`${key}Length`] = value.length;
      } else meta[key] = value;
    }
    return meta;
  };
  const logStatus = () => {
    const status = document.querySelector("#status");
    if (status) probe.status.push({ at: stamp(), text: (status.textContent || "").trim() });
  };
  const inspectMessage = (message) => {
    if (!(message instanceof HTMLElement) || !message.classList.contains("msg")) return;
    const role = message.classList.contains("user")
      ? "user"
      : message.classList.contains("assistant") ? "assistant" : null;
    const pending = message.matches(
      "[data-voice-pending], [data-awaiting-echo], [data-voice-unheard], [data-voice-unsent], [data-voice-undelivered]"
    );
    if (pending) {
      probe.pending.push({
        at: stamp(), role, className: message.className,
        text: (message.textContent || "").trim(), present: message.isConnected,
        undelivered: message.matches("[data-voice-undelivered]"),
        turnId: message.dataset.turnId || null,
      });
    }
    const words = (message.dataset.transcript || message.textContent || "").trim();
    if (!role || pending || !words) return;
    if (!message.__fieldPlayback) {
      message.__fieldPlayback = {
        index: probe.playback.length, role, appearedAt: stamp(), controlAt: null,
        turnId: message.dataset.turnId || null,
        sessionId: message.dataset.sessionId || null,
        text: words,
      };
      probe.playback.push(message.__fieldPlayback);
    }
    if (message.querySelector(".play-button") && message.__fieldPlayback.controlAt === null) {
      message.__fieldPlayback.controlAt = stamp();
    }
  };

  new MutationObserver((records) => {
    for (const record of records) {
      probe.mutations += 1;
      for (const node of record.addedNodes) {
        if (!(node instanceof HTMLElement)) continue;
        inspectMessage(node);
        for (const message of node.querySelectorAll?.(".msg") || []) inspectMessage(message);
      }
      const owner = record.target instanceof HTMLElement
        ? record.target.closest(".msg")
        : record.target.parentElement?.closest(".msg");
      if (owner) inspectMessage(owner);
      if (record.target === document.querySelector("#status")
          || record.target.parentElement === document.querySelector("#status")) logStatus();
    }
  }).observe(document, { childList: true, subtree: true, attributes: true, characterData: true });

  const nativeAddEventListener = EventTarget.prototype.addEventListener;
  EventTarget.prototype.addEventListener = function (type, listener, options) {
    let installed = listener;
    if (this === document && type === "visibilitychange" && typeof listener === "function") {
      const source = Function.prototype.toString.call(listener);
      // capture-v62 delegates background hide parking into
      // `parkVoiceCaptureForHiddenPage(event)` (and hard departure into
      // `disconnectConversationForHiddenPage(event)`); keep the direct dock check
      // too so legacy listeners (or a duplicate dock listener) still register.
      if (source.includes("parkVoiceCaptureForHiddenPage")
          || source.includes("disconnectConversationForHiddenPage")
          || /VoiceDock\??\.endGestureForLifecycle/.test(source)) {
        probe.lifecycleListenerAdds += 1;
        installed = function (...args) {
          probe.lifecycleExecutions.push({ at: stamp(), state: document.visibilityState });
          return listener.apply(this, args);
        };
      }
    }
    return nativeAddEventListener.call(this, type, installed, options);
  };
  nativeAddEventListener.call(document, "visibilitychange", () => {
    probe.visibility.push({ at: stamp(), state: document.visibilityState });
  });

  const nativePlay = HTMLMediaElement.prototype.play;
  HTMLMediaElement.prototype.play = function (...args) {
    const witness = {
      // `src` is what was asked for; `currentSrc` lags until resource selection runs.
      at: stamp(), src: this.src || this.currentSrc || "", media: this,
      resolved: false, rejected: null,
    };
    probe.mediaPlays.push(witness);
    const result = nativePlay.apply(this, args);
    Promise.resolve(result).then(
      () => { witness.resolved = true; },
      (error) => { witness.rejected = String(error); },
    );
    return result;
  };

  const nativeClose = RTCPeerConnection.prototype.close;
  window.RTCPeerConnection = class extends RTCPeerConnection {
    constructor(...args) {
      super(...args);
      const peer = { id: probe.peers.length + 1, createdAt: stamp(), events: [] };
      this.__fieldPeer = peer;
      probe.peers.push(peer);
      const note = (what, detail = null) => peer.events.push({ at: stamp(), what, detail });
      this.addEventListener("connectionstatechange", () => note("pc", this.connectionState));
      const attach = () => {
        const dtls = this.sctp?.transport;
        if (!dtls || this.__fieldDtlsAttached) return Boolean(dtls);
        this.__fieldDtlsAttached = true;
        note("dtls", dtls.state);
        dtls.addEventListener("statechange", () => note("dtls", dtls.state));
        return true;
      };
      if (!attach()) {
        const poll = setInterval(() => { if (attach()) clearInterval(poll); }, 10);
        setTimeout(() => clearInterval(poll), 60000);
      }
    }
    close(...args) {
      this.__fieldPeer?.events.push({ at: stamp(), what: "close_called", detail: null });
      return nativeClose.apply(this, args);
    }
  };
  const NativePeer = Object.getPrototypeOf(window.RTCPeerConnection);
  const nativeSetRemote = NativePeer.prototype?.setRemoteDescription
    || RTCPeerConnection.prototype.setRemoteDescription;
  const setRemoteOwner = window.RTCPeerConnection.prototype;
  setRemoteOwner.setRemoteDescription = function (...args) {
    this.__fieldPeer?.events.push({ at: stamp(), what: "answer_applied", detail: null });
    return nativeSetRemote.apply(this, args);
  };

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
        allWorklet: true, ranges: [],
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
      const record = args[0] instanceof ArrayBuffer ? derivedBuffers.get(args[0]) : null;
      if (fullWorkletCoverage(record)) {
        let binary = "";
        for (let index = 0; index < view.length; index += 1) {
          binary += String.fromCharCode(view[index]);
        }
        pendingDerivedBinaries.set(binary, (pendingDerivedBinaries.get(binary) || 0) + 1);
      }
      return view;
    },
  });
  window.btoa = (binary) => {
    const encoded = nativeBtoa(binary);
    const pending = pendingDerivedBinaries.get(binary) || 0;
    if (pending === 1) pendingDerivedBinaries.delete(binary);
    else if (pending > 1) pendingDerivedBinaries.set(binary, pending - 1);
    lastEncoding = { encoded, bytes: binary.length, workletDerived: pending > 0 };
    return encoded;
  };
  window.AudioWorkletNode = new Proxy(NativeWorklet, {
    construct(target, args) {
      const node = Reflect.construct(target, args, target);
      const nodeRecord = {
        processor: args[1], sampleRate: args[0]?.sampleRate,
        nativeFrames: args[2]?.processorOptions?.nativeFrames === true, runs: [],
      };
      probe.workletNodes.push(nodeRecord);
      let active = null;
      const postMessage = node.port.postMessage.bind(node.port);
      node.port.postMessage = (message, ...rest) => {
        if (message === "start") {
          active = openCaptureRun("worklet");
          nodeRecord.runs.push(active);
          probe.workletRuns.push(active);
        } else if (message === "stop" && active) active.stopAt = stamp();
        return postMessage(message, ...rest);
      };
      node.port.addEventListener("message", (event) => {
        if (event.data instanceof NativeInt16Array) {
          workletObjects.add(event.data);
          if (active) active.chunks.push(event.data);
          else noteUnkeptCapture(event.data.length);
        } else if (event.data?.done && active) {
          active.doneAt = stamp();
          active.doneMeta = boundedMeta(event.data);
          active.doneCount += 1;
          active = null;
        }
      });
      return node;
    },
  });

  // The track-processor producer: a capture node whose PCM is 16 kHz by
  // construction (`mic-capture-pcm.js`), with one run per start, like the worklet.
  window.Worker = new Proxy(window.Worker, {
    construct(target, args) {
      const worker = Reflect.construct(target, args, target);
      if (String(args[0] ?? "").includes("/capture-v62/mic-capture-worker.js")) {
        return observeV62Worker(worker);
      }
      if (!String(args[0] ?? "").includes("mic-capture-worker.js")) return worker;
      const nodeRecord = { processor: "mic-capture", sampleRate: 16000, runs: [] };
      probe.workletNodes.push(nodeRecord);
      const runsByProducerRun = new Map();
      const postMessage = worker.postMessage.bind(worker);
      worker.postMessage = (message, ...rest) => {
        if (message?.cmd === "start") {
          const run = openCaptureRun(
            "mstp", message.run ?? null, { at: message.at ?? null, after: message.after ?? null },
          );
          nodeRecord.runs.push(run);
          probe.workletRuns.push(run);
          runsByProducerRun.set(message.run, run);
        } else if (message?.cmd === "stop") {
          const run = runsByProducerRun.get(message.run);
          if (run) {
            run.stopAt = stamp();
            run.stopMeta = { stop: message.stop ?? null, at: message.at ?? null };
          }
        }
        return postMessage(message, ...rest);
      };
      worker.addEventListener("message", (event) => {
        const run = runsByProducerRun.get(event.data?.run) || null;
        if (event.data?.pcm instanceof NativeInt16Array) {
          workletObjects.add(event.data.pcm);
          if (run && run.doneAt === null) run.chunks.push(event.data.pcm);
          else noteUnkeptCapture(event.data.pcm.length);
        } else if (event.data?.done && run) {
          run.doneAt = stamp();
          run.doneMeta = boundedMeta(event.data);
          run.doneCount += 1;
        }
      });
      return worker;
    },
  });

  // capture-v62, either producer: its worker reads the source itself and posts each
  // sealed turn as a publication (`effect-start`, `pcm` packets, `effect-end`), so
  // each publication is a capture run and its packets the capture output.
  function observeV62Worker(worker) {
    const nodeRecord = { processor: "capture-v62", sampleRate: null, runs: [] };
    probe.workletNodes.push(nodeRecord);
    const transfers = new Map();
    // Sources a native capture-render output reaches through a track processor in the worker.
    const nativeSources = new Set();
    let attachedSource = null;
    const post = worker.postMessage.bind(worker);
    worker.postMessage = (message, ...rest) => {
      const result = post(message, ...rest);
      const scenario = probe.scenario.firstTwo;
      if (message?.type === "attach" && (message.readable || message.port)) {
        if (message.readable && !message.port && message.nativeFrames === true && probe.workletNodes.some(
          (node) => node.processor === "capture-render" && node.nativeFrames)) nativeSources.add(message.source);
        else nativeSources.delete(message.source);
        const source = { at: stamp(), id: message.source, epoch: message.sourceEpoch ?? null };
        attachedSource = source;
        const start = startOnSourceAttach;
        startOnSourceAttach = null;
        // Let the graph finish installing the source before dispatching the press.
        if (start) queueMicrotask(() => start(source));
      } else if (message?.type === "detach" && message.source === attachedSource?.id) {
        attachedSource = null;
      } else if (message?.type === "arm" && message.mode === "manual"
        && scenario.firstSource && !scenario.firstArm) {
        scenario.firstArm = {
          source: attachedSource,
          mappedEpoch: message.frameMapping?.sourceEpoch ?? null,
        };
      }
      return result;
    };
    worker.addEventListener("message", ({ data }) => {
      if (data?.type === "effect-start" && data.effect?.type === "publication") {
        const run = openCaptureRun("v62", data.effect.id ?? null, {
          rate: data.effect.rate ?? null, source: data.effect.source ?? null,
          nativeTrackProcessor: nativeSources.has(data.effect.source),
        });
        nodeRecord.sampleRate = data.effect.rate ?? null;
        nodeRecord.runs.push(run);
        probe.workletRuns.push(run);
        transfers.set(data.id, run);
      } else if (data?.type === "pcm" && data.pcm instanceof NativeInt16Array) {
        const run = transfers.get(data.id);
        if (run) {
          workletObjects.add(data.pcm);
          run.chunks.push(data.pcm);
        }
      } else if (data?.type === "effect-end" && transfers.has(data.id)) {
        const run = transfers.get(data.id);
        run.doneAt = stamp();
        run.doneCount += 1;
        transfers.delete(data.id);
      }
    });
    return worker;
  }

  const nativeStop = MediaStreamTrack.prototype.stop;
  MediaStreamTrack.prototype.stop = function (...args) {
    // Only microphone tracks this page was handed: the capture producer's own
    // clones are stopped by the producer and are not the owner's microphone.
    if (this.kind === "audio" && probe.micHandouts.some((handout) => handout.id === this.id)) {
      probe.micStops.push({ at: stamp(), id: this.id, before: this.readyState });
    }
    return nativeStop.apply(this, args);
  };
  const micIsLive = () => fixtureDestination?.stream?.getAudioTracks()[0]?.readyState === "live";
  const ensureMic = async () => {
    if (!micIsLive()) {
      fixtureDestination = fixtureContext.createMediaStreamDestination();
      window.__keepMicAlive(fixtureContext, fixtureDestination);
    }
    await fixtureContext.resume();
    return fixtureDestination;
  };
  navigator.mediaDevices.getUserMedia = async () => {
    const destination = await ensureMic();
    const track = destination.stream.getAudioTracks()[0];
    probe.micHandouts.push({ at: stamp(), id: track.id, state: track.readyState });
    return destination.stream;
  };

  const createDataChannel = RTCPeerConnection.prototype.createDataChannel;
  RTCPeerConnection.prototype.createDataChannel = function (...args) {
    const channel = createDataChannel.apply(this, args);
    const peer = this.__fieldPeer;
    peer?.events.push({ at: stamp(), what: "dc_created", detail: channel.label });
    channel.addEventListener("open", () => peer?.events.push({ at: stamp(), what: "dc", detail: "open" }));
    channel.addEventListener("close", () => peer?.events.push({ at: stamp(), what: "dc", detail: "closed" }));
    const send = channel.send.bind(channel);
    channel.send = (data) => {
      try {
        const message = JSON.parse(data);
        if (message?.type === "audio_turn") {
          const derived = message.phase === "chunk"
            && lastEncoding?.encoded === message.pcm
            && lastEncoding?.bytes === atob(message.pcm).length
            && lastEncoding?.workletDerived === true;
          probe.sent.push({ ...message, at: stamp(), workletDerived: message.phase === "chunk" ? derived : null });
        } else {
          probe.sent.push({ ...message, at: stamp() });
        }
      } catch {}
      lastEncoding = null;
      return send(data);
    };
    channel.addEventListener("message", (event) => {
      try { probe.received.push({ ...JSON.parse(event.data), __at: stamp() }); } catch {}
    });
    return channel;
  };

  document.addEventListener("therapy:voice-start", (event) => {
    probe.gestures.push({ at: stamp(), type: "start", mode: event.detail?.mode });
  });
  document.addEventListener("therapy:voice-end", (event) => {
    probe.gestures.push({ at: stamp(), type: "end", cancelled: Boolean(event.detail?.cancelled) });
  });
  // capture-v62 dispatches neither: its gestures as its capture worker receives them.
  (window.__v62CaptureListeners ||= []).push((record) => {
    if (record.kind === "start") probe.gestures.push({ at: stamp(), type: "start", mode: record.mode });
    else if (record.kind === "end") probe.gestures.push({ at: stamp(), type: "end", cancelled: record.cancelled });
  });

  const pointer = (mic, pointerId, type, buttons) => {
    const box = mic.getBoundingClientRect();
    mic.dispatchEvent(new PointerEvent(type, {
      bubbles: true, cancelable: true, pointerId, pointerType: "mouse",
      isPrimary: true, button: 0, buttons,
      clientX: box.left + box.width / 2, clientY: box.top + box.height / 2,
    }));
  };
  const decode = async (encoded) => {
    const bytes = NativeUint8Array.from(atob(encoded), (value) => value.charCodeAt(0));
    return fixtureContext.decodeAudioData(bytes.buffer);
  };
  const playBuffer = async (buffer, destination) => {
    const source = fixtureContext.createBufferSource();
    source.buffer = buffer;
    source.connect(destination);
    const ended = new Promise((resolve) => source.addEventListener("ended", resolve, { once: true }));
    source.start();
    await ended;
  };
  const audioClockGap = async (seconds, destination) => {
    if (seconds <= 0) return;
    const marker = fixtureContext.createConstantSource();
    const gain = fixtureContext.createGain();
    gain.gain.value = 0;
    marker.connect(gain).connect(destination);
    const ended = new Promise((resolve) => marker.addEventListener("ended", resolve, { once: true }));
    marker.start();
    marker.stop(fixtureContext.currentTime + seconds);
    await ended;
  };
  const nextGesture = (type, after) => new Promise((resolve) => {
    const poll = () => {
      const found = probe.gestures.find((event) => event.type === type && event.at >= after);
      if (found) resolve(found); else requestAnimationFrame(poll);
    };
    poll();
  });
  const prepareTurn = async (clips) => ({
    destination: await ensureMic(),
    buffers: await Promise.all(clips.map(decode)),
  });
  const playTurn = async (prepared, gapSeconds, pointerId, firstScenario = null) => {
    const { destination, buffers } = prepared;
    const mic = document.getElementById("mic");
    if (!mic) throw new Error("the shipped microphone button is missing");
    const pressAt = stamp();
    pointer(mic, pointerId, "pointerdown", 1);
    await nextGesture("start", pressAt);
    if (firstScenario && (firstScenario.firstArm?.source !== firstScenario.firstSource
      || firstScenario.firstArm?.mappedEpoch !== firstScenario.firstSource.epoch)) {
      throw new Error("the first press did not arm on the just-attached recorder source");
    }
    const startedAt = stamp();
    await playBuffer(buffers[0], destination);
    let pause = null;
    if (gapSeconds > 0) {
      window.dispatchEvent(new Event("blur"));
      const track = destination.stream.getAudioTracks()[0];
      pause = {
        blurAt: stamp(), visibility: document.visibilityState,
        trackState: track?.readyState, trackMuted: track?.muted,
        micPressed: mic.getAttribute("aria-pressed"),
      };
      await audioClockGap(gapSeconds, destination);
    }
    for (const buffer of buffers.slice(1)) await playBuffer(buffer, destination);
    const releaseAt = stamp();
    pointer(mic, pointerId, "pointerup", 0);
    const ended = await nextGesture("end", releaseAt);
    return {
      pressAt, startedAt, releaseAt, endedAt: ended.at,
      cancelled: ended.cancelled === true, gapSeconds, pause,
      sourceDurationSeconds: buffers.reduce((total, buffer) => total + buffer.duration, 0),
    };
  };

  window.__fieldMarkCreation = () => {
    probe.creationAt = stamp();
    probe.status = [];
    probe.mutations = 0;
    probe.pending = [];
    logStatus();
  };
  let preparedFirstTwo = null;
  window.__fieldPrepareFirstTwo = async (payload) => {
    preparedFirstTwo = {
      first: await prepareTurn(payload.first),
      second: await prepareTurn(payload.second),
      pauseSeconds: payload.pauseSeconds,
      interTurnGapSeconds: payload.interTurnGapSeconds,
    };
    probe.preparedFirstTwoAt = stamp();
  };
  window.__fieldCreateAndStartFirstTwo = () => {
    if (!preparedFirstTwo) throw new Error("the first-two audio was not prepared");
    const scenario = probe.scenario.firstTwo;
    if (scenario.started) throw new Error("the first-two scenario already started");
    scenario.started = true;
    window.__fieldMarkCreation();
    startOnSourceAttach = async (source) => {
      scenario.firstSource = source;
      try {
        const first = await playTurn(preparedFirstTwo.first, preparedFirstTwo.pauseSeconds, 71, scenario);
        scenario.turns.push(first);
        await audioClockGap(preparedFirstTwo.interTurnGapSeconds, preparedFirstTwo.second.destination);
        const second = await playTurn(preparedFirstTwo.second, 0, 72);
        scenario.turns.push(second);
        scenario.releaseToPressMs = second.pressAt - first.releaseAt;
        scenario.releaseToReleaseMs = second.releaseAt - first.releaseAt;
        scenario.finished = true;
      } catch (error) {
        scenario.error = `${error?.name || "Error"}: ${error?.message || error}`;
      }
    };
    document.getElementById("session-new")?.click();
    void startVoiceInput();
  };
  window.__fieldStartThird = (clips) => {
    const scenario = probe.scenario.third;
    if (scenario.started) throw new Error("the third scenario already started");
    scenario.started = true;
    void (async () => {
      try {
        scenario.turns.push(await playTurn(await prepareTurn(clips), 0, 73));
        scenario.finished = true;
      } catch (error) {
        scenario.error = `${error?.name || "Error"}: ${error?.message || error}`;
      }
    })();
  };

  const uniqueAudio = () => {
    const unique = new Map();
    for (const message of probe.sent.filter((item) => item.type === "audio_turn")) {
      const key = `${message.turn_id}:${message.seq}:${message.phase}`;
      if (!unique.has(key)) unique.set(key, message);
    }
    return [...unique.values()];
  };
  const turnSummaries = () => {
    const turns = new Map();
    for (const message of uniqueAudio()) {
      let turn = turns.get(message.turn_id);
      if (!turn) {
        turn = { turnId: message.turn_id, phases: [], chunks: 0, samples: 0, workletChunks: 0 };
        turns.set(message.turn_id, turn);
      }
      turn.phases.push(message.phase);
      if (message.phase !== "chunk") continue;
      turn.chunks += 1;
      turn.samples += atob(message.pcm).length / 2;
      if (message.workletDerived) turn.workletChunks += 1;
    }
    return [...turns.values()];
  };
  window.__fieldTrackProcessorRuns = () => probe.workletRuns.map(
    (run) => run.kind === "mstp" || (run.kind === "v62" && run.startMeta?.nativeTrackProcessor === true),
  );
  window.__fieldWorkletWire = () => {
    const turns = new Map();
    for (const message of uniqueAudio()) {
      if (!turns.has(message.turn_id)) turns.set(message.turn_id, []);
      if (message.phase === "chunk") turns.get(message.turn_id).push(message);
    }
    return [...turns.entries()].map(([turnId, chunks], index) => {
      const wire = [];
      for (const message of chunks.sort((left, right) => left.seq - right.seq)) {
        const bytes = atob(message.pcm);
        for (let offset = 0; offset + 1 < bytes.length; offset += 2) {
          const raw = bytes.charCodeAt(offset) | (bytes.charCodeAt(offset + 1) << 8);
          wire.push(raw >= 0x8000 ? raw - 0x10000 : raw);
        }
      }
      const run = probe.workletRuns[index];
      const worklet = run ? run.chunks.flatMap((chunk) => [...chunk]) : [];
      let mismatchAt = null;
      const compared = Math.min(wire.length, worklet.length);
      for (let offset = 0; offset < compared; offset += 1) {
        if (wire[offset] !== worklet[offset]) { mismatchAt = offset; break; }
      }
      if (mismatchAt === null && wire.length !== worklet.length) mismatchAt = compared;
      return { turnId, wireSamples: wire.length, workletSamples: worklet.length, mismatchAt };
    });
  };

  // RCA-only, never gated: explains one `__fieldWorkletWire()` result, which it
  // takes as input so the pairing it reports is the oracle's by construction.
  const DIAGNOSTIC_RADIUS = 64;
  const DIAGNOSTIC_WIRE_ROWS = 2048;
  const DIAGNOSTIC_DUPLICATES = 256;
  const DIAGNOSTIC_SIZE_RUNS = 64;
  const DIAGNOSTIC_REALIGN_REACH = 8192;
  const decodeChunk = (encoded) => {
    const bytes = atob(encoded);
    const samples = [];
    for (let offset = 0; offset + 1 < bytes.length; offset += 2) {
      const raw = bytes.charCodeAt(offset) | (bytes.charCodeAt(offset + 1) << 8);
      samples.push(raw >= 0x8000 ? raw - 0x10000 : raw);
    }
    return samples;
  };
  const firstDifference = (left, right) => {
    const compared = Math.min(left.length, right.length);
    for (let index = 0; index < compared; index += 1) {
      if (left[index] !== right[index]) return index;
    }
    return left.length === right.length ? null : compared;
  };
  const sizeRuns = (sizes) => {
    const runs = [];
    for (const size of sizes) {
      const last = runs[runs.length - 1];
      if (last && last[0] === size) last[1] += 1;
      else runs.push([size, 1]);
    }
    return { runs: runs.slice(0, DIAGNOSTIC_SIZE_RUNS), truncated: runs.length > DIAGNOSTIC_SIZE_RUNS };
  };
  const locateSample = (spans, at) => {
    const span = spans.find((item) => at >= item.offset && at < item.offset + item.samples);
    return span ? { ...span, offsetInChunk: at - span.offset } : null;
  };
  // Shifts s for which source[at, at+width) reappears as target[at+s, at+s+width).
  const realign = (source, target, at) => {
    const width = Math.min(DIAGNOSTIC_RADIUS, source.length - at);
    const shifts = [];
    let matches = 0;
    if (width <= 0) return { width: 0, matches, shifts };
    for (let shift = -DIAGNOSTIC_REALIGN_REACH; shift <= DIAGNOSTIC_REALIGN_REACH; shift += 1) {
      const base = at + shift;
      if (shift === 0 || base < 0 || base + width > target.length) continue;
      let equal = true;
      for (let index = 0; index < width && equal; index += 1) {
        equal = source[at + index] === target[base + index];
      }
      if (!equal) continue;
      matches += 1;
      if (shifts.length < DIAGNOSTIC_ARRAY_LIMIT) shifts.push(shift);
    }
    return { width, matches, shifts };
  };
  const canonicalFields = (message) => Object.keys(message)
    .filter((key) => key !== "at" && key !== "workletDerived")
    .sort();
  window.__fieldWorkletWireDiagnostics = (comparisons) => {
    const computedAt = stamp();
    const audio = [];
    probe.sent.forEach((message, sentIndex) => {
      if (message.type !== "audio_turn") return;
      const samples = typeof message.pcm === "string" ? decodeChunk(message.pcm) : null;
      audio.push({ message, sentIndex, samples });
    });
    const describe = ({ message, sentIndex, samples }) => ({
      sentIndex, at: message.at ?? null, turnId: message.turn_id ?? null,
      seq: message.seq ?? null, phase: message.phase ?? null,
      samples: samples ? samples.length : null, workletDerived: message.workletDerived ?? null,
    });

    const byKey = new Map();
    for (const entry of audio) {
      const key = `${entry.message.turn_id}:${entry.message.seq}:${entry.message.phase}`;
      if (!byKey.has(key)) byKey.set(key, []);
      byKey.get(key).push(entry);
    }
    const duplicates = [];
    for (const [key, entries] of byKey) {
      if (entries.length < 2) continue;
      const [kept, ...others] = entries;
      const keptFields = canonicalFields(kept.message);
      duplicates.push({
        key, count: entries.length, kept: describe(kept),
        others: others.map((other) => {
          const fields = [...new Set([...keptFields, ...canonicalFields(other.message)])];
          const differingFields = fields.filter(
            (field) => JSON.stringify(kept.message[field]) !== JSON.stringify(other.message[field]),
          );
          return {
            ...describe(other),
            contentIdentical: differingFields.length === 0,
            differingFields,
            firstDifferingSample: kept.samples && other.samples
              ? firstDifference(kept.samples, other.samples) : null,
          };
        }),
      });
    }

    const chunksByTurn = new Map();
    for (const message of uniqueAudio()) {
      if (!chunksByTurn.has(message.turn_id)) chunksByTurn.set(message.turn_id, []);
      if (message.phase === "chunk") chunksByTurn.get(message.turn_id).push(message);
    }
    const pairs = comparisons.map((comparison, index) => {
      const wire = [];
      const wireSpans = [];
      const chunks = [...(chunksByTurn.get(comparison.turnId) || [])]
        .sort((left, right) => left.seq - right.seq);
      for (const message of chunks) {
        const samples = decodeChunk(message.pcm);
        wireSpans.push({ seq: message.seq, sentAt: message.at, offset: wire.length, samples: samples.length });
        for (const sample of samples) wire.push(sample);
      }
      const run = probe.workletRuns[index] ?? null;
      const worklet = [];
      const runSpans = [];
      for (const [chunkIndex, chunk] of (run?.chunks ?? []).entries()) {
        runSpans.push({ chunkIndex, offset: worklet.length, samples: chunk.length });
        for (const sample of chunk) worklet.push(sample);
      }
      const compared = Math.min(wire.length, worklet.length);
      let differingSamples = 0;
      let lastDifferingSample = null;
      for (let offset = 0; offset < compared; offset += 1) {
        if (wire[offset] !== worklet[offset]) {
          differingSamples += 1;
          lastDifferingSample = offset;
        }
      }
      const at = comparison.mismatchAt ?? null;
      const windowStart = at === null ? null : Math.max(0, at - DIAGNOSTIC_RADIUS);
      return {
        wireTurnIndex: index, runIndex: run ? index : null, turnId: comparison.turnId,
        wireSamples: wire.length, workletSamples: worklet.length, mismatchAt: at,
        reconstructionMatchesOracle: wire.length === comparison.wireSamples
          && worklet.length === comparison.workletSamples
          && firstDifference(wire, worklet) === at,
        wireChunkSeqs: wireSpans.map((span) => span.seq),
        differingSamples, lastDifferingSample,
        wireChunkAtMismatch: at === null ? null : locateSample(wireSpans, at),
        runChunkAtMismatch: at === null ? null : locateSample(runSpans, at),
        window: at === null ? null : {
          start: windowStart,
          wire: wire.slice(windowStart, at + DIAGNOSTIC_RADIUS),
          worklet: worklet.slice(windowStart, at + DIAGNOSTIC_RADIUS),
        },
        wireFromMismatchFoundInWorklet: at === null ? null : realign(wire, worklet, at),
        workletFromMismatchFoundInWire: at === null ? null : realign(worklet, wire, at),
      };
    });

    return {
      computedAt,
      elapsedMs: stamp() - computedAt,
      captureKind: window.__therapyCaptureKind ?? null,
      workletNodes: probe.workletNodes.map((node) => ({
        processor: node.processor, sampleRate: node.sampleRate ?? null, runs: node.runs.length,
      })),
      runs: probe.workletRuns.map((run, index) => ({
        index, kind: run.kind ?? null, producerRun: run.producerRun ?? null,
        startedAt: run.startedAt, stopAt: run.stopAt, doneAt: run.doneAt,
        doneCount: run.doneCount ?? null, startMeta: run.startMeta ?? null,
        stopMeta: run.stopMeta ?? null, doneMeta: run.doneMeta ?? null,
        chunks: run.chunks.length,
        samples: run.chunks.reduce((total, chunk) => total + chunk.length, 0),
        firstChunkSamples: run.chunks[0]?.length ?? null,
        lastChunkSamples: run.chunks[run.chunks.length - 1]?.length ?? null,
        chunkSizes: sizeRuns(run.chunks.map((chunk) => chunk.length)),
      })),
      unkeptCapture: probe.unkeptCapture,
      wireMessageCount: audio.length,
      wireMessagesTruncated: audio.length > DIAGNOSTIC_WIRE_ROWS,
      wireMessages: audio.slice(0, DIAGNOSTIC_WIRE_ROWS).map(describe),
      duplicateKeyCount: duplicates.length,
      duplicatesTruncated: duplicates.length > DIAGNOSTIC_DUPLICATES,
      duplicates: duplicates.slice(0, DIAGNOSTIC_DUPLICATES),
      pairs,
    };
  };
  window.__fieldSilence = (turnId) => {
    const chunks = uniqueAudio()
      .filter((message) => message.turn_id === turnId && message.phase === "chunk")
      .sort((left, right) => left.seq - right.seq);
    const samples = [];
    for (const message of chunks) {
      const bytes = atob(message.pcm);
      for (let offset = 0; offset + 1 < bytes.length; offset += 2) {
        const raw = bytes.charCodeAt(offset) | (bytes.charCodeAt(offset + 1) << 8);
        samples.push(raw >= 0x8000 ? raw - 0x10000 : raw);
      }
    }
    const peak = samples.reduce((value, sample) => Math.max(value, Math.abs(sample)), 0);
    const speechThreshold = Math.max(64, Math.floor(peak / 8));
    const midpoint = Math.floor(samples.length / 2);
    let leftLandmark = -1;
    for (let index = 0; index < midpoint; index += 1) {
      if (Math.abs(samples[index]) >= speechThreshold) leftLandmark = index;
    }
    let rightLandmark = -1;
    for (let index = midpoint; index < samples.length; index += 1) {
      if (Math.abs(samples[index]) >= speechThreshold) { rightLandmark = index; break; }
    }
    let longest = 0;
    let run = 0;
    for (let index = Math.max(0, leftLandmark); index <= rightLandmark; index += 1) {
      if (Math.abs(samples[index]) <= 2) { run += 1; longest = Math.max(longest, run); }
      else run = 0;
    }
    const edgeSlack = Math.round(0.25 * 16000);
    const residueStart = Math.min(samples.length, leftLandmark + edgeSlack);
    const residueEnd = Math.max(residueStart, rightLandmark - edgeSlack);
    let residuePeak = 0;
    for (let index = residueStart; index < residueEnd; index += 1) {
      residuePeak = Math.max(residuePeak, Math.abs(samples[index]));
    }
    const flankWidth = Math.round(0.25 * 16000);
    let leftPeak = 0;
    for (let index = Math.max(0, leftLandmark - flankWidth); index <= leftLandmark; index += 1) {
      leftPeak = Math.max(leftPeak, Math.abs(samples[index]));
    }
    let rightPeak = 0;
    for (let index = rightLandmark; index < Math.min(samples.length, rightLandmark + flankWidth); index += 1) {
      rightPeak = Math.max(rightPeak, Math.abs(samples[index]));
    }
    return {
      samples: samples.length, peak, speechThreshold, leftLandmark, rightLandmark,
      longestSilentRun: longest, edgeSlack, residueStart, residueEnd, residuePeak,
      leftPeak, rightPeak, flankDenominator: Math.min(leftPeak, rightPeak),
    };
  };
  window.__fieldSnapshot = () => ({
    creationAt: probe.creationAt,
    preparedFirstTwoAt: probe.preparedFirstTwoAt,
    status: probe.status,
    mutations: probe.mutations,
    pending: probe.pending,
    gestures: probe.gestures,
    received: probe.received,
    turnSummaries: turnSummaries(),
    workletNodes: probe.workletNodes.map((node) => ({ processor: node.processor, sampleRate: node.sampleRate })),
    workletRuns: probe.workletRuns.map((run) => ({
      startedAt: run.startedAt, stopAt: run.stopAt, doneAt: run.doneAt,
      chunks: run.chunks.length,
      samples: run.chunks.reduce((total, chunk) => total + chunk.length, 0),
      peak: run.chunks.reduce(
        (maximum, chunk) => chunk.reduce((value, sample) => Math.max(value, Math.abs(sample)), maximum), 0
      ),
    })),
    micHandouts: probe.micHandouts,
    micStops: probe.micStops,
    fixtureTrackState: fixtureDestination?.stream?.getAudioTracks()[0]?.readyState || null,
    visibility: probe.visibility,
    lifecycleListenerAdds: probe.lifecycleListenerAdds,
    lifecycleExecutions: probe.lifecycleExecutions,
    peers: probe.peers,
    playback: probe.playback,
    mediaPlays: probe.mediaPlays.map((play) => ({
      at: play.at, src: play.src, resolved: play.resolved, rejected: play.rejected,
      currentTime: play.media?.currentTime ?? null, duration: play.media?.duration ?? null,
      ended: play.media?.ended === true,
    })),
    currentMessages: [...document.querySelectorAll(".msg")].map((message) => ({
      role: message.classList.contains("user") ? "user"
        : message.classList.contains("assistant") ? "assistant" : null,
      text: (message.dataset.transcript || message.textContent || "").trim(),
      turnId: message.dataset.turnId || null,
      sessionId: message.dataset.sessionId || null,
      pending: message.matches(
        "[data-voice-pending], [data-awaiting-echo], [data-voice-unheard], [data-voice-unsent], [data-voice-undelivered]"
      ),
      hasControl: Boolean(message.querySelector(".play-button")),
      audioUrl: message.dataset.audioUrl || null,
    })),
    scenario: probe.scenario,
  });
})();
"""


def _gate(
    ac: str,
    claim: str,
    *,
    passed: bool,
    conjuncts: Mapping[str, bool],
    window: Mapping[str, object],
    witness: object,
    reddening: object,
    measured: Mapping[str, object] | None = None,
) -> None:
    """Emit and enforce one independently falsifiable acceptance claim."""
    payload: dict[str, object] = {
        "ac": ac,
        "claim": claim,
        "evaluated": True,
        "passed": passed,
        "conjuncts": dict(conjuncts),
        "window": dict(window),
        "witness": witness,
        "reddening": reddening,
    }
    if measured is not None:
        payload["measured"] = dict(measured)
    print(f"GATE_ASSERTION {json.dumps(payload, sort_keys=True)}", flush=True)
    assert passed == all(conjuncts.values()), (
        f"{ac} {claim} aggregate disagrees with named conjuncts: {conjuncts!r}"
    )
    assert passed, f"{ac} {claim} failed: {json.dumps(payload, sort_keys=True)}"


def _scenario_never_formed(
    message: str,
    evidence: Mapping[str, object],
    *,
    pending: Mapping[str, bool] | None = None,
) -> Never:
    """VOID: a stimulus the scenario needs could not be built (ruling 2026-11-08 (2)).

    `_gate` prints every claim as it is computed, so a claim already failed
    reaches the certifier as a failed marker (N4) and wins. `pending` carries
    what was computed but not yet gated; none of it is explained, so any false
    conjunct there makes this a RED (ruling 1).
    """
    declare_void("precondition", message, evidence, pending=pending or {}, explains={})


@pytest.fixture
def field_push_probe() -> Iterator[tuple[ProbeHTTPServer, list[dict[str, Any]]]]:
    """Collect service-worker receipt evidence for this one field session."""
    server, events = serve(_PROBE_PORT)
    events.clear()
    try:
        yield server, events
    finally:
        server.close(timeout=_CLEANUP_BUDGET_S)


def _encoded_fixture(name: str) -> str:
    """Return a checked-in spoken fixture as browser-decodable base64."""
    path = _AUDIO_DIR / name
    assert path.is_file(), f"missing spoken fixture: {path}"
    return base64.b64encode(path.read_bytes()).decode("ascii")


def _spoken_words(name: str) -> str:
    """Read the declarative source sentence for a generated fixture."""
    manifest_object: object = json.loads(
        (_AUDIO_DIR / "spoken.json").read_text(encoding="utf-8")
    )
    assert isinstance(manifest_object, dict), "spoken fixture manifest is not an object"
    manifest = cast("dict[str, object]", manifest_object)
    entry_object = manifest.get(name)
    assert isinstance(entry_object, dict), f"{name} has no manifest entry"
    entry = cast("dict[str, object]", entry_object)
    text = entry.get("text")
    assert isinstance(text, str), f"{name} has no declared text"
    assert text.strip(), f"{name} has empty declared text"
    return text


def _fixture_quiet_run(names: Sequence[str]) -> int:
    """Measure fixture-only quiet so the injected pause must add positive margin."""
    longest = 0
    current = 0
    for name in names:
        with wave.open(str(_AUDIO_DIR / name), "rb") as recording:
            assert (
                recording.getnchannels(),
                recording.getsampwidth(),
                recording.getframerate(),
            ) == (1, 2, _RATE)
            pcm = recording.readframes(recording.getnframes())
        for offset in range(0, len(pcm), 2):
            sample = int.from_bytes(pcm[offset : offset + 2], "little", signed=True)
            if abs(sample) <= _SILENT_SAMPLE_CEILING:
                current += 1
                longest = max(longest, current)
            else:
                current = 0
    return longest


def _snapshot(page: Page) -> dict[str, object]:
    """Read bounded field-probe evidence."""
    assert_v62_capture_probe_clean(page)
    return cast("dict[str, object]", page.evaluate("() => window.__fieldSnapshot()"))


def _persist_worklet_wire_diagnostics(
    page: Page, stage: str, comparisons: Sequence[Mapping[str, object]]
) -> None:
    """Retain the evidence behind one worklet/wire oracle reading; RCA only, never gated."""
    oracle = [dict(item) for item in comparisons]
    artifact = _DIAGNOSTIC_ROOT / f"field-u3-{uuid4().hex}.json"
    started = time.monotonic()
    try:
        diagnostics = page.evaluate(
            "(comparisons) => window.__fieldWorkletWireDiagnostics(comparisons)", oracle
        )
        payload: dict[str, object] = {
            "stage": stage,
            "written_at": datetime.now().astimezone().isoformat(),
            "oracle": oracle,
            "diagnostics": diagnostics,
            "round_trip_ms": (time.monotonic() - started) * 1_000,
        }
        _DIAGNOSTIC_ROOT.mkdir(exist_ok=True)
        artifact.write_text(json.dumps(payload, sort_keys=True), encoding="utf-8")
    except Exception as error:  # noqa: BLE001 - a diagnostic must never change the verdict
        print(
            f"FIELD_WORKLET_WIRE_DIAGNOSTIC stage={stage} error={error!r}", flush=True
        )
        return
    mismatches = [item.get("mismatchAt") for item in oracle]
    print(
        f"FIELD_WORKLET_WIRE_DIAGNOSTIC stage={stage} artifact={artifact} "
        f"bytes={artifact.stat().st_size} mismatches={mismatches}",
        flush=True,
    )


def _bounded_evaluate(
    page: Page,
    function: str,
    argument: object,
    *,
    timeout_ms: int,
) -> object:
    """Keep the renderer execution budget distinct from the driver round trip."""
    # Allow the renderer's own budget plus one driver round trip if Chrome stops replying.
    with fail_after(timeout_ms / 1_000 + BROWSER_COMMAND_TIMEOUT_S, "field browser evaluation"):
        return page.evaluate(
            """async ([source, arg, ms]) => {
              let timer;
              const limit = new Promise((_, reject) => {
                timer = setTimeout(() => reject(new Error(`field evaluation exceeded ${ms}ms`)), ms);
              });
              try {
                return await Promise.race([Promise.resolve().then(() => (0, eval)(`(${source})`)(arg)), limit]);
              } finally {
                clearTimeout(timer);
              }
            }""",
            [function, argument, timeout_ms],
        )


def _wait_for(
    page: Page,
    predicate: str,
    argument: object,
    failure: str,
    *,
    timeout_ms: int = _TURN_CEILING_MS,
) -> None:
    """Wait on a product observable and report the probe state on timeout."""
    try:
        page.wait_for_function(predicate, arg=argument, timeout=timeout_ms)
    except PlaywrightTimeoutError:
        raise AssertionError(f"{failure}: {_snapshot(page)!r}") from None


def _verify_controlling_worker(
    page: Page, deadline: _ScenarioDeadline
) -> dict[str, object]:
    """Require this navigation to be controlled by the newly installed worker."""
    result = _bounded_evaluate(
        page,
        """async () => {
          const registration = await navigator.serviceWorker.ready;
          const controller = navigator.serviceWorker.controller;
          return {
            controlled: Boolean(controller),
            controllerState: controller?.state || null,
            controllerScript: controller?.scriptURL || null,
            activeIsController: registration.active === controller,
          };
        }""",
        None,
        timeout_ms=deadline.milliseconds(15_000, reserve=540.0),
    )
    assert isinstance(result, dict)
    worker = cast("dict[str, object]", result)
    checks = {
        "controlled": worker.get("controlled") is True,
        "activated": worker.get("controllerState") == "activated",
        "active_is_controller": worker.get("activeIsController") is True,
        "current_script": str(worker.get("controllerScript", "")).endswith("/sw.js"),
    }
    assert all(checks.values()), (
        f"the clean navigation has no verified new controlling worker: "
        f"checks={checks!r} worker={worker!r}"
    )
    return worker


def _subscribe(
    page: Page,
    server: str,
    cursor: ServerEventCursor,
    deadline: _ScenarioDeadline,
) -> tuple[str, float, float]:
    """Subscribe through the shipped UI and require this epoch's accepted POST."""
    page.goto(
        f"{server}/#model",
        timeout=deadline.milliseconds(15_000, reserve=570.0),
    )
    page.wait_for_selector(
        "#model-workspace",
        state="visible",
        timeout=deadline.milliseconds(15_000, reserve=555.0),
    )
    page.click('#memory-tabs [data-memory-tab="outreach"]')
    page.wait_for_selector(
        "#push-subscribe",
        state="visible",
        timeout=deadline.milliseconds(15_000, reserve=540.0),
    )
    opened = time.monotonic()
    endpoint = subscribe_and_witness(
        page, server, lambda: page.click("#push-subscribe"),
        # Reserve the next field phase; charge registration and log visibility only after click.
        setup_budget=lambda: deadline.seconds(60.0, reserve=510.0),
        cursor=cursor,
    )
    return endpoint, opened, time.monotonic()


def _clear_answer_notifications(
    page: Page,
    deadline: _ScenarioDeadline,
    *,
    reserve: float = 500.0,
) -> None:
    """Close prior answer notifications so this run cannot select stale evidence."""
    _bounded_evaluate(
        page,
        """async (tag) => {
          const registration = await navigator.serviceWorker.ready;
          for (const notification of await registration.getNotifications({tag})) {
            notification.close();
          }
        }""",
        _ANSWER_TAG,
        timeout_ms=deadline.milliseconds(5_000, reserve=reserve),
    )


def _gcm_registration_witness(
    page: Page, origin: str, deadline: _ScenarioDeadline
) -> dict[str, object]:
    """Read Chrome's own GCM diagnostics for this origin's web-push registration.

    `chrome://gcm-internals` never prints the FCM token, and its logs only
    record while the page is open; what it keeps is the registered web-push app
    id (`wp:<origin>…`) and the GCM connection state — the browser's own record
    that a real FCM registration exists for this origin.
    """
    app_id_prefix = f"wp:{origin.rstrip('/')}"
    # Opening a tab is a driver command, separate from loading the diagnostics UI.
    with fail_after(BROWSER_COMMAND_TIMEOUT_S, "Chrome to open GCM diagnostics"):
        diagnostics = page.context.new_page()
    registered = False
    connected = False
    text = ""
    try:
        diagnostics.goto(
            "chrome://gcm-internals/",
            timeout=deadline.milliseconds(5_000, reserve=495.0),
        )
        lookup_deadline = time.monotonic() + deadline.seconds(15.0, reserve=485.0)
        registered_app_ids: list[str] = []
        connection_state = ""
        while time.monotonic() < lookup_deadline:
            remaining_ms = max(
                1,
                round((lookup_deadline - time.monotonic()) * 1_000),
            )
            diagnostics.click("text=Refresh", timeout=remaining_ms)
            remaining_ms = max(
                1,
                round((lookup_deadline - time.monotonic()) * 1_000),
            )
            text = diagnostics.locator("body").inner_text(timeout=remaining_ms)
            fields: dict[str, str] = {}
            for line in text.splitlines():
                parts = [part.strip() for part in line.split("\t")]
                if len(parts) >= 2 and parts[0] in {
                    "Registered App Ids",
                    "Connection State",
                }:
                    fields[parts[0]] = "\t".join(parts[1:]).strip()
            registered_app_ids = [
                value.strip("[],'\"")
                for value in re.split(r"[,\s]+", fields.get("Registered App Ids", ""))
                if value.strip("[],'\"")
            ]
            connection_state = fields.get("Connection State", "")
            registered = any(
                value.startswith(app_id_prefix) for value in registered_app_ids
            )
            connected = connection_state == "CONNECTED"
            if registered and connected:
                break
            diagnostics.wait_for_timeout(500)
        dump = re.sub(r"[A-Za-z0-9_\-:]{40,}", "<TOKEN>", text)[:1_500]
    finally:
        primary = sys.exception()
        try:
            # Closing the tab needs one driver acknowledgement, not a scenario reserve.
            with fail_after(BROWSER_COMMAND_TIMEOUT_S, "Chrome to close GCM diagnostics"):
                diagnostics.close()
        except (Exception, asyncio.CancelledError) as cleanup_error:
            if primary is None:
                raise
            primary.add_note(f"GCM diagnostics cleanup failed: {cleanup_error}")
    return {
        "app_id_prefix": app_id_prefix,
        "registered_app_id_visible": registered,
        "registered_app_ids": registered_app_ids,
        "connection_state": connection_state,
        "gcm_connected": connected,
        "visible": registered and connected,
        "diagnostics_dump_redacted": dump,
    }


def _window(start: object, end: object, outside: str) -> dict[str, object]:
    """Build the explicit G-17 window shape used by every field assertion."""
    return {"start": start, "end": end, "outside": outside}


def _records_since(path: Path, offset: int) -> list[dict[str, object]]:
    """Read structured server records appended inside a completed window."""
    with path.open("rb") as stream:
        stream.seek(offset)
        text = stream.read().decode("utf-8", errors="replace")
    records: list[dict[str, object]] = []
    for line in text.splitlines():
        try:
            value: object = json.loads(line)
        except json.JSONDecodeError:
            continue
        if isinstance(value, dict):
            records.append(cast("dict[str, object]", value))
    return records


def _request_path_loads(
    records: Sequence[Mapping[str, object]],
) -> list[dict[str, object]]:
    """Return every connection-path model-load event in the field window."""
    return [
        dict(record)
        for record in records
        if isinstance(record.get("event.name"), str)
        and str(record["event.name"]).endswith(".load")
        and record.get("operation") == "connection"
    ]


def _event_epoch(record: Mapping[str, object]) -> float:
    """Parse one structured server timestamp into Unix seconds."""
    stamped = record.get("timestamp")
    assert isinstance(stamped, str), f"event has no timestamp: {record}"
    assert stamped, f"event has an empty timestamp: {record}"
    return datetime.fromisoformat(stamped.replace("Z", "+00:00")).timestamp()


@dataclass(frozen=True, slots=True)
class _ClockCalibration:
    """Measured epoch offsets and midpoint uncertainty for scenario clocks."""

    server_to_host_s: float
    server_uncertainty_s: float
    browser_to_host_s: float
    browser_uncertainty_s: float

    def server_host_epoch(self, epoch: float) -> float:
        """Translate a server timestamp into the probe host epoch."""
        return epoch + self.server_to_host_s

    def browser_host_epoch(self, epoch_ms: float) -> float:
        """Translate a browser event timestamp into the probe host epoch."""
        return epoch_ms / 1_000 + self.browser_to_host_s


def _server_clock(
    server: str, log_path: Path, deadline: _ScenarioDeadline, *, reserve: float
) -> tuple[float, float]:
    """Measure the server-to-host epoch offset and its midpoint uncertainty."""
    # `api.request` is logged only for `/api` routes, so the clock is read off
    # a cheap logged GET rather than `/ready`.
    with ServerEventCursor(log_path) as cursor:
        server_before = time.time()
        with urllib.request.urlopen(
            f"{server}/api/sessions", timeout=deadline.seconds(30.0, reserve=reserve)
        ) as response:
            response.read()
        server_after = time.time()
        event = cursor.wait_for_fields(
            {
                "event.name": "api.request",
                "http.route": "/api/sessions",
                "operation": "GET",
            },
            timeout=deadline.seconds(5.0, reserve=reserve),
        )
    midpoint = (server_before + server_after) / 2
    return midpoint - _event_epoch(event.record), (server_after - server_before) / 2


def _readiness_and_clock_calibration(
    page: Page,
    server: str,
    log_path: Path,
    deadline: _ScenarioDeadline,
) -> tuple[dict[str, object], _ClockCalibration]:
    """Read readiness while calibrating server, browser, and probe host clocks."""
    with urllib.request.urlopen(
        f"{server}/ready", timeout=deadline.seconds(30.0, reserve=650.0)
    ) as response:
        ready_object: object = json.loads(response.read())
    server_to_host_s, server_uncertainty_s = _server_clock(
        server, log_path, deadline, reserve=645.0
    )
    assert isinstance(ready_object, dict)

    browser_before = time.time()
    browser_epoch = _bounded_evaluate(
        page,
        "() => Date.now()",
        None,
        timeout_ms=deadline.milliseconds(2_000, reserve=643.0),
    )
    browser_after = time.time()
    assert isinstance(browser_epoch, (int, float))
    browser_midpoint = (browser_before + browser_after) / 2
    return cast("dict[str, object]", ready_object), _ClockCalibration(
        server_to_host_s=server_to_host_s,
        server_uncertainty_s=server_uncertainty_s,
        browser_to_host_s=browser_midpoint - float(browser_epoch) / 1_000,
        browser_uncertainty_s=(browser_after - browser_before) / 2,
    )


def _settled_voice_messages(snapshot: Mapping[str, object]) -> list[dict[str, object]]:
    return [
        message
        for message in cast("list[dict[str, object]]", snapshot["currentMessages"])
        if message.get("role") in {"user", "assistant"}
        and message.get("pending") is False
        and message.get("turnId") is not None
    ]


def _session_id(snapshot: Mapping[str, object]) -> str:
    """Return the single fresh session observed on the data channel."""
    received = cast("list[dict[str, object]]", snapshot["received"])
    sessions = {
        str(message["session_id"])
        for message in received
        if message.get("type") == "session"
        and message.get("resumed") is False
        and isinstance(message.get("session_id"), str)
        and message.get("session_id")
    }
    assert len(sessions) == 1, (
        f"the field flow did not own one fresh session: {sessions}"
    )
    return sessions.pop()


def _transcripts(snapshot: Mapping[str, object], role: str) -> list[dict[str, object]]:
    """Return non-empty transcript frames for one role."""
    received = cast("list[dict[str, object]]", snapshot["received"])
    return [
        message
        for message in received
        if message.get("type") == "transcript"
        and message.get("role") == role
        and str(message.get("text", "")).strip()
    ]


def _durable_user_turns(
    server: str, session_id: str, deadline: _ScenarioDeadline
) -> list[dict[str, object]]:
    """Return the conversation's stored user messages in their stored order.

    The scenario hides the page right after U3, which can close the peer before
    U3's live transcript frame lands; the stored conversation is what AC-3 is
    about, so it is read from the server rather than from the wire.
    """
    with urllib.request.urlopen(
        f"{server}/api/sessions/{session_id}",
        timeout=deadline.seconds(10.0, reserve=5.0),
    ) as response:
        detail_object: object = json.loads(response.read())
    assert isinstance(detail_object, dict), "session detail is not an object"
    detail = cast("dict[str, object]", detail_object)
    turns_object = detail.get("turns")
    assert isinstance(turns_object, list), "session detail has no turns"
    return [
        cast("dict[str, object]", turn)
        for turn in cast("list[object]", turns_object)
        if isinstance(turn, dict)
        and cast("dict[str, object]", turn).get("role") == "user"
        and str(cast("dict[str, object]", turn).get("text", "")).strip()
    ]


def _accepted_turn_ids(snapshot: Mapping[str, object]) -> list[str]:
    """Return accepted client turn identities in wire order."""
    received = cast("list[dict[str, object]]", snapshot["received"])
    return [
        str(message["turn_id"])
        for message in received
        if message.get("type") == "audio_turn_ack"
        and message.get("status") == "accepted"
        and message.get("turn_id")
    ]


def _assert_playback(
    page: Page,
    expected_count: int,
    deadline: _ScenarioDeadline,
) -> list[dict[str, object]]:
    """Play each target message and return its message-local media witness."""
    messages = page.locator(".msg[data-audio-url]:has(.play-button)")
    assert messages.count() == expected_count, (
        f"{messages.count()} playback controls exist for {expected_count} messages"
    )
    attempts: list[dict[str, object]] = []
    for index in range(expected_count):
        before = len(cast("list[object]", _snapshot(page)["mediaPlays"]))
        message = messages.nth(index)
        expected = cast(
            "dict[str, object]",
            message.evaluate(
                """(item) => ({
                  turnId: item.dataset.turnId || null,
                  audioUrl: item.dataset.audioUrl || null,
                })"""
            ),
        )
        message.locator(".play-button").click()
        _wait_for(
            page,
            """(before) => {
              const plays = window.__fieldSnapshot().mediaPlays;
              const play = plays[before];
              return Boolean(play && play.rejected === null
                && (play.currentTime > 0.05 || (play.duration > 0 && play.ended)));
            }""",
            before,
            f"playback control {index} did not start real archived audio",
            timeout_ms=deadline.milliseconds(10_000, reserve=420.0),
        )
        play = cast("list[dict[str, object]]", _snapshot(page)["mediaPlays"])[before]
        expected_url = str(expected.get("audioUrl") or "")
        assert expected_url, f"message has no archived audio URL: {expected!r}"
        assert str(play.get("src") or "").endswith(expected_url), (
            f"playback for message {expected!r} used unrelated media: {play!r}"
        )
        attempts.append({**expected, **play})
    return attempts


def _read_journal_in_container(
    journal_path: Path,
    deadline: _ScenarioDeadline,
) -> list[str]:
    """Snapshot provider requests inside the container, never over live virtiofs."""
    scratch = _REPO / ".e2e-tmp"
    container_path = f"/e2e-tmp/{journal_path.relative_to(scratch)}"
    script = """
import json
import sqlite3
import sys

connection = sqlite3.connect(f"file:{sys.argv[1]}?mode=ro", uri=True)
try:
    rows = [row[0] for row in connection.execute(
        "select provider_request_json from interactions order by started_at"
    ) if row[0]]
finally:
    connection.close()
print(json.dumps(rows))
"""
    completed = subprocess.run(
        [
            "docker",
            "compose",
            "exec",
            "-T",
            "therapy",
            "/app/.venv/bin/python",
            "-c",
            script,
            container_path,
        ],
        cwd=_REPO,
        check=False,
        capture_output=True,
        text=True,
        timeout=deadline.seconds(30.0, reserve=_CLEANUP_BUDGET_S),
    )
    assert completed.returncode == 0, (
        "container-side journal snapshot failed: "
        f"stdout={completed.stdout!r}, stderr={completed.stderr!r}"
    )
    value: object = json.loads(completed.stdout)
    assert isinstance(value, list), f"journal snapshot is not a list: {value!r}"
    rows = cast("list[object]", value)
    assert all(isinstance(item, str) for item in rows), (
        f"journal snapshot contains a non-string row: {value!r}"
    )
    return cast("list[str]", rows)


def _language_context_evidence(
    requests: Sequence[str],
    expected: Sequence[str],
    boundary_expected_indexes: Sequence[set[int]],
) -> tuple[list[dict[str, object]], list[str]]:
    """Inspect one relevant model context for each observed reply boundary."""
    parsed_requests: list[list[dict[str, object]]] = []
    outliving: list[str] = []
    forbidden = (
        "until they switch again",
        "hasta que cambie de idioma",
        "até novo aviso",
    )
    for raw in requests:
        request: object = json.loads(raw)
        if not isinstance(request, dict):
            continue
        messages_object = cast("dict[str, object]", request).get("messages")
        if not isinstance(messages_object, list):
            continue
        raw_messages = cast("list[object]", messages_object)
        messages: list[dict[str, object]] = []
        for item in raw_messages:
            if not isinstance(item, dict):
                continue
            raw_message = cast("dict[object, object]", item)
            if not all(isinstance(key, str) for key in raw_message):
                continue
            messages.append(cast("dict[str, object]", raw_message))
        parsed_requests.append(messages)

    contexts: list[dict[str, object]] = []
    search_from = 0
    for boundary_index, required in enumerate(boundary_expected_indexes):
        match: tuple[int, list[dict[str, object]], list[int]] | None = None
        for request_index in range(search_from, len(parsed_requests)):
            messages = parsed_requests[request_index]
            identified: list[int] = []
            for message in messages:
                if message.get("role") != "user":
                    continue
                content = str(message.get("content", ""))
                recalls = [word_recall(content, sentence) for sentence in expected]
                if not recalls:
                    continue
                best = max(recalls)
                index = recalls.index(best)
                clear = all(
                    best - other >= IDENTITY_MARGIN
                    for position, other in enumerate(recalls)
                    if position != index
                )
                if best >= IDENTITY_FLOOR and clear:
                    identified.append(index)
            if required.issubset(identified):
                match = (request_index, messages, identified)
                break
        if match is None:
            contexts.append(
                {
                    "boundary": boundary_index,
                    "required_indexes": sorted(required),
                    "request_index": None,
                    "identified_indexes": [],
                }
            )
            continue
        request_index, messages, identified = match
        search_from = request_index + 1
        contexts.append(
            {
                "boundary": boundary_index,
                "required_indexes": sorted(required),
                "request_index": request_index,
                "identified_indexes": identified,
            }
        )
        for message in messages:
            if message.get("role") != "system":
                continue
            content = str(message.get("content", ""))
            if any(claim in content for claim in forbidden):
                outliving.append(" ".join(content.split())[:160])
    return contexts, outliving


def _dwell_hidden(
    page: Page,
    seconds: float,
    scenario_deadline: _ScenarioDeadline,
    *,
    reserve: float,
) -> tuple[float, list[dict[str, object]]]:
    """Spend the scenario's real hidden dwell observing until a monotonic deadline.

    The bounded waits below are the stimulus itself, not synchronization with a
    product transition.  Product progression elsewhere always waits on an
    observable event.
    """
    started = time.monotonic()
    granted = scenario_deadline.seconds(seconds, reserve=reserve)
    if granted < seconds:
        _scenario_never_formed(
            "shared deadline cannot preserve the complete hidden dwell",
            {"required": seconds, "granted": granted, "reserve": reserve},
        )
    deadline = started + granted
    observations: list[dict[str, object]] = []
    ticker = Event()
    while True:
        now = time.monotonic()
        remaining = deadline - now
        if remaining <= 0:
            return time.monotonic() - started, observations
        hidden = bool(
            _bounded_evaluate(
                page,
                "() => document.hidden",
                None,
                timeout_ms=max(1, round(min(1.0, remaining) * 1_000)),
            )
        )
        snapshot = cast(
            "dict[str, object]",
            _bounded_evaluate(
                page,
                "() => window.__fieldSnapshot()",
                None,
                timeout_ms=max(1, round(min(1.0, remaining) * 1_000)),
            ),
        )
        observations.append(
            {
                "monotonic": now,
                "hidden": hidden,
                "snapshot": snapshot,
            }
        )
        ticker.wait(min(0.5, remaining))


def test_the_field_session_of_2026_07_28_still_works_end_to_end(
    request: pytest.FixtureRequest,
    voice_page: Page,
    real_voice_server: str,
    real_voice_server_log_path: Path,
    real_voice_server_journal_path: Path,
    field_push_probe: tuple[ProbeHTTPServer, list[dict[str, Any]]],
) -> None:
    """Run the uninterrupted three-utterance field replay through real FCM."""
    scenario_deadline = _ScenarioDeadline.start()
    _probe_server, push_events = field_push_probe
    page = voice_page
    first_names = ("hola-alder.wav", "como-estas.wav")
    second_name = "one_sentence_16k.wav"
    # Two different sentences: a recogniser hears an exact repeat as one.
    third_names = ("como-estas.wav", "dia-largo.wav")
    first_expected = " ".join(_spoken_words(name) for name in first_names)
    second_expected = SPOKEN_SENTENCE
    third_expected = " ".join(_spoken_words(name) for name in third_names)
    expected_transcripts = (first_expected, second_expected, third_expected)

    ready, clock = _readiness_and_clock_calibration(
        page, real_voice_server, real_voice_server_log_path, scenario_deadline
    )
    checks_object = ready.get("checks", ready)
    assert isinstance(checks_object, dict)
    checks = cast("dict[str, object]", checks_object)
    ready_window = _window("GET /ready", "response decoded", "startup before this GET")
    _gate(
        "AC-16",
        "models-ready-includes-tts",
        passed=checks.get("models") == "ready" and checks.get("tts") == "ready",
        conjuncts={
            "models_ready": checks.get("models") == "ready",
            "tts_ready": checks.get("tts") == "ready",
        },
        window=ready_window,
        witness={"models": checks.get("models"), "tts": checks.get("tts")},
        reddening="models == 'ready' while tts != 'ready'",
    )

    with ServerEventCursor(real_voice_server_log_path) as subscription_cursor:
        endpoint, subscribed_at, subscription_closed = _subscribe(
            page, real_voice_server, subscription_cursor, scenario_deadline
        )
    _gate(
        "AC-8",
        "real-fcm-subscription",
        passed=endpoint.startswith("https://") and "fcm" in endpoint,
        conjuncts={
            "https_endpoint": endpoint.startswith("https://"),
            "fcm_endpoint": "fcm" in endpoint,
        },
        window=_window(
            subscribed_at,
            subscription_closed,
            "fresh Chrome profile precedes the click; answer delivery follows acceptance",
        ),
        witness={"accepted_post": True, "endpoint_scheme": endpoint.split(":", 1)[0]},
        reddening="non-FCM endpoint or no accepted subscription POST",
    )
    gcm = _gcm_registration_witness(page, real_voice_server, scenario_deadline)
    _gate(
        "AC-8",
        "browser-gcm-diagnostics-record-the-origin-registration",
        passed=gcm["visible"] is True,
        conjuncts={
            "registered_app_id_matches_origin": gcm["registered_app_id_visible"]
            is True,
            "connection_state_exactly_connected": gcm["connection_state"]
            == "CONNECTED",
        },
        window=_window(
            "accepted subscription POST",
            "chrome://gcm-internals registration lookup",
            "fresh Chrome profile precedes; push delivery follows",
        ),
        witness=gcm,
        reddening="no wp:<origin> app id registered, or the GCM connection is not CONNECTED",
    )

    page.add_init_script(MIC_KEEP_ALIVE_JS + _FIELD_PROBE + V62_CAPTURE_PROBE)
    page.goto(
        f"{real_voice_server}/",
        timeout=scenario_deadline.milliseconds(15_000, reserve=470.0),
    )
    controlling_worker = _verify_controlling_worker(page, scenario_deadline)
    _install_push_correlation(page, probe_port=_PROBE_PORT, answer_tag=_ANSWER_TAG)
    history = page.locator("#history")
    if history.is_visible():
        history.click()
    log_offset = real_voice_server_log_path.stat().st_size
    scenario_stack = ExitStack()
    request.addfinalizer(scenario_stack.close)
    scenario_cursor = scenario_stack.enter_context(
        ServerEventCursor(real_voice_server_log_path)
    )
    _bounded_evaluate(
        page,
        """async (payload) => window.__fieldPrepareFirstTwo(payload)""",
        {
            "first": [_encoded_fixture(name) for name in first_names],
            "second": [_encoded_fixture(second_name)],
            "pauseSeconds": _SILENCE_SECONDS,
            "interTurnGapSeconds": 0.35,
        },
        timeout_ms=scenario_deadline.milliseconds(30_000, reserve=455.0),
    )
    page.evaluate("() => window.__fieldCreateAndStartFirstTwo()")
    first_two_cursor = scenario_cursor
    _wait_for(
        page,
        """() => {
          const scenario = window.__fieldSnapshot().scenario.firstTwo;
          return scenario.finished || scenario.error;
        }""",
        None,
        "the first two real mic gestures did not finish",
        timeout_ms=scenario_deadline.milliseconds(_GESTURE_CEILING_MS, reserve=425.0),
    )
    scenario_error = page.evaluate("() => window.__fieldProbe.scenario.firstTwo.error")
    assert scenario_error is None, f"first-two microphone driver failed: {scenario_error}"
    _wait_for(
        page,
        """() => {
          const received = window.__fieldSnapshot().received;
          const accepted = received.filter(
            (message) => message.type === "audio_turn_ack"
              && message.status === "accepted"
          );
          const users = received.filter(
            (message) => message.type === "transcript" && message.role === "user"
          );
          return accepted.length >= 2 && users.length >= 2;
        }""",
        None,
        "the first two turns did not reach accepted user outcomes",
        timeout_ms=scenario_deadline.milliseconds(_TURN_CEILING_MS, reserve=425.0),
    )
    accepted_first_two = _accepted_turn_ids(_snapshot(page))
    assert len(accepted_first_two) >= 2, (
        f"first two turns lack accepted identities: {accepted_first_two!r}"
    )
    first_two_turn_ids = set(accepted_first_two[:2])
    provisional_first_two_reply_window = _wait_for_reply_window(
        first_two_cursor,
        first_two_turn_ids,
        deadline=time.monotonic()
        + scenario_deadline.seconds(_TURN_CEILING_MS / 1_000, reserve=425.0),
    )
    provisional_missed = (
        "first two turns did not reach provisional reply boundaries: "
        f"{provisional_first_two_reply_window!r}"
    )
    assert not provisional_first_two_reply_window.timed_out, provisional_missed
    assert provisional_first_two_reply_window.boundaries, provisional_missed
    assert not provisional_first_two_reply_window.pending_drains, provisional_missed
    provisional_boundary_count = len(provisional_first_two_reply_window.boundaries)
    first_two_reply_window = provisional_first_two_reply_window
    first_two_boundary_count = provisional_boundary_count
    _wait_for(
        page,
        """(expectedReplies) => {
          const received = window.__fieldSnapshot().received;
          const accepted = received.filter(
            (message) => message.type === "audio_turn_ack"
              && message.status === "accepted"
          );
          const users = received.filter(
            (message) => message.type === "transcript" && message.role === "user"
          );
          const replies = received.filter(
            (message) => message.type === "transcript"
              && message.role === "assistant"
          );
          return accepted.length >= 2
            && users.length >= 2
            && replies.length >= expectedReplies;
        }""",
        provisional_boundary_count,
        "the first two turns did not reach accepted users and all boundary replies",
        timeout_ms=scenario_deadline.milliseconds(_TURN_CEILING_MS, reserve=425.0),
    )
    first_two = _snapshot(page)
    first_two_scenario = cast(
        "dict[str, object]",
        cast("dict[str, object]", first_two["scenario"])["firstTwo"],
    )
    assert first_two_scenario.get("error") is None, (
        f"first-two microphone driver failed: {first_two_scenario!r}"
    )
    turns = cast("list[dict[str, object]]", first_two_scenario["turns"])
    assert len(turns) == 2, (
        f"first-two microphone driver did not produce two turns: {turns!r}"
    )
    session_id = _session_id(first_two)

    creation_at = first_two["creationAt"]
    first_press_at = turns[0]["pressAt"]
    status = cast("list[dict[str, object]]", first_two["status"])
    waiting_copy = page.evaluate("() => window.I18n.t('voiceMessageWaiting').trim()")
    sending_copy = page.evaluate("() => window.I18n.t('voiceMessageSending').trim()")
    # Durable acceptance says "received, transcribing" once the server has it.
    thinking_copy = page.evaluate(
        "() => window.I18n.t('voiceMessageTranscribing').trim()"
    )
    pending = cast("list[dict[str, object]]", first_two["pending"])
    waiting_pending = [item for item in pending if item.get("text") == waiting_copy]
    sending_pending = [item for item in pending if item.get("text") == sending_copy]
    thinking_pending = [item for item in pending if item.get("text") == thinking_copy]
    first_peer = cast("list[dict[str, object]]", first_two["peers"])[0]
    first_connected = next(
        (
            event.get("at")
            for event in cast("list[dict[str, object]]", first_peer["events"])
            if event.get("what") == "pc" and event.get("detail") == "connected"
        ),
        None,
    )
    press_inside_connecting = (
        isinstance(creation_at, (int, float))
        and isinstance(first_press_at, (int, float))
        and isinstance(first_connected, (int, float))
        and float(creation_at) <= float(first_press_at) < float(first_connected)
    )
    prepared_before_creation = (
        isinstance(first_two.get("preparedFirstTwoAt"), (int, float))
        and isinstance(creation_at, (int, float))
        and float(cast("float", first_two["preparedFirstTwoAt"]))
        <= float(cast("float", creation_at))
    )
    _gate(
        "AC-1",
        "press-at-creation-never-renders-waiting",
        passed=(
            isinstance(creation_at, (int, float))
            and isinstance(first_press_at, (int, float))
            and float(first_press_at) >= float(creation_at)
            and not waiting_pending
            and len(sending_pending) >= 2
            and len(thinking_pending) >= 2
            and press_inside_connecting
            and prepared_before_creation
        ),
        conjuncts={
            "creation_observed": isinstance(creation_at, (int, float)),
            "press_observed": isinstance(first_press_at, (int, float)),
            "press_inside_connecting_interval": press_inside_connecting,
            "fixtures_prepared_before_creation": prepared_before_creation,
            "no_waiting_bubble": not waiting_pending,
            "sending_ledger_witnesses_both_turns": len(sending_pending) >= 2,
            "thinking_ledger_witnesses_both_turns": len(thinking_pending) >= 2,
        },
        window=_window(
            creation_at,
            "every first-two reply boundary settled",
            "pre-existing page state is reset; later foreground/third-turn state is separate",
        ),
        witness={
            "sending_pending_count": len(sending_pending),
            "status": status[-12:],
            "controlling_worker": controlling_worker,
            "first_source_attachment": first_two_scenario["firstSource"],
            "first_worker_arm": first_two_scenario["firstArm"],
        },
        reddening={"waiting_count": 1, "press_before_creation": True},
        measured={
            "creation_to_press_ms": float(cast("float", first_press_at))
            - float(cast("float", creation_at)),
            "waiting_count": len(waiting_pending),
            "sending_count": len(sending_pending),
            "thinking_count": len(thinking_pending),
            "first_connected_at": first_connected,
            "prepared_at": first_two.get("preparedFirstTwoAt"),
        },
    )

    comparisons = cast(
        "list[dict[str, object]]", page.evaluate("() => window.__fieldWorkletWire()")
    )
    first_two_comparisons = comparisons[:2]
    capture_kind = page.evaluate("() => window.__therapyCaptureKind")
    # The producer that captured the judged turns; the live getter names the page's next one.
    track_processor_runs = cast(
        "list[bool]", page.evaluate("() => window.__fieldTrackProcessorRuns()")
    )[:2]
    track_processor_capture = len(track_processor_runs) == 2 and all(track_processor_runs)
    if any(item.get("mismatchAt") is not None for item in comparisons):
        _persist_worklet_wire_diagnostics(page, "first_two", comparisons)
    _gate(
        "AC-1",
        "captured-audio-reaches-wire-without-loss-or-reordering",
        passed=(
            track_processor_capture
            and len(first_two_comparisons) == 2
            and all(item.get("mismatchAt") is None for item in first_two_comparisons)
            and all(
                cast("int", item["wireSamples"]) > 0 for item in first_two_comparisons
            )
        ),
        conjuncts={
            "chromium_track_processor_capture": track_processor_capture,
            "two_turns_observed": len(first_two_comparisons) == 2,
            "no_sample_mismatch": all(
                item.get("mismatchAt") is None for item in first_two_comparisons
            ),
            "positive_wire_samples": all(
                cast("int", item["wireSamples"]) > 0 for item in first_two_comparisons
            ),
        },
        window=_window(
            "first worklet PCM", "second terminal audio frame", "no judged PCM outside"
        ),
        witness=first_two_comparisons,
        reddening="any mismatchAt value, zero wire samples, or missing turn",
        measured={
            "track_processor_runs": track_processor_runs,
            "capture_kind_after_turns": capture_kind,
        },
    )

    silence = cast(
        "dict[str, object]",
        page.evaluate(
            "(turnId) => window.__fieldSilence(turnId)", accepted_first_two[0]
        ),
    )
    fixture_quiet = _fixture_quiet_run(first_names)
    demanded_silence = fixture_quiet + round(
        (_SILENCE_SECONDS - _SILENCE_SLACK_SECONDS) * _RATE
    )
    signed_margin = demanded_silence - fixture_quiet
    denominator = cast("int", silence["flankDenominator"])
    residue_peak = cast("int", silence["residuePeak"])
    residue_ceiling = denominator / _RESIDUE_RATIO
    pause = cast("dict[str, object]", turns[0]["pause"])
    _gate(
        "AC-2",
        "three-second-pause-remains-inside-held-recording",
        passed=(
            cast("int", silence["longestSilentRun"]) >= demanded_silence
            and cast("int", silence["leftLandmark"]) >= 0
            and cast("int", silence["rightLandmark"])
            > cast("int", silence["leftLandmark"])
            and cast("int", silence["samples"])
            > cast("int", silence["longestSilentRun"])
            and residue_peak <= residue_ceiling
            and signed_margin > 0
        ),
        conjuncts={
            "silence_run_long_enough": cast("int", silence["longestSilentRun"])
            >= demanded_silence,
            "left_speech_landmark": cast("int", silence["leftLandmark"]) >= 0,
            "ordered_speech_landmarks": cast("int", silence["rightLandmark"])
            > cast("int", silence["leftLandmark"]),
            "recording_contains_speech": cast("int", silence["samples"])
            > cast("int", silence["longestSilentRun"]),
            "bounded_silence_residue": residue_peak <= residue_ceiling,
            "injected_pause_adds_margin": signed_margin > 0,
        },
        window=_window(
            "U1 first delivered chunk", "U1 terminal frame", "held burst is atomic"
        ),
        witness={
            "wire_samples": silence["samples"],
            "left_peak": silence["leftPeak"],
            "right_peak": silence["rightPeak"],
            "fixture_quiet_samples": fixture_quiet,
        },
        reddening={
            "longest_silent_run_lt": demanded_silence,
            "missing_flank": True,
            "residue_peak_gt": residue_ceiling,
        },
        measured={
            **silence,
            "demanded_silence_samples": demanded_silence,
            "signed_margin_samples": signed_margin,
            "residue_ceiling": residue_ceiling,
        },
    )
    _gate(
        "AC-2",
        "focus-only-blur-does-not-end-held-capture",
        passed=(
            pause.get("visibility") == "visible"
            and pause.get("trackState") == "live"
            and pause.get("trackMuted") is False
            and turns[0].get("cancelled") is False
        ),
        conjuncts={
            "visibility_remained_visible": pause.get("visibility") == "visible",
            "track_remained_live": pause.get("trackState") == "live",
            "track_remained_unmuted": pause.get("trackMuted") is False,
            "turn_not_cancelled": turns[0].get("cancelled") is False,
        },
        window=_window(
            pause.get("blurAt"), turns[0].get("releaseAt"), "release ends capture"
        ),
        witness=pause,
        reddening="hidden visibility, stopped/muted track, or cancelled end before release",
    )

    release_to_press = float(cast("float", first_two_scenario["releaseToPressMs"]))
    release_to_release = float(cast("float", first_two_scenario["releaseToReleaseMs"]))
    _gate(
        "AC-3",
        "closely-spaced-completed-turns-keep-distinct-wire-identities",
        passed=(
            len(set(accepted_first_two[:2])) == 2
            and release_to_press < 2_000
            and release_to_release > release_to_press
        ),
        conjuncts={
            "distinct_turn_ids": len(set(accepted_first_two[:2])) == 2,
            "second_press_within_two_seconds": release_to_press < 2_000,
            "second_release_after_press": release_to_release > release_to_press,
        },
        window=_window(
            turns[0]["pressAt"], turns[1]["endedAt"], "reply settlement follows"
        ),
        witness={"accepted_turn_ids": accepted_first_two[:2]},
        reddening="duplicate/missing turn id or release-to-press >= 2000ms",
        measured={
            "release_to_press_ms": release_to_press,
            "release_to_release_ms": release_to_release,
            "release_to_release_is_sub_2s": release_to_release < 2_000,
        },
    )

    first_two_users = _transcripts(first_two, "user")
    first_two_replies = _transcripts(first_two, "assistant")
    heard_first_two = [str(message.get("text", "")) for message in first_two_users]
    _gate(
        "AC-3",
        "first-two-user-messages-are-once-in-order-in-the-current-conversation",
        passed=(
            len(first_two_users) == 2
            and transcripts_identify(heard_first_two, expected_transcripts[:2])
            and all(
                message.get("session_id") == session_id for message in first_two_users
            )
        ),
        conjuncts={
            "exactly_two_users_unsliced": len(first_two_users) == 2,
            "ordered_distinct_identity": transcripts_identify(
                heard_first_two, expected_transcripts[:2]
            ),
            "same_session": all(
                message.get("session_id") == session_id for message in first_two_users
            ),
        },
        window=_window(
            first_press_at,
            "every first-two reply boundary settled",
            "third turn not yet sent",
        ),
        witness={
            "user_count": len(first_two_users),
            "recall": identity_scores(heard_first_two, expected_transcripts[:2]),
        },
        reddening="user_count != 2, swapped/merged identity, or wrong session",
    )
    failures = [
        str(message.get("text", "")).strip()
        for message in first_two_replies
        if str(message.get("text", "")).strip() in _UNHEARD_REPLIES
    ]
    # The client's own failure note ("reached me, but I couldn't answer it")
    # for a turn the server then transcribed is the same spurious failure.
    failure_notes = [
        entry
        for entry in cast("list[dict[str, object]]", first_two.get("pending", []))
        if entry.get("undelivered") is True
    ]
    _gate(
        "AC-6",
        "accepted-transcripts-have-no-unheard-reply",
        passed=(
            len(first_two_users) == 2
            and len(first_two_replies) == first_two_boundary_count
            and not failures
            and not failure_notes
            and len(sending_pending) >= 2
            and len(thinking_pending) >= 2
        ),
        conjuncts={
            "two_user_transcripts": len(first_two_users) == 2,
            "reply_count_matches_boundaries": len(first_two_replies)
            == first_two_boundary_count,
            "no_unheard_reply": not failures,
            "no_client_failure_note": not failure_notes,
            "same_pending_collection_has_sending": len(sending_pending) >= 2,
            "same_pending_collection_has_thinking": len(thinking_pending) >= 2,
        },
        window=_window(
            "first accepted ack",
            "every first-two reply boundary settled",
            "failure branch is residual",
        ),
        witness={
            "accepted": accepted_first_two[:2],
            "reply_count": len(first_two_replies),
            "sending_pending_count": len(sending_pending),
            "thinking_pending_count": len(thinking_pending),
        },
        reddening={"unheard_reply_count": 1, "client_failure_note_count": 1},
        measured={
            "unheard_reply_count": len(failures),
            "client_failure_note_count": len(failure_notes),
            "client_failure_notes": [
                str(e.get("text", ""))[:60] for e in failure_notes
            ],
        },
    )
    # Voice messages only: a status note carries no turn id and no recording.
    expected_live_controls = 2 + first_two_boundary_count
    _wait_for(
        page,
        """([expected, budget]) => {
          const targets = window.__fieldSnapshot().playback.filter(
            (item) => item.turnId !== null
          );
          return targets.length >= expected && targets.slice(0, expected).every(
            (item) => item.controlAt !== null
              || performance.now() >= item.appearedAt + budget
          );
        }""",
        [expected_live_controls, _CONTROL_BUDGET_MS],
        "target voice messages did not reach their individual control deadlines",
        timeout_ms=scenario_deadline.milliseconds(5_000, reserve=425.0),
    )
    control_snapshot = _snapshot(page)
    playback = [
        item
        for item in cast("list[dict[str, object]]", control_snapshot["playback"])
        if item.get("turnId") is not None
    ]
    first_controls = playback
    control_deltas = [
        float(cast("float", item["controlAt"]))
        - float(cast("float", item["appearedAt"]))
        for item in first_controls
        if isinstance(item.get("controlAt"), (int, float))
    ]
    _gate(
        "AC-4",
        "live-user-and-assistant-controls-appear-within-two-seconds",
        passed=(
            len(first_controls) == expected_live_controls
            and {str(item.get("role")) for item in first_controls}
            == {"user", "assistant"}
            and len(control_deltas) == expected_live_controls
            and all(delta <= _CONTROL_BUDGET_MS for delta in control_deltas)
        ),
        conjuncts={
            "exact_target_message_count": len(first_controls) == expected_live_controls,
            "user_and_assistant_roles_present": {
                str(item.get("role")) for item in first_controls
            }
            == {"user", "assistant"},
            "every_target_has_control": len(control_deltas) == expected_live_controls,
            "every_control_within_budget": all(
                delta <= _CONTROL_BUDGET_MS for delta in control_deltas
            ),
        },
        window=_window(
            "first final message mutation",
            "last first-two control mutation",
            "later U3 excluded",
        ),
        witness={
            "message_count": len(first_controls),
            "roles": [item.get("role") for item in first_controls],
            "messages": [
                {
                    "role": item.get("role"),
                    "turn_id": item.get("turnId"),
                    "text": str(item.get("text") or "")[:60],
                    "appeared_at": item.get("appearedAt"),
                    "control_at": item.get("controlAt"),
                }
                for item in playback
            ],
        },
        reddening={"missing_control": True, "delta_ms_gt": _CONTROL_BUDGET_MS},
        measured={"control_deltas_ms": control_deltas},
    )
    playback_attempts = _assert_playback(
        page,
        expected_live_controls,
        scenario_deadline,
    )
    _gate(
        "AC-4",
        "live-user-and-assistant-audio-plays",
        passed=(
            len(playback_attempts) == expected_live_controls
            and all(item.get("rejected") is None for item in playback_attempts)
            and all(
                float(cast("float", item.get("currentTime", 0))) > 0.05
                for item in playback_attempts
            )
        ),
        conjuncts={
            "one_attempt_per_target_message": len(playback_attempts)
            == expected_live_controls,
            "no_target_play_rejected": all(
                item.get("rejected") is None for item in playback_attempts
            ),
            "every_target_media_advanced": all(
                float(cast("float", item.get("currentTime", 0))) > 0.05
                for item in playback_attempts
            ),
        },
        window=_window(
            "first playback click",
            "last first-two media advancement",
            "restart/re-entry is residual",
        ),
        witness={
            "play_attempts": len(playback_attempts),
            "targets": playback_attempts,
        },
        reddening="rejected play or currentTime <= 0.05",
    )

    before_hidden = _snapshot(page)
    hidden_browser_at = cast(
        "float",
        _bounded_evaluate(
            page,
            "() => performance.now()",
            None,
            timeout_ms=scenario_deadline.milliseconds(1_000, reserve=480.0),
        ),
    )
    hidden_session, hidden_mechanism = hide_page(page)
    hidden_started = time.monotonic()
    dwell_elapsed, dwell = _dwell_hidden(
        page,
        _BACKGROUND_DWELL_S,
        scenario_deadline,
        reserve=420.0,
    )
    after_dwell = _snapshot(page)
    # AC-10's dwell conjuncts exist from here; the budget wait below must not void
    # over either of them false (ruling 2026-11-08 (1)). Gated at "background-dwell".
    all_hidden = all(item["hidden"] is True for item in dwell)
    dwell_conjuncts = {
        "full_dwell_elapsed": dwell_elapsed >= _BACKGROUND_DWELL_S,
        "every_sample_hidden": all_hidden,
    }
    first_hide_disconnect_terminal = scenario_cursor.wait_for_fields(
        {
            "event.name": "api.request",
            "http.route": "/api/voice/disconnect",
            "operation": "POST",
            "outcome": "success",
        },
        timeout=scenario_deadline.seconds(5.0, reserve=415.0, pending=dwell_conjuncts),
    )
    peers_before = cast("list[dict[str, object]]", before_hidden["peers"])
    peers_after = cast("list[dict[str, object]]", after_dwell["peers"])
    open_channels = sum(
        1
        for peer in peers_before
        for event in cast("list[dict[str, object]]", peer["events"])
        if event.get("what") == "dc" and event.get("detail") == "open"
    )
    closed_channels = sum(
        1
        for peer in peers_after
        for event in cast("list[dict[str, object]]", peer["events"])
        if event.get("what") == "dc" and event.get("detail") == "closed"
    )
    _gate(
        "AC-10",
        "background-releases-live-capture-and-transport",
        passed=(
            bool(cast("list[object]", before_hidden["micHandouts"]))
            and bool(cast("list[object]", after_dwell["micStops"]))
            and after_dwell["fixtureTrackState"] == "ended"
            and cast("int", after_dwell["lifecycleListenerAdds"]) == 1
            and len(
                [
                    event
                    for event in cast(
                        "list[dict[str, object]]",
                        after_dwell["lifecycleExecutions"],
                    )
                    if event.get("state") == "hidden"
                ]
            )
            == 1
            and open_channels > 0
            and closed_channels > 0
            and all_hidden
        ),
        conjuncts={
            "capture_was_owned": bool(
                cast("list[object]", before_hidden["micHandouts"])
            ),
            "capture_was_stopped": bool(cast("list[object]", after_dwell["micStops"])),
            "fixture_track_ended": after_dwell["fixtureTrackState"] == "ended",
            "one_lifecycle_owner_registered": cast(
                "int", after_dwell["lifecycleListenerAdds"]
            )
            == 1,
            "one_hidden_lifecycle_execution": len(
                [
                    event
                    for event in cast(
                        "list[dict[str, object]]",
                        after_dwell["lifecycleExecutions"],
                    )
                    if event.get("state") == "hidden"
                ]
            )
            == 1,
            "transport_opened": open_channels > 0,
            "transport_closed": closed_channels > 0,
            "all_dwell_samples_hidden": all_hidden,
        },
        window=_window(
            hidden_started,
            hidden_started + dwell_elapsed,
            "resources minted before; foreground remints later",
        ),
        witness={
            "mic_handouts": len(cast("list[object]", before_hidden["micHandouts"])),
            "lifecycle_listener_adds": after_dwell["lifecycleListenerAdds"],
            "lifecycle_executions": after_dwell["lifecycleExecutions"],
            "hidden_observations": len(dwell),
            "mechanism": hidden_mechanism,
            "open_channels_before": open_channels,
        },
        reddening="no stop, live fixture track, blind listener counter, or visible dwell sample",
        measured={
            "mic_stops": len(cast("list[object]", after_dwell["micStops"])),
            "track_state": after_dwell["fixtureTrackState"],
            "closed_channels": closed_channels,
        },
    )
    _gate(
        "AC-10",
        "background-dwell-is-real-elapsed-stimulus",
        passed=dwell_elapsed >= _BACKGROUND_DWELL_S and all_hidden,
        conjuncts={
            "full_dwell_elapsed": dwell_elapsed >= _BACKGROUND_DWELL_S,
            "every_sample_hidden": all_hidden,
        },
        window=_window(
            hidden_started,
            hidden_started + dwell_elapsed,
            "this dwell is stimulus, never synchronization",
        ),
        witness={"samples": len(dwell), "all_hidden": all_hidden},
        reddening={"elapsed_lt_seconds": _BACKGROUND_DWELL_S, "visible_sample": True},
        measured={"elapsed_seconds": dwell_elapsed},
    )
    _gate(
        "AC-10",
        "visibility-lifecycle-listener-is-installed-once",
        passed=(
            cast("int", after_dwell["lifecycleListenerAdds"]) == 1
            and len(cast("list[dict[str, object]]", after_dwell["lifecycleExecutions"]))
            == 1
        ),
        conjuncts={
            "one_voice_lifecycle_registration": cast(
                "int", after_dwell["lifecycleListenerAdds"]
            )
            == 1,
            "one_execution_for_hidden_transition": len(
                cast("list[dict[str, object]]", after_dwell["lifecycleExecutions"])
            )
            == 1,
        },
        window=_window(
            creation_at,
            hidden_started + dwell_elapsed,
            "probe listener is installed through the native method and excluded",
        ),
        witness={
            "lifecycle_listener_adds": after_dwell["lifecycleListenerAdds"],
            "lifecycle_executions": after_dwell["lifecycleExecutions"],
        },
        reddening={"app_listener_adds": 0, "duplicate_adds": 2},
    )

    show_page(page, hidden_session)
    _wait_for(
        page,
        """() => document.visibilityState === "visible"
          && document.querySelector("#status")?.dataset.state === 'listening'""",
        None,
        "the original conversation did not become usable after foreground",
        timeout_ms=scenario_deadline.milliseconds(_CONNECT_CEILING_MS, reserve=360.0),
    )
    assert_mic_keep_alive_is_exact(page)
    foreground = _snapshot(page)
    foreground_session = page.evaluate(
        """() => (0, eval)("typeof openSessionId === 'string' ? openSessionId : null")"""
    )
    first_two_closed_events = scenario_cursor.snapshot()
    assert first_two_closed_events, (
        "no server events observed before the foreground terminal: {}"
    )
    first_two_reply_window = _analyse_reply_window(
        first_two_closed_events,
        first_two_turn_ids,
        close_ordinal=first_hide_disconnect_terminal.ordinal,
    )
    first_two_boundary_count = len(first_two_reply_window.boundaries)
    first_two_drains = [
        event
        for event in first_two_reply_window.events
        if event.record.get("event.name") == "voice.turn_drained"
        and event.record.get("turn_id") in first_two_turn_ids
    ]
    first_two_drain_counts = Counter(
        str(event.record.get("turn_id")) for event in first_two_drains
    )
    first_two_all_terminals = [
        event
        for event in first_two_reply_window.events
        if event.record.get("event.name") == "llm.attempt"
        and event.record.get("operation") == "reply"
    ]
    first_two_all_archives = [
        event
        for event in first_two_reply_window.events
        if event.record.get("event.name") == "voice.reply_archived"
    ]
    first_two_boundaries_passed = (
        not first_two_reply_window.pending_drains
        and first_two_boundary_count in {1, 2}
        and len(first_two_all_terminals) == first_two_boundary_count
        and len(first_two_all_archives) == first_two_boundary_count
        and all(
            boundary.drains
            and len(boundary.terminals) == 1
            and len(boundary.archives) == 1
            for boundary in first_two_reply_window.boundaries
        )
    )
    before_hidden_messages = _settled_voice_messages(before_hidden)
    foreground_messages = _settled_voice_messages(foreground)
    foreground_users = [
        message for message in foreground_messages if message.get("role") == "user"
    ]
    foreground_user_texts = [
        str(message.get("text", "")) for message in foreground_users
    ]
    dom_order = [(message["role"], message["turnId"]) for message in foreground_messages]
    dom_order_expected = [
        (message["role"], message["turnId"]) for message in before_hidden_messages
    ]
    restored_controls = [
        message
        for message in foreground_messages
        if message.get("turnId") is not None and message.get("hasControl") is True
    ]
    _gate(
        "AC-3",
        "foreground-keeps-the-same-conversation-and-order",
        passed=(
            foreground_session == session_id
            and len(_transcripts(foreground, "user")) == 2
            and len(_transcripts(foreground, "assistant")) == first_two_boundary_count
            and transcripts_identify(foreground_user_texts, expected_transcripts[:2])
            and dom_order == dom_order_expected
            and len(restored_controls) == expected_live_controls
        ),
        conjuncts={
            "same_session": foreground_session == session_id,
            "two_wire_users": len(_transcripts(foreground, "user")) == 2,
            "wire_replies_match_closed_boundaries": len(
                _transcripts(foreground, "assistant")
            )
            == first_two_boundary_count,
            "dom_user_identities_and_order": transcripts_identify(
                foreground_user_texts, expected_transcripts[:2]
            ),
            "dom_message_order": dom_order == dom_order_expected,
            "all_restored_voice_messages_have_controls": len(restored_controls)
            == expected_live_controls,
        },
        window=_window(
            "visible transition",
            "listening with restored messages",
            "hidden dwell precedes; U3 follows",
        ),
        witness={
            "session_id": foreground_session,
            "user_count": len(_transcripts(foreground, "user")),
            "reply_count": len(_transcripts(foreground, "assistant")),
            "dom_order_before_hidden": dom_order_expected,
            "dom_messages": foreground_messages,
        },
        reddening=(
            "wrong session, changed displayed turn order, user count != 2, "
            "or reply count != first-two boundary count after foreground"
        ),
    )

    hidden_message_counts: list[int] = []
    hidden_placeholder_counts: list[int] = []
    for observation in dwell:
        snapshot = cast("dict[str, object]", observation["snapshot"])
        messages = cast("list[dict[str, object]]", snapshot["currentMessages"])
        hidden_message_counts.append(
            sum(
                message.get("role") in {"user", "assistant"}
                and message.get("pending") is False
                and message.get("turnId") is not None
                for message in messages
            )
        )
        hidden_placeholder_counts.append(
            sum(message.get("pending") is True for message in messages)
        )
    foreground_placeholder_count = sum(
        message.get("pending") is True
        for message in cast("list[dict[str, object]]", foreground["currentMessages"])
    )
    _gate(
        "AC-5",
        "no-placeholder-survives-background-to-foreground",
        passed=(
            bool(hidden_message_counts)
            and max(hidden_message_counts) >= expected_live_controls
            and foreground_placeholder_count == 0
            and len(foreground_messages) == expected_live_controls
        ),
        conjuncts={
            "window_has_hidden_samples": bool(hidden_message_counts),
            "populated_messages_observed_in_window": bool(hidden_message_counts)
            and max(hidden_message_counts) >= expected_live_controls,
            "no_placeholder_after_foreground": foreground_placeholder_count == 0,
            "foreground_population_complete": len(foreground_messages)
            == expected_live_controls,
        },
        window=_window(
            hidden_browser_at,
            "foreground listening snapshot",
            "all pre-hide mutations and U3 are excluded",
        ),
        witness={
            "hidden_populated_counts": hidden_message_counts,
            "hidden_placeholder_counts": hidden_placeholder_counts,
            "foreground_messages": foreground_messages,
        },
        reddening={"surviving_placeholder_count": 1, "populated_witness_count": 0},
        measured={"foreground_placeholder_count": foreground_placeholder_count},
    )
    lifecycle_executions = cast(
        "list[dict[str, object]]", foreground["lifecycleExecutions"]
    )
    _gate(
        "AC-10",
        "voice-lifecycle-owner-runs-once-per-visibility-transition",
        passed=(
            cast("int", foreground["lifecycleListenerAdds"]) == 1
            and sum(event.get("state") == "hidden" for event in lifecycle_executions)
            == 1
            and sum(event.get("state") == "visible" for event in lifecycle_executions)
            == 1
        ),
        conjuncts={
            "one_lifecycle_owner_registration": cast(
                "int", foreground["lifecycleListenerAdds"]
            )
            == 1,
            "one_hidden_execution": sum(
                event.get("state") == "hidden" for event in lifecycle_executions
            )
            == 1,
            "one_visible_execution": sum(
                event.get("state") == "visible" for event in lifecycle_executions
            )
            == 1,
        },
        window=_window(
            hidden_browser_at, "foreground listening snapshot", "U3 excluded"
        ),
        witness={"executions": lifecycle_executions},
        reddening="missing or duplicate lifecycle-owner execution for either transition",
    )
    _gate(
        "AC-7",
        "each-first-window-utterance-is-answered-exactly-once",
        passed=(
            len(first_two_users) == 2
            and all(
                first_two_drain_counts[turn_id] == 1 for turn_id in first_two_turn_ids
            )
            and first_two_boundaries_passed
            and len(first_two_replies) == first_two_boundary_count
        ),
        conjuncts={
            "two_user_messages": len(first_two_users) == 2,
            "one_drain_per_turn": all(
                first_two_drain_counts[turn_id] == 1 for turn_id in first_two_turn_ids
            ),
            "one_start_terminal_archive_per_boundary": first_two_boundaries_passed,
            "client_reply_count_matches_boundaries": len(first_two_replies)
            == first_two_boundary_count,
        },
        window=_window(
            first_press_at,
            first_hide_disconnect_terminal.ordinal,
            "closed on the independent completed hidden-page disconnect",
        ),
        witness={
            "per_turn_drain_count": dict(first_two_drain_counts),
            "boundary_count": first_two_boundary_count,
            "start_trace_ids": [
                boundary.started.record.get("trace_id")
                for boundary in first_two_reply_window.boundaries
            ],
            "per_boundary_terminal_count": [
                len(boundary.terminals)
                for boundary in first_two_reply_window.boundaries
            ],
            "per_boundary_archive_count": [
                len(boundary.archives) for boundary in first_two_reply_window.boundaries
            ],
            "all_terminal_count": len(first_two_all_terminals),
            "all_archive_count": len(first_two_all_archives),
            "reply_count": len(first_two_replies),
            "disconnect_terminal": first_hide_disconnect_terminal.record,
        },
        reddening=(
            "a duplicate start, unmatched terminal, duplicate archive, duplicate drain, "
            "or client reply count mismatch exists before lifecycle close"
        ),
    )

    _clear_answer_notifications(
        page,
        scenario_deadline,
        reserve=340.0,
    )
    with nullcontext(scenario_cursor) as third_cursor:
        page.evaluate(
            "(clips) => window.__fieldStartThird(clips)",
            [_encoded_fixture(name) for name in third_names],
        )
        _wait_for(
            page,
            """() => {
              const scenario = window.__fieldSnapshot().scenario.third;
              return scenario.finished || scenario.error;
            }""",
            None,
            "the longer third utterance did not finish its real mic gesture",
            timeout_ms=scenario_deadline.milliseconds(
                _GESTURE_CEILING_MS, reserve=330.0
            ),
        )
        # A turn id, not a count: a resent U1/U2 is acknowledged again.
        _wait_for(
            page,
            """(earlier) => window.__fieldSnapshot().received.some(
              (message) => message.type === "audio_turn_ack"
                && message.status === "accepted"
                && message.turn_id
                && !earlier.includes(message.turn_id)
            )""",
            sorted(first_two_turn_ids),
            "the longer third utterance was not accepted",
            timeout_ms=scenario_deadline.milliseconds(_TURN_CEILING_MS, reserve=330.0),
        )
        third_started = _snapshot(page)
        third_scenario = cast(
            "dict[str, object]",
            cast("dict[str, object]", third_started["scenario"])["third"],
        )
        assert third_scenario.get("error") is None, (
            f"third microphone driver failed: {third_scenario!r}"
        )
        third_turn_ids = set(_accepted_turn_ids(third_started)) - first_two_turn_ids
        assert len(third_turn_ids) == 1, (
            "third microphone driver did not produce one new accepted turn: "
            f"{sorted(third_turn_ids)!r}"
        )
        third_timing = cast("list[dict[str, object]]", third_scenario["turns"])[0]
        _gate(
            "AC-10",
            "foreground-remints-a-live-microphone-for-recapture",
            passed=(
                len(cast("list[object]", third_started["micHandouts"]))
                > len(cast("list[object]", before_hidden["micHandouts"]))
                and third_started["fixtureTrackState"] == "live"
            ),
            conjuncts={
                "new_microphone_handout": len(
                    cast("list[object]", third_started["micHandouts"])
                )
                > len(cast("list[object]", before_hidden["micHandouts"])),
                "replacement_track_live": third_started["fixtureTrackState"] == "live",
            },
            window=_window(
                "foreground visible",
                third_timing["endedAt"],
                "first background released old track",
            ),
            witness={
                "handouts_before": len(
                    cast("list[object]", before_hidden["micHandouts"])
                ),
                "handouts_after": len(
                    cast("list[object]", third_started["micHandouts"])
                ),
            },
            reddening="no new handout or dead replacement track",
        )
        third_comparisons = cast(
            "list[dict[str, object]]",
            page.evaluate("() => window.__fieldWorkletWire()"),
        )
        third_mismatch_at = (
            third_comparisons[-1].get("mismatchAt") if third_comparisons else "missing"
        )
        _persist_worklet_wire_diagnostics(page, "u3", third_comparisons)
        _gate(
            "AC-1",
            "post-foreground-long-utterance-keeps-complete-worklet-wire-content",
            passed=(
                float(cast("float", third_timing["sourceDurationSeconds"]))
                > float(cast("float", turns[0]["sourceDurationSeconds"]))
                and len(third_comparisons) == 3
                and third_mismatch_at is None
            ),
            conjuncts={
                "u3_longer_than_u1": float(
                    cast("float", third_timing["sourceDurationSeconds"])
                )
                > float(cast("float", turns[0]["sourceDurationSeconds"])),
                "three_wire_turns": len(third_comparisons) == 3,
                "u3_wire_matches_worklet": third_mismatch_at is None,
            },
            window=_window(
                third_timing["pressAt"],
                third_timing["endedAt"],
                "reply completion follows",
            ),
            witness={
                "u1_source_seconds": turns[0]["sourceDurationSeconds"],
                "u3_source_seconds": third_timing["sourceDurationSeconds"],
            },
            reddening="U3 not longer, missing third run, or worklet/wire mismatch",
            measured={
                "wire_turn_count": len(third_comparisons),
                "u3_mismatch_at": third_mismatch_at,
            },
        )

        third_turn_id = next(iter(third_turn_ids))
        model_start = third_cursor.wait_for_fields(
            {
                "event.name": "llm.attempt_started",
                "operation": "reply",
                "turn_id": third_turn_id,
            },
            timeout=scenario_deadline.seconds(60.0, reserve=270.0),
        )
        archived_before_hide = [
            event
            for event in third_cursor.snapshot()
            if event.ordinal > model_start.ordinal
            and event.record.get("event.name") == "voice.reply_archived"
        ]
        if archived_before_hide:
            _scenario_never_formed(
                "U3 answer completed before the required final background",
                {"archived_before_hide": archived_before_hide},
            )
        final_hide_started_epoch = time.time()
        final_hidden_session, final_hidden_mechanism = hide_page(page)
        final_hidden_ack_epoch = time.time()
        final_hidden_at = time.monotonic()
        assert (
            final_hidden_session is not None or "visibility" in final_hidden_mechanism
        )
        third_reply_window = _wait_for_reply_window(
            third_cursor,
            third_turn_ids,
            deadline=time.monotonic()
            + scenario_deadline.seconds(
                _DETACHED_ANSWER_CEILING_S, reserve=_PUSH_BUDGET_S + 5.0
            ),
        )
        incomplete = (
            f"U3 did not reach a complete reply boundary: {third_reply_window!r}"
        )
        assert not third_reply_window.timed_out, incomplete
        assert third_reply_window.boundaries, incomplete
        assert not third_reply_window.pending_drains, incomplete
        assert third_reply_window.boundaries[0].archives, incomplete
        completion = third_reply_window.boundaries[0].archives[0]
        completion_observed_at = time.time()

    # The guest clock drifts against the host (+11 ms/min measured after a VM
    # restart), so the start-of-scenario offset is minutes stale by now.
    server_to_host_s, server_uncertainty_s = _server_clock(
        real_voice_server,
        real_voice_server_log_path,
        scenario_deadline,
        reserve=_PUSH_BUDGET_S,
    )
    clock = dataclasses.replace(
        clock,
        server_to_host_s=server_to_host_s,
        server_uncertainty_s=server_uncertainty_s,
    )
    completion_epoch = _event_epoch(completion.record)
    completion_host_epoch = clock.server_host_epoch(completion_epoch)
    observer_lag = completion_observed_at - completion_host_epoch
    assert observer_lag >= -clock.server_uncertainty_s, (
        "server clock calibration placed an observed archive in the future: "
        + repr(
            {
                "observer_lag_seconds": observer_lag,
                "server_clock_uncertainty_seconds": clock.server_uncertainty_s,
            }
        )
    )
    if completion_host_epoch - clock.server_uncertainty_s < final_hidden_ack_epoch:
        ordering = (
            "completed_before_hide"
            if completion_host_epoch + clock.server_uncertainty_s
            < final_hidden_ack_epoch
            else "completion_hide_order_ambiguous_within_clock_uncertainty"
        )
        _scenario_never_formed(
            "U3 completion was not proven after the acknowledged hide; "
            "final-background stimulus missed",
            {
                "ordering": ordering,
                "hide_started_epoch": final_hide_started_epoch,
                "hide_ack_epoch": final_hidden_ack_epoch,
                "completion_host_epoch": completion_host_epoch,
                "server_clock_uncertainty_seconds": clock.server_uncertainty_s,
            },
        )
    completion_boundary = third_reply_window.boundaries[0]
    terminal_matches_start = len(completion_boundary.terminals) == 1 and all(
        completion_boundary.terminals[0].record.get(key)
        == completion_boundary.started.record.get(key)
        for key in ("turn_id", "trace_id", "span_id")
    )
    _gate(
        "AC-8",
        "hidden-u3-answer-completes-with-text-and-audio",
        passed=(
            model_start.ordinal < completion.ordinal
            and completion_boundary.started == model_start
            and terminal_matches_start
            and cast("int", completion.record.get("count", 0)) > 0
        ),
        conjuncts={
            "model_start_precedes_archive": model_start.ordinal < completion.ordinal,
            "exact_turn_start": completion_boundary.started == model_start,
            "terminal_matches_trace_identity": terminal_matches_start,
            "archive_contains_audio": cast("int", completion.record.get("count", 0))
            > 0,
        },
        window=_window(
            model_start.ordinal,
            completion.ordinal,
            "push send and receipt follow completion",
        ),
        witness={
            "llm_attempt_ordinal": model_start.ordinal,
            "archive_bytes": completion.record.get("count"),
            "hide_mechanism": final_hidden_mechanism,
        },
        reddening="archive before hide, missing/zero audio, or mismatched reply trace",
        measured={
            "completion_server_epoch": completion_epoch,
            "completion_host_epoch": completion_host_epoch,
            "observer_lag_seconds": observer_lag,
            "server_clock_offset_seconds": clock.server_to_host_s,
            "server_clock_uncertainty_seconds": clock.server_uncertainty_s,
            "hide_ack_epoch": final_hidden_ack_epoch,
        },
    )

    exact_url = f"/#session/{session_id}"
    expected_trace_id = completion_boundary.started.record.get("trace_id")
    # The push is sent under the departure's span, whose trace depends on what
    # started the departure; the archived answer's turn id names U3's alone.
    expected_answer_turn_id = completion.record.get("turn_id")
    push_elapsed = max(0.0, time.time() - completion_host_epoch)
    push_wait = scenario_deadline.seconds(
        max(0.001, _PUSH_BUDGET_S - push_elapsed), reserve=2.0
    )
    push_deadline = time.monotonic() + push_wait

    def matching_receipts() -> list[dict[str, Any]]:
        """Return receipts correlated to U3 without discarding diagnostics."""
        return [
            event
            for event in list(push_events)
            if event.get("name") == "sw_push"
            and event.get("outcome") == "received"
            and event.get("payload_type") == "answer_available"
            and event.get("notification_url") == exact_url
            and event.get("session_id") == session_id
            and event.get("job_id") is None
            and event.get("expected_tag") == _ANSWER_TAG
            and isinstance(event.get("sw_event_at"), (int, float))
            and clock.browser_host_epoch(float(event["sw_event_at"]))
            >= max(
                final_hidden_ack_epoch - clock.browser_uncertainty_s,
                completion_host_epoch
                - clock.server_uncertainty_s
                - clock.browser_uncertainty_s,
            )
            and clock.browser_host_epoch(float(event["sw_event_at"]))
            <= completion_host_epoch
            + _PUSH_BUDGET_S
            + clock.server_uncertainty_s
            + clock.browser_uncertainty_s
        ]

    def matching_server_sends() -> list[ServerEvent]:
        """Return send completions naming the archived U3 answer."""
        return [
            event
            for event in scenario_cursor.snapshot()
            if event.ordinal > completion.ordinal
            and event.record.get("event.name") == "voice.answer_push"
            and isinstance(expected_answer_turn_id, str)
            and event.record.get("turn_id") == expected_answer_turn_id
        ]

    correlated: list[dict[str, Any]] = []
    u3_push_sends: list[ServerEvent] = []
    while True:
        if not correlated:
            correlated = matching_receipts()
        if not u3_push_sends:
            u3_push_sends = matching_server_sends()
        remaining = push_deadline - time.monotonic()
        if (correlated and u3_push_sends) or remaining <= 0:
            break
        time.sleep(min(0.05, remaining))

    total_push_uncertainty = clock.server_uncertainty_s + clock.browser_uncertainty_s
    notifications: list[dict[str, object]] = []
    exact_notifications: list[dict[str, object]] = []
    while True:
        notification_object = _bounded_evaluate(
            page,
            """async (tag) => {
              const registration = await navigator.serviceWorker.ready;
              const notifications = await registration.getNotifications({ tag });
              return notifications.map((notification) => ({
                tag: notification.tag,
                url: notification.data?.url || null,
                jobId: notification.data?.job_id || null,
              }));
            }""",
            _ANSWER_TAG,
            timeout_ms=scenario_deadline.milliseconds(2_000, reserve=1.0),
        )
        assert isinstance(notification_object, list)
        notifications = cast("list[dict[str, object]]", notification_object)
        exact_notifications = [
            notification
            for notification in notifications
            if notification.get("tag") == _ANSWER_TAG
            and notification.get("url") == exact_url
            and notification.get("jobId") is None
        ] or [
            # This host's registration query can miss a notification the OS
            # centre already took; the worker's own record of showing it can't.
            {"tag": event.get("tag"), "url": event.get("url"), "jobId": None}
            for event in list(push_events)
            if event.get("name") == "sw_notification_shown"
            and event.get("tag") == _ANSWER_TAG
            and event.get("url") == exact_url
            and isinstance(event.get("received_at"), (int, float))
            and completion_host_epoch - clock.server_uncertainty_s
            <= float(event["received_at"])
            <= completion_host_epoch + _PUSH_BUDGET_S + total_push_uncertainty
        ]
        remaining = push_deadline - time.monotonic()
        if exact_notifications or remaining <= 0:
            break
        time.sleep(min(0.05, remaining))

    landed_at = math.inf
    probe_received_at = math.inf
    if len(correlated) == 1:
        sw_event_at = correlated[0].get("sw_event_at")
        received_at = correlated[0].get("received_at")
        if isinstance(sw_event_at, (int, float)):
            landed_at = clock.browser_host_epoch(float(sw_event_at))
        if isinstance(received_at, (int, float)):
            probe_received_at = float(received_at)
    receipt_observer_lag = probe_received_at - landed_at
    delivery_latency = landed_at - completion_host_epoch
    total_clock_uncertainty = clock.server_uncertainty_s + clock.browser_uncertainty_s
    assert not (
        len(correlated) == 1 and receipt_observer_lag < -clock.browser_uncertainty_s
    ), "browser clock calibration placed a probe receipt before its SW event: " + repr(
        {
            "probe_observer_lag_seconds": receipt_observer_lag,
            "browser_clock_uncertainty_seconds": clock.browser_uncertainty_s,
        }
    )
    sent = u3_push_sends[0] if len(u3_push_sends) == 1 else None
    send_host_epoch = (
        clock.server_host_epoch(_event_epoch(sent.record))
        if sent is not None
        else math.inf
    )
    archive_trace_matches = (
        isinstance(expected_trace_id, str)
        and completion.record.get("trace_id") == expected_trace_id
    )
    send_names_answer = (
        sent is not None
        and isinstance(expected_answer_turn_id, str)
        and sent.record.get("turn_id") == expected_answer_turn_id
    )
    if sent is not None:
        third_reply_window = _analyse_reply_window(
            scenario_cursor.snapshot(),
            third_turn_ids,
            close_ordinal=sent.ordinal,
        )
    all_receipts = list(push_events)
    records = _records_since(real_voice_server_log_path, log_offset)
    _gate(
        "AC-8",
        "exact-u3-service-worker-receipt-within-thirty-seconds-of-completion",
        passed=(
            len(correlated) == 1
            and len(u3_push_sends) == 1
            and sent is not None
            and sent.record.get("outcome") == "success"
            and archive_trace_matches
            and send_names_answer
            and send_host_epoch >= completion_host_epoch - clock.server_uncertainty_s
            and len(exact_notifications) == 1
            and -total_clock_uncertainty
            <= delivery_latency
            <= _PUSH_BUDGET_S + total_clock_uncertainty
        ),
        conjuncts={
            "one_exact_probe_receipt": len(correlated) == 1,
            "one_answer_matched_server_send": len(u3_push_sends) == 1,
            "server_send_succeeded": sent is not None
            and sent.record.get("outcome") == "success",
            "archive_matches_reply_trace": archive_trace_matches,
            "send_names_archived_answer": send_names_answer,
            "send_follows_archive": send_host_epoch
            >= completion_host_epoch - clock.server_uncertainty_s,
            "one_exact_answer_notification": len(exact_notifications) == 1,
            "receipt_payload_names_expected_answer": len(correlated) == 1,
            "delivery_within_calibrated_budget": -total_clock_uncertainty
            <= delivery_latency
            <= _PUSH_BUDGET_S + total_clock_uncertainty,
        },
        window=_window(
            completion_epoch,
            completion_epoch + _PUSH_BUDGET_S,
            "older notifications closed before U3; later pushes excluded",
        ),
        witness={
            "exact_correlated_receipts": len(correlated),
            "notification_url": exact_url,
            "answer_job_id": correlated[0].get("job_id")
            if len(correlated) == 1
            else None,
            "reply_trace_id": expected_trace_id,
            "answer_turn_id": expected_answer_turn_id,
            "server_send_outcomes": [
                event.record.get("outcome") for event in u3_push_sends
            ],
            "notifications": notifications,
            "all_probe_receipts": all_receipts,
        },
        reddening={
            "exact_correlated_receipts": 0,
            "latency_seconds_gt": _PUSH_BUDGET_S,
        },
        measured={
            "completion_epoch": completion_epoch,
            "completion_host_epoch": completion_host_epoch,
            "sw_event_host_epoch": landed_at,
            "probe_received_epoch": probe_received_at,
            "send_host_epoch": send_host_epoch,
            "delivery_latency_seconds": delivery_latency,
            "probe_observer_lag_seconds": receipt_observer_lag,
            "server_clock_offset_seconds": clock.server_to_host_s,
            "browser_clock_offset_seconds": clock.browser_to_host_s,
            "total_clock_uncertainty_seconds": total_clock_uncertainty,
        },
    )

    final_snapshot = _snapshot(page)
    wire_users = _transcripts(final_snapshot, "user")
    wire_heard = [str(message.get("text", "")) for message in wire_users]
    final_users = _durable_user_turns(real_voice_server, session_id, scenario_deadline)
    final_replies = _transcripts(final_snapshot, "assistant")
    heard = [str(message.get("text", "")) for message in final_users]
    final_accepted = _accepted_turn_ids(final_snapshot)
    durable_ids = [message.get("client_turn_id") for message in final_users]
    wire_faithful = (
        len(wire_users) <= 3
        and all(
            is_the_utterance(wire_heard, expected_transcripts, index)
            for index in range(len(wire_heard))
        )
        and all(message.get("session_id") == session_id for message in wire_users)
    )
    reply_boundaries = (
        *first_two_reply_window.boundaries,
        *third_reply_window.boundaries,
    )
    reply_boundary_count = len(reply_boundaries)
    reply_window_events = (
        *first_two_reply_window.events,
        *third_reply_window.events,
    )
    reply_terminals = [
        event
        for event in reply_window_events
        if event.record.get("event.name") == "llm.attempt"
        and event.record.get("operation") == "reply"
    ]
    archived_replies = [
        event
        for event in reply_window_events
        if event.record.get("event.name") == "voice.reply_archived"
    ]
    final_drain_counts = Counter(
        str(drain.record.get("turn_id"))
        for boundary in reply_boundaries
        for drain in boundary.drains
    )
    _gate(
        "AC-3",
        "three-completed-utterances-are-once-in-order-in-one-session",
        passed=(
            len(final_accepted) == 3
            and len(set(final_accepted)) == 3
            and len(final_users) == 3
            and durable_ids == final_accepted
            and transcripts_identify(heard, expected_transcripts)
            and all(message.get("session_id") == session_id for message in final_users)
            and wire_faithful
        ),
        conjuncts={
            "three_accepted_acks": len(final_accepted) == 3,
            "three_distinct_turn_ids": len(set(final_accepted)) == 3,
            "three_unsliced_user_transcripts": len(final_users) == 3,
            "durable_turns_are_the_accepted_turns_in_order": durable_ids
            == final_accepted,
            "wire_transcripts_never_duplicate_or_misorder": wire_faithful,
            "ordered_transcript_identity": transcripts_identify(
                heard, expected_transcripts
            ),
            "one_session": all(
                message.get("session_id") == session_id for message in final_users
            ),
        },
        window=_window(
            creation_at, completion.ordinal, "notification transport follows durable U3"
        ),
        witness={
            "accepted_count": len(final_accepted),
            "user_count": len(final_users),
            "wire_user_count": len(wire_users),
            "durable_ids": durable_ids,
            "accepted_ids": final_accepted,
            "recall": identity_scores(heard, expected_transcripts),
            "wire_recall": identity_scores(wire_heard, expected_transcripts),
        },
        reddening=(
            "accepted/stored user count != 3, duplicate id, stored ids not the acks "
            "in order, wrong order/identity/session, or a duplicated live frame"
        ),
    )
    _gate(
        "AC-7",
        "three-utterances-each-answered-exactly-once",
        passed=(
            len(final_users) == 3
            and all(final_drain_counts[turn_id] == 1 for turn_id in final_accepted)
            and all(
                boundary.drains
                and len(boundary.terminals) == 1
                and len(boundary.archives) == 1
                for boundary in reply_boundaries
            )
            and len(reply_terminals) == reply_boundary_count
            and len(final_replies) == first_two_boundary_count
            and len(archived_replies) == reply_boundary_count
        ),
        conjuncts={
            "three_user_messages": len(final_users) == 3,
            "one_drain_per_turn": all(
                final_drain_counts[turn_id] == 1 for turn_id in final_accepted
            ),
            "every_start_has_drains_one_terminal_one_archive": all(
                bool(boundary.drains)
                and len(boundary.terminals) == 1
                and len(boundary.archives) == 1
                for boundary in reply_boundaries
            ),
            "terminal_count_matches_boundaries": len(reply_terminals)
            == reply_boundary_count,
            "visible_reply_count_matches_visible_boundaries": len(final_replies)
            == first_two_boundary_count,
            "archive_count_matches_all_boundaries": len(archived_replies)
            == reply_boundary_count,
        },
        window=_window(
            creation_at,
            sent.ordinal if sent is not None else "missing push terminal",
            "window closes on the independent U3 push-send terminal",
        ),
        witness={
            "user_count": len(final_users),
            "per_turn_drain_count": dict(final_drain_counts),
            "boundary_count": reply_boundary_count,
            "reply_count": len(reply_terminals),
            "client_reply_boundary_count": first_two_boundary_count,
            "page_reply_count": len(final_replies),
            "archived_reply_count": len(archived_replies),
            "start_identities": [
                {
                    key: boundary.started.record.get(key)
                    for key in ("turn_id", "trace_id", "span_id")
                }
                for boundary in reply_boundaries
            ],
        },
        reddening=(
            "user count != 3, a turn drain or boundary reply count != 1, "
            "client reply count != delivered boundary count, or reply/archive "
            "count != boundary count"
        ),
    )

    voice_switches = [
        str(record["operation"]).removeprefix("language:")
        for record in records
        if record.get("event.name") == "voice.reply_voice_switched"
        and isinstance(record.get("operation"), str)
        and str(record["operation"]).startswith("language:")
    ]
    user_languages = [message.get("language") for message in final_users]
    turn_expected_indexes = {
        turn_id: index for index, turn_id in enumerate(final_accepted)
    }
    boundary_expected_indexes = [
        {
            turn_expected_indexes[str(drain.record.get("turn_id"))]
            for drain in boundary.drains
            if str(drain.record.get("turn_id")) in turn_expected_indexes
        }
        for boundary in reply_boundaries
    ]
    boundary_reply_languages = [
        user_languages[max(indexes)] if indexes else None
        for indexes in boundary_expected_indexes
    ]
    observed_voice_switches = voice_switches
    _gate(
        "AC-9",
        "spoken-language-switches-drive-the-reply-voice",
        passed=(
            user_languages == ["es", "en", "es"]
            and observed_voice_switches == boundary_reply_languages
        ),
        conjuncts={
            "user_language_sequence": user_languages == ["es", "en", "es"],
            "reply_voice_matches_each_boundary_latest_turn": observed_voice_switches
            == boundary_reply_languages,
        },
        window=_window(
            log_offset,
            completion.ordinal,
            "startup and other tests are before the byte offset",
        ),
        witness={
            "user_languages": user_languages,
            "boundary_expected_indexes": [
                sorted(indexes) for indexes in boundary_expected_indexes
            ],
            "expected_voice_switches": boundary_reply_languages,
            "observed_voice_switches": observed_voice_switches,
        },
        reddening=(
            "detected user sequence differs from es/en/es or any reply boundary "
            "uses a voice other than its latest drained turn"
        ),
    )
    reply_texts = [str(message.get("text", "")).strip() for message in final_replies]
    reply_labels = [message.get("language") for message in final_replies]
    actual_languages = [label_language(text, fallback="und") for text in reply_texts]
    _gate(
        "AC-9",
        "reply-label-matches-the-full-text",
        passed=(bool(reply_texts) and reply_labels == actual_languages),
        conjuncts={
            "page_has_reply_text": bool(reply_texts),
            "every_label_matches_full_text": reply_labels == actual_languages,
        },
        window=_window(
            "first reply transcript",
            "last page-delivered reply transcript",
            "hidden U3 text is checked durably by AC-8",
        ),
        witness={"reply_count": len(reply_texts), "labels": reply_labels},
        reddening="any reply label differs from label_language(full_text)",
        measured={"full_text_languages": actual_languages},
    )
    journal = _read_journal_in_container(
        real_voice_server_journal_path,
        scenario_deadline,
    )
    boundary_contexts, outliving = _language_context_evidence(
        journal, expected_transcripts, boundary_expected_indexes
    )
    every_boundary_has_context = bool(boundary_contexts) and all(
        context.get("request_index") is not None
        and set(cast("list[int]", context["required_indexes"])).issubset(
            cast("list[int]", context["identified_indexes"])
        )
        for context in boundary_contexts
    )
    _gate(
        "AC-9",
        "language-instructions-do-not-outlive-their-turn",
        passed=(
            len(boundary_contexts) == reply_boundary_count
            and every_boundary_has_context
            and not outliving
        ),
        conjuncts={
            "one_context_record_per_observed_boundary": len(boundary_contexts)
            == reply_boundary_count,
            "all_drained_turns_present_in_boundary_context": every_boundary_has_context,
            "no_stale_language_directive": not outliving,
        },
        window=_window(
            "U1 model request",
            "U3 archived model request",
            "container snapshot occurs after timing gates",
        ),
        witness={
            "boundary_contexts": boundary_contexts,
            "observed_boundary_count": reply_boundary_count,
        },
        reddening={
            "outliving_directive_count": 1,
            "missing_boundary_context": True,
        },
        measured={"outliving": outliving},
    )

    loads = _request_path_loads(records)
    unallowlisted = [
        record for record in loads if record.get("event.name") not in _ALLOWLIST
    ]
    _gate(
        "AC-13",
        "no-unallowlisted-inference-construction-on-the-request-path",
        passed=(
            any(record.get("event.name") == "tts.voice.load" for record in loads)
            and not unallowlisted
        ),
        conjuncts={
            "tts_load_witnessed": any(
                record.get("event.name") == "tts.voice.load" for record in loads
            ),
            "no_unallowlisted_load": not unallowlisted,
        },
        window=_window(
            log_offset, completion.ordinal, "server startup precedes; push send follows"
        ),
        witness={"request_path_loads": [record.get("event.name") for record in loads]},
        reddening={"unallowlisted_count": 1, "witness_count": 0},
        measured={"unallowlisted_count": len(unallowlisted)},
    )
    _gate(
        "AC-14",
        "request-path-loads-are-allowlisted-and-observable",
        passed=(bool(loads) and not unallowlisted),
        conjuncts={
            "load_capture_nonempty": bool(loads),
            "every_load_allowlisted": not unallowlisted,
        },
        window=_window(
            log_offset,
            completion.ordinal,
            "50ms warm-process budget remains with residual carrier",
        ),
        witness={"load_count": len(loads), "allowlist": sorted(_ALLOWLIST)},
        reddening="empty load capture or any load outside the spec-controlled allowlist",
        measured={
            "loads": [
                {
                    "name": record.get("event.name"),
                    "duration_ms": record.get("duration_ms"),
                }
                for record in loads
            ]
        },
    )

    peers = cast("list[dict[str, object]]", final_snapshot["peers"])
    peer_results: list[dict[str, object]] = []
    for peer in peers:
        events = cast("list[dict[str, object]]", peer["events"])
        answers = [event for event in events if event.get("what") == "answer_applied"]
        connected = [
            event
            for event in events
            if event.get("what") == "pc" and event.get("detail") == "connected"
        ]
        dtls = [event for event in events if event.get("what") == "dtls"]
        answer_at = (
            float(cast("float", answers[0]["at"])) if len(answers) == 1 else None
        )
        connected_at = (
            float(cast("float", connected[0]["at"])) if len(connected) == 1 else None
        )
        ordered = (
            answer_at is not None
            and connected_at is not None
            and answer_at <= connected_at
        )
        interval_dtls = [
            event
            for event in dtls
            if ordered
            and answer_at is not None
            and connected_at is not None
            and answer_at <= float(cast("float", event["at"])) <= connected_at
        ]
        teardown = [
            event
            for event in interval_dtls
            if event.get("detail") in {"closed", "failed"}
        ]
        classification = (
            "missing_answer"
            if len(answers) == 0
            else "duplicate_answer"
            if len(answers) > 1
            else "missing_connected"
            if len(connected) == 0
            else "duplicate_connected"
            if len(connected) > 1
            else "connected_before_answer"
            if not ordered
            else "missing_interval_dtls"
            if not interval_dtls
            else "interval_teardown"
            if teardown
            else "valid"
        )
        peer_results.append(
            {
                "id": cast("int", peer["id"]),
                "answers": len(answers),
                "connected": len(connected),
                "answer_at": answer_at,
                "connected_at": connected_at,
                "interval_dtls": [event.get("detail") for event in interval_dtls],
                "teardown": len(teardown),
                "classification": classification,
            }
        )
    _gate(
        "AC-17",
        "no-dtls-teardown-between-answer-and-connected-on-each-peer",
        passed=(
            bool(peer_results)
            and len(peer_results) == len(peers)
            and all(result["classification"] == "valid" for result in peer_results)
        ),
        conjuncts={
            "at_least_one_peer_observed": bool(peer_results),
            "every_observed_peer_classified": len(peer_results) == len(peers),
            "every_peer_has_ordered_positive_dtls_without_teardown": all(
                result["classification"] == "valid" for result in peer_results
            ),
        },
        window=_window(
            "each answer_applied",
            "that peer's connected state",
            "normal teardown after connected excluded",
        ),
        witness=peer_results,
        reddening="any peer has zero answer/connected/DTLS witnesses or teardown > 0",
    )

    final_stops = cast("list[object]", final_snapshot["micStops"])
    final_lifecycle_executions = cast(
        "list[dict[str, object]]", final_snapshot["lifecycleExecutions"]
    )
    _gate(
        "AC-10",
        "final-background-releases-recaptured-resources-before-push",
        passed=(
            len(final_stops) >= 2
            and final_snapshot["fixtureTrackState"] == "ended"
            and cast("int", final_snapshot["lifecycleListenerAdds"]) == 1
            and sum(
                item.get("state") == "hidden" for item in final_lifecycle_executions
            )
            == 2
        ),
        conjuncts={
            "both_capture_generations_stopped": len(final_stops) >= 2,
            "recaptured_track_ended": final_snapshot["fixtureTrackState"] == "ended",
            "one_lifecycle_owner_registration": cast(
                "int", final_snapshot["lifecycleListenerAdds"]
            )
            == 1,
            "one_execution_per_hidden_transition": sum(
                item.get("state") == "hidden" for item in final_lifecycle_executions
            )
            == 2,
        },
        window=_window(
            final_hidden_at, landed_at, "U3 capture precedes; no foreground follows"
        ),
        witness={
            "mic_stop_count": len(final_stops),
            "visibility_events": final_snapshot["visibility"],
            "lifecycle_executions": final_lifecycle_executions,
        },
        reddening="fewer than two lifecycle stops, live recaptured track, or no hidden witness",
    )
