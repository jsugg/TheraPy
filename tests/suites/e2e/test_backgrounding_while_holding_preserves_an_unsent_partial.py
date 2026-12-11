"""Backgrounding a held voice gesture preserves it without sending it.

The browser feeds the tracked spoken WAV through a real MediaStream while the
shipped press-and-hold gesture remains down. The shipped capture worklet,
WebRTC data channel, real server, Whisper, LLM, and TTS remain in the path. The
probe only injects microphone PCM and observes browser resources, app state,
IndexedDB recovery state, and messages crossing the real data channel.
"""

from __future__ import annotations

from collections.abc import Callable, Iterator, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import cast

import pytest
from playwright.sync_api import CDPSession, Page, Playwright, expect
from playwright.sync_api import Error as PlaywrightError
from playwright.sync_api import TimeoutError as PlaywrightTimeoutError

from tests.suites.e2e.voice_helpers import (
    V62_CAPTURE_PROBE,
    assert_v62_capture_probe_clean,
)
from tests.utils.deadline import fail_after
from tests.utils.gate_marker import GateMarker
from tests.utils.mic_keep_alive import MIC_KEEP_ALIVE_JS, assert_mic_keep_alive_is_exact
from tests.utils.page_visibility import show_page
from tests.utils.page_waits import BROWSER_COMMAND_TIMEOUT_S
from tests.utils.type_contracts import CdpCommands

pytestmark = pytest.mark.e2e

CONNECT_CEILING_MS = 60_000
AUDIO_EVENT_CEILING_MS = 15_000
RESOURCE_CEILING_MS = 30_000
TURN_CEILING_MS = 120_000
BACKGROUND_AFTER_SECONDS = 2.0
SPOKEN_SENTENCE_WAV = (
    Path(__file__).resolve().parents[2] / "data" / "audio" / "one_sentence_16k.wav"
)

_HOLD_PROBE = """
(() => {
  const AudioContextClass = window.AudioContext || window.webkitAudioContext;
  if (!AudioContextClass) throw new Error("Web Audio is unavailable");

  // This context is the test's real PCM source, not an app-owned audio session,
  // so construct it before wrapping the contexts whose release is under test.
  const inputContext = new AudioContextClass();
  const destination = inputContext.createMediaStreamDestination();
  window.__keepMicAlive(inputContext, destination);
  const inputTrack = destination.stream.getAudioTracks()[0];
  const state = {
    peers: [],
    channels: [],
    tracks: [],
    contexts: [],
    // The track-processor recorder's own resources: its workers, and the clones
    // of the microphone track it reads (stopped by the recorder, not the call).
    workers: [],
    clones: [],
  };
  const cloneObjects = [];
  const peerObjects = [];
  const channelObjects = [];
  const trackObjects = [];
  const contextObjects = [];
  const trackRecords = new WeakMap();
  const probe = {
    inputContext,
    destination,
    inputTrack,
    gumCalls: 0,
    events: [],
    sent: [],
    received: [],
    // Positive witness for every absence assertion that reads `received`.
    // `received` keeps only three message types and this scenario can leave it
    // legitimately empty, so an app that correctly sent nothing and a capture
    // that was never listening print the same green. These two count what the
    // channel delivered BEFORE any filter, which is independent of the absence
    // being asserted: a dead hook reds here instead of passing there.
    wireMessagesSeen: 0,
    wireTypesSeen: [],
    assistantObservations: [],
    violations: [],
    holding: false,
    blurs: 0,
    blurCheckpoint: false,
    audio: null,
    durability: { available: null, turns: [], partials: [], error: null },
    // The durable record the preservation wait actually matched, kept so a
    // passing run leaves the measurement behind. pytest prints nothing on a
    // green, so an observable that only returns a boolean proves the claim to
    // whoever watched it run and to nobody afterwards.
    preservedRecord: null,
    reloadedRecord: null,
    diagnostics: [],
    diagnosticsWitness: false,
    durabilityRefreshPending: false,
    foregroundRefreshPending: false,
    sessionTurns: [],
    sessionReadError: null,
    foregroundOutcome: null,
    visibilityMechanism: null,
    visibilityFallback: null,
  };
  window.__holdProbe = probe;

  const describeArgument = (value) => {
    if (value instanceof Error) return `${value.name}: ${value.message}`;
    if (typeof value === "string") return value;
    try {
      return JSON.stringify(value);
    } catch {
      return String(value);
    }
  };

  // When the app cannot open its audio-turn database it reports it the only way
  // a shipped page can — it warns and carries on degraded. Nothing in this lane
  // was listening, so a page that never got a database looked identical to a
  // page that stored nothing, and an empty read could be read as either. Read
  // in the page rather than through the console event, because the app passes a
  // real Error and only here is it still one. Wrapped rather than replaced, so
  // the app's own logging still reaches the browser log.
  const DIAGNOSTIC_WITNESS = "[probe] diagnostics channel live";
  for (const level of ["warn", "error"]) {
    const original = console[level].bind(console);
    console[level] = (...args) => {
      const line = `${level}: ${args.map(describeArgument).join(" ")}`;
      if (line.includes(DIAGNOSTIC_WITNESS)) probe.diagnosticsWitness = true;
      probe.diagnostics.push(line);
      original(...args);
    };
  }
  // Positive witness for the storage-degradation assertion, which asks whether a
  // particular warning is ABSENT from this channel. A channel that never carries
  // anything answers "absent" for every question put to it, so the assertion
  // cannot fail and says nothing. Emitting one line through the real wrapped
  // console proves the path console -> diagnostics works end to end, and it is
  // independent of whether storage warned. The flag is set at push time rather
  // than read back from the array, because the snapshot keeps only the last 24
  // lines and this marker is the first of them.
  console.warn(DIAGNOSTIC_WITNESS);
  window.addEventListener("error", (event) => {
    probe.diagnostics.push(
      `error-event: ${event.error ? describeArgument(event.error) : event.message}`
    );
  });
  window.addEventListener("unhandledrejection", (event) => {
    probe.diagnostics.push(`rejection: ${describeArgument(event.reason)}`);
  });

  const noteViolation = (message) => {
    if (probe.holding && !probe.violations.includes(message)) {
      probe.violations.push(message);
    }
  };
  const inspectHeldState = () => {
    if (probe.holding) {
      const activeTrack = probe.inputTrack || inputTrack;
      if (!activeTrack.enabled) noteViolation("the microphone track became disabled");
      if (activeTrack.muted) noteViolation("the microphone track became muted");
      if (activeTrack.readyState !== "live") {
        noteViolation(`the microphone track became ${activeTrack.readyState}`);
      }
      const mic = document.getElementById("mic");
      if (mic && mic.getAttribute("aria-pressed") !== "true") {
        noteViolation("the microphone button toggled off");
      }
      if (mic && !mic.classList.contains("armed")) {
        noteViolation("the microphone button lost its held styling");
      }
    }
    requestAnimationFrame(inspectHeldState);
  };
  requestAnimationFrame(inspectHeldState);

  for (const name of ["mute", "ended"]) {
    inputTrack.addEventListener(name, () => {
      noteViolation(`the microphone track emitted ${name}`);
    });
  }

  const instrumentTrack = (track) => {
    if (trackRecords.has(track)) return;
    const record = { stopCalls: 0 };
    trackRecords.set(track, record);
    state.tracks.push(record);
    trackObjects.push(track);
    const stop = track.stop.bind(track);
    track.stop = (...args) => {
      record.stopCalls += 1;
      return stop(...args);
    };
    for (const name of ["mute", "ended"]) {
      track.addEventListener(name, () => {
        noteViolation(`the microphone track emitted ${name}`);
      });
    }
  };

  const originalGetUserMedia = navigator.mediaDevices.getUserMedia.bind(
    navigator.mediaDevices
  );
  navigator.mediaDevices.getUserMedia = async (constraints) => {
    if (constraints && constraints.audio) {
      probe.gumCalls += 1;
      // Each real getUserMedia call returns a fresh track from the same decoded
      // PCM source, just as a device reacquisition does after the app stops the
      // prior track while hidden.
      const stream = destination.stream.clone();
      const track = stream.getAudioTracks()[0];
      probe.inputTrack = track;
      instrumentTrack(track);
      return stream;
    }
    return originalGetUserMedia(constraints);
  };

  document.addEventListener("therapy:voice-start", (event) => {
    probe.events.push({
      name: "start",
      mode: event.detail && event.detail.mode,
      at: performance.now(),
    });
    // The app's listener runs in this dispatch and enables its microphone.
    queueMicrotask(() => { probe.holding = true; });
  });
  document.addEventListener("therapy:voice-end", (event) => {
    probe.holding = false;
    probe.events.push({
      name: "end",
      cancelled: Boolean(event.detail && event.detail.cancelled),
      lifecycle: Boolean(event.detail && event.detail.lifecycle),
      at: performance.now(),
    });
  });
  // capture-v62 dispatches neither: its gestures as its capture worker receives them.
  // capture-v62: the PCM its worker read while the held capture was open, at the
  // 16 kHz the v61 counts are in.
  window.__v62CaptureObservePcm = true;
  let v62Scaled = 0;
  (window.__v62CaptureListeners ||= []).push((record) => {
    if (record.kind === "pcm") {
      const capture = probe.v62Capture;
      if (!capture || !window.__v62CaptureProbe.held().includes(capture.id)) return;
      v62Scaled += record.pcm.length * 16000;
      const length = Math.floor(v62Scaled / record.rate);
      v62Scaled -= length * record.rate;
      capture.samples += length;
      for (const sample of record.pcm) capture.peak = Math.max(capture.peak, Math.abs(sample));
    } else if (record.kind === "start") {
      probe.v62Capture = {id: record.id, samples: 0, peak: 0};
      probe.events.push({name: "start", mode: record.mode, at: record.at});
      probe.holding = true;
    } else if (record.kind === "end") {
      probe.holding = false;
      probe.events.push({
        name: "end", cancelled: record.cancelled, lifecycle: record.lifecycle, at: record.at,
      });
    }
  });
  window.addEventListener("blur", () => { probe.blurs += 1; });
  const observeAssistantMessages = () => {
    for (const element of document.querySelectorAll(".msg.assistant")) {
      const text = element.textContent || "";
      if (!probe.assistantObservations.includes(text)) {
        probe.assistantObservations.push(text);
      }
    }
  };
  const watchAssistantMessages = () => {
    observeAssistantMessages();
    new MutationObserver((records) => {
      for (const record of records) {
        for (const node of record.addedNodes || []) {
          if (!(node instanceof Element)) continue;
          const assistants = [
            ...(node.matches(".msg.assistant") ? [node] : []),
            ...node.querySelectorAll(".msg.assistant"),
          ];
          for (const assistant of assistants) {
            const text = assistant.textContent || "";
            if (!probe.assistantObservations.includes(text)) {
              probe.assistantObservations.push(text);
            }
          }
        }
      }
      observeAssistantMessages();
    }).observe(
      document.documentElement,
      { childList: true, subtree: true, characterData: true }
    );
  };
  if (document.readyState === "loading") {
    document.addEventListener("DOMContentLoaded", watchAssistantMessages, {
      once: true,
    });
  } else {
    watchAssistantMessages();
  }

  const NativePeer = window.RTCPeerConnection;
  const nativePeerClose = NativePeer.prototype.close;
  NativePeer.prototype.close = function (...args) {
    let index = peerObjects.indexOf(this);
    if (index < 0) {
      index = peerObjects.length;
      peerObjects.push(this);
      state.peers.push({ closeCalls: 0 });
    }
    state.peers[index].closeCalls += 1;
    return nativePeerClose.apply(this, args);
  };
  const createDataChannel = NativePeer.prototype.createDataChannel;
  NativePeer.prototype.createDataChannel = function (...args) {
    if (!peerObjects.includes(this)) {
      peerObjects.push(this);
      state.peers.push({ closeCalls: 0 });
    }
    const dataChannel = createDataChannel.apply(this, args);
    const channelRecord = { closeCalls: 0 };
    state.channels.push(channelRecord);
    channelObjects.push(dataChannel);
    const close = dataChannel.close.bind(dataChannel);
    dataChannel.close = (...closeArgs) => {
      channelRecord.closeCalls += 1;
      return close(...closeArgs);
    };
    const send = dataChannel.send.bind(dataChannel);
    dataChannel.send = (data) => {
      try {
        const message = JSON.parse(data);
        if (message && message.type === "audio_turn") probe.sent.push(message);
      } catch {}
      return send(data);
    };
    dataChannel.addEventListener("message", (event) => {
      // Counted before the parse, so a malformed frame still witnesses a live
      // channel. Liveness of the capture is the claim here, not well-formedness.
      probe.wireMessagesSeen += 1;
      try {
        const message = JSON.parse(event.data);
        if (message && typeof message.type === "string"
          && !probe.wireTypesSeen.includes(message.type)) {
          probe.wireTypesSeen.push(message.type);
        }
        if (message && (
          message.type === "audio_turn_received"
          || message.type === "audio_turn_ack"
        )) {
          probe.received.push({
            type: message.type,
            status: message.status,
            reason: message.reason,
            turn_id: message.turn_id,
          });
        }
        if (message && message.type === "transcript") {
          probe.received.push({
            type: message.type,
            role: message.role,
            text: message.text,
          });
        }
      } catch {}
    });
    return dataChannel;
  };

  const ContextProxy = new Proxy(AudioContextClass, {
    construct(target, args) {
      const context = Reflect.construct(target, args, target);
      const record = { closeCalls: 0, sampleRate: context.sampleRate };
      state.contexts.push(record);
      contextObjects.push(context);
      const close = context.close.bind(context);
      context.close = (...closeArgs) => {
        record.closeCalls += 1;
        return close(...closeArgs);
      };
      return context;
    },
  });
  window.AudioContext = ContextProxy;
  if (window.webkitAudioContext) window.webkitAudioContext = ContextProxy;

  const nativeClone = MediaStreamTrack.prototype.clone;
  MediaStreamTrack.prototype.clone = function (...args) {
    const clone = Reflect.apply(nativeClone, this, args);
    if (!trackRecords.has(this)) return clone;
    const record = { stopCalls: 0 };
    state.clones.push(record);
    cloneObjects.push(clone);
    const stop = clone.stop.bind(clone);
    clone.stop = (...stopArgs) => {
      record.stopCalls += 1;
      return stop(...stopArgs);
    };
    return clone;
  };
  window.Worker = new Proxy(window.Worker, {
    construct(target, args) {
      const worker = Reflect.construct(target, args, target);
      if (!String(args[0] ?? "").includes("mic-capture-worker.js")) return worker;
      const record = { terminateCalls: 0 };
      state.workers.push(record);
      const terminate = worker.terminate.bind(worker);
      worker.terminate = (...terminateArgs) => {
        record.terminateCalls += 1;
        return terminate(...terminateArgs);
      };
      return worker;
    },
  });

  const dynamic = () => {
    try {
      return (0, eval)(`({
        captureActive: typeof captureActive === "boolean" ? captureActive : null,
        captureStreamMode: typeof captureStreamMode === "string" ? captureStreamMode : null,
        bufferedTurnMode: typeof bufferedTurnMode === "string" ? bufferedTurnMode : null,
        capturedSamples: typeof capturedChunks !== "undefined"
          ? capturedChunks.reduce((total, chunk) => total + chunk.length, 0)
          : null,
        capturedPeak: typeof capturedChunks !== "undefined"
          ? capturedChunks.reduce(
              (peak, chunk) => Math.max(
                peak,
                chunk.reduce((inner, sample) => Math.max(inner, Math.abs(sample)), 0)
              ),
              0
            )
          : null,
        captureContextState: typeof captureContext !== "undefined"
          ? captureContext?.state || null
          : null,
        captureContextSampleRate: typeof captureContext !== "undefined"
          ? captureContext?.sampleRate || null
          : null,
        captureKind: typeof window.__therapyCaptureKind === "string"
          ? window.__therapyCaptureKind
          : null,
        // Whether the recorder is open, whichever producer it is: the worklet's
        // 16 kHz context running, or the track processor reading a live clone.
        captureRunning: typeof captureGraph === "undefined" || captureGraph === null
          ? false
          : captureGraph.kind === "mstp"
            ? captureGraph.closing !== true && captureSource?.track?.readyState === "live"
            : captureContext?.state === "running" && captureContext?.sampleRate === 16000,
        queuedAudioTurns: typeof queuedAudioTurns !== "undefined"
          ? queuedAudioTurns.length
          : null,
        audioTurnOutbox: typeof audioTurnOutbox !== "undefined"
          ? audioTurnOutbox.size
          : null,
        outbox: typeof audioTurnOutbox !== "undefined"
          ? [...audioTurnOutbox.entries()].map(([turnId, entry]) => ({
              turnId,
              phases: entry.messages.map((message) => message.phase),
              pcmSamples: entry.messages
                .filter((message) => message.phase === "chunk")
                .reduce((total, message) => total + atob(message.pcm).length / 2, 0),
            }))
          : [],
        storageOperations: typeof audioTurnStorageOperations !== "undefined"
          ? audioTurnStorageOperations.size
          : null,
        turnState: typeof Turn !== "undefined" ? Turn.state : null,
        openSessionId: typeof openSessionId === "string" ? openSessionId : null,
      })`);
    } catch {
      return {
        captureActive: null,
        captureStreamMode: null,
        bufferedTurnMode: null,
        capturedSamples: null,
        capturedPeak: null,
        captureContextState: null,
        captureContextSampleRate: null,
        captureKind: null,
        captureRunning: null,
        queuedAudioTurns: null,
        audioTurnOutbox: null,
        outbox: [],
        storageOperations: null,
        turnState: null,
        openSessionId: null,
      };
    }
  };

  const summarizeMessages = (messages) => {
    const seen = new Set();
    const turns = new Map();
    for (const message of messages || []) {
      if (!message || message.type !== "audio_turn") continue;
      const key = `${message.turn_id}:${message.seq}:${message.phase}`;
      if (seen.has(key)) continue;
      seen.add(key);
      let turn = turns.get(message.turn_id);
      if (!turn) {
        turn = {
          turnId: message.turn_id,
          phases: [],
          pcmSamples: 0,
          pcmPeak: 0,
        };
        turns.set(message.turn_id, turn);
      }
      turn.phases.push(message.phase);
      if (message.phase !== "chunk" || typeof message.pcm !== "string") continue;
      const bytes = atob(message.pcm);
      turn.pcmSamples += bytes.length / 2;
      for (let i = 0; i + 1 < bytes.length; i += 2) {
        const raw = bytes.charCodeAt(i) | (bytes.charCodeAt(i + 1) << 8);
        const sample = raw >= 0x8000 ? raw - 0x10000 : raw;
        turn.pcmPeak = Math.max(turn.pcmPeak, Math.abs(sample));
      }
    }
    return [...turns.values()];
  };

  const summarizePartial = (record) => {
    let pcm = null;
    if (record?.pcm instanceof Int16Array) pcm = record.pcm;
    else if (record?.pcm instanceof ArrayBuffer) pcm = new Int16Array(record.pcm);
    else if (ArrayBuffer.isView(record?.pcm)) {
      pcm = new Int16Array(
        record.pcm.buffer,
        record.pcm.byteOffset,
        record.pcm.byteLength / Int16Array.BYTES_PER_ELEMENT
      );
    }
    let peak = 0;
    for (const sample of pcm || []) peak = Math.max(peak, Math.abs(sample));
    return {
      turnId: record?.turn_id,
      pcmSamples: pcm?.length || 0,
      pcmPeak: peak,
    };
  };

  const refreshV61Durability = async () => {
    /* Existence is established WITHOUT opening anything.
     *
     * Every open is a potential write. Naming a version creates the database at
     * that version with no object stores; omitting the version creates it at
     * version 1 with no object stores. Either way the app's own open can then
     * find a database it did not make, and a probe that reports "no drafts" may
     * be reporting a database it created itself one line earlier. So the
     * catalogue is read first, and if the app's database is not in it this probe
     * says so and touches nothing.
     */
    const catalogue = window.indexedDB?.databases
      ? await window.indexedDB.databases().catch(() => null)
      : null;
    const listed = catalogue
      ? catalogue.find((entry) => entry.name === "therapy-voice-outbox")
      : undefined;
    if (catalogue && !listed) {
      probe.durability = {
        available: true,
        catalogue,
        version: null,
        storeNames: [],
        turns: [],
        partials: [],
        error: "the app never created its audio-turn database",
      };
      return probe.durability;
    }
    const database = await new Promise((resolve) => {
      if (!window.indexedDB) return resolve(null);
      let request;
      try {
        // Version-less, so an existing database opens at whatever version it is
        // already on and is never upgraded by the act of being measured.
        request = window.indexedDB.open("therapy-voice-outbox");
      } catch {
        resolve(null);
        return;
      }
      request.onsuccess = () => resolve(request.result);
      request.onerror = () => resolve(null);
      request.onblocked = () => resolve(null);
    });
    if (!database) {
      probe.durability = {
        available: false,
        catalogue,
        turns: [],
        partials: [],
        error: "IndexedDB unavailable",
      };
      return probe.durability;
    }
    try {
      const present = [...database.objectStoreNames];
      const names = ["turns", "partials"].filter(
        (name) => database.objectStoreNames.contains(name)
      );
      // Reported so an empty read is never mistaken for an empty store. A probe
      // that says "no drafts" when it could not look anywhere is the shape of
      // false negative that hid the whole draft path once already.
      if (!names.length) {
        probe.durability = {
          available: true,
          version: database.version,
          storeNames: present,
          turns: [],
          partials: [],
          error: "no audio-turn object stores exist to read",
        };
        return probe.durability;
      }
      const transaction = database.transaction(names, "readonly");
      const values = {};
      await Promise.all(names.map((name) => new Promise((resolve) => {
        const request = transaction.objectStore(name).getAll();
        request.onsuccess = () => {
          values[name] = request.result;
          resolve();
        };
        request.onerror = () => resolve();
      })));
      const turns = (values.turns || []).map((record) => {
        const summary = summarizeMessages(record.messages);
        return summary[0] || {
          turnId: record?.turn_id,
          phases: [],
          pcmSamples: 0,
          pcmPeak: 0,
        };
      });
      const partials = (values.partials || []).map(summarizePartial);
      probe.durability = {
        available: true,
        version: database.version,
        storeNames: present,
        turns,
        partials,
        error: null,
      };
    } catch (error) {
      probe.durability = {
        available: true,
        version: database.version,
        storeNames: [...database.objectStoreNames],
        turns: [],
        partials: [],
        error: String(error),
      };
    } finally {
      database.close();
    }
    return probe.durability;
  };

  // capture-v62 keeps the partial as a recovery draft: a `records` entry of its
  // own database whose effect is an `unsent-partial` draft. Opened only once the
  // catalogue lists it, and version-less, for the same reasons as above.
  const readV62Partials = async () => {
    const catalogue = window.indexedDB?.databases
      ? await window.indexedDB.databases().catch(() => null)
      : null;
    if (!catalogue) return { partials: [], error: "IndexedDB catalogue unavailable" };
    if (!catalogue.some((entry) => entry.name === "therapy-voice-capture-v62")) {
      return { partials: [], error: "the app never created its capture database" };
    }
    const database = await new Promise((resolve) => {
      let request;
      try {
        request = window.indexedDB.open("therapy-voice-capture-v62");
      } catch {
        resolve(null);
        return;
      }
      request.onsuccess = () => resolve(request.result);
      request.onerror = () => resolve(null);
      request.onblocked = () => resolve(null);
    });
    if (!database) return { partials: [], error: "IndexedDB unavailable" };
    try {
      if (!database.objectStoreNames.contains("records")) {
        return { partials: [], error: "no records store exists to read" };
      }
      const records = await new Promise((resolve) => {
        const request = database.transaction(["records"], "readonly")
          .objectStore("records").getAll();
        request.onsuccess = () => resolve(request.result);
        request.onerror = () => resolve(null);
      });
      if (!records) return { partials: [], error: "the records store could not be read" };
      const partials = records
        .filter((record) => record?.effect?.type === "draft"
          && record.effect.disposition === "unsent-partial")
        .map((record) => summarizePartial({ pcm: record.effect.pcm, turn_id: record.id }));
      return { partials, error: null };
    } finally {
      database.close();
    }
  };

  window.__refreshHoldDurability = async () => {
    const v61 = await refreshV61Durability();
    const v62 = await readV62Partials();
    probe.durability = { ...v61, v62Partials: v62.partials, v62Error: v62.error };
    return probe.durability;
  };

  // capture-v62's held capture and pending uploads: ledger turns not yet published
  // or acknowledged, and published ones still in the outbox. Null on v61.
  const v62State = () => {
    const capture = window.__v62CaptureProbe;
    if (!capture || capture.workers === 0) return null;
    let outbox = [];
    try {
      outbox = (0, eval)(
        "typeof audioTurnOutbox !== 'undefined' ? [...audioTurnOutbox.keys()] : []"
      );
    } catch {}
    const dispatchPending = window.__holdDispatchPending?.() ?? [];
    return {
      held: capture.held(),
      dispatchPending,
      pendingUploads: [...new Set([...capture.ledgerPending(), ...outbox, ...dispatchPending])],
      capturedSamples: probe.v62Capture?.samples ?? 0,
      capturedPeak: probe.v62Capture?.peak ?? 0,
    };
  };

  window.__refreshHoldSessionTurns = async () => {
    const current = dynamic();
    if (!current.openSessionId) return probe.sessionTurns;
    try {
      const response = await fetch(
        `/api/sessions/${encodeURIComponent(current.openSessionId)}`,
        { cache: "no-store" }
      );
      if (!response.ok) throw new Error(`session returned ${response.status}`);
      const detail = await response.json();
      probe.sessionTurns = (detail.turns || []).map((turn) => ({
        role: turn.role,
        text: turn.text,
      }));
      probe.sessionReadError = null;
    } catch (error) {
      probe.sessionReadError = String(error);
    }
    return probe.sessionTurns;
  };

  const ui = () => {
    const pendingTexts = [...document.querySelectorAll(
      ".msg.user[data-voice-pending]"
    )].map((element) => element.textContent);
    const turnStatus = document.getElementById("turn-status")?.textContent || "";
    const retry = document.getElementById("turn-retry");
    const failedCopy = window.I18n
      && turnStatus === window.I18n.t("turnNotDelivered")
      && retry
      && !retry.hidden;
    const waitingVoice = window.I18n
      && pendingTexts.includes(window.I18n.t("voiceMessageWaiting"));
    /* The unsent recording, read as itself.
     *
     * This used to be `failedCopy || waitingVoice` — a turn reported not
     * delivered, or a pending bubble saying it was waiting. Both are states of a
     * turn the app TRIED TO SEND, so the only preservation they could ever see
     * was preservation by sending. A recording kept and deliberately not sent is
     * neither pending nor failed, and the old reading called it absent.
     */
    const unsent = [...document.querySelectorAll(
      ".msg.user[data-voice-unsent]"
    )].map((element) => ({
      text: element.textContent,
      stale: element.dataset.voiceUnsentStale === "true",
      // The only thing that can put this recording on a wire, so whether it is
      // offered is part of the state, not decoration.
      resendOffered: Boolean(element.querySelector("[data-voice-unsent-send]")),
      turnId: element.querySelector("[data-voice-unsent-send]")
        ?.dataset.voiceUnsentSend
        || element.querySelector("[data-voice-unsent-discard]")?.dataset.voiceUnsentDiscard
        || null,
      pending: element.hasAttribute("data-voice-pending"),
    }));
    return {
      pendingTexts,
      turnStatus,
      retryVisible: Boolean(retry && !retry.hidden),
      unsent,
      unsentVisible: unsent.length > 0,
      // Kept under its own name: "the app said this turn failed to deliver" is a
      // real state and an AC-6 concern, it is just not what unsent means.
      deliveryFailureVisible: Boolean(failedCopy || waitingVoice),
      assistantTexts: [...document.querySelectorAll(".msg.assistant")]
        .map((element) => element.textContent),
      assistantObserved: probe.assistantObservations,
    };
  };

  window.__holdProbeSnapshot = () => ({
    events: probe.events,
    violations: probe.violations,
    blurs: probe.blurs,
    blurCheckpoint: probe.blurCheckpoint,
    visibility: {
      state: document.visibilityState,
      hidden: document.hidden,
      mechanism: probe.visibilityMechanism,
      fallback: probe.visibilityFallback,
    },
    buttonPressed: document.getElementById("mic")?.getAttribute("aria-pressed"),
    buttonArmed: Boolean(document.getElementById("mic")?.classList.contains("armed")),
    inputTrack: {
      enabled: probe.inputTrack.enabled,
      muted: probe.inputTrack.muted,
      readyState: probe.inputTrack.readyState,
    },
    sentTurns: summarizeMessages(probe.sent),
    received: probe.received,
    wireMessagesSeen: probe.wireMessagesSeen,
    wireTypesSeen: probe.wireTypesSeen,
    durability: probe.durability,
    v62: v62State(),
    preservedRecord: probe.preservedRecord,
    reloadedRecord: probe.reloadedRecord,
    diagnostics: probe.diagnostics.slice(-24),
    diagnosticsWitness: probe.diagnosticsWitness,
    sessionTurns: probe.sessionTurns,
    sessionReadError: probe.sessionReadError,
    foregroundOutcome: probe.foregroundOutcome,
    audio: probe.audio,
    resources: {
      peers: state.peers.map((record, index) => ({
        ...record,
        readyState: peerObjects[index]?.connectionState || null,
      })),
      channels: state.channels.map((record, index) => ({
        ...record,
        readyState: channelObjects[index]?.readyState || null,
      })),
      tracks: state.tracks.map((record, index) => ({
        ...record,
        readyState: trackObjects[index]?.readyState || null,
      })),
      contexts: state.contexts.map((record, index) => ({
        ...record,
        readyState: contextObjects[index]?.state || null,
      })),
      workers: state.workers.map((record) => ({ ...record })),
      clones: state.clones.map((record, index) => ({
        ...record,
        readyState: cloneObjects[index]?.readyState || null,
      })),
    },
    ui: ui(),
    ...dynamic(),
  });

  window.__playHeldUtterance = async (url, backgroundAfterSeconds) => {
    const response = await fetch(url);
    if (!response.ok) throw new Error(`audio fixture returned ${response.status}`);
    const buffer = await inputContext.decodeAudioData(await response.arrayBuffer());
    await inputContext.resume();
    const source = inputContext.createBufferSource();
    const marker = inputContext.createConstantSource();
    source.buffer = buffer;
    source.connect(destination);
    marker.offset.value = 0;
    marker.connect(destination);
    const startAt = inputContext.currentTime + 0.05;
    const endAt = startAt + buffer.duration;
    probe.audio = {
      clipDuration: buffer.duration,
      sampleRate: buffer.sampleRate,
      startAt,
      endAt,
      backgroundPoint: false,
      finished: false,
    };
    source.addEventListener("ended", () => { probe.audio.finished = true; });
    marker.addEventListener("ended", async () => {
      // Freeze the real audio clock at the requested mid-speech point until
      // Playwright can synchronously resume it and issue the lifecycle event.
      await inputContext.suspend();
      probe.audio.backgroundPoint = true;
    });
    source.start(startAt);
    marker.start(startAt);
    marker.stop(startAt + backgroundAfterSeconds);
    return {
      clipDuration: buffer.duration,
      sampleRate: buffer.sampleRate,
      contextState: inputContext.state,
    };
  };
})();
"""


@dataclass(frozen=True)
class BackgroundedHoldObservation:
    """Snapshots spanning the complete background/foreground observation."""

    start: dict[str, object]
    capture: dict[str, object]
    after_blur: dict[str, object]
    hidden: dict[str, object]
    preservation: dict[str, object]
    released: dict[str, object]
    drained: dict[str, object]
    foreground: dict[str, object]
    after_reload: dict[str, object]
    lifecycle_failure: str | None
    preservation_failure: str | None
    release_failure: str | None
    drain_failure: str | None
    foreground_failure: str | None
    reload_failure: str | None


def _dispatch_event(
    locator: object, event_type: str, event_init: Mapping[str, object]
) -> None:
    """Dispatch a typed pointer event through Playwright's partial stub."""
    dispatch = getattr(locator, "dispatch_event", None)
    # Observation window: the synchronous shipped-pointer dispatch call.
    assert callable(dispatch), (
        "the microphone control could not dispatch a pointer event"
    )
    cast(Callable[[str, dict[str, object]], None], dispatch)(
        event_type, dict(event_init)
    )


@pytest.fixture(scope="module")
def held_silence_page(playwright: Playwright) -> Iterator[Page]:
    """Yield an isolated browser with controllable real PCM microphone input."""
    # Observation window: fixture discovery before the browser is launched.
    assert SPOKEN_SENTENCE_WAV.is_file(), (
        f"the spoken fixture is missing: {SPOKEN_SENTENCE_WAV}"
    )
    browser = playwright.chromium.launch(
        headless=True,
        args=[
            "--autoplay-policy=no-user-gesture-required",
            "--disable-dev-shm-usage",
            # Never the host's real speaker (test-harness.md trap 6b).
            "--disable-audio-output",
            # One network path, as a phone has (test-harness.md trap 6f).
            "--force-webrtc-ip-handling-policy=default_public_interface_only",
        ],
    )
    context = browser.new_context(
        permissions=["microphone"],
        service_workers="block",
    )
    page = context.new_page()
    # The capture probe first, so this file's worker registry wraps it and sees the
    # app's own worker URL rather than the probe's module shim.
    page.add_init_script(MIC_KEEP_ALIVE_JS + V62_CAPTURE_PROBE + _HOLD_PROBE)
    page.route(
        "**/test-audio/held-sentence.wav",
        lambda route: route.fulfill(
            path=str(SPOKEN_SENTENCE_WAV), content_type="audio/wav"
        ),
    )
    try:
        yield page
        # The teardown checks the existing shim without waiting on capture.
        with fail_after(
            BROWSER_COMMAND_TIMEOUT_S, "browser to verify the held microphone shim"
        ):
            assert_mic_keep_alive_is_exact(page)
    finally:
        context.close()
        browser.close()


def _wait_for_observable(
    page: Page,
    expression: str,
    *,
    timeout_ms: int,
    failure: str,
) -> None:
    """Wait once for product state, replacing a generic timeout with evidence."""
    try:
        page.wait_for_function(expression, timeout=timeout_ms)
    except PlaywrightTimeoutError:
        raise AssertionError(f"{failure}; observed {_snapshot(page)}") from None


def _observe(
    page: Page,
    expression: str,
    *,
    timeout_ms: int,
    failure: str,
) -> str | None:
    """Record a product failure without hiding later joint-case observations."""
    try:
        _wait_for_observable(
            page,
            expression,
            timeout_ms=timeout_ms,
            failure=failure,
        )
    except AssertionError as error:
        return str(error)
    return None


# A snapshot reads the probe as it stands, without waiting for a state change.
@fail_after(BROWSER_COMMAND_TIMEOUT_S, "browser to read the held-voice probe")
def _snapshot(page: Page) -> dict[str, object]:
    """Return bounded lifecycle state without copying PCM into pytest output."""
    assert_v62_capture_probe_clean(page)
    value = page.evaluate("() => window.__holdProbeSnapshot()")
    return cast("dict[str, object]", value)


def _start_new_conversation(page: Page, server: str) -> None:
    """Open a blank real conversation and wait for its data channel."""
    page.goto(f"{server}/")
    history = page.locator("#history")
    if history.is_visible():
        history.click()
    page.locator("#session-new").click()
    # page started attached to a prior run's session (autoconnect resume); the
    # probe's assistantObservations accumulator has already recorded that
    # session's assistant bubbles and is never reset by the app (resetTranscript
    # only clears the DOM). Rescope the observation window to THIS session so a
    # stale prior reply cannot be mis-counted as a reply to the held partial.
    # Reset only the in-page witness, without waiting on voice work.
    with fail_after(BROWSER_COMMAND_TIMEOUT_S, "browser to arm the held-voice witness"):
        page.evaluate("() => { window.__holdProbe.assistantObservations = []; }")
    expect(page.locator("#status")).to_have_text(
        "listening", timeout=CONNECT_CEILING_MS
    )
    expect(page.locator(".msg")).to_have_count(0, timeout=CONNECT_CEILING_MS)
    # The G-8 witness guarding the auto-commit assertions asks whether the data
    # channel delivered anything at all, and this scenario deliberately arranges
    # for nothing to be committed — so the only inbound frames are the ones the
    # server sends unprompted, measured as `session` then `metrics`. Nothing
    # waited for either of them, so the witness was a race the run could lose
    # without saying a word about the product: observed once in 20 runs, which
    # voided a gate rather than reddening a defect. Waited for here, where it is
    # a precondition of the scenario, so the assertion downstream keeps its full
    # strength and stops depending on arrival timing.
    _wait_for_observable(
        page,
        "() => window.__holdProbe && window.__holdProbe.wireMessagesSeen > 0",
        timeout_ms=CONNECT_CEILING_MS,
        failure="the data channel delivered no server frame at all",
    )


def _press_and_hold(page: Page) -> None:
    """Press the shipped halo until it emits its hold-start event."""
    mic = page.locator("#mic")
    mic.scroll_into_view_if_needed()
    box = mic.bounding_box()
    # Observation window: pointer placement immediately before the held gesture.
    assert box is not None, "the microphone button was not on screen to press"
    _dispatch_event(
        mic,
        "pointerdown",
        {
            "pointerId": 1,
            "isPrimary": True,
            "button": 0,
            "buttons": 1,
            "clientX": box["x"] + box["width"] / 2,
            "clientY": box["y"] + box["height"] / 2,
        },
    )
    _wait_for_observable(
        page,
        "() => window.__holdProbe && window.__holdProbe.gumCalls > 0",
        timeout_ms=5_000,
        failure="the shipped app never requested microphone audio",
    )
    _wait_for_observable(
        page,
        """() => (window.__holdProbe.events || []).some(
          (event) => event.name === "start" && event.mode === "hold"
        )""",
        timeout_ms=5_000,
        failure="holding the shipped microphone button did not start a held turn",
    )
    _wait_for_observable(
        page,
        """() => window.__v62CaptureProbe?.workers > 0
          ? window.__v62CaptureProbe.held().length === 1
          : (window.__holdProbe.sent || []).some(
            (message) => message.type === "audio_turn" && message.phase === "begin"
          )""",
        timeout_ms=5_000,
        failure="the held gesture never opened a captured audio turn",
    )


# Nothing in this module calls this, on purpose: it is the counterfactual the
# backgrounding scenario refuses — see the note above the `_hide_page` call
# below — kept executable so that refusal can be checked by hand. The name is
# public because a private helper nobody calls reads as dead code to a type
# checker, and this one is not dead: it is the alternative the test rules out.
def release_hold(page: Page) -> None:
    """Release the same primary pointer that began the shipped hold."""
    mic = page.locator("#mic")
    box = mic.bounding_box()
    # Observation window: pointer placement immediately before an explicit release.
    assert box is not None, "the microphone button vanished before release"
    _dispatch_event(
        mic,
        "pointerup",
        {
            "pointerId": 1,
            "isPrimary": True,
            "button": 0,
            "buttons": 0,
            "clientX": box["x"] + box["width"] / 2,
            "clientY": box["y"] + box["height"] / 2,
        },
    )


# Blur completion is the next animation frame, bounded by the audio-event window.
@fail_after(
    AUDIO_EVENT_CEILING_MS / 1_000,
    "browser to reach the pre-background blur checkpoint",
)
def _dispatch_pre_background_blur(page: Page) -> None:
    """Dispatch the focus loss that precedes many genuine background events."""
    page.evaluate(
        """() => new Promise((resolve) => {
          window.dispatchEvent(new Event("blur"));
          requestAnimationFrame(() => {
            window.__holdProbe.blurCheckpoint = true;
            resolve();
          });
        })"""
    )


def _hide_page(page: Page) -> tuple[CDPSession | None, str]:
    """Make the page hidden through CDP, with the permitted DOM fallback."""
    # CDP session attachment is a separate protocol command.
    with fail_after(BROWSER_COMMAND_TIMEOUT_S, "attach held-page CDP session"):
        session = page.context.new_cdp_session(page)
    commands = cast("CdpCommands", session)
    try:
        # Setting the override is separate from observing the renderer.
        with fail_after(BROWSER_COMMAND_TIMEOUT_S, "set held-page hidden visibility"):
            commands.send("Emulation.setPageVisibilityOverride", {"visibilityState": "hidden"})
        # Read the renderer snapshot under its own command budget.
        with fail_after(BROWSER_COMMAND_TIMEOUT_S, "verify held-page hidden visibility"):
            hidden = page.evaluate("() => document.hidden === true")
        if hidden:
            mechanism = "CDP Emulation.setPageVisibilityOverride"
            # Record the verified mechanism with a separate renderer acknowledgement.
            with fail_after(BROWSER_COMMAND_TIMEOUT_S, "record held-page visibility mechanism"):
                page.evaluate(
                    "(value) => { window.__holdProbe.visibilityMechanism = value; }",
                    mechanism,
                )
            return session, mechanism
        # Reverting the attempted override also needs one protocol reply.
        with fail_after(BROWSER_COMMAND_TIMEOUT_S, "revert held-page CDP override"):
            commands.send("Emulation.setPageVisibilityOverride", {"visibilityState": "visible"})
        fallback = "CDP command returned without making document.hidden true"
    except PlaywrightError as error:
        fallback = str(error)
    # Detach has its own acknowledgement even after a reverted override.
    with fail_after(BROWSER_COMMAND_TIMEOUT_S, "detach held-page CDP session"):
        session.detach()

    # CDP is preferable because Chromium then owns the lifecycle state. Builds
    # without that command use the allowed fallback: override the two getters
    # the shipped listeners read, then dispatch the real visibilitychange event.
    mechanism = "document visibility getters plus real visibilitychange"
    # The fallback needs one renderer acknowledgement.
    with fail_after(BROWSER_COMMAND_TIMEOUT_S, "dispatch held-page DOM visibility"):
        page.evaluate(
        """([value, reason]) => {
          window.__forcedVisibilityState = value;
          Object.defineProperty(document, "visibilityState", {
            configurable: true,
            get: () => window.__forcedVisibilityState,
          });
          Object.defineProperty(document, "hidden", {
            configurable: true,
            get: () => window.__forcedVisibilityState === "hidden",
          });
          window.__holdProbe.visibilityMechanism =
            "document visibility getters plus real visibilitychange";
          window.__holdProbe.visibilityFallback = reason;
          document.dispatchEvent(new Event("visibilitychange"));
        }""",
        ["hidden", fallback],
        )
    return None, mechanism


def _foreground_page(
    page: Page,
    session: CDPSession | None,
    mechanism: str,
) -> None:
    """Restore the corresponding visible state and lifecycle event."""
    show_page(page, session)
    if session is not None:
        return
    # Observation window: the fallback's synchronous visible event dispatch.
    assert mechanism == "document visibility getters plus real visibilitychange"


@pytest.fixture(scope="module")
def backgrounded_hold(
    held_silence_page: Page,
    real_voice_server: str,
) -> BackgroundedHoldObservation:
    """Exercise one held turn across hidden and visible lifecycle states."""
    page = held_silence_page
    _start_new_conversation(page, real_voice_server)
    with fail_after(BROWSER_COMMAND_TIMEOUT_S, "observe real upload reservations"):
        page.evaluate(
            """async () => {
              const {OrderedDispatch} = await import("/capture-v62/ordered-dispatch.js");
              const reserve = OrderedDispatch.prototype.reserve;
              const dispatchers = new Map();
              OrderedDispatch.prototype.reserve = function (route) {
                const reserved = reserve.call(this, route);
                if (reserved) dispatchers.set(route.id, this);
                return reserved;
              };
              window.__holdDispatchPending = () =>
                window.__v62CaptureProbe.started().filter(
                  (id) => dispatchers.get(id)?.ordinal(id) > 0
                );
            }"""
        )
    _press_and_hold(page)
    start = _snapshot(page)

    # Fetch, decode and graph startup belong to the enclosing fixture setup, before audio observation.
    audio = cast(
        "dict[str, object]",
        page.evaluate(
            "(seconds) => window.__playHeldUtterance("
            "'/test-audio/held-sentence.wav', seconds)",
            BACKGROUND_AFTER_SECONDS,
        ),
    )
    # Observation window: decode/resume completion before the source is scheduled.
    assert audio["contextState"] == "running", (
        f"the real PCM input graph did not start: {audio}"
    )
    # The measured 3.403 s clip speaks from sample zero through 2.603 s. Reaching
    # 2.0 s leaves genuine speech still entering the worklet when backgrounded.
    _wait_for_observable(
        page,
        """() => {
          const probe = window.__holdProbe;
          return Boolean(
            probe.audio
            && probe.audio.backgroundPoint === true
            && probe.inputContext.state === "suspended"
            && probe.audio.finished === false
          );
        }""",
        timeout_ms=AUDIO_EVENT_CEILING_MS,
        failure="the injected spoken clip never reached the mid-hold background point",
    )
    # AudioContext.resume must complete inside the existing audio-event window.
    with fail_after(
        AUDIO_EVENT_CEILING_MS / 1_000, "browser to resume the held PCM clip"
    ):
        resumed_audio = cast(
            "dict[str, object]",
            page.evaluate(
                """async () => {
                  const probe = window.__holdProbe;
                  await probe.inputContext.resume();
                  return {
                    contextState: probe.inputContext.state,
                    finished: probe.audio.finished,
                    beforeEnd: probe.inputContext.currentTime < probe.audio.endAt,
                  };
                }"""
            ),
        )
    # Observation window: audio-clock resume through the immediate capture snapshot.
    assert resumed_audio == {
        "contextState": "running",
        "finished": False,
        "beforeEnd": True,
    }, f"the spoken clip did not resume at the background point: {resumed_audio}"
    capture = _snapshot(page)

    _dispatch_pre_background_blur(page)
    after_blur = _snapshot(page)

    # Intentionally no release_hold(page): the hidden lifecycle event must end a
    # pointer that is still down, preserving what it has already recorded.
    session, mechanism = _hide_page(page)
    # Observation window: after the visibility override and before lifecycle checks.
    # The visibility override is complete; only a renderer snapshot remains.
    with fail_after(BROWSER_COMMAND_TIMEOUT_S, "browser to confirm hidden state"):
        assert page.evaluate("() => document.hidden === true"), (
            "the background setup was invalid because the shipped app could not observe "
            f"document.hidden=true via {mechanism}: {_snapshot(page)}"
        )
    hidden = _snapshot(page)

    lifecycle_failure = _observe(
        page,
        """() => window.__holdProbe.events.some(
          (event) => (
            event.name === "end"
            && event.lifecycle === true
            && event.cancelled === false
          )
        )""",
        timeout_ms=5_000,
        failure=(
            "backgrounding did not end the still-held recording as a non-cancelled "
            "lifecycle turn"
        ),
    )

    preservation_failure = _observe(
        page,
        """() => {
          const probe = window.__holdProbe;
          if (!probe.durabilityRefreshPending) {
            probe.durabilityRefreshPending = true;
            void window.__refreshHoldDurability().finally(() => {
              probe.durabilityRefreshPending = false;
            });
          }
          const snapshot = window.__holdProbeSnapshot();
          // Only durability can satisfy bullet 1. This wait used to accept
          // `(sent || durable) && (serverHasIt || durable)`, which greened on a
          // delivered fragment — and delivering a partial IS the auto-commit
          // AC-2 rejects by name, so the observable admitted the one outcome
          // this AC forbids. Narrowed deliberately, not loosened: every input
          // that passes now passed before, and the send path no longer does.
          const durable = [
            ...snapshot.durability.turns,
            ...snapshot.durability.partials,
            ...(snapshot.durability.v62Partials || []),
          ].find((turn) => turn.pcmSamples > 0 && turn.pcmPeak > 2);
          if (durable) probe.preservedRecord = durable;
          return Boolean(durable);
        }""",
        timeout_ms=RESOURCE_CEILING_MS,
        failure=(
            "backgrounding did not keep the partial recording as durable, audible PCM"
        ),
    )
    preservation = _snapshot(page)

    release_failure = _observe(
        page,
        """() => {
          const snapshot = window.__holdProbeSnapshot();
          const resources = snapshot.resources;
          return resources.peers.length > 0
            && resources.peers.every((item) => item.closeCalls === 1)
            && resources.channels.length > 0
            && resources.channels.every((item) => item.closeCalls === 1)
            && resources.tracks.length > 0
            && resources.tracks.every((item) => (
              item.stopCalls === 1 && item.readyState === "ended"
            ))
            && resources.contexts.every((item) => (
              item.closeCalls === 1 && item.readyState === "closed"
            ))
            && resources.workers.length > 0
            && resources.workers.every((item) => item.terminateCalls === 1)
            && resources.clones.length > 0
            && resources.clones.every((item) => (
              item.stopCalls === 1 && item.readyState === "ended"
            ))
            && snapshot.captureActive === false
            && snapshot.captureRunning === false
            && (snapshot.v62 === null || snapshot.v62.held.length === 0);
        }""",
        timeout_ms=RESOURCE_CEILING_MS,
        failure=(
            "backgrounding did not release the recorder, microphone track, and "
            "audio session exactly once"
        ),
    )
    released = _snapshot(page)

    drain_failure = _observe(
        page,
        """() => {
          const snapshot = window.__holdProbeSnapshot();
          return snapshot.queuedAudioTurns === 0
            && snapshot.audioTurnOutbox === 0
            && (snapshot.v62 === null || snapshot.v62.pendingUploads.length === 0);
        }""",
        timeout_ms=TURN_CEILING_MS,
        failure=(
            "backgrounding left an orphaned voice upload instead of draining the "
            "audio-turn outbox to zero"
        ),
    )
    drained = _snapshot(page)

    _foreground_page(page, session, mechanism)
    # Observation window: after the visible override and before foreground checks.
    # The visibility override is complete; only a renderer snapshot remains.
    with fail_after(BROWSER_COMMAND_TIMEOUT_S, "browser to confirm visible state"):
        assert page.evaluate("() => document.hidden === false"), (
            "the foreground setup was invalid because the shipped app still observed "
            f"document.hidden=true via {mechanism}: {_snapshot(page)}"
        )

    foreground_failure = _observe(
        page,
        """() => {
          const probe = window.__holdProbe;
          if (!probe.foregroundRefreshPending) {
            probe.foregroundRefreshPending = true;
            void Promise.all([
              window.__refreshHoldDurability(),
              window.__refreshHoldSessionTurns(),
            ]).finally(() => {
              probe.foregroundRefreshPending = false;
            });
          }
          const snapshot = window.__holdProbeSnapshot();
          const assistants = [
            ...snapshot.received.filter((message) => (
              message.type === "transcript" && message.role === "assistant"
            )),
            ...snapshot.sessionTurns.filter((turn) => turn.role === "assistant"),
            ...snapshot.ui.assistantTexts.map((text) => ({ role: "assistant", text })),
            ...snapshot.ui.assistantObserved.map(
              (text) => ({ role: "assistant", text })
            ),
          ];
          const audioReachedWire = snapshot.sentTurns.some(
            (turn) => turn.phases.includes("chunk")
          );
          // With no frame carrying audio, the real protocol cannot commit the
          // partial (an end without audio is refused as empty): a visible unsent
          // surface therefore closes the negative-reply window.
          const safelyUnsent = (
            snapshot.ui.unsentVisible && !audioReachedWire
          );
          const terminalRejection = snapshot.received.some((message) => (
            message.type === "audio_turn_ack"
            && message.status === "rejected"
          ));
          const outcome = assistants.length > 0
            ? "assistant"
            : safelyUnsent
              ? "unsent"
              : terminalRejection
                ? "rejected"
                : null;
          if (outcome) {
            window.__holdProbe.foregroundOutcome = {
              outcome,
              assistants,
              safelyUnsent,
              // Both halves of `safelyUnsent`, recorded rather than left to be
              // reconstructed from the frame phases. A compound may carry a
              // mutation proof only where the failing conjunct is identifiable
              // from the output alone (G-14), and "derivable by hand" is not
              // that.
              unsentVisible: snapshot.ui.unsentVisible,
              audioReachedWire,
              terminalRejection,
            };
          }
          return outcome !== null;
        }""",
        timeout_ms=TURN_CEILING_MS,
        failure=(
            "foregrounding reached neither a safely unsent partial nor a terminal "
            "real-pipeline outcome, so the no-assistant observation window stayed open"
        ),
    )
    foreground = _snapshot(page)

    # A draft that only outlives the hold is not durable, it is remembered. The
    # in-page map would satisfy every check above it on its own, so the record
    # has to be read back by a page that never held it: reloading discards the
    # map and leaves IndexedDB as the only place the audio can come from. This
    # runs last because it destroys the page state every observation above reads.
    page.reload()
    reload_failure = _observe(
        page,
        """() => {
          const probe = window.__holdProbe;
          if (!probe.durabilityRefreshPending) {
            probe.durabilityRefreshPending = true;
            void window.__refreshHoldDurability().finally(() => {
              probe.durabilityRefreshPending = false;
            });
          }
          const snapshot = window.__holdProbeSnapshot();
          const durable = [
            ...snapshot.durability.turns,
            ...snapshot.durability.partials,
            ...(snapshot.durability.v62Partials || []),
          ].find((turn) => turn.pcmSamples > 0 && turn.pcmPeak > 2);
          if (durable) probe.reloadedRecord = durable;
          return Boolean(durable);
        }""",
        timeout_ms=TURN_CEILING_MS,
        failure=(
            "the preserved partial did not survive a page reload, so it was kept "
            "in memory rather than durably"
        ),
    )
    after_reload = _snapshot(page)

    return BackgroundedHoldObservation(
        start=start,
        capture=capture,
        after_blur=after_blur,
        hidden=hidden,
        preservation=preservation,
        released=released,
        drained=drained,
        foreground=foreground,
        after_reload=after_reload,
        lifecycle_failure=lifecycle_failure,
        preservation_failure=preservation_failure,
        release_failure=release_failure,
        drain_failure=drain_failure,
        foreground_failure=foreground_failure,
        reload_failure=reload_failure,
    )


def test_the_hold_started_and_the_button_reported_pressed(
    backgrounded_hold: BackgroundedHoldObservation,
) -> None:
    snapshot = backgrounded_hold.start
    events = cast("list[dict[str, object]]", snapshot["events"])
    gate = GateMarker(
        "AC-2",
        "hold-started-and-button-reported-pressed",
        start="held-start dispatch",
        end="immediately before WAV playback",
        event_count=len(events),
    )
    gate.measured.update(
        button_pressed=snapshot["buttonPressed"],
        button_armed=snapshot["buttonArmed"],
    )
    # Observation window, all three: held-start dispatch through immediately
    # before WAV playback.
    #
    # Asserted one claim at a time. As one conjunction these could only report
    # that the hold "did not start pressed", which is three different failures
    # wearing one sentence — the gesture never dispatching, the button not
    # reporting itself pressed, and the button not looking held are separate
    # defects with separate owners, and a mutation proof needs to know which.
    hold_started = any(
        event.get("name") == "start" and event.get("mode") == "hold" for event in events
    )
    gate.record({"hold_started_dispatched": hold_started})
    assert hold_started, f"the shipped hold never dispatched a held start: {events}"
    button_pressed = snapshot["buttonPressed"] == "true"
    gate.record({"button_reported_pressed": button_pressed})
    assert button_pressed, (
        "the held microphone button did not report itself pressed: "
        f"aria-pressed={snapshot['buttonPressed']!r}"
    )
    button_armed = snapshot["buttonArmed"] is True
    gate.record({"button_armed": button_armed})
    assert button_armed, (
        f"the held microphone button was not armed: {snapshot['buttonArmed']!r}"
    )
    gate.emit()


def test_real_audio_was_being_captured_before_backgrounding(
    backgrounded_hold: BackgroundedHoldObservation,
) -> None:
    snapshot = backgrounded_hold.capture
    audio = cast("dict[str, object]", snapshot["audio"])
    gate = GateMarker(
        "AC-2",
        "real-audio-captured-before-backgrounding",
        start="the 2.0 s mid-clip point",
        end="the pre-background blur",
        capture_kind=snapshot["captureKind"],
        capture_stream_mode=snapshot["captureStreamMode"],
    )
    gate.measured.update(
        captured_samples=snapshot["capturedSamples"],
        captured_peak=snapshot["capturedPeak"],
    )
    # Observation window, all seven: the 2.0 s mid-clip point until the
    # pre-background blur.
    #
    # The FIXTURE's own validity comes first and says so, because a rig that
    # silently stopped playing or built a 48 kHz context would otherwise red this
    # test with a message accusing the app. Seven conjuncts in one boolean could
    # not tell those apart from the five app claims that follow.
    assert audio["finished"] is False, (
        f"the fixture clip had already finished before the hold was observed: {audio}"
    )
    is_mstp = snapshot["captureKind"] == "mstp"
    gate.record({"capture_kind_mstp": is_mstp})
    assert is_mstp, (
        "Chromium did not record through its shipped track-processor producer, so "
        f"this run proves nothing about the shipped path: {snapshot['captureKind']!r}"
    )
    v62 = cast("dict[str, object] | None", snapshot["v62"])
    is_turn_mode = (
        snapshot["captureStreamMode"] == "turn"
        if v62 is None
        else len(cast("list[str]", v62["held"])) == 1
    )
    gate.record({"capture_stream_mode_turn": is_turn_mode})
    assert is_turn_mode, f"no buffered held turn was open: {snapshot}"
    capture_active = (
        snapshot["captureActive"] is True
        if v62 is None
        else len(cast("list[str]", v62["held"])) == 1
    )
    gate.record({"capture_active": capture_active})
    assert capture_active, f"capture was not active mid-hold: {snapshot}"
    capture_running = snapshot["captureRunning"] is True
    gate.record({"capture_running": capture_running})
    assert capture_running, (
        f"the recorder was not running mid-hold: {snapshot['captureRunning']!r}"
    )
    samples = snapshot["capturedSamples"] if v62 is None else v62["capturedSamples"]
    peak = snapshot["capturedPeak"] if v62 is None else v62["capturedPeak"]
    captured_samples = int(cast("int", samples)) > 0
    gate.record({"captured_samples_positive": captured_samples})
    assert captured_samples, f"no samples reached capture mid-hold: {samples!r}"
    captured_peak = int(cast("int", peak)) > 2
    gate.record({"captured_peak_above_floor": captured_peak})
    assert captured_peak, (
        "what reached the worklet mid-hold was silent, so nothing audible was "
        f"being recorded: peak={peak!r}"
    )
    gate.emit()


def test_pre_background_blur_did_not_cancel_the_live_page_gesture(
    backgrounded_hold: BackgroundedHoldObservation,
) -> None:
    snapshot = backgrounded_hold.after_blur
    events = cast("list[dict[str, object]]", snapshot["events"])
    gate = GateMarker(
        "AC-2",
        "pre-background-blur-did-not-cancel-live-gesture",
        start="real blur dispatch",
        end="the next animation frame, before hidden",
        blurs=snapshot["blurs"],
    )
    gate.measured.update(
        button_pressed=snapshot["buttonPressed"],
        button_armed=snapshot["buttonArmed"],
        end_events=sum(1 for event in events if event.get("name") == "end"),
    )
    # Observation window, all five: real blur dispatch until the next animation
    # frame, before hidden.
    #
    # The blur actually happening is setup and is asserted as setup: if no blur
    # were delivered, every claim below would hold vacuously and the test would
    # green while proving nothing. The AC-2 claim itself is the third assertion —
    # a focus-only blur is not a page-context end and must not end the turn.
    assert snapshot["blurCheckpoint"] is True, (
        f"the rig never reached its blur checkpoint, so nothing was tested: {snapshot}"
    )
    assert snapshot["blurs"] == 1, (
        f"expected exactly one real blur to have been delivered: {snapshot['blurs']!r}"
    )
    no_end_on_blur = not any(event.get("name") == "end" for event in events)
    gate.record({"no_end_event_on_blur": no_end_on_blur})
    assert no_end_on_blur, (
        "a focus-only blur ended the held recording, which is the field defect: "
        f"{events}"
    )
    still_pressed = snapshot["buttonPressed"] == "true"
    gate.record({"button_still_pressed_after_blur": still_pressed})
    assert still_pressed, (
        "the microphone button stopped reporting itself pressed after a blur: "
        f"aria-pressed={snapshot['buttonPressed']!r}"
    )
    still_armed = snapshot["buttonArmed"] is True
    gate.record({"button_still_armed_after_blur": still_armed})
    assert still_armed, (
        "the microphone button disarmed itself after a blur: "
        f"{snapshot['buttonArmed']!r}"
    )
    gate.emit()


def test_hidden_ended_the_hold_as_lifecycle_not_cancel(
    backgrounded_hold: BackgroundedHoldObservation,
) -> None:
    snapshot = backgrounded_hold.hidden
    events = cast("list[dict[str, object]]", snapshot["events"])
    lifecycle_end = any(
        event.get("name") == "end"
        and event.get("lifecycle") is True
        and event.get("cancelled") is False
        for event in events
    )
    cancelled_end = any(
        event.get("name") == "end" and event.get("cancelled") is True
        for event in events
    )
    gate = GateMarker(
        "AC-2",
        "hidden-ended-hold-as-lifecycle-not-cancel",
        start="hidden visibilitychange",
        end="its shipped listeners",
        event_count=len(events),
    )
    gate.measured.update(
        lifecycle_end=lifecycle_end,
        cancelled_end=cancelled_end,
    )
    # Observation window, all three: hidden visibilitychange through its shipped
    # listeners.
    #
    # "The right event fired" and "the wrong event did not" are separate claims,
    # and the violation this AC names is exactly the case where one holds and the
    # other does not — a lifecycle end that also arrives as a cancel discards the
    # recording. Conjoined, the message could not say which happened.
    no_lifecycle_failure = backgrounded_hold.lifecycle_failure is None
    gate.record({"turn_end_observed": no_lifecycle_failure})
    assert no_lifecycle_failure, (
        backgrounded_hold.lifecycle_failure
        or f"no turn-end was observed at all after the page went hidden: {snapshot}"
    )
    gate.record({"ended_as_lifecycle": lifecycle_end})
    assert lifecycle_end, (
        f"backgrounding did not end the held turn as a page-lifecycle end: {events}"
    )
    gate.record({"not_ended_as_cancel": not cancelled_end})
    assert not cancelled_end, (
        f"backgrounding ended the held gesture as a cancel, which discards it: {events}"
    )
    gate.emit()


def test_backgrounding_preserved_the_partial_audio(
    backgrounded_hold: BackgroundedHoldObservation,
) -> None:
    # Observation window: hidden lifecycle end through the durable-write budget.
    preservation = backgrounded_hold.preservation
    gate = GateMarker(
        "AC-2",
        "backgrounding-preserved-partial-audio",
        start="hidden lifecycle end",
        end="the durable-write budget",
        diagnostics_witness=preservation["diagnosticsWitness"],
    )
    no_preservation_failure = backgrounded_hold.preservation_failure is None
    gate.record({"partial_preserved": no_preservation_failure})
    assert no_preservation_failure, (
        backgrounded_hold.preservation_failure
        or f"backgrounding discarded the partial recording: {backgrounded_hold.preservation}"
    )
    record = cast("dict[str, object] | None", preservation["preservedRecord"])
    # Fixture validity, not a product claim: the wait above cannot pass without
    # matching a record, so an absent one means the probe stopped reporting what
    # it measured and every assertion below would be reading nothing.
    assert record is not None, (
        f"the preservation wait passed without recording its match: {preservation}"
    )
    sent_turns = cast("list[dict[str, object]]", preservation["sentTurns"])
    carried_pcm = [turn for turn in sent_turns if cast("int", turn["pcmSamples"]) > 0]
    gate.measured.update(
        record_turn_id=record["turnId"],
        carried_pcm_count=len(carried_pcm),
    )
    # Bullet 1 asserted independently of bullet 3, which is the whole point of
    # re-writing it: the old green could be produced by the partial being
    # delivered, and delivery is the outcome bullet 3 forbids by name.
    no_pcm_on_wire = carried_pcm == []
    gate.record({"no_partial_pcm_on_wire": no_pcm_on_wire})
    assert no_pcm_on_wire, (
        "the partial's PCM reached the wire, so what passed for preservation was "
        f"delivery: {sent_turns}"
    )
    gesture_ids = {turn["turnId"] for turn in sent_turns}
    matches_gesture = record["turnId"] in gesture_ids
    gate.record({"durable_record_matches_gesture": matches_gesture})
    assert matches_gesture, (
        f"the durable record belongs to no gesture this run observed: {record} "
        f"against {sent_turns}"
    )
    # Storage degrades silently by design: every failed path warns and carries
    # on, so a run where IndexedDB misbehaved could still satisfy the assertions
    # above by luck and would say nothing about it. Named here so degradation is
    # a red with the app's own words in it rather than an invisible condition.
    # G-8 positive witness, placed before the absence it guards: this channel
    # answering "no storage warning" is worth nothing until it is shown to carry
    # a line at all. Reddens if the console wrapper is not installed or no longer
    # reaches `diagnostics`. Observation window: page load through the
    # preservation match, the same one the assertion below uses.
    diagnostics_witness = preservation["diagnosticsWitness"] is True
    gate.record({"diagnostics_channel_witnessed": diagnostics_witness})
    assert diagnostics_witness, (
        "the diagnostics channel never carried the probe's own marker, so the "
        "storage assertion below could not have failed for any input: "
        f"{preservation['diagnostics']}"
    )
    storage_warnings = [
        line
        for line in cast("list[str]", preservation["diagnostics"])
        if "voice-turn recovery unavailable" in line
    ]
    no_storage_warnings = storage_warnings == []
    gate.record({"no_storage_warnings": no_storage_warnings})
    assert no_storage_warnings, (
        "the app reported its audio-turn storage unavailable during the hold, so "
        f"durability held here only by luck: {storage_warnings}"
    )
    gate.emit()


def _released_resources(
    observation: BackgroundedHoldObservation, kind: str
) -> list[dict[str, object]]:
    """Return the recorded lifecycle of every resource of one kind."""
    resources = cast("dict[str, object]", observation.released["resources"])
    return cast("list[dict[str, object]]", resources[kind])


def test_backgrounding_released_the_recorder_and_audio_session(
    backgrounded_hold: BackgroundedHoldObservation,
) -> None:
    """Each resource class answers for itself.

    The wait that synchronises this is still the single conjunction, so a green
    means exactly what it meant before. What changed is what a red can say: the
    conjunction was upwards of a dozen claims behind one boolean, and it could
    only ever report that something had leaked. Asked one class at a time, the
    same evidence names which one.
    """
    # Observation window: hidden lifecycle end through the bounded ACK/teardown path.
    peers = _released_resources(backgrounded_hold, "peers")
    channels = _released_resources(backgrounded_hold, "channels")
    tracks = _released_resources(backgrounded_hold, "tracks")
    contexts = _released_resources(backgrounded_hold, "contexts")
    workers = _released_resources(backgrounded_hold, "workers")
    clones = _released_resources(backgrounded_hold, "clones")

    # A class with no members proves nothing about release, so absence is its own
    # failure rather than a vacuous pass — the same defect as a predicate tested
    # against a set selected by that predicate (G-8).
    gate = GateMarker(
        "AC-10",
        "backgrounding-released-recorder-and-audio-session",
        start="hidden lifecycle end",
        end="the bounded ACK/teardown path",
        peers=len(peers),
        channels=len(channels),
        tracks=len(tracks),
        contexts=len(contexts),
        workers=len(workers),
        clones=len(clones),
    )
    gate.record(
        {
            "peers_recorded": bool(peers),
            "channels_recorded": bool(channels),
            "tracks_recorded": bool(tracks),
            "workers_recorded": bool(workers),
            "clones_recorded": bool(clones),
        }
    )
    assert peers, f"no peer connection was ever recorded: {backgrounded_hold.released}"
    assert channels, f"no data channel was ever recorded: {backgrounded_hold.released}"
    assert tracks, (
        f"no microphone track was ever recorded: {backgrounded_hold.released}"
    )
    # The recorder here is a worker reading a clone of the microphone, not an
    # AudioContext: those are the classes that must have members.
    assert workers, f"no capture worker was ever recorded: {backgrounded_hold.released}"
    assert clones, f"no recorder clone was ever recorded: {backgrounded_hold.released}"

    peers_closed = [peer["closeCalls"] for peer in peers] == [1] * len(peers)
    gate.record({"peers_closed_once": peers_closed})
    assert peers_closed, (
        f"backgrounding did not close every peer connection exactly once: {peers}"
    )
    channels_closed = [channel["closeCalls"] for channel in channels] == [1] * len(
        channels
    )
    gate.record({"channels_closed_once": channels_closed})
    assert channels_closed, (
        f"backgrounding did not close every data channel exactly once: {channels}"
    )
    tracks_stopped = [track["stopCalls"] for track in tracks] == [1] * len(tracks)
    gate.record({"tracks_stopped_once": tracks_stopped})
    assert tracks_stopped, (
        f"backgrounding did not stop every microphone track exactly once: {tracks}"
    )
    tracks_ended = [track["readyState"] for track in tracks] == ["ended"] * len(tracks)
    gate.record({"tracks_ended": tracks_ended})
    assert tracks_ended, (
        f"backgrounding left a microphone track that had not ended: {tracks}"
    )
    contexts_closed = [context["closeCalls"] for context in contexts] == [1] * len(
        contexts
    )
    gate.record({"contexts_closed_once": contexts_closed})
    assert contexts_closed, (
        f"backgrounding did not close every audio context exactly once: {contexts}"
    )
    contexts_state_closed = [context["readyState"] for context in contexts] == [
        "closed"
    ] * len(contexts)
    gate.record({"contexts_state_closed": contexts_state_closed})
    assert contexts_state_closed, (
        f"backgrounding left an audio context that had not closed: {contexts}"
    )
    workers_terminated = [worker["terminateCalls"] for worker in workers] == [1] * len(
        workers
    )
    gate.record({"workers_terminated_once": workers_terminated})
    assert workers_terminated, (
        f"backgrounding did not terminate every capture worker exactly once: {workers}"
    )
    clones_stopped = [clone["stopCalls"] for clone in clones] == [1] * len(clones)
    gate.record({"clones_stopped_once": clones_stopped})
    assert clones_stopped, (
        f"backgrounding did not stop every recorder clone exactly once: {clones}"
    )
    clones_ended = [clone["readyState"] for clone in clones] == ["ended"] * len(clones)
    gate.record({"clones_ended": clones_ended})
    assert clones_ended, (
        f"backgrounding left a recorder clone that had not ended: {clones}"
    )

    capture_inactive = backgrounded_hold.released["captureActive"] is False
    gate.record({"capture_inactive": capture_inactive})
    assert capture_inactive, (
        "backgrounding left capture active: "
        f"{backgrounded_hold.released['captureActive']!r}"
    )
    released_v62 = cast("dict[str, object] | None", backgrounded_hold.released["v62"])
    assert released_v62 is None or released_v62["held"] == [], (
        f"backgrounding left a held capture open: {released_v62}"
    )
    # A recorder still running is the microphone still open whatever the other
    # counters say.
    capture_not_running = backgrounded_hold.released["captureRunning"] is False
    gate.record({"capture_not_running": capture_not_running})
    assert capture_not_running, (
        "backgrounding left the recorder running: "
        f"{backgrounded_hold.released['captureRunning']!r}"
    )

    # Kept last and deliberately: the wait above is the sync point for all of it,
    # so anything the per-class assertions do not cover still has to be answered
    # for rather than passing silently.
    no_release_failure = backgrounded_hold.release_failure is None
    gate.record({"release_wait_succeeded": no_release_failure})
    assert no_release_failure, (
        backgrounded_hold.release_failure
        or f"backgrounding leaked voice resources: {backgrounded_hold.released}"
    )
    gate.emit()


def test_backgrounding_left_no_orphaned_upload(
    backgrounded_hold: BackgroundedHoldObservation,
) -> None:
    # Observation window: hidden lifecycle end through the full real-turn drain budget.
    gate = GateMarker(
        "AC-10",
        "backgrounding-left-no-orphaned-upload",
        start="hidden lifecycle end",
        end="the full real-turn drain budget",
        drained=backgrounded_hold.drained,
    )
    v62 = cast("dict[str, object] | None", backgrounded_hold.capture["v62"])
    held_reservations = (
        sorted(
            set(cast("list[str]", v62["held"])).intersection(
                cast("list[str]", v62["dispatchPending"])
            )
        )
        if v62 is not None
        else []
    )
    drained_v62 = cast("dict[str, object] | None", backgrounded_hold.drained["v62"])
    gate.measured.update(
        held_reservation_ids=held_reservations,
        dispatch_pending_at_drain=(
            [] if drained_v62 is None else drained_v62["dispatchPending"]
        ),
    )
    gate.record({"held_upload_reservation_observed": bool(held_reservations)})
    assert held_reservations, (
        f"the live hold's upload reservation was never observed: {v62}"
    )
    no_orphaned_upload = backgrounded_hold.drain_failure is None
    gate.record({"no_orphaned_upload": no_orphaned_upload})
    assert no_orphaned_upload, (
        backgrounded_hold.drain_failure
        or f"backgrounding left an orphaned voice upload: {backgrounded_hold.drained}"
    )
    gate.emit()


def test_foreground_surfaced_the_partial_as_unsent(
    backgrounded_hold: BackgroundedHoldObservation,
) -> None:
    snapshot = backgrounded_hold.foreground
    ui = cast("dict[str, object]", snapshot["ui"])
    unsent = cast("list[dict[str, object]]", ui["unsent"])
    gate = GateMarker(
        "AC-10",
        "foreground-surfaced-partial-as-unsent",
        start="visible visibilitychange",
        end="unsent UI or terminal pipeline state",
        unsent_count=len(unsent),
    )
    gate.measured.update(unsent_visible=ui["unsentVisible"], unsent_count=len(unsent))
    # Observation window, all of these: visible visibilitychange through unsent UI
    # or terminal pipeline state.
    #
    # The window closing and the recording being on screen are separate claims.
    # Conjoined, a window that never closed printed the same sentence as a partial
    # that was never surfaced — which is what happened on the run before this one.
    no_foreground_failure = backgrounded_hold.foreground_failure is None
    gate.record({"foreground_window_closed": no_foreground_failure})
    assert no_foreground_failure, (
        backgrounded_hold.foreground_failure
        or f"foregrounding reached no terminal outcome: {snapshot}"
    )
    unsent_visible = ui["unsentVisible"] is True
    gate.record({"unsent_visible": unsent_visible})
    assert unsent_visible, (
        f"the preserved partial was not surfaced as unsent on foreground: {ui}"
    )
    # AC-10's third replacement assertion: the resend path, and the staleness
    # bound that governs it. A draft this recent must still offer to be sent —
    # preserved audio nothing can ever send again is not resendable, it is lost
    # with a note attached.
    one_unsent = len(unsent) == 1
    gate.record({"exactly_one_unsent": one_unsent})
    assert one_unsent, (
        f"expected exactly one unsent recording to be surfaced: {unsent}"
    )
    not_stale = unsent[0]["stale"] is False
    gate.record({"unsent_not_stale": not_stale})
    assert not_stale, (
        "a recording preserved seconds ago was already treated as stale, so the "
        f"staleness bound is not the one AC-10 asked for: {unsent[0]}"
    )
    resend_offered = unsent[0]["resendOffered"] is True
    gate.record({"resend_offered": resend_offered})
    assert resend_offered, (
        f"the surfaced recording offered the owner no way to send it: {unsent[0]}"
    )
    # Unsent is not "sending" and not "being thought about": a bubble that is also
    # pending claims a delivery that is not happening.
    not_pending = unsent[0]["pending"] is False
    gate.record({"unsent_not_pending": not_pending})
    assert not_pending, (
        f"the unsent recording was also marked pending delivery: {unsent[0]}"
    )
    gate.emit()


def test_backgrounded_partial_was_never_auto_committed_to_the_llm(
    backgrounded_hold: BackgroundedHoldObservation,
) -> None:
    snapshot = backgrounded_hold.foreground
    received = cast("list[dict[str, object]]", snapshot["received"])
    session_turns = cast("list[dict[str, object]]", snapshot["sessionTurns"])
    ui = cast("dict[str, object]", snapshot["ui"])
    outcome = cast("dict[str, object] | None", snapshot["foregroundOutcome"])
    outcome_assistants = (
        cast("list[dict[str, object]]", outcome["assistants"]) if outcome else []
    )
    assistants = {
        "wire": [
            message
            for message in received
            if message.get("type") == "transcript"
            and message.get("role") == "assistant"
        ],
        "session": [turn for turn in session_turns if turn.get("role") == "assistant"],
        "visible": [
            *cast("list[str]", ui["assistantTexts"]),
            *cast("list[str]", ui["assistantObserved"]),
        ],
        "window": outcome_assistants,
    }
    user_transcripts = [
        message
        for message in received
        if message.get("type") == "transcript" and message.get("role") == "user"
    ]
    gate = GateMarker(
        "AC-2",
        "backgrounded-partial-never-auto-committed",
        start="foreground",
        end="a safely unsent or terminal real-pipeline outcome",
        wire_messages_seen=snapshot["wireMessagesSeen"],
    )
    gate.measured.update(
        wire_assistants=len(assistants["wire"]),
        session_assistants=len(assistants["session"]),
        visible_assistants=len(assistants["visible"]),
        window_assistants=len(assistants["window"]),
        user_transcripts=len(user_transcripts),
    )
    # Observation window, all of these: foreground through a safely unsent or
    # terminal real-pipeline outcome.
    #
    # AC-10's fourth replacement assertion, and the four surfaces are asserted
    # SEPARATELY on purpose. A reply that reached the wire and a reply that only
    # appeared in the DOM are different defects with different owners, and
    # `not any(...)` across all four could name neither. The window is its own
    # assertion for the same reason: on the run before this one it was the only
    # false conjunct while every surface below was already clean, and the printed
    # message accused the app of auto-committing anyway.
    no_foreground_failure = backgrounded_hold.foreground_failure is None
    gate.record({"foreground_window_closed": no_foreground_failure})
    assert no_foreground_failure, (
        backgrounded_hold.foreground_failure
        or f"foregrounding reached no terminal outcome: {snapshot}"
    )
    # G-8 positive witness, and it comes FIRST because everything below it is an
    # absence over a collection this scenario can legitimately leave empty. A
    # capture that never listened and an app that correctly stayed silent print
    # the same green, so without this the four assertions below cannot tell
    # silence from blindness. Counted before any filter, which is what keeps it
    # independent of the absence being asserted. Reddens on a run where the data
    # channel delivered nothing. Observation window: the same one the assertions
    # it guards use — foreground through a terminal outcome.
    wire_witness = int(cast("int", snapshot["wireMessagesSeen"])) > 0
    gate.record({"wire_messages_witnessed": wire_witness})
    assert wire_witness, (
        "the data channel delivered nothing at all, so the silence asserted "
        f"below is the probe's and not the app's: {snapshot['wireTypesSeen']}"
    )
    gate.record({"no_assistant_on_wire": not assistants["wire"]})
    assert not assistants["wire"], (
        "an assistant reply to the unfinished recording arrived on the wire: "
        f"{assistants['wire']}"
    )
    gate.record({"no_assistant_in_session": not assistants["session"]})
    assert not assistants["session"], (
        "the server's own session history holds an assistant reply to the "
        f"unfinished recording: {assistants['session']}"
    )
    gate.record({"no_assistant_visible": not assistants["visible"]})
    assert not assistants["visible"], (
        "an assistant reply to the unfinished recording is on screen: "
        f"{assistants['visible']}"
    )
    gate.record({"no_assistant_in_window": not assistants["window"]})
    assert not assistants["window"], (
        "an assistant reply to the unfinished recording was observed while the "
        f"foreground window was open: {assistants['window']}"
    )
    # Never transcribed, not merely never answered: a transcript of the fragment
    # means the audio was committed even if no reply came back.
    gate.record({"no_user_transcript": not user_transcripts})
    assert not user_transcripts, (
        "the unfinished recording was transcribed, so it was committed to the "
        f"pipeline: {user_transcripts}"
    )
    gate.emit()


def test_the_preserved_partial_survived_a_page_reload(
    backgrounded_hold: BackgroundedHoldObservation,
) -> None:
    # Observation window: the reload through the outbox rehydration budget.
    gate = GateMarker(
        "AC-10",
        "preserved-partial-survived-page-reload",
        start="the reload",
        end="the outbox rehydration budget",
    )
    no_reload_failure = backgrounded_hold.reload_failure is None
    gate.record({"reload_rehydration_succeeded": no_reload_failure})
    assert no_reload_failure, (
        backgrounded_hold.reload_failure
        or "the preserved partial did not survive a reload: "
        f"{backgrounded_hold.after_reload}"
    )
    after_reload = backgrounded_hold.after_reload
    reloaded = cast("dict[str, object] | None", after_reload["reloadedRecord"])
    # Fixture validity, not a product claim: as above, the wait cannot pass
    # without a match, so an absent record means the probe went quiet.
    assert reloaded is not None, (
        f"the reload wait passed without recording its match: {after_reload}"
    )
    preserved = cast(
        "dict[str, object] | None",
        backgrounded_hold.preservation["preservedRecord"],
    )
    assert preserved is not None, (
        "the pre-reload record is missing, so survival cannot be compared: "
        f"{backgrounded_hold.preservation}"
    )
    gate.measured.update(
        reloaded_turn_id=reloaded["turnId"],
        preserved_turn_id=preserved["turnId"],
        reloaded_pcm_samples=reloaded["pcmSamples"],
        preserved_pcm_samples=preserved["pcmSamples"],
    )
    same_turn = reloaded["turnId"] == preserved["turnId"]
    gate.record({"reloaded_turn_matches_preserved": same_turn})
    assert same_turn, (
        "the record read back after the reload belongs to a different turn than "
        f"the one preserved: {reloaded} against {preserved}"
    )
    # Survival means the whole recording, not a surviving stub of it.
    no_audio_lost = cast("int", reloaded["pcmSamples"]) >= cast(
        "int", preserved["pcmSamples"]
    )
    gate.record({"reloaded_audio_intact": no_audio_lost})
    assert no_audio_lost, (
        f"the recording lost audio across the reload: {reloaded} against {preserved}"
    )
    unsent = cast(
        "list[dict[str, object]]",
        cast("dict[str, object]", after_reload["ui"])["unsent"],
    )
    # The record surviving is worth nothing to the owner if the page comes back
    # without it on screen, so the reloaded page has to offer it too.
    surfaced_after_reload = [entry["turnId"] for entry in unsent] == [
        reloaded["turnId"]
    ]
    gate.record({"surfaced_unsent_after_reload": surfaced_after_reload})
    assert surfaced_after_reload, (
        f"the reloaded page did not surface the surviving draft as unsent: {unsent}"
    )
    gate.emit()
