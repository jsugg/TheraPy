"""Two closely spaced real utterances both arrive once and in spoken order.

Two distinct manifest-backed WAVs feed a ``MediaStreamAudioDestinationNode``
whose stream is returned by an intercepted ``getUserMedia``. The shipped mic
gesture, 16 kHz capture worklet, PCM encoder, ordered WebRTC data channel, real
server, STT, model, and rendered UI remain in the path.

The probe observes the real worklet's ``MessagePort`` and traces each encoded
chunk back to buffers composed exclusively from objects emitted by that port.
It does not replace the worklet, encoder, transport, or either endpoint.
"""

from __future__ import annotations

import base64
import json
from collections.abc import Mapping
from pathlib import Path
from typing import cast

import pytest
from playwright.sync_api import Page, expect
from playwright.sync_api import TimeoutError as PlaywrightTimeoutError

from tests.suites.e2e.transcript_identity import (
    IDENTITY_FLOOR,
    IDENTITY_MARGIN,
    identity_scores,
    is_the_utterance,
    transcripts_identify,
)
from tests.suites.e2e.voice_helpers import (
    V62_CAPTURE_PROBE,
    assert_v62_capture_probe_clean,
)
from tests.utils.mic_keep_alive import MIC_KEEP_ALIVE_JS, assert_mic_keep_alive_is_exact

pytestmark = pytest.mark.e2e

_AUDIO_DIR = Path(__file__).resolve().parents[2] / "data" / "audio"
_UTTERANCES = ("como-estas.wav", "dia-largo.wav")
_INTER_UTTERANCE_GAP_MS = 350
_CONNECT_CEILING_MS = 60_000
_GESTURE_CEILING_MS = 20_000
_TURN_CEILING_MS = 120_000

_TWO_UTTERANCE_PROBE = r"""
(() => {
  const AudioContextClass = window.AudioContext || window.webkitAudioContext;
  if (!AudioContextClass) throw new Error("Web Audio is unavailable");

  const pinWorklet = window.__therapyCaptureBackend === "worklet";
  // The worklet uses the browser's default Web Audio rate.
  const workletRate = 16_000;
  if (pinWorklet) {
    window.AudioContext = new Proxy(AudioContextClass, {
      construct(target, [options]) {
        return new target({ sampleRate: workletRate, ...options });
      },
    });
  }
  const inputContext = new AudioContextClass(pinWorklet ? { sampleRate: workletRate } : {});
  const destination = inputContext.createMediaStreamDestination();
  window.__keepMicAlive(inputContext, destination);
  const NativeAudioWorkletNode = window.AudioWorkletNode;
  const NativeInt16Array = window.Int16Array;
  const NativeUint8Array = window.Uint8Array;
  const nativeInt16Set = NativeInt16Array.prototype.set;
  const nativeBtoa = window.btoa.bind(window);
  const workletObjects = new WeakSet();
  const derivedBuffers = new WeakMap();
  const pendingDerivedBinaries = new Map();
  let lastEncoding = null;

  const probe = {
    gumCalls: 0,
    gestures: [],
    sent: [],
    received: [],
    wireMessagesSeen: 0,
    wireTypesSeen: [],
    workletNodes: [],
    workletRuns: [],
    scenario: {
      started: false,
      finished: false,
      error: null,
      utterances: [],
      interUtteranceGapMs: null,
    },
    sessionDetail: null,
    sessionReadError: null,
    sessionRefreshPending: false,
  };
  window.__twoUtteranceProbe = probe;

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

  // Observe the app's ordinary concatenation without changing its result. A
  // target buffer is worklet-derived only when worklet-emitted objects cover it
  // exactly, with neither a gap nor a non-worklet source.
  // A copy of a buffer worklet objects cover exactly is worklet-derived too:
  // capture-v62's dispatcher keeps its own copy (`slice`) of each turn's PCM.
  const fullyDerived = (view) => view instanceof NativeInt16Array
    && fullWorkletCoverage(derivedBuffers.get(view.buffer));
  const nativeInt16Slice = NativeInt16Array.prototype.slice;
  NativeInt16Array.prototype.slice = function (...args) {
    const copy = nativeInt16Slice.apply(this, args);
    if (fullyDerived(this)) {
      derivedBuffers.set(copy.buffer, {
        allWorklet: true, ranges: [[0, copy.length]], totalSamples: copy.length,
      });
    }
    return copy;
  };
  NativeInt16Array.prototype.set = function (source, offset = 0) {
    const result = nativeInt16Set.call(this, source, offset);
    const fromWorklet = workletObjects.has(source) || fullyDerived(source);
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

  // pcmToBase64 constructs this view immediately before calling btoa. Recording
  // the exact binary string lets the data-channel hook prove that each encoded
  // chunk came from a fully worklet-derived buffer, not merely that it resembles
  // PCM which could have reached the encoder through a bypass.
  window.Uint8Array = new Proxy(NativeUint8Array, {
    construct(target, args) {
      const view = Reflect.construct(target, args, target);
      const source = args[0];
      const record = source instanceof ArrayBuffer
        ? derivedBuffers.get(source)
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
    lastEncoding = {
      encoded,
      bytes: binary.length,
      workletDerived: pending > 0,
    };
    return encoded;
  };

  // A native render can read through a relay from the injected clone to a generator.
  // The worker gets either a native readable from output 1 or a render port.
  const NativeStreamDestination = window.MediaStreamAudioDestinationNode;
  const channelPeers = new WeakMap();
  const sourceOrigins = new WeakMap();
  const renderNodes = new WeakMap();
  const destinationsByTrack = new WeakMap();
  const inputConnections = new WeakMap();
  const outputConnections = new WeakMap();
  const portNodes = new WeakMap();
  const turnPathChecks = new Set();
  const checkTurnPaths = () => {
    for (const check of turnPathChecks) check();
  };
  if (pinWorklet) {
    const NativeMessageChannel = window.MessageChannel;
    window.MessageChannel = class extends NativeMessageChannel {
      constructor() {
        super();
        channelPeers.set(this.port1, this.port2);
        channelPeers.set(this.port2, this.port1);
      }
    };
  }
  const createSource = AudioContextClass.prototype.createMediaStreamSource;
  AudioContextClass.prototype.createMediaStreamSource = function (stream) {
    const source = createSource.call(this, stream);
    sourceOrigins.set(
      source,
      stream.getAudioTracks().map((track) => cloneOrigins.get(track) || track),
    );
    return source;
  };

  const connectionsFor = (index, node) => {
    if (!index.has(node)) index.set(node, new Set());
    return index.get(node);
  };
  const connect = AudioNode.prototype.connect;
  AudioNode.prototype.connect = function (target, ...rest) {
    const result = connect.call(this, target, ...rest);
    const render = renderNodes.get(target);
    const isDestination = NativeStreamDestination && target instanceof NativeStreamDestination;
    if (!render && !isDestination) return result;
    if (render) render.inputConnected = true;
    if (isDestination) {
      for (const track of target.stream.getAudioTracks()) destinationsByTrack.set(track, target);
    }
    const [output = 0, input = 0] = rest;
    const outputs = connectionsFor(outputConnections, this);
    if (![...outputs].some(edge => edge.target === target && edge.output === output
      && edge.input === input)) {
      const edge = {source: this, target, output, input};
      outputs.add(edge);
      connectionsFor(inputConnections, target).add(edge);
      checkTurnPaths();
    }
    return result;
  };
  const disconnect = AudioNode.prototype.disconnect;
  AudioNode.prototype.disconnect = function (...args) {
    const result = disconnect.apply(this, args);
    const [targetOrOutput, targetOutput, input] = args;
    const byOutput = typeof targetOrOutput === "number";
    const target = byOutput ? undefined : targetOrOutput;
    const output = byOutput ? targetOrOutput : targetOutput;
    const outputs = outputConnections.get(this);
    let changed = false;
    for (const edge of outputs ?? []) {
      if ((target === undefined || edge.target === target)
        && (output === undefined || edge.output === output)
        && (input === undefined || edge.input === input)) {
        outputs.delete(edge);
        inputConnections.get(edge.target).delete(edge);
        changed = true;
      }
    }
    if (changed) checkTurnPaths();
    return result;
  };

  const isInjectedTrack = track =>
    destination.stream.getAudioTracks().includes(cloneOrigins.get(track) || track);
  const hasOnlyInjectedInputs = (node, relay) => {
    const inputs = inputConnections.get(node);
    return inputs?.size > 0 && [...inputs].every(({source}) => {
      const origins = sourceOrigins.get(source);
      return origins?.length > 0 && origins.every(track =>
        isInjectedTrack(track) || (track === relay?.generator && isInjectedTrack(relay.track))
      );
    });
  };
  const nativeRenderForTrack = (track, relay) => {
    const inputs = inputConnections.get(destinationsByTrack.get(track));
    if (inputs?.size !== 1) return null;
    const [{source, output}] = inputs;
    const render = renderNodes.get(source);
    return output === 1 && render?.nativeFrames && hasOnlyInjectedInputs(source, relay) ? render : null;
  };

  window.AudioWorkletNode = new Proxy(NativeAudioWorkletNode, {
    construct(target, args) {
      const node = Reflect.construct(target, args, target);
      const context = args[0];
      const nodeRecord = {
        processor: args[1],
        sampleRate: context?.sampleRate ?? null,
        runs: [],
      };
      probe.workletNodes.push(nodeRecord);
      if (args[1] === "capture-render") {
        nodeRecord.nativeFrames = args[2]?.processorOptions?.nativeFrames === true;
        nodeRecord.inputConnected = false;
        nodeRecord.injectedInput = false;
        nodeRecord.attachedToMstp = false;
        nodeRecord.attachedToWorker = false;
        renderNodes.set(node, nodeRecord);
      }
      let activeRun = null;

      const postMessage = node.port.postMessage.bind(node.port);
      node.port.postMessage = (message, ...rest) => {
        if (pinWorklet && message?.port instanceof MessagePort) {
          portNodes.set(message.port, node);
        }
        if (message === "start") {
          activeRun = {
            node: probe.workletNodes.length - 1,
            startedAt: performance.now(),
            stopSentAt: null,
            doneAt: null,
            chunks: [],
          };
          nodeRecord.runs.push(activeRun);
          probe.workletRuns.push(activeRun);
        } else if (message === "stop" && activeRun) {
          activeRun.stopSentAt = performance.now();
        }
        return postMessage(message, ...rest);
      };

      node.port.addEventListener("message", (event) => {
        if (event.data instanceof NativeInt16Array) {
          workletObjects.add(event.data);
          if (activeRun) activeRun.chunks.push(event.data);
        } else if (event.data?.done && activeRun) {
          activeRun.doneAt = performance.now();
          activeRun = null;
        }
      });
      return node;
    },
  });

  // capture-v62: which track each processor reads, so an `attach` can be traced
  // back to the injected stream through the app's clone of it.
  const cloneOrigins = new WeakMap();
  const readableTracks = new WeakMap();
  const writableGenerators = new WeakMap();
  if (window.MediaStreamTrackGenerator) {
    window.MediaStreamTrackGenerator = new Proxy(window.MediaStreamTrackGenerator, {
      construct(target, args) {
        const generator = Reflect.construct(target, args, target);
        writableGenerators.set(generator.writable, generator);
        return generator;
      },
    });
  }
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
        return processor;
      },
    });
  }

  // The worker receives a transferred readable and opens its reader in that realm.
  function observeV62InputOpens(scope) {
    scope.addEventListener("message", ({data}) => {
      if (data?.type !== "attach" || data.ac3InputId === undefined) return;
      const {source, port, readable, relayReadable, relayWritable, ac3InputId} = data;
      delete data.ac3InputId;
      const opened = transport => scope.postMessage({
        type: "ac3-input-opened", source, ac3InputId, transport,
      });
      const observeOpen = (stream, method, transport) => {
        const open = stream[method];
        stream[method] = function (...args) {
          const endpoint = open.apply(this, args);
          opened(transport);
          return endpoint;
        };
      };
      if (relayReadable) observeOpen(relayReadable, "getReader", "relay-reader");
      if (relayWritable) observeOpen(relayWritable, "getWriter", "relay-writer");
      if (port instanceof MessagePort) {
        const onmessage = Object.getOwnPropertyDescriptor(MessagePort.prototype, "onmessage");
        Object.defineProperty(port, "onmessage", {
          configurable: true,
          get() { return onmessage.get.call(this); },
          set(handler) {
            onmessage.set.call(this, handler);
            if (handler) opened("port");
          },
        });
      } else if (readable) {
        observeOpen(readable, "getReader", "readable");
      }
    });
  }

  // The track-processor producer: a capture node whose PCM is 16 kHz by
  // construction (`mic-capture-pcm.js`), recorded exactly like the worklet's.
  window.Worker = new Proxy(window.Worker, {
    construct(target, args) {
      if (String(args[0] ?? "").includes("/capture-v62/mic-capture-worker.js")) {
        const real = new URL(String(args[0]), location.href).href;
        const observer = URL.createObjectURL(new Blob(
          [`(${observeV62InputOpens})(self);`], {type: "text/javascript"},
        ));
        const entry = URL.createObjectURL(new Blob(
          [`import ${JSON.stringify(observer)};\nimport ${JSON.stringify(real)};`],
          {type: "text/javascript"},
        ));
        const revoke = () => {
          URL.revokeObjectURL(entry);
          URL.revokeObjectURL(observer);
        };
        try {
          const worker = Reflect.construct(target, [entry, ...args.slice(1)], target);
          worker.addEventListener("message", revoke, {once: true});
          worker.addEventListener("error", revoke, {once: true});
          return observeV62Worker(worker, revoke);
        } catch (error) {
          revoke();
          throw error;
        }
      }
      const worker = Reflect.construct(target, args, target);
      if (!String(args[0] ?? "").includes("mic-capture-worker.js")) return worker;
      const nodeRecord = { processor: "mic-capture", sampleRate: 16000, runs: [] };
      probe.workletNodes.push(nodeRecord);
      const runsByProducerRun = new Map();
      const postMessage = worker.postMessage.bind(worker);
      worker.postMessage = (message, ...rest) => {
        if (message?.cmd === "start") {
          const run = {
            node: probe.workletNodes.length - 1,
            startedAt: performance.now(),
            stopSentAt: null,
            doneAt: null,
            chunks: [],
          };
          nodeRecord.runs.push(run);
          probe.workletRuns.push(run);
          runsByProducerRun.set(message.run, run);
        } else if (message?.cmd === "stop") {
          const run = runsByProducerRun.get(message.run);
          if (run) run.stopSentAt = performance.now();
        }
        return postMessage(message, ...rest);
      };
      worker.addEventListener("message", (event) => {
        const run = runsByProducerRun.get(event.data?.run) || null;
        if (event.data?.pcm instanceof NativeInt16Array) {
          workletObjects.add(event.data.pcm);
          if (run && run.doneAt === null) run.chunks.push(event.data.pcm);
        } else if (event.data?.done && run) {
          run.doneAt = performance.now();
        }
      });
      return worker;
    },
  });

  // capture-v62's worker reads the source itself and posts each sealed turn as a
  // publication: `effect-start`, its PCM in `pcm` packets, `effect-end`. Those
  // packets are this producer's capture output, as the worklet's PCM events were.
  function observeV62Worker(worker, revoke) {
    const nodeRecord = { processor: "capture-v62", sampleRate: null, runs: [], injectedSources: new Set() };
    probe.workletNodes.push(nodeRecord);
    const node = probe.workletNodes.length - 1;
    const attachments = new Map();
    const turns = new Map();
    let currentAttachment = null;
    let nextInputId = 0;
    const ownsInput = attachment => {
      if (!attachment?.injectedAtAttach || attachments.get(attachment.source) !== attachment) return false;
      const {track, portNode, relay} = attachment;
      return Boolean(nativeRenderForTrack(track, relay) || hasOnlyInjectedInputs(portNode) || isInjectedTrack(track));
    };
    // A restored graph cannot undo an ownership loss during an armed turn.
    const checkTurns = () => {
      for (const turn of turns.values()) {
        if (turn.injected && turn.attachment) turn.injected = ownsInput(turn.attachment);
      }
    };
    const terminate = worker.terminate.bind(worker);
    worker.terminate = (...args) => {
      turnPathChecks.delete(checkTurns);
      revoke();
      return terminate(...args);
    };
    const post = worker.postMessage.bind(worker);
    worker.postMessage = (message, ...rest) => {
      if (message?.type === "attach") {
        const source = message.source;
        const hasPort = Boolean(message.port), hasReadable = Boolean(message.readable);
        const transport = hasPort === hasReadable ? null : (hasPort ? "port" : "readable");
        const track = transport === "readable" ? readableTracks.get(message.readable) : undefined;
        const relay = (message.relayReadable || message.relayWritable) ? {
          track: readableTracks.get(message.relayReadable),
          generator: writableGenerators.get(message.relayWritable),
        } : null;
        const nativeRender = nativeRenderForTrack(track, relay);
        const portNode = pinWorklet && transport === "port" && message.port instanceof MessagePort
          ? portNodes.get(channelPeers.get(message.port)) : null;
        const portRender = hasOnlyInjectedInputs(portNode) ? renderNodes.get(portNode) : null;
        const injectedAtAttach = Boolean(nativeRender || portRender || isInjectedTrack(track));
        const ac3InputId = ++nextInputId;
        currentAttachment = hasReadable || hasPort ? {
          source, ac3InputId, transport, track, portNode, nativeRender, portRender, relay,
          injectedAtAttach, opened: false, openedEndpoints: new Set(),
        } : null;
        attachments.set(source, currentAttachment);
        for (const turn of turns.values()) {
          turn.attachment ??= currentAttachment;
        }
        checkTurns();
        return post({...message, ac3InputId}, ...rest);
      } else if (message?.type === "detach") {
        attachments.delete(message.source);
        if (currentAttachment?.source === message.source) currentAttachment = null;
        checkTurns();
      } else if ((message?.type === "arm" || message?.type === "late-input") && !turns.has(message.id)) {
        turns.set(message.id, {attachment: currentAttachment, injected: true});
        turnPathChecks.add(checkTurns);
        checkTurns();
      }
      return post(message, ...rest);
    };
    const transfers = new Map();
    worker.addEventListener("message", ({ data }) => {
      if (data?.type === "ac3-input-opened") {
        const attachment = attachments.get(data.source);
        if (!attachment || attachment.ac3InputId !== data.ac3InputId) return;
        attachment.openedEndpoints.add(data.transport);
        if (!attachment.openedEndpoints.has(attachment.transport)) return;
        if (attachment.relay && !(attachment.openedEndpoints.has("relay-reader")
          && attachment.openedEndpoints.has("relay-writer"))) return;
        attachment.opened = true;
        if (attachment.injectedAtAttach) nodeRecord.injectedSources.add(data.source);
        if (attachment.nativeRender) {
          attachment.nativeRender.injectedInput = true;
          attachment.nativeRender.attachedToMstp = true;
        }
        if (attachment.portRender) {
          attachment.portRender.injectedInput = true;
          attachment.portRender.attachedToWorker = true;
        }
        return;
      }
      const effect = data?.effect;
      if (data?.type === "effect-start" && effect?.type === "publication") {
        const turn = turns.get(effect.id);
        const injectedAtPublication = Boolean(turn?.injected && turn.attachment?.opened
          && turn.attachment.source === effect.source && ownsInput(turn.attachment));
        const run = {
          node, startedAt: performance.now(), stopSentAt: null, doneAt: null, chunks: [],
          rate: effect.rate ?? null, source: effect.source, injectedAtPublication,
        };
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
        transfers.get(data.id).doneAt = performance.now();
        transfers.delete(data.id);
      }
      if (["sealed", "draft", "discarded", "overlap", "not-recorded", "refused"].includes(effect?.type)) {
        for (const id of effect.ids ?? [effect.id]) turns.delete(id);
        if (!turns.size) turnPathChecks.delete(checkTurns);
      }
    });
    return worker;
  }

  navigator.mediaDevices.getUserMedia = async () => {
    probe.gumCalls += 1;
    return destination.stream;
  };

  document.addEventListener("therapy:voice-start", (event) => {
    probe.gestures.push({
      type: "start",
      mode: event.detail?.mode,
      at: performance.now(),
    });
  });
  document.addEventListener("therapy:voice-end", (event) => {
    probe.gestures.push({
      type: "end",
      cancelled: Boolean(event.detail?.cancelled),
      at: performance.now(),
    });
  });
  // capture-v62 dispatches neither: its gestures as its capture worker receives
  // them, handed to the same records and waits as the v61 events.
  const v62Waiters = new Set();
  (window.__v62CaptureListeners ||= []).push((record) => {
    if (record.kind !== "start" && record.kind !== "end") return;
    const start = record.kind === "start";
    probe.gestures.push(start
      ? { type: "start", mode: record.mode, at: record.at }
      : { type: "end", cancelled: record.cancelled, at: record.at });
    const event = {
      name: start ? "therapy:voice-start" : "therapy:voice-end",
      detail: start ? { mode: record.mode } : { cancelled: record.cancelled },
    };
    for (const waiter of [...v62Waiters]) waiter(event);
  });

  const createDataChannel = RTCPeerConnection.prototype.createDataChannel;
  RTCPeerConnection.prototype.createDataChannel = function (...args) {
    const channel = createDataChannel.apply(this, args);
    const send = channel.send.bind(channel);
    channel.send = (data) => {
      try {
        const message = JSON.parse(data);
        if (message?.type === "audio_turn") {
          const workletEncoded = message.phase === "chunk"
            && lastEncoding?.encoded === message.pcm
            && lastEncoding?.bytes === atob(message.pcm).length
            && lastEncoding?.workletDerived === true;
          probe.sent.push({
            ...message,
            at: performance.now(),
            workletEncoded: message.phase === "chunk"
              ? Boolean(workletEncoded)
              : null,
          });
        }
      } catch {}
      lastEncoding = null;
      return send(data);
    };
    channel.addEventListener("message", (event) => {
      probe.wireMessagesSeen += 1;
      try {
        const message = JSON.parse(event.data);
        if (message && typeof message.type === "string"
          && !probe.wireTypesSeen.includes(message.type)) {
          probe.wireTypesSeen.push(message.type);
        }
        probe.received.push({ message, at: performance.now() });
      } catch {}
    });
    return channel;
  };

  const nextVoiceEvent = (name, predicate) => new Promise((resolve) => {
    const listener = (event) => {
      if (!predicate(event)) return;
      document.removeEventListener(name, listener);
      v62Waiters.delete(v62Listener);
      resolve(event);
    };
    const v62Listener = (event) => { if (event.name === name) listener(event); };
    document.addEventListener(name, listener);
    v62Waiters.add(v62Listener);
  });

  const pointer = (mic, pointerId, type, buttons) => {
    const box = mic.getBoundingClientRect();
    mic.dispatchEvent(new PointerEvent(type, {
      bubbles: true,
      cancelable: true,
      pointerId,
      pointerType: "mouse",
      isPrimary: true,
      button: 0,
      buttons,
      clientX: box.left + box.width / 2,
      clientY: box.top + box.height / 2,
    }));
  };

  const decode = async (encoded) => {
    const bytes = NativeUint8Array.from(
      atob(encoded),
      (value) => value.charCodeAt(0),
    );
    return inputContext.decodeAudioData(bytes.buffer);
  };

  const playOne = async (mic, buffer, pointerId) => {
    const held = nextVoiceEvent(
      "therapy:voice-start",
      (event) => event.detail?.mode === "hold",
    );
    const pressAt = performance.now();
    pointer(mic, pointerId, "pointerdown", 1);
    await held;

    const source = inputContext.createBufferSource();
    source.buffer = buffer;
    source.connect(destination);
    const ended = new Promise((resolve) => {
      source.addEventListener("ended", resolve, { once: true });
    });
    const audioStartedAt = inputContext.currentTime + 0.05;
    source.start(audioStartedAt);
    await ended;

    const released = nextVoiceEvent(
      "therapy:voice-end",
      (event) => event.detail?.cancelled !== true,
    );
    const releaseAt = performance.now();
    const releaseAudioTime = inputContext.currentTime;
    pointer(mic, pointerId, "pointerup", 0);
    await released;
    return {
      pressAt,
      audioStartedAt,
      releaseAt,
      releaseAudioTime,
      duration: buffer.duration,
    };
  };

  window.__startTwoUtterances = (encoded, gapMs) => {
    if (probe.scenario.started) throw new Error("the scenario already started");
    probe.scenario.started = true;
    void (async () => {
      try {
        await inputContext.resume();
        const buffers = await Promise.all(encoded.map(decode));
        const mic = document.getElementById("mic");
        if (!mic) throw new Error("the shipped microphone button is missing");

        const first = await playOne(mic, buffers[0], 41);
        probe.scenario.utterances.push(first);

        // Deliberate pause: this audio-clock interval is the sub-two-second
        // scenario itself, not synchronisation with product progress.
        const marker = inputContext.createConstantSource();
        const silentGain = inputContext.createGain();
        silentGain.gain.value = 0;
        marker.connect(silentGain).connect(destination);
        const gapEnded = new Promise((resolve) => {
          marker.addEventListener("ended", resolve, { once: true });
        });
        marker.start();
        marker.stop(first.releaseAudioTime + gapMs / 1000);
        await gapEnded;

        const second = await playOne(mic, buffers[1], 42);
        probe.scenario.utterances.push(second);
        probe.scenario.interUtteranceGapMs = second.pressAt - first.releaseAt;
        probe.scenario.finished = true;
      } catch (error) {
        probe.scenario.error = `${error?.name || "Error"}: ${error?.message || error}`;
      }
    })();
  };

  const uniqueAudioMessages = () => {
    const unique = new Map();
    for (const message of probe.sent) {
      const key = `${message.turn_id}:${message.seq}:${message.phase}`;
      if (!unique.has(key)) unique.set(key, message);
    }
    return [...unique.values()];
  };

  const sentTurns = () => {
    const turns = new Map();
    for (const message of uniqueAudioMessages()) {
      let turn = turns.get(message.turn_id);
      if (!turn) {
        turn = {
          turnId: message.turn_id,
          phases: [],
          chunkCount: 0,
          pcmSamples: 0,
          workletEncodedChunks: 0,
        };
        turns.set(message.turn_id, turn);
      }
      turn.phases.push(message.phase);
      if (message.phase !== "chunk") continue;
      turn.chunkCount += 1;
      turn.pcmSamples += atob(message.pcm).length / 2;
      if (message.workletEncoded) turn.workletEncodedChunks += 1;
    }
    return [...turns.values()];
  };

  const workletRuns = () => probe.workletRuns.map((run) => {
    let samples = 0;
    let peak = 0;
    for (const chunk of run.chunks) {
      samples += chunk.length;
      for (const sample of chunk) peak = Math.max(peak, Math.abs(sample));
    }
    return {
      node: run.node,
      pcmMessages: run.chunks.length,
      samples,
      peak,
      stopSent: run.stopSentAt !== null,
      done: run.doneAt !== null,
      rate: run.rate ?? null,
      source: run.source ?? null,
      injectedAtPublication: run.injectedAtPublication ?? null,
    };
  });

  const received = () => probe.received.filter(({ message }) => [
    "session",
    "audio_turn_received",
    "audio_turn_ack",
    "transcript",
    "presence",
    // An error frame is the server saying out loud that this went wrong, and a
    // failure report that omits it makes the app look silent when it was not.
    "error",
  ].includes(message?.type)).map(({ message, at }) => ({
    type: message?.type,
    role: message?.role,
    text: message?.text,
    state: message?.state,
    status: message?.status,
    reason: message?.reason,
    turn_id: message?.turn_id,
    session_id: message?.session_id,
    resumed: message?.resumed,
    turns: message?.type === "session" ? message.turns : undefined,
    // Whatever the error frame carried, bounded: the shape is the sender's to
    // choose, so it is taken whole rather than guessed at field by field.
    detail: message?.type === "error"
      ? JSON.stringify(message).slice(0, 600)
      : undefined,
    at,
  }));

  const openSessionId = () => {
    try {
      return (0, eval)(
        "typeof openSessionId === 'string' ? openSessionId : null"
      );
    } catch {
      return null;
    }
  };

  window.__twoUtteranceSnapshot = () => ({
    gumCalls: probe.gumCalls,
    gestures: probe.gestures,
    scenario: probe.scenario,
    workletNodes: probe.workletNodes.map((node) => ({
      processor: node.processor,
      sampleRate: node.sampleRate,
      injectedAttached: node.injectedSources ? node.injectedSources.size > 0 : null,
      injectedSources: [...(node.injectedSources ?? [])],
      nativeFrames: node.nativeFrames ?? null,
      inputConnected: node.inputConnected ?? null,
      injectedInput: node.injectedInput ?? null,
      attachedToMstp: node.attachedToMstp ?? null,
      attachedToWorker: node.attachedToWorker ?? null,
    })),
    workletRuns: workletRuns(),
    sentTurns: sentTurns(),
    received: received(),
    wireMessagesSeen: probe.wireMessagesSeen,
    wireTypesSeen: probe.wireTypesSeen,
    openSessionId: openSessionId(),
    sessionDetail: probe.sessionDetail,
    sessionReadError: probe.sessionReadError,
  });

  window.__compareWorkletToWire = () => {
    const turns = new Map();
    for (const message of uniqueAudioMessages()) {
      if (!turns.has(message.turn_id)) turns.set(message.turn_id, []);
      if (message.phase === "chunk") turns.get(message.turn_id).push(message);
    }
    return [...turns.entries()].map(([turnId, chunks], index) => {
      const wire = [];
      for (const message of chunks.sort((left, right) => left.seq - right.seq)) {
        const bytes = atob(message.pcm);
        for (let offset = 0; offset + 1 < bytes.length; offset += 2) {
          const raw = bytes.charCodeAt(offset)
            | (bytes.charCodeAt(offset + 1) << 8);
          wire.push(raw >= 0x8000 ? raw - 0x10000 : raw);
        }
      }
      const run = probe.workletRuns[index];
      const worklet = run ? run.chunks.flatMap((chunk) => [...chunk]) : [];
      let mismatchAt = null;
      const compared = Math.min(wire.length, worklet.length);
      for (let offset = 0; offset < compared; offset += 1) {
        if (wire[offset] === worklet[offset]) continue;
        mismatchAt = offset;
        break;
      }
      if (mismatchAt === null && wire.length !== worklet.length) {
        mismatchAt = compared;
      }
      return {
        turnId,
        run: index,
        wireSamples: wire.length,
        workletSamples: worklet.length,
        mismatchAt,
        wireSample: mismatchAt === null ? null : wire[mismatchAt] ?? null,
        workletSample: mismatchAt === null ? null : worklet[mismatchAt] ?? null,
      };
    });
  };

  window.__refreshTwoUtteranceSession = async (sessionId) => {
    probe.sessionRefreshPending = true;
    try {
      const response = await fetch(
        `/api/sessions/${encodeURIComponent(sessionId)}`,
        { cache: "no-store" },
      );
      if (!response.ok) throw new Error(`session returned ${response.status}`);
      probe.sessionDetail = await response.json();
      probe.sessionReadError = null;
    } catch (error) {
      probe.sessionReadError = `${error?.name || "Error"}: ${error?.message || error}`;
    } finally {
      probe.sessionRefreshPending = false;
    }
  };
})();
"""


def _fixture(name: str) -> str:
    """Return one checked-in spoken fixture as browser-decodable base64."""
    path = _AUDIO_DIR / name
    # Observation window: fixture discovery before any browser audio is scheduled.
    assert path.is_file(), f"the spoken fixture is missing: {path}"
    return base64.b64encode(path.read_bytes()).decode("ascii")


def _spoken_words(name: str) -> str:
    """Return the declarative sentence used to synthesize a fixture."""
    manifest_path = _AUDIO_DIR / "spoken.json"
    raw = cast("object", json.loads(manifest_path.read_text(encoding="utf-8")))
    # Observation window: manifest load through lookup of this fixture's source words.
    assert isinstance(raw, dict), (
        f"the spoken-fixture manifest is not an object: {raw!r}"
    )
    untyped_manifest = cast("dict[object, object]", raw)
    assert all(isinstance(key, str) for key in untyped_manifest), (
        f"the spoken-fixture manifest has a non-string key: {raw!r}"
    )
    manifest = cast("dict[str, object]", raw)
    raw_entry = manifest.get(name)
    assert isinstance(raw_entry, dict), (
        f"{name} has no declarative sentence in {manifest_path}: {raw_entry!r}"
    )
    untyped_entry = cast("dict[object, object]", raw_entry)
    assert all(isinstance(key, str) for key in untyped_entry), (
        f"{name} has a non-string manifest field: {raw_entry!r}"
    )
    entry = cast("dict[str, object]", raw_entry)
    text = entry.get("text")
    assert isinstance(text, str), (
        f"{name} has no spoken text in {manifest_path}: {entry!r}"
    )
    assert text.strip(), (
        f"{name} has empty spoken text in {manifest_path}: {entry!r}"
    )
    return text


def _snapshot(page: Page) -> dict[str, object]:
    """Return bounded probe evidence without copying PCM into pytest output."""
    assert_v62_capture_probe_clean(page)
    return cast(
        "dict[str, object]",
        page.evaluate("() => window.__twoUtteranceSnapshot()"),
    )


def _wait_for(
    page: Page,
    predicate: str,
    argument: object,
    failure: str,
    *,
    timeout_ms: int = _TURN_CEILING_MS,
) -> None:
    """Wait for product evidence, replacing a generic timeout with its state."""
    try:
        page.wait_for_function(predicate, arg=argument, timeout=timeout_ms)
    except PlaywrightTimeoutError:
        raise AssertionError(f"{failure}: {_snapshot(page)}") from None


def _messages(snapshot: Mapping[str, object]) -> list[dict[str, object]]:
    """Return the bounded messages observed on the real data channel."""
    return cast("list[dict[str, object]]", snapshot["received"])


@pytest.mark.browser_process_isolated
def test_two_utterances_sent_less_than_two_seconds_apart_both_arrive_in_order(
    webrtc_page: Page,
    real_voice_server: str,
) -> None:
    """Two rapid completed turns become exactly two ordered user messages."""
    _exercise_two_utterances(webrtc_page, real_voice_server, pin_worklet=False)


@pytest.mark.browser_process_isolated
def test_two_utterances_sent_less_than_two_seconds_apart_both_arrive_in_order_on_the_worklet(
    webrtc_page: Page,
    real_voice_server: str,
) -> None:
    """The same carrier with the AudioWorklet producer pinned, as AC-1's worklet node.

    The producer WebKit, Firefox and a browser the capture gate does not admit run.
    """
    _exercise_two_utterances(webrtc_page, real_voice_server, pin_worklet=True)


def _assert_publishing_sources(nodes: list[dict[str, object]], runs: list[dict[str, object]]) -> None:
    for run in runs:
        index = run.get("node")
        assert isinstance(index, int), run
        assert 0 <= index < len(nodes), (run, nodes)
        node = nodes[index]
        if node.get("processor") == "capture-v62":
            assert node.get("injectedAttached") is True, (run, node)
            assert run.get("source") in cast("list[object]", node.get("injectedSources")), (run, node)
            assert run.get("injectedAtPublication") is True, (run, node)


def _assert_track_processor_capture_path(
    page: Page, capture: Mapping[str, object], nodes: list[dict[str, object]]
) -> None:
    assert page.evaluate("() => window.__therapyCaptureKind") == "mstp"
    assert nodes, f"the injected microphone stream created no worklet node: {capture}"
    capture_nodes = [
        node for node in nodes if node.get("processor") != "capture-clock-quantum"
    ]
    assert capture_nodes, f"the injected stream created no capture node: {nodes}"
    # A source-free native standby has no readable until it is activated.
    assert all(
        (node.get("processor") == "mic-capture" and node.get("sampleRate") == 16_000)
        or (
            node.get("processor") == "capture-render"
            and node.get("sampleRate") == 16_000
            and node.get("nativeFrames") is True
            and (
                node.get("inputConnected") is False or node.get("attachedToMstp") is True
            )
        )
        or node.get("processor") == "capture-v62"
        for node in capture_nodes
    ), f"the injected stream did not enter the real 16 kHz native capture path: {nodes}"
    v62_nodes = [
        node for node in capture_nodes if node.get("processor") == "capture-v62"
    ]
    renders = [node for node in capture_nodes if node.get("processor") == "capture-render"]
    assert not renders or (
        v62_nodes and any(node.get("attachedToMstp") is True for node in renders)
    ), f"no v62 native render fed the capture worker through a track processor: {nodes}"
    assert not v62_nodes or any(
        node.get("injectedAttached") is True for node in v62_nodes
    ), f"no v62 capture worker was handed a readable from the injected track: {nodes}"
    _assert_publishing_sources(nodes, cast("list[dict[str, object]]", capture["workletRuns"]))


def _assert_worklet_capture_path(
    page: Page, nodes: list[dict[str, object]], runs: list[dict[str, object]]
) -> None:
    """The injected stream reached v62's capture worker through its render worklet."""
    kind = page.evaluate("() => window.__therapyCaptureKind")
    assert kind == "worklet", f"the pinned worklet producer did not record: {kind!r}"
    capture_nodes = [
        node for node in nodes if node.get("processor") != "capture-clock-quantum"
    ]
    assert capture_nodes, f"the injected stream created no capture node: {nodes}"
    assert all(
        (node.get("processor") == "capture-render" and node.get("sampleRate") == 16_000)
        or node.get("processor") == "capture-v62"
        for node in capture_nodes
    ), f"a node outside v62's 16 kHz render capture path was built: {nodes}"
    renders = [
        node for node in capture_nodes if node.get("processor") == "capture-render"
    ]
    assert any(node.get("injectedInput") is True for node in renders), (
        f"the injected track was never connected into the capture-render worklet: {nodes}"
    )
    assert any(node.get("attachedToWorker") is True for node in renders), (
        f"the injected stream's capture-render port never reached a capture worker: {nodes}"
    )
    workers = [node for node in capture_nodes if node.get("processor") == "capture-v62"]
    assert workers, nodes
    assert any(node.get("injectedAttached") is True for node in workers), (
        f"a v62 capture worker lacked the injected stream's render port: {nodes}"
    )
    _assert_publishing_sources(nodes, runs)


def _exercise_two_utterances(
    page: Page, real_voice_server: str, *, pin_worklet: bool
) -> None:
    expected = tuple(_spoken_words(name) for name in _UTTERANCES)
    encoded = [_fixture(name) for name in _UTTERANCES]
    backend = "window.__therapyCaptureBackend = 'worklet';\n" if pin_worklet else ""
    page.add_init_script(
        backend + MIC_KEEP_ALIVE_JS + _TWO_UTTERANCE_PROBE + V62_CAPTURE_PROBE
    )
    page.goto(f"{real_voice_server}/")
    history = page.locator("#history")
    if history.is_visible():
        history.click()
    page.locator("#session-new").click()

    # Observation window: fresh-conversation request through the real peer becoming ready.
    expect(page.locator("#status")).to_have_text(
        "listening", timeout=_CONNECT_CEILING_MS
    )
    assert_mic_keep_alive_is_exact(page)
    _wait_for(
        page,
        """() => {
          const snapshot = window.__twoUtteranceSnapshot();
          return typeof snapshot.openSessionId === "string"
            && snapshot.received.some(
              (message) => message.type === "session"
                && message.session_id === snapshot.openSessionId
            )
            && snapshot.workletNodes.length > 0;
        }""",
        None,
        "the new conversation never exposed its session or real capture worklet",
        timeout_ms=_CONNECT_CEILING_MS,
    )
    initial = _snapshot(page)
    open_session_id = initial["openSessionId"]
    assert isinstance(open_session_id, str), (
        "the shipped conversation had no current identity after becoming ready: "
        f"{initial}"
    )
    assert open_session_id, (
        "the shipped conversation had an empty identity after becoming ready: "
        f"{initial}"
    )
    session_messages = [
        message
        for message in _messages(initial)
        if message.get("type") == "session"
        and message.get("session_id") == open_session_id
    ]
    assert session_messages, (
        f"the data channel carried no session for the current conversation: {initial}"
    )
    session_message = session_messages[-1]
    session_id = session_message.get("session_id")
    assert isinstance(session_id, str), (
        f"the conversation I opened had no string identity: {session_message}"
    )
    assert session_id, (
        f"the conversation I opened had an empty identity: {session_message}"
    )
    assert session_message.get("resumed") is False, (
        "the supposedly new conversation resumed a different conversation: "
        f"{session_message}"
    )
    # The positive session frame above guards this empty-history assertion on
    # the same wire channel; a dead receiver cannot satisfy it vacuously.
    assert session_message.get("turns") == [], (
        "the conversation was not empty before I spoke the two utterances: "
        f"{session_message}"
    )

    page.evaluate(
        "([clips, gapMs]) => window.__startTwoUtterances(clips, gapMs)",
        [encoded, _INTER_UTTERANCE_GAP_MS],
    )
    # Observation window: first pointerdown through the second shipped pointerup.
    _wait_for(
        page,
        """() => {
          const scenario = window.__twoUtteranceSnapshot().scenario;
          return scenario.finished || scenario.error;
        }""",
        None,
        "the two closely spaced utterances never completed their real mic gestures",
        timeout_ms=_GESTURE_CEILING_MS,
    )
    scenario_snapshot = _snapshot(page)
    scenario = cast("dict[str, object]", scenario_snapshot["scenario"])
    assert scenario["error"] is None, (
        f"the microphone driver failed before both utterances were released: {scenario}"
    )
    utterance_timings = cast("list[dict[str, object]]", scenario["utterances"])
    assert len(utterance_timings) >= 2, (
        f"the microphone driver did not complete both utterances: {utterance_timings}"
    )
    assert len(utterance_timings) == 2, (
        "the microphone driver did not complete exactly two utterances: "
        f"{utterance_timings}"
    )
    observed_gap_ms = float(cast("int | float", scenario["interUtteranceGapMs"]))
    assert observed_gap_ms >= _INTER_UTTERANCE_GAP_MS * 0.75, (
        "the deliberate gap did not occur, so this was not the required two-utterance "
        f"scenario: gap={observed_gap_ms:.1f}ms, observed={scenario}"
    )
    assert observed_gap_ms < 2_000, (
        "the second utterance did not start less than two seconds after the first "
        f"release: gap={observed_gap_ms:.1f}ms, observed={scenario}"
    )

    # Observation window: first press through both releases reaching the ordered wire.
    _wait_for(
        page,
        """() => {
          const snapshot = window.__twoUtteranceSnapshot();
          return snapshot.sentTurns.filter(
            (turn) => turn.phases.includes("end")
          ).length >= 2 && snapshot.workletRuns.filter((run) => run.done).length >= 2;
        }""",
        None,
        "both completed utterances never left the real 16 kHz capture path",
    )
    capture = _snapshot(page)
    nodes = cast("list[dict[str, object]]", capture["workletNodes"])
    runs = cast("list[dict[str, object]]", capture["workletRuns"])
    sent_turns = cast("list[dict[str, object]]", capture["sentTurns"])
    if pin_worklet:
        _assert_worklet_capture_path(page, nodes, runs)
    else:
        _assert_track_processor_capture_path(page, capture, nodes)
    v62_nodes = [node for node in nodes if node.get("processor") == "capture-v62"]
    assert len(runs) >= 2, (
        f"fewer than two worklet runs observed the two utterances: {runs}"
    )
    assert len(runs) == 2, (
        f"two utterances unexpectedly opened {len(runs)} worklet runs: {runs}"
    )
    assert all(cast("int", run["pcmMessages"]) > 0 for run in runs), (
        f"a completed utterance produced no real worklet PCM event: {runs}"
    )
    assert all(cast("int", run["peak"]) > 2 for run in runs), (
        f"a completed utterance was silent at the real worklet: {runs}"
    )
    assert all(run["done"] is True for run in runs), (
        f"a completed utterance never received the real worklet's done event: {runs}"
    )
    assert not v62_nodes or all(run["rate"] == 16_000 for run in runs), (
        f"a v62 utterance's run was not a 16 kHz publication of its worker: {runs}"
    )
    assert len(sent_turns) >= 2, (
        f"fewer than two correlated turns reached the real data channel: {sent_turns}"
    )
    assert len(sent_turns) == 2, (
        f"two utterances opened {len(sent_turns)} wire turns: {sent_turns}"
    )
    # Load-bearing worklet assertion: every encoder input is traced through
    # Int16Array objects delivered by the real worklet port. A raw-stream bypass
    # cannot mark its encoder buffer as fully worklet-derived, so this reds even
    # if that bypass happens to put a plausible number of PCM samples on the wire.
    assert all(
        cast("int", turn["chunkCount"]) > 0
        and turn["workletEncodedChunks"] == turn["chunkCount"]
        for turn in sent_turns
    ), (
        "an injected utterance reached the encoder without traversing the real "
        f"16 kHz worklet: {sent_turns}"
    )
    comparison = cast(
        "list[dict[str, object]]",
        page.evaluate("() => window.__compareWorkletToWire()"),
    )
    assert len(comparison) == 2, (
        f"the worklet-to-wire comparison did not cover both utterances: {comparison}"
    )
    assert all(cast("int", item["wireSamples"]) > 0 for item in comparison), (
        f"the wire comparison observed no PCM for an utterance: {comparison}"
    )
    assert all(cast("int", item["workletSamples"]) > 0 for item in comparison), (
        f"the worklet comparison observed no PCM for an utterance: {comparison}"
    )
    assert all(item["mismatchAt"] is None for item in comparison), (
        "the PCM emitted by the real worklet differed from the PCM sent for an "
        f"utterance: {comparison}"
    )
    assert all(item["wireSamples"] == item["workletSamples"] for item in comparison), (
        "the PCM emitted by the real worklet was not the PCM sent for both "
        f"utterances: {comparison}"
    )

    turn_ids = [str(turn["turnId"]) for turn in sent_turns]
    # Observation window: the second release through both terminal dispositions
    # and the arrival of both user transcripts.
    _wait_for(
        page,
        """(turnIds) => {
          const received = window.__twoUtteranceSnapshot().received;
          const users = received.filter(
            (message) => message.type === "transcript" && message.role === "user"
          );
          const dispositions = received.filter(
            (message) => message.type === "audio_turn_ack"
              && ["accepted", "rejected"].includes(message.status)
          );
          const terminal = new Set(
            dispositions.map((message) => message.turn_id)
          );
          const rejected = dispositions.some(
            (message) => message.status === "rejected"
          );
          return turnIds.every((turnId) => terminal.has(turnId))
            && (rejected || users.length >= 2);
        }""",
        turn_ids,
        "both utterances never became terminal user messages",
    )
    terminal = _snapshot(page)
    terminal_messages = _messages(terminal)
    dispositions = [
        message
        for message in terminal_messages
        if message.get("type") == "audio_turn_ack"
        and message.get("status") in {"accepted", "rejected"}
    ]
    assert len(dispositions) >= 2, (
        "the data channel never reported a terminal result for both completed "
        f"utterances: {dispositions}; observed={terminal_messages}"
    )
    terminal_ids = {str(message.get("turn_id")) for message in dispositions}
    assert terminal_ids.issuperset(turn_ids), (
        "the observation window closed without a terminal result for both "
        f"utterances: expected={turn_ids}, observed={dispositions}"
    )

    wire_users = [
        message
        for message in terminal_messages
        if message.get("type") == "transcript" and message.get("role") == "user"
    ]
    wire_texts = [str(message.get("text", "")).strip() for message in wire_users]
    # A terminal ack is emitted after persistence and releases the client's resend
    # copy, so both acks close the product work that could create a late duplicate.
    # Observation window: both terminal acks through shipped UI and durable reads.
    visible_messages = page.locator(".msg.user:not([data-voice-unheard])")
    visible_users = cast(
        "list[str]",
        visible_messages.evaluate_all(
            "nodes => nodes.map(node => node.dataset.transcript || node.textContent || '')"
        ),
    )
    page.evaluate(
        "(sessionId) => { void window.__refreshTwoUtteranceSession(sessionId); }",
        session_id,
    )
    _wait_for(
        page,
        """() => {
          const probe = window.__twoUtteranceProbe;
          return !probe.sessionRefreshPending
            && (probe.sessionDetail !== null || probe.sessionReadError !== null);
        }""",
        None,
        "the terminal conversation could not be read from durable storage",
    )
    durable = _snapshot(page)
    raw_detail = durable["sessionDetail"]
    assert isinstance(raw_detail, dict), (
        "the conversation detail was not an object after both messages arrived: "
        f"detail={raw_detail!r}, error={durable['sessionReadError']!r}"
    )
    detail = cast("dict[str, object]", raw_detail)
    raw_session = detail.get("session")
    assert isinstance(raw_session, dict), (
        f"the conversation detail had no session object: {detail!r}"
    )
    session = cast("dict[str, object]", raw_session)
    raw_turns = detail.get("turns")
    assert isinstance(raw_turns, list), (
        f"the conversation detail had no ordered turn list: {detail!r}"
    )
    server_users: list[dict[str, object]] = []
    for raw_turn in cast("list[object]", raw_turns):
        assert isinstance(raw_turn, dict), (
            f"the conversation contained a non-object turn: {raw_turn!r}"
        )
        untyped_turn = cast("dict[object, object]", raw_turn)
        assert all(isinstance(key, str) for key in untyped_turn), (
            f"the conversation contained a turn with a non-string field: {raw_turn!r}"
        )
        turn = cast("dict[str, object]", raw_turn)
        if turn.get("role") == "user":
            server_users.append(turn)
    server_texts = [str(turn.get("text", "")).strip() for turn in server_users]
    visible_texts = [text.strip() for text in visible_users]
    wire_passed = transcripts_identify(wire_texts, expected)
    visible_passed = transcripts_identify(visible_texts, expected)
    durable_passed = (
        durable["openSessionId"] == session_id
        and session.get("id") == session_id
        and transcripts_identify(server_texts, expected)
    )
    print(
        "GATE_ASSERTION "
        + json.dumps(
            {
                "ac": "AC-3",
                "evaluated": True,
                "expected_count": len(expected),
                "expected_texts": expected,
                "passed": wire_passed and visible_passed and durable_passed,
                "sent_turn_ids": turn_ids,
                "terminal_dispositions": dispositions,
                "identity_floor": IDENTITY_FLOOR,
                "identity_margin": IDENTITY_MARGIN,
                "wire": {
                    "count": len(wire_texts),
                    "passed": wire_passed,
                    "recall": identity_scores(wire_texts, expected),
                    "texts": wire_texts,
                },
                "visible": {
                    "count": len(visible_texts),
                    "passed": visible_passed,
                    "recall": identity_scores(visible_texts, expected),
                    "texts": visible_texts,
                },
                "durable": {
                    "count": len(server_texts),
                    "open_session_id": durable["openSessionId"],
                    "passed": durable_passed,
                    "recall": identity_scores(server_texts, expected),
                    "session_id": session.get("id"),
                    "texts": server_texts,
                },
            },
            sort_keys=True,
        ),
        flush=True,
    )

    # Positive witness before exact-count absence: two messages on each surface
    # prove that surface could expose a duplicate or reordered message.
    assert len(wire_users) >= 2, (
        "the second utterance never became a user message on the wire: "
        f"expected={expected!r}, observed={wire_users!r}; "
        f"sent={turn_ids!r}, dispositions={dispositions!r}"
    )
    assert is_the_utterance(wire_texts, expected, 0), (
        "the first utterance was not the first user message: "
        f"expected={expected[0]!r}, observed={wire_texts!r}, "
        f"recall={identity_scores(wire_texts, expected)!r}"
    )
    assert is_the_utterance(wire_texts, expected, 1), (
        "the second utterance did not arrive after the first user message: "
        f"expected={expected[1]!r}, observed={wire_texts!r}, "
        f"recall={identity_scores(wire_texts, expected)!r}"
    )
    assert len(wire_users) == 2, (
        "two completed utterances produced late or duplicate user messages on "
        f"the wire: {wire_users!r}"
    )
    assert len(visible_users) >= 2, (
        "the shipped conversation did not render both user messages: "
        f"expected={expected!r}, observed={visible_users!r}"
    )
    assert is_the_utterance(visible_texts, expected, 0), (
        "the first utterance rendered in the wrong place or order: "
        f"expected={expected[0]!r}, observed={visible_users!r}, "
        f"recall={identity_scores(visible_texts, expected)!r}"
    )
    assert is_the_utterance(visible_texts, expected, 1), (
        "the second utterance rendered in the wrong place or order: "
        f"expected={expected[1]!r}, observed={visible_users!r}, "
        f"recall={identity_scores(visible_texts, expected)!r}"
    )
    assert len(visible_users) == 2, (
        "two completed utterances rendered a late or duplicate user message: "
        f"{visible_users!r}"
    )
    assert durable["openSessionId"] == session_id, (
        "the shipped UI moved away from the conversation while the utterances "
        f"arrived: expected={session_id!r}, observed={durable['openSessionId']!r}"
    )
    assert session.get("id") == session_id, (
        "the server returned a different conversation for the two utterances: "
        f"expected={session_id!r}, observed={session!r}"
    )
    # Positive witness before exact-count absence: both durable user rows in
    # this same session prove the session view could reveal duplication.
    assert len(server_users) >= 2, (
        "the second utterance never became a user message in the conversation "
        f"I was in: expected={expected!r}, observed={server_users!r}"
    )
    assert is_the_utterance(server_texts, expected, 0), (
        "the first utterance was stored outside its send-order position: "
        f"expected={expected[0]!r}, observed={server_texts!r}, "
        f"recall={identity_scores(server_texts, expected)!r}"
    )
    assert is_the_utterance(server_texts, expected, 1), (
        "the second utterance was stored outside its send-order position: "
        f"expected={expected[1]!r}, observed={server_texts!r}, "
        f"recall={identity_scores(server_texts, expected)!r}"
    )
    assert len(server_users) == 2, (
        "two completed utterances produced a late or duplicate user message in "
        f"the conversation I was in: {server_users!r}"
    )
