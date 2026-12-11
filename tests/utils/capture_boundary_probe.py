"""Dependency-neutral capture-boundary browser observer."""

from __future__ import annotations

from typing import Final

CAPTURE_BOUNDARY_PROBE: Final[str] = r"""
(() => {
  const MAX_EVENTS = 2048;
  const MAX_RUNS = 32;
  const MAX_PCM_MESSAGES = 2048;
  const MAX_PCM_SAMPLES = 256000;
  const MAX_ERRORS = 64;
  const NativeAudioWorkletNode = window.AudioWorkletNode;
  const NativeInt16Array = window.Int16Array;
  const NativeUint8Array = window.Uint8Array;
  const nativeBtoa = window.btoa.bind(window);
  const AudioContextClass = window.AudioContext || window.webkitAudioContext;
  if (!AudioContextClass || !NativeAudioWorkletNode) {
    throw new Error("capture-boundary Web Audio APIs are unavailable");
  }

  const contextIds = new WeakMap();
  const nodeIds = new WeakMap();
  const sourceIds = new WeakMap();
  const trackIds = new WeakMap();
  const contextObjects = new Map();
  const nodeObjects = new Map();
  const sourceObjects = new Map();
  const trackObjects = new Map();
  const contexts = [];
  const nodes = [];
  const sources = [];
  const tracks = [];
  const events = [];
  const errors = [];
  const runs = [];
  const workerInputs = {
    "native-block": 0, "input-barrier": 0, "frame-mapping": 0,
    "discard-counter": 0, "level-accepted": 0, "pcm-accepted": 0, "checkpoint-ack": 0,
  };
  const overflow = {
    events: 0, runs: 0, pcmMessages: 0, pcmSamples: 0,
    errors: 0, errorObservationFailures: 0,
  };
  let ordinal = 0;
  let observationOpenedAt = null;
  let pointerReleaseOrdinal = null;

  const contextId = (context) => {
    let id = contextIds.get(context);
    if (id) return id;
    id = `context-${contexts.length + 1}`;
    contextIds.set(context, id);
    contextObjects.set(id, context);
    contexts.push({
      id,
      sampleRate: context.sampleRate,
      initialState: context.state,
      createdAt: ordinal + 1,
    });
    return id;
  };
  const nodeId = (node, processor = null, context = null) => {
    let id = nodeIds.get(node);
    if (id) return id;
    id = `node-${nodes.length + 1}`;
    nodeIds.set(node, id);
    nodeObjects.set(id, node);
    nodes.push({
      id,
      processor,
      contextId: context ? contextId(context) : null,
      commands: [],
      activeRunId: null,
    });
    return id;
  };
  const trackId = (track) => {
    let id = trackIds.get(track);
    if (id) return id;
    id = `track-${tracks.length + 1}`;
    trackIds.set(track, id);
    trackObjects.set(id, track);
    tracks.push({
      id,
      kind: track.kind,
      readyState: track.readyState,
      initialEnabled: track.enabled,
      transitions: [],
    });
    return id;
  };
  const sourceId = (source, context, stream) => {
    let id = sourceIds.get(source);
    if (id) return id;
    id = `source-${sources.length + 1}`;
    sourceIds.set(source, id);
    sourceObjects.set(id, source);
    sources.push({
      id,
      contextId: contextId(context),
      trackIds: stream.getTracks().map(trackId),
      connects: [],
    });
    return id;
  };
  const event = (kind, details = {}, context = null) => {
    ordinal += 1;
    const record = {
      ordinal,
      kind,
      performanceNow: performance.now(),
      contextId: context ? contextId(context) : null,
      contextState: context?.state ?? null,
      contextCurrentTime: context?.currentTime ?? null,
      ...details,
    };
    if (events.length < MAX_EVENTS) events.push(record);
    else overflow.events += 1;
    return record;
  };
  const recordError = (kind, error, location = {}) => {
    if (errors.length >= MAX_ERRORS) {
      overflow.errors += 1;
      return;
    }
    const record = event(kind, {
      message: String(location.message ?? error?.message ?? error ?? "").slice(0, 512),
      stack: String(error?.stack ?? "").slice(0, 4096),
      filename: String(location.filename ?? "").slice(0, 512),
      line: location.line ?? null,
      column: location.column ?? null,
    });
    errors.push(record);
  };
  const observeError = (...args) => {
    try { recordError(...args); }
    catch { overflow.errorObservationFailures += 1; }
  };
  window.addEventListener("error", (errorEvent) => {
    observeError("window-error", errorEvent.error, {
      message: errorEvent.message,
      filename: errorEvent.filename,
      line: errorEvent.lineno,
      column: errorEvent.colno,
    });
  });
  window.addEventListener("unhandledrejection", (rejectionEvent) => {
    observeError("unhandled-rejection", rejectionEvent.reason);
  });
  const nativeWarn = console.warn;
  console.warn = function (...args) {
    if (args[0] === "[voice-turn capture unavailable]") {
      observeError("capture-warning", args[1]);
    }
    return Reflect.apply(nativeWarn, this, args);
  };
  const failureDetails = (error) => {
    const bounded = (value, limit) => typeof value === "string" ? value.slice(0, limit) : null;
    return {
      name: bounded(error?.name, 128),
      message: bounded(error?.message, 512),
      stack: bounded(error?.stack, 4096),
    };
  };
  window.__ac1TrackBoundaryConnection = (promise) => {
    const tracked = { state: "pending", error: null, failure: null };
    window.__ac1BoundaryConnection = tracked;
    void promise.then(
      () => { tracked.state = "resolved"; },
      (error) => {
        tracked.state = "rejected";
        tracked.error = String(error?.message || error);
        tracked.failure = {
          ...failureDetails(error),
          stage: typeof error?.stage === "string" ? error.stage.slice(0, 128) : null,
          cause: error?.cause == null ? null : failureDetails(error.cause),
        };
      },
    );
    return tracked;
  };
  window.__ac1CaptureBoundarySourceSnapshot = () => ({
    // The stimulus's first frame on the source context's clock (`startSources`).
    sourceStartFrame: window.__ac1Probe.sourceStartFrame ?? null,
    preparation: window.__ac1Probe.preparation,
    scenario: window.__ac1Probe.scenario,
    monitor: window.__ac1Probe.monitor,
    capture: window.__ac1Probe.capture,
    overflow: window.__ac1Probe.overflow,
    sourceReleasePointerUps: window.__ac1Probe.sourceReleasePointerUps,
    connection: window.__ac1BoundaryConnection ?? null,
    rtcObserver: {
      peers: window.__ac1Probe.peers,
      channels: window.__ac1Probe.channels,
    },
    rtcHarness: {
      peerCount: Array.isArray(window.__rtc?.peers) ? window.__rtc.peers.length : null,
      channelCount: Array.isArray(window.__rtc?.peers)
        && window.__rtc.peers.every(peer => Array.isArray(peer.channels))
        ? window.__rtc.peers.reduce((count, peer) => count + peer.channels.length, 0)
        : null,
    },
  });
  const nodeRecord = (id) => nodes.find((item) => item.id === id);
  const sourceRecord = (id) => sources.find((item) => item.id === id);
  const trackRecord = (id) => tracks.find((item) => item.id === id);
  const sourcesForNode = (id) => sources
    .filter((source) => source.connects.some((connect) => connect.targetNodeId === id))
    .map((source) => source.id);
  const tracksForSources = (ids) => ids.flatMap(
    (id) => sourceRecord(id)?.trackIds || [],
  );
  const encode = (chunks) => {
    const length = chunks.reduce((total, chunk) => total + chunk.length, 0);
    const joined = new NativeInt16Array(length);
    let offset = 0;
    for (const chunk of chunks) {
      joined.set(chunk, offset);
      offset += chunk.length;
    }
    const bytes = new NativeUint8Array(joined.buffer);
    let binary = "";
    for (let index = 0; index < bytes.length; index += 1) {
      binary += String.fromCharCode(bytes[index]);
    }
    return { samples: joined.length, pcm: nativeBtoa(binary) };
  };

  const nativeCreateMediaStreamSource =
    AudioContextClass.prototype.createMediaStreamSource;
  AudioContextClass.prototype.createMediaStreamSource = function (stream) {
    const source = nativeCreateMediaStreamSource.call(this, stream);
    const id = sourceId(source, this, stream);
    event("source-created", {
      sourceId: id,
      trackIds: sourceRecord(id).trackIds,
      constructionMs: null,
    }, this);
    return source;
  };

  const nativeConnect = AudioNode.prototype.connect;
  AudioNode.prototype.connect = function (target, ...rest) {
    const result = nativeConnect.call(this, target, ...rest);
    const source = sourceIds.get(this) || null;
    const targetNode = nodeIds.get(target) || null;
    const context = this.context || null;
    const record = event("node-connect", {
      sourceId: source,
      sourceNodeId: nodeIds.get(this) || null,
      targetNodeId: targetNode,
    }, context);
    if (source) {
      sourceRecord(source).connects.push({
        ordinal: record.ordinal,
        targetNodeId: targetNode,
      });
      const targetRecord = nodeRecord(targetNode);
      const run = runs.find((item) => item.id === targetRecord?.activeRunId);
      if (run) {
        run.sourceIds = sourcesForNode(targetNode);
        run.trackIds = tracksForSources(run.sourceIds);
      }
    }
    return result;
  };

  const enabledDescriptor = Object.getOwnPropertyDescriptor(
    MediaStreamTrack.prototype,
    "enabled",
  );
  if (enabledDescriptor?.get && enabledDescriptor?.set) {
    Object.defineProperty(MediaStreamTrack.prototype, "enabled", {
      configurable: enabledDescriptor.configurable,
      enumerable: enabledDescriptor.enumerable,
      get: enabledDescriptor.get,
      set(value) {
        const id = trackId(this);
        const before = enabledDescriptor.get.call(this);
        enabledDescriptor.set.call(this, value);
        const after = enabledDescriptor.get.call(this);
        const record = event("track-enabled-set", {
          trackId: id,
          before,
          requested: value,
          after,
        });
        trackRecord(id).transitions.push({
          ordinal: record.ordinal,
          before,
          requested: value,
          after,
        });
      },
    });
  }

  window.AudioWorkletNode = new Proxy(NativeAudioWorkletNode, {
    construct(target, args) {
      const node = Reflect.construct(target, args, target);
      const context = args[0];
      const processor = String(args[1] || "");
      const id = nodeId(node, processor, context);
      event("worklet-created", { nodeId: id, processor }, context);
      if (processor !== "mic-capture") return node;

      const postMessage = node.port.postMessage.bind(node.port);
      node.port.postMessage = (message, ...rest) => {
        const command = String(message).slice(0, 40);
        const commandEvent = event("worklet-command", {
          nodeId: id,
          command,
        }, context);
        const record = nodeRecord(id);
        record.commands.push({ ordinal: commandEvent.ordinal, command });
        if (message === "start") {
          const previous = runs.find((run) => run.id === record.activeRunId);
          if (previous && !previous.done) previous.supersededAt = commandEvent.ordinal;
          if (runs.length < MAX_RUNS) {
            const sourceIds = sourcesForNode(id);
            const run = {
              id: `run-${runs.length + 1}`,
              nodeId: id,
              contextId: contextId(context),
              sourceIds,
              sourceIdsAtStart: [...sourceIds],
              trackIds: tracksForSources(sourceIds),
              startOrdinal: commandEvent.ordinal,
              stopOrdinal: null,
              doneOrdinal: null,
              done: false,
              supersededAt: null,
              pcmMessages: 0,
              samples: 0,
              chunks: [],
            };
            runs.push(run);
            record.activeRunId = run.id;
          } else {
            overflow.runs += 1;
          }
        } else if (message === "stop") {
          const run = runs.find((item) => item.id === record.activeRunId);
          if (run) run.stopOrdinal = commandEvent.ordinal;
        }
        return postMessage(message, ...rest);
      };
      node.port.addEventListener("message", (messageEvent) => {
        const record = nodeRecord(id);
        const run = runs.find((item) => item.id === record.activeRunId);
        if (messageEvent.data instanceof NativeInt16Array) {
          const pcmEvent = event("worklet-pcm", {
            nodeId: id,
            runId: run?.id || null,
            samples: messageEvent.data.length,
          }, context);
          if (!run) return;
          run.pcmMessages += 1;
          if (run.pcmMessages > MAX_PCM_MESSAGES) {
            overflow.pcmMessages += 1;
            return;
          }
          if (run.samples + messageEvent.data.length > MAX_PCM_SAMPLES) {
            overflow.pcmSamples += messageEvent.data.length;
            return;
          }
          run.samples += messageEvent.data.length;
          run.chunks.push(new NativeInt16Array(messageEvent.data));
          run.lastPcmOrdinal = pcmEvent.ordinal;
        } else if (messageEvent.data?.done) {
          const doneEvent = event("worklet-done", {
            nodeId: id,
            runId: run?.id || null,
          }, context);
          if (run) {
            run.done = true;
            run.doneOrdinal = doneEvent.ordinal;
            record.activeRunId = null;
          }
        }
      });
      return node;
    },
  });

  // The track-processor producer: a module Worker reading processors built on
  // clones of the microphone track. Recorded as the same node, sources and runs,
  // in the same schema; its `contextId` names the producer, as there is no
  // AudioContext. A source names the cloned track's original, and a run is
  // closed by the `done` that answers its own stop, never a superseded one.
  const NativeWorker = window.Worker;
  const NativeTrackProcessor = window.MediaStreamTrackProcessor;
  const cloneOrigins = new WeakMap();
  const readableTracks = new WeakMap();
  const readableConstructionMs = new WeakMap();
  const nativeClone = MediaStreamTrack.prototype.clone;
  MediaStreamTrack.prototype.clone = function (...args) {
    const clone = Reflect.apply(nativeClone, this, args);
    cloneOrigins.set(clone, cloneOrigins.get(this) || this);
    return clone;
  };
  if (NativeTrackProcessor) {
    window.MediaStreamTrackProcessor = new Proxy(NativeTrackProcessor, {
      construct(target, args) {
        const before = performance.now();
        const processor = Reflect.construct(target, args, target);
        const after = performance.now();
        const track = args[0]?.track;
        if (track) readableTracks.set(processor.readable, track);
        readableConstructionMs.set(processor.readable, after - before);
        return processor;
      },
    });
  }
  if (NativeWorker) {
    window.Worker = new Proxy(NativeWorker, {
      construct(target, args) {
        const worker = Reflect.construct(target, args, target);
        if (!String(args[0] ?? "").includes("mic-capture-worker.js")) return worker;
        const id = nodeId(worker, "mic-capture", null);
        const producerContextId = `track-processor-${id}`;
        event("worklet-created", { nodeId: id, processor: "mic-capture" });
        let attachedSourceId = null;
        const runsByProducerRun = new Map();
        const producerTags = new Map(); // run id -> { producerRun, stopSequence }
        const v62Sources = new Map();
        let transfer = null;
        const postMessage = worker.postMessage.bind(worker);
        worker.postMessage = (message, ...rest) => {
          const type = message?.type;
          if (Object.hasOwn(workerInputs, type)
              && !(message.id != null && ["frame-mapping", "discard-counter"].includes(type))) {
            workerInputs[type] += 1;
            return postMessage(message, ...rest);
          }
          const command = String(type ?? message?.cmd ?? "").slice(0, 40);
          const record = nodeRecord(id);
          if (command === "attach") {
            const clone = readableTracks.get(message.readable) || null;
            const track = clone ? (cloneOrigins.get(clone) || clone) : null;
            const source = `source-${sources.length + 1}`;
            sourceObjects.set(source, message.readable);
            sources.push({
              id: source,
              contextId: producerContextId,
              trackIds: track ? [trackId(track)] : [],
              connects: [],
            });
            event("source-created", {
              sourceId: source,
              trackIds: sourceRecord(source).trackIds,
              constructionMs: readableConstructionMs.get(message.readable) ?? null,
            });
            const attached = event("node-connect", {
              sourceId: source,
              sourceNodeId: null,
              targetNodeId: id,
            });
            sourceRecord(source).connects.push({ ordinal: attached.ordinal, targetNodeId: id });
            attachedSourceId = source;
            if (type) v62Sources.set(message.source, source);
            return postMessage(message, ...rest);
          }
          const commandEvent = event("worklet-command", { nodeId: id, command });
          record.commands.push({ ordinal: commandEvent.ordinal, command });
          if (command === "detach") {
            if (v62Sources.get(message.source) === attachedSourceId) attachedSourceId = null;
            v62Sources.delete(message.source);
          } else if (command === "start" || command === "arm") {
            const previous = runs.find((run) => run.id === record.activeRunId);
            if (previous && !previous.done) previous.supersededAt = commandEvent.ordinal;
            if (runs.length < MAX_RUNS) {
              const sourceIds = attachedSourceId ? [attachedSourceId] : [];
              const run = {
                id: `run-${runs.length + 1}`,
                nodeId: id,
                contextId: producerContextId,
                sourceIds,
                sourceIdsAtStart: [...sourceIds],
                trackIds: tracksForSources(sourceIds),
                startOrdinal: commandEvent.ordinal,
                stopOrdinal: null,
                doneOrdinal: null,
                done: false,
                supersededAt: null,
                pcmMessages: 0,
                samples: 0,
                chunks: [],
              };
              runs.push(run);
              record.activeRunId = run.id;
              const producerRun = type ? message.id : message.run ?? null;
              producerTags.set(run.id, { producerRun, stopSequence: null });
              runsByProducerRun.set(producerRun, run);
            } else {
              overflow.runs += 1;
            }
          } else if (command === "stop" || command === "release") {
            const run = type ? runsByProducerRun.get(message.id)
              : runs.find((item) => item.id === record.activeRunId);
            if (run) {
              run.stopOrdinal = commandEvent.ordinal;
              producerTags.get(run.id).stopSequence = message.stop ?? null;
            }
          }
          return postMessage(message, ...rest);
        };
        const recordPcm = (run, pcm) => {
          const pcmEvent = event("worklet-pcm", {
            nodeId: id, runId: run?.id || null, samples: pcm.length,
          });
          if (!run || run.done) return;
          run.pcmMessages += 1;
          if (run.pcmMessages > MAX_PCM_MESSAGES) {
            overflow.pcmMessages += 1;
            return;
          }
          if (run.samples + pcm.length > MAX_PCM_SAMPLES) {
            overflow.pcmSamples += pcm.length;
            return;
          }
          run.samples += pcm.length;
          run.chunks.push(new NativeInt16Array(pcm));
          run.lastPcmOrdinal = pcmEvent.ordinal;
        };
        const finish = (run) => {
          const doneEvent = event("worklet-done", { nodeId: id, runId: run?.id || null });
          if (!run) return;
          run.done = true;
          run.doneOrdinal = doneEvent.ordinal;
          const record = nodeRecord(id);
          if (record.activeRunId === run.id) record.activeRunId = null;
        };
        worker.addEventListener("message", ({ data }) => {
          if (data?.pcm instanceof NativeInt16Array) {
            if (data.type === "pcm") {
              if (transfer?.id === data.id && data.part === 0) recordPcm(transfer.run, data.pcm);
            } else {
              recordPcm(runsByProducerRun.get(data.run), data.pcm);
            }
          } else if (data?.type === "effect-start") {
            const effect = data.effect;
            const run = runsByProducerRun.get(effect?.id);
            if (run && effect.pcm && ["publication", "draft"].includes(effect.type)) {
              // Each proposal carries the whole cut. A later revision replaces it.
              run.samples = 0;
              run.chunks = [];
              transfer = { id: data.id, run, draft: effect.type === "draft" };
            }
          } else if (data?.type === "effect-end" && transfer?.id === data.id) {
            if (transfer.draft) finish(transfer.run);
            transfer = null;
          } else if (data?.type === "effect" && data.effect?.type === "sealed") {
            const run = runsByProducerRun.get(data.effect.id);
            if (run) finish(run);
          } else if (data?.done) {
            const run = runs.find((item) => (
              item.nodeId === id
              && producerTags.get(item.id)?.producerRun === data.run
              && producerTags.get(item.id)?.stopSequence === data.stop
            )) || null;
            finish(run);
            if (run) {
              // What the run's start boundary saw, as the worker reports it.
              run.startReport = {
                droppedAtStart: data.droppedAtStart ?? null,
                firstRecord: data.firstRecord ?? null,
                startAt: data.startAt ?? null,
                sourceFirstTimestampsUs: data.sourceFirstTimestampsUs ?? null,
              };
            }
          }
        });
        return worker;
      },
    });
  }

  document.addEventListener("pointerup", (pointerEvent) => {
    const mic = document.getElementById("mic");
    if (!mic || pointerEvent.target === mic || pointerEvent.pointerId !== 71) return;
    if (!(pointerEvent.target instanceof HTMLElement) || !pointerEvent.target.hidden) return;
    if (!window.__ac1Probe?.scenario?.started) return;
    const link = event("source-drain-pointerup", {
      sourceTarget: pointerEvent.target.tagName,
      micTarget: mic.id,
      pointerId: pointerEvent.pointerId,
    });
    pointerReleaseOrdinal = link.ordinal;
    mic.dispatchEvent(new PointerEvent("pointerup", {
      bubbles: true,
      cancelable: true,
      pointerId: pointerEvent.pointerId,
      pointerType: pointerEvent.pointerType,
      isPrimary: pointerEvent.isPrimary,
      button: 0,
      buttons: 0,
      clientX: pointerEvent.clientX,
      clientY: pointerEvent.clientY,
    }));
    event("mic-pointerup-dispatched", {
      pointerId: pointerEvent.pointerId,
      linkedFromOrdinal: link.ordinal,
    });
  }, true);

  window.__ac1CaptureBoundaryOpen = (arm) => {
    const opened = event("observation-open", { arm });
    observationOpenedAt = opened.ordinal;
  };
  window.__ac1CaptureBoundaryPointerDown = () => {
    const mic = document.getElementById("mic");
    if (!mic) throw new Error("the shipped microphone control is missing");
    const box = mic.getBoundingClientRect();
    const down = event("mic-pointerdown-dispatched", {
      pointerId: 71,
      micTarget: mic.id,
    });
    mic.dispatchEvent(new PointerEvent("pointerdown", {
      bubbles: true,
      cancelable: true,
      pointerId: 71,
      pointerType: "mouse",
      isPrimary: true,
      button: 0,
      buttons: 1,
      clientX: box.left + box.width / 2,
      clientY: box.top + box.height / 2,
    }));
    return down.ordinal;
  };
  window.__ac1CaptureBoundaryComplete = () => (
    window.__ac1Probe?.scenario?.pointerReleased === true
    && pointerReleaseOrdinal !== null
    && runs.some((run) => (
      run.done
      && run.startOrdinal <= pointerReleaseOrdinal
      && run.stopOrdinal !== null
      && run.stopOrdinal >= pointerReleaseOrdinal
    ))
  );
  window.__ac1CaptureBoundarySnapshot = () => ({
    observationOpenedAt,
    pointerReleaseOrdinal,
    events,
    errors,
    overflow,
    workerInputs,
    contexts: contexts.map((record) => {
      const context = contextObjects.get(record.id);
      return {
        ...record,
        finalState: context?.state ?? null,
        finalCurrentTime: context?.currentTime ?? null,
      };
    }),
    nodes: nodes.map((record) => ({ ...record })),
    sources: sources.map((record) => ({ ...record })),
    tracks: tracks.map((record) => {
      const track = trackObjects.get(record.id);
      return {
        ...record,
        finalEnabled: track?.enabled ?? null,
        finalReadyState: track?.readyState ?? null,
      };
    }),
    runs: runs.map((run) => ({
      ...run,
      ...encode(run.chunks),
      chunks: undefined,
    })),
  });
})();
"""
