"""Adapt the shared source-boundary witness to versioned ledger workers."""

from tests.utils.capture_boundary_probe import CAPTURE_BOUNDARY_PROBE

_RENDER_SOURCE = r"""
      if (processor === "capture-render") {
        const post = node.port.postMessage.bind(node.port);
        node.port.postMessage = (message, ...rest) => {
          if (message?.port && message.sourceEpoch) {
            const source = sourcesForNode(id).at(-1);
            if (source) sourceRecord(source).renderEpoch = message.sourceEpoch;
          }
          return post(message, ...rest);
        };
      }
"""

# Reuse the shared witness's clone identity, pointer ordinals, limits and snapshot
# encoding. The versioned branch sees the real worker messages on both ports.
_LEDGER_WORKER = r"""
        if (String(args[0]).includes("/capture-v62/")) {
          const bySource = new Map();
          const byGesture = new Map();
          const transfers = new Map();
          const post = worker.postMessage.bind(worker);
          let currentSource = null;
          worker.postMessage = (message, ...rest) => {
            const {type, source, readable, id: gesture} = message;
            if (type === "attach" && message.timeKind === "render") {
              const renderSource = message.sourceEpoch == null ? null
                : sources.find(item => item.renderEpoch === message.sourceEpoch);
              if (renderSource) bySource.set(source, renderSource.id);
              currentSource = renderSource?.id ?? null;
            } else if (type === "attach" && readable) {
              const clone = readableTracks.get(readable);
              const track = cloneOrigins.get(clone) || clone;
              const sourceId = `source-${sources.length + 1}`;
              const trackIds = track ? [trackId(track)] : [];
              bySource.set(source, sourceId);
              currentSource = sourceId;
              event("source-created", {sourceId, trackIds,
                constructionMs: readableConstructionMs.get(readable) ?? null});
              const attached = event("node-connect", {sourceId, sourceNodeId: null, targetNodeId: id});
              sources.push({id: sourceId, contextId: producerContextId, trackIds,
                connects: [{ordinal: attached.ordinal, targetNodeId: id}]});
            } else if (!message.replayed && (type === "release"
              || (type === "arm" || type === "late-input") && !byGesture.has(gesture))) {
              const command = event("worklet-command", {nodeId: id, command: type, turnId: gesture});
              nodeRecord(id).commands.push({ordinal: command.ordinal, command: type});
              if (type === "release") {
                const run = byGesture.get(gesture);
                if (run) run.stopOrdinal = command.ordinal;
              } else if (runs.length < MAX_RUNS) {
                const sourceIds = currentSource ? [currentSource] : [];
                const run = {id: `run-${runs.length + 1}`, turnId: gesture, nodeId: id,
                  contextId: producerContextId,
                  sourceIds, sourceIdsAtStart: [...sourceIds], trackIds: tracksForSources(sourceIds),
                  startOrdinal: command.ordinal, stopOrdinal: null, doneOrdinal: null,
                  done: false, supersededAt: null, pcmMessages: 0, samples: 0, chunks: []};
                runs.push(run);
                byGesture.set(gesture, run);
              } else overflow.runs += 1;
            }
            return post(message, ...rest);
          };
          worker.addEventListener("message", ({data}) => {
            if (data?.type === "effect-start"
              && ["publication", "draft"].includes(data.effect.type) && data.effect.pcm) {
              const run = byGesture.get(data.effect.id);
              if (!run || run.done) return;
              run.effectType = data.effect.type;
              run.effectReason = data.effect.reason ?? null;
              run.pcmComplete = false;
              const {source, first, sourceFirstTimestampUs, pcm} = data.effect;
              run.sourceIds = bySource.has(source) ? [bySource.get(source)] : [];
              run.trackIds = tracksForSources(run.sourceIds);
              run.startReport = {droppedAtStart: first,
                firstRecord: first === 0 ? {timestampUs: sourceFirstTimestampUs} : null,
                startAt: null, sourceFirstTimestampsUs: [sourceFirstTimestampUs]};
              run.chunks = [];
              run.samples = 0;
              run.pcmMessages = 0;
              transfers.set(data.id, {run, expected: pcm.length});
            } else if (data?.type === "pcm" && transfers.has(data.id)) {
              const {run} = transfers.get(data.id);
              if (!(data.pcm instanceof NativeInt16Array) || data.offset !== run.samples || data.part !== 0) {
                observeError("ledger-pcm", new Error("Invalid capture packet"));
                return;
              }
              const pcmEvent = event("worklet-pcm", {nodeId: id, runId: run.id, samples: data.pcm.length});
              run.pcmMessages += 1;
              if (run.pcmMessages > MAX_PCM_MESSAGES) {
                overflow.pcmMessages += 1;
              } else if (run.samples + data.pcm.length > MAX_PCM_SAMPLES) {
                overflow.pcmSamples += data.pcm.length;
              } else {
                run.samples += data.pcm.length;
                run.chunks.push(new NativeInt16Array(data.pcm));
                run.lastPcmOrdinal = pcmEvent.ordinal;
              }
            } else if (data?.type === "effect-end" && transfers.has(data.id)) {
              const {run, expected} = transfers.get(data.id);
              transfers.delete(data.id);
              if (run.samples !== expected) {
                observeError("ledger-pcm", new Error("Incomplete capture"));
                return;
              }
              run.pcmComplete = true;
              if (run.effectType !== "publication"
                && !(run.effectType === "draft" && run.effectReason === "late_source"
                  && run.sourceIdsAtStart.length === 0)) return;
              const done = event("worklet-done", {nodeId: id, runId: run.id});
              run.done = true;
              run.doneOrdinal = done.ordinal;
            }
          });
          return worker;
        }
"""

_WORKER_SEAM = "        let attachedSourceId = null;"
_RENDER_SEAM = '      if (processor !== "mic-capture") return node;'
assert CAPTURE_BOUNDARY_PROBE.count(_WORKER_SEAM) == 1
assert CAPTURE_BOUNDARY_PROBE.count(_RENDER_SEAM) == 1
LEDGER_CAPTURE_BOUNDARY_PROBE = CAPTURE_BOUNDARY_PROBE.replace(
    _WORKER_SEAM, _LEDGER_WORKER + _WORKER_SEAM
).replace(_RENDER_SEAM, _RENDER_SOURCE + _RENDER_SEAM)
