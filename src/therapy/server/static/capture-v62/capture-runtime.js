import {CaptureGraph} from "./capture-graph.js";
import {OrderedDispatch} from "./ordered-dispatch.js";
import {pcmDigest} from "./capture-pcm.js";
import {wasReleased} from "./recovery-store.js";

export const SMART_TURN_TIMEOUT_MS = 1500;

function captureModeOf(mode) {
  if (mode === "auto" || mode === "hands-free" || mode === "hands_free") return "hands_free";
  if (mode === "manual" || mode === "hold" || mode === "tap") return "manual";
  return undefined;
}

const failedTurnCheck = provenance => ({decision: "commit", probability: null, provenance});
const isModelTurnCheck = result => result?.provenance === "model"
  && (result.decision === "commit" || result.decision === "extend")
  && Number.isFinite(result.probability) && result.probability >= 0 && result.probability <= 1;

export async function turnDecisionWithProvenance(checkTurn, pcm, timeoutMs = SMART_TURN_TIMEOUT_MS,
  request = new AbortController(), {inBand} = {}) {
  const {signal} = request;
  if (signal.aborted) return failedTurnCheck("abort");
  let timer;
  let onAbort;
  const stopped = new Promise(resolve => {
    onAbort = () => resolve(failedTurnCheck("abort"));
    signal.addEventListener("abort", onAbort, {once: true});
    timer = setTimeout(() => resolve(failedTurnCheck("timeout")), timeoutMs);
  });
  const check = async () => {
    if (signal.aborted) return failedTurnCheck("abort");
    if (inBand) {
      const result = await Promise.resolve().then(() => inBand(signal)).catch(() => null);
      if (isModelTurnCheck(result)) return result;
      if (result && result.provenance !== "incomplete") {
        return failedTurnCheck(result.provenance === "unavailable" ? "unavailable" : "error");
      }
    }
    if (signal.aborted) return failedTurnCheck("abort");
    try {
      const result = await checkTurn(pcm, signal);
      if (isModelTurnCheck(result)) return result;
      if (result === "commit" || result === "extend") {
        return {decision: result, probability: null, provenance: "legacy"};
      }
      if (["timeout", "abort", "offline", "error", "unavailable"].includes(result?.provenance)) {
        return failedTurnCheck(result.provenance);
      }
      return failedTurnCheck("error");
    } catch {
      return failedTurnCheck(signal.aborted ? "abort" : "error");
    }
  };
  try {
    return await Promise.race([stopped, Promise.resolve().then(check)]);
  } finally {
    clearTimeout(timer);
    signal.removeEventListener("abort", onAbort);
    request.abort();
  }
}

export async function turnDecision(checkTurn, pcm, timeoutMs, request) {
  return (await turnDecisionWithProvenance(checkTurn, pcm, timeoutMs, request)).decision;
}

// One page runtime shares ordering and storage across active and parked graphs.
export class CaptureRuntime {
  #store;
  #route;
  #onEffect;
  #dispatch;
  #graphs = new Set();
  #jobs = new Map();
  #cardGraphs = new Map();
  #handedOver = new Set();
  #combined = new Map();
  #earlyReceipts = new Map();
  #resolutionBudgetMs;
  #peer = null;
  #backpressureRetry = null;
  #unsubscribe;
  #checkpointWrites = new Map();
  #captureOnset;
  #joined = false;
  #meterPolicy = null;
  #segmentUploadEnabled = false;
  #checkTurn;
  #turnChecks = new Map();
  #breaker = {failures: 0, retryAt: 0, trial: false};
  #closed = false;

  constructor({store, legacy, route, onEffect, resolutionBudgetMs = 25_000, post = null, stream = null,
    checkTurn = null, captureOnset = () => undefined}) {
    this.#store = store;
    this.#checkTurn = checkTurn;
    this.#captureOnset = captureOnset;
    if (checkTurn) this.#meterPolicy = {smartTurn: true};
    this.#route = route;
    this.#onEffect = onEffect;
    this.#resolutionBudgetMs = resolutionBudgetMs;
    this.#dispatch = new OrderedDispatch({
      onState: state => this.#wireState(state),
      onBackpressure: () => this.#retryAfterBackpressure(),
      post,
      stream,
    });
    this.#unsubscribe = store.subscribe(() => {
      for (const id of this.#cardGraphs.keys()) {
        if (store.wasDiscarded(id)) this.#releaseCard(id);
      }
      this.#settleHandedOver();
      if (store.storageState === "lost") {
        this.#dispatch.fenceAutomatic();
        for (const {effect, graph} of this.#jobs.values()) graph.retainPublication(effect);
      }
      for (const graph of this.#graphs) graph.closeIfRecoverable();
      this.pump();
    });
    this.ready = this.#join(legacy);
  }

  async #join(legacy) {
    try {
      const [available, prior] = await Promise.all([this.#store.ready, legacy]);
      if (this.#closed) return false;
      const durable = available ? await this.#store.publications() : null;
      for (const intent of durable ?? []) {
        if (!intent.attempted && !intent.explicit) {
          intent.resumeReleased = await this.#store.canResumeReleased(intent);
        }
      }
      const {storageState} = this.#store;
      if (this.#closed) return false;
      if (storageState === "lost") this.#dispatch.fenceAutomatic();
      // Only a failed first open creates a page-local ordering scope.
      const memoryScope = storageState === "never-opened" || storageState === "lost";
      const settled = durable?.filter(intent => this.#earlyReceipts.get(intent.id)?.has(intent.session)) ?? [];
      // One that has had its time already holds back nothing that was said after it.
      const eligible = durable?.filter(intent => !settled.includes(intent)).map(intent => ({
        ...intent, passed: intent.attempted && Date.now() - intent.firstRenderWallMs >= this.#resolutionBudgetMs,
      })) ?? null;
      if (Array.isArray(prior)) for (const intent of eligible ?? []) {
        if (!intent.explicit && !intent.manualOnly && (intent.attempted || intent.resumeReleased)) {
          const {id, owner, session, createdAt, firstRenderWallMs, failed, captureMode} = intent;
          this.#onEffect({type: "publication-restored", id, owner, session, createdAt, firstRenderWallMs, failed,
            captureMode});
        }
      }
      this.#joined = this.#dispatch.join(memoryScope
        ? {v62: [], legacy: prior ?? []}
        : {v62: eligible, legacy: prior});
      if (this.#joined) for (const job of this.#jobs.values()) void this.#stage(job);
      if (this.#joined) {
        this.#earlyReceipts.clear();
        await Promise.all(settled.map(intent => this.#store.acceptPublication(intent)));
      }
      return this.#joined;
    } catch {
      return false;
    }
  }

  adoptLegacy(legacy) {
    this.ready = this.ready.then(joined => joined || this.#join(legacy));
    return this.ready;
  }

  get hydrated() { return this.#joined; }

  // A hard lifecycle boundary for every graph, parked ones included.
  cutoff(options) {
    for (const graph of this.#graphs) graph.cutoff(options);
  }

  // A conversation boundary: every parked drain ends by default; pass
  // `{departing: false}` only when preserving a released turn's tail across a non-ending step.
  cutoffParked({departing = true} = {}) {
    for (const graph of this.#graphs) {
      if (graph.parked && (departing || !graph.hasReleasedTurn)) graph.cutoff();
    }
  }

  flushCheckpoints() {
    for (const graph of this.#graphs) {
      if (!graph.parked) graph.input({type: "flush-checkpoints"});
    }
  }

  setSegmentUploadEnabled(enabled) {
    this.#segmentUploadEnabled = enabled === true;
    for (const graph of this.#graphs) {
      if (!graph.parked) graph.input({type: "segment-policy", enabled: this.#segmentUploadEnabled});
    }
  }

  graph(options) {
    if (this.#closed) throw new Error("capture runtime closed");
    const graph = new CaptureGraph({...options, route: this.#route,
      admit: async intent => {
        const granted = await options.admit(intent);
        if (granted === true && graph.canOpenMetadata) {
          const provisionStream = options.streamCapture && (() => {
            if (!graph.canOpenMetadata) return;
            const streamCapture = options.streamCapture?.();
            const stop = () => graph.input({type: "stream-capture", id: intent.id, enabled: false});
            if (this.#dispatch.provisional(intent.id, streamCapture, stop)) {
              graph.input({type: "stream-capture", id: intent.id, enabled: true});
            }
          });
          this.#dispatch.admit(intent.id, captureModeOf(intent.mode), provisionStream);
        }
        return granted;
      },
      onInput: event => {
        if (event.type === "arm" || event.type === "late-input") {
          const captureMode = captureModeOf(event.mode);
          const reserved = this.#dispatch.reserve({
            ...this.#route(), id: event.id, onset: this.#captureOnset(graph.onsetEpochUs(event)),
            ...(captureMode ? {captureMode} : {}), live: false,
          });
          const result = options.onInput?.(event);
          if (!reserved || result?.type === "cancel") graph.input({type: "cancel", id: event.id, atUs: event.deliveredUs});
          return result;
        }
        const result = options.onInput?.(event);
        if ((result ?? event).type === "cancel") this.#omit([event.id]);
        if ((result ?? event).type === "release") this.#dispatch.released(event.id);
        return result;
      },
      canRecover: id => this.#store.hasResendableRecovery(id),
      checkpoint: async effect => {
        const {id} = effect;
        const onset = this.#dispatch.captureOnset(id);
        const captureMode = this.#dispatch.captureMode(id);
        const stamp = {...effect, safe: effect.retryProved ? effect.safe : null,
          ...(onset ? {onset} : {}), ...(captureMode ? {captureMode} : {})};
        const write = this.#store.checkpoint(stamp);
        const pending = this.#checkpointWrites.get(id) ?? new Set();
        pending.add(write);
        this.#checkpointWrites.set(id, pending);
        try {
          const committed = await write;
          if (committed) graph.closeIfRecoverable();
          return committed;
        } finally {
          pending.delete(write);
          if (!pending.size) this.#checkpointWrites.delete(id);
        }
      },
      publish: effect => this.#publish(effect),
      onEffect: effect => {
        if (effect.type === "stream-pcm") {
          const {id, pcm, source, first, rate, replyMarks} = effect;
          this.#dispatch.streamPcm(id, pcm, {source, first, rate, replyMarks, capture: options.streamCapture?.()});
          return;
        }
        if (effect.type === "stream-invalid") {
          this.#dispatch.cancelProvisional(effect.id);
          return;
        }
        this.#effect(graph, effect, options.streamCapture);
        options.onEffect?.(effect);
      },
      onClose: abandoned => {
        this.#graphs.delete(graph);
        for (const request of this.#turnChecks.get(graph)?.values() ?? []) request.abort();
        for (const [id, retained] of this.#cardGraphs) {
          if (retained === graph) this.#cardGraphs.delete(id);
        }
        if (this.#closed) return;
        for (const id of abandoned) {
          this.#jobs.delete(id);
          const unpublished = this.#dispatch.omit(id);
          options.onEffect?.({type: "capture-abandoned", id});
          if (unpublished) void this.#recoverAbandoned(id);
        }
      },
    });
    this.#graphs.add(graph);
    if (this.#meterPolicy) graph.input({type: "meter-policy", ...this.#meterPolicy});
    if (this.#segmentUploadEnabled) graph.input({type: "segment-policy", enabled: true});
    return graph;
  }

  // Graphs made later start from the policy already sent.
  meterPolicy(policy) {
    this.#meterPolicy = {...this.#meterPolicy, ...policy};
    for (const graph of this.#graphs) graph.input({type: "meter-policy", ...policy});
  }

  resetTurnChecks() {
    this.#breaker = {failures: 0, retryAt: 0, trial: false};
  }

  setPeer(peer) {
    if (peer && peer.lease !== this.#peer?.lease) this.resetTurnChecks();
    if (peer?.lease !== this.#peer?.lease) this.#clearBackpressureRetry();
    this.#peer = peer;
    this.#dispatch.setPeer(peer);
    this.pump();
  }

  bind(owner, session) {
    // A peer set before its conversation was named carries the name too, as the dispatcher's does.
    if (typeof session === "string" && session && this.#peer?.session === null && this.#peer.owner === owner) {
      this.#peer = {...this.#peer, session};
    }
    this.#dispatch.bind(owner, session);
    for (const graph of this.#graphs) graph.input({type: "bind-session", owner, session});
  }

  ack(reply, lease) {
    if (this.#dispatch.ack(reply, lease)) {
      this.pump();
      return true;
    }
    if (!this.#joined && this.#peer?.lease === lease && this.#peer.session === reply.session_id
      && reply.type === "audio_turn_ack" && reply.status === "accepted" && reply.acceptance === "durable_audio") {
      this.#rememberReceipt(reply.session_id, reply.turn_id);
    }
    return false;
  }

  intake(session, id) {
    if (!this.#joined) this.#rememberReceipt(session, id);
    return this.#dispatch.intake(session, id);
  }

  #rememberReceipt(session, id) {
    if (typeof session !== "string" || !session || typeof id !== "string" || !id) return;
    const sessions = this.#earlyReceipts.get(id) ?? new Set();
    sessions.add(session);
    this.#earlyReceipts.set(id, sessions);
  }

  pendingEndIds(lease) { return this.#dispatch.pendingEndIds(lease); }

  disarm(id) { this.#dispatch.disarm(id); }

  closeOpening(id) { return this.#dispatch.closeOpening(id); }

  retry(id, manual) { return this.#dispatch.retry(id, manual); }

  letOthersPass(id) { if (this.#dispatch.letOthersPass(id)) this.pump(); }

  blocksRecovery(id, record, waitingForReplay) {
    return this.#dispatch.blocksRecovery(id, record, waitingForReplay);
  }

  draining(id) { return this.#dispatch.draining(id); }

  allowPosts(lease) { this.#dispatch.allowPosts(lease); }

  allowStream(lease, capabilities, stored) { this.#dispatch.allowStream(lease, capabilities, stored); }

  noteStored(session) {
    this.#dispatch.noteStored(session);
    this.pump();
  }

  stopPosting() { this.#dispatch.stopPosting(); }

  expire(id) {
    if (this.#dispatch.expire(id)) this.pump();
  }

  async discardPublication(id, session) {
    if (!await this.#store.discardPublication(id, session)) return false;
    this.#dispatch.discard(id, session);
    this.pump();
    return true;
  }

  // Accepted over HTTP: settled as an acknowledgement would settle it.
  async delivered(intent) {
    const saved = await this.#store.acceptPublication(intent);
    this.#dispatch.discard(intent.id, intent.session);
    this.pump();
    return saved;
  }

  reserveLegacy(route) { return this.#dispatch.reserveLegacy(route); }

  sendLegacy(message, lease) { return this.#dispatch.sendLegacy(message, lease); }

  settleLegacy(id) { return this.#dispatch.settleLegacy(id); }

  abandonLegacy(id) { return this.#dispatch.abandonLegacy(id); }

  sendRecovery(selection) {
    if (!selection || this.#closed || !this.#store.hasCombined(selection)
      || selection.session !== this.#route().session) return Promise.resolve(false);
    const {turnId: id} = selection;
    const existing = this.#combined.get(id);
    if (existing) return existing.staged;
    const job = {selection, intent: null, sent: false};
    this.#combined.set(id, job);
    job.staged = this.#stageCombined(job);
    return job.staged;
  }

  async #stageCombined(job) {
    const {selection} = job;
    const {turnId: id} = selection;
    if (await this.ready && !this.#closed && this.#store.hasCombined(selection)) {
      this.#dispatch.reserve({...selection, id, live: false});
      const ordinal = this.#dispatch.ordinal(id);
      if (ordinal) {
        const intent = {...selection, id, ordinal, revision: 0};
        job.intent = selection.memoryOnly ? intent : await this.#store.stagePublication(intent);
        if (!this.#closed && job.intent && this.#store.hasCombined(selection)) {
          this.pump();
          return true;
        }
      }
    }
    this.#combined.delete(id);
    this.#dispatch.omit(id);
    return false;
  }

  pump() {
    if (this.#closed) return;
    this.#dispatch.pump();
    for (const [id, job] of this.#combined) {
      if (job.sent) continue;
      if (!this.#store.hasCombined(job.selection)) {
        this.#combined.delete(id);
        this.#dispatch.omit(id, {unattemptedExplicit: true});
      } else if (job.intent && job.intent.session === this.#route().session) {
        job.sent = this.#dispatch.publish(job.intent) || this.#dispatch.resumeExplicit(job.intent);
      }
    }
    for (const graph of this.#graphs) graph.retryPublications();
  }

  #effect(graph, effect, streamCapture) {
    switch (effect.type) {
      case "segment-ready": {
        this.#dispatch.cancelProvisional(effect.id);
        break;
      }
      case "publication": {
        const job = {graph, effect, streamCapture, intent: null};
        this.#jobs.set(effect.id, job);
        if (this.#dispatch.blockedByPrior(effect)) graph.waitForTransport(effect, this.#resolutionBudgetMs);
        if (this.#joined) void this.#stage(job);
        break;
      }
      case "draft":
      case "overlap": {
        const onset = this.#dispatch.captureOnset(effect.id);
        const captureMode = this.#dispatch.captureMode(effect.id);
        const kept = this.#store.retain({
          ...effect, ...(onset ? {onset} : {}), ...(captureMode ? {captureMode} : {}),
        });
        if (effect.type === "overlap") {
          if (kept) this.#cardGraphs.set(effect.id, graph);
          else graph.releaseCard(effect.id);
        }
        const ids = effect.ids ?? [effect.id];
        if (kept && wasReleased({effect}) && !effect.segmentFault) this.#handOver(ids);
        else this.#omit(ids);
        break;
      }
      case "discarded":
        this.#store.discard(effect.id);
        this.#omit(effect.ids ?? [effect.id]);
        break;
      case "not-recorded":
        if (["sender_not_ready", "no_sound", "unproved_capture"].includes(effect.reason)) this.#store.discard(effect.id);
        this.#omit([effect.id]);
        break;
      case "refused":
        this.#omit([effect.id]);
        break;
      case "sealed": this.#jobs.delete(effect.id); break;
      case "turn-check": void this.#answerTurnCheck(graph, effect); break;
      case "turn-check-cancel": this.#turnChecks.get(graph)?.get(effect.checkId)?.abort(effect.expired ? "timeout" : "abort"); break;
    }
    this.#onEffect(effect);
  }

  async #answerTurnCheck(graph, effect) {
    const {id, checkId} = effect;
    const started = performance.now();
    const breaker = this.#breaker;
    let result = failedTurnCheck("circuit_open");
    if (!breaker.trial && started >= breaker.retryAt) {
      breaker.trial = breaker.failures >= 2;
      result = await this.#requestTurnCheck(graph, effect);
      breaker.trial = false;
      if (breaker === this.#breaker) {
        if (result.provenance === "model" || result.provenance === "legacy") this.resetTurnChecks();
        else if (result.provenance !== "abort" && ++breaker.failures >= 2) breaker.retryAt = performance.now() + 15_000;
      }
    }
    if (!this.#graphs.has(graph)) return;
    graph.answerTurnCheck({type: "turn-check-result", id, checkId, ...result});
    this.#onEffect({type: "turn-check-finished", provenance: result.provenance, durationMs: performance.now() - started});
  }

  async #requestTurnCheck(graph, {id, checkId, pcm, timeoutMs, streamSpan}) {
    const checks = this.#turnChecks.get(graph) ?? new Map();
    this.#turnChecks.set(graph, checks);
    const request = new AbortController();
    checks.set(checkId, request);
    const inBand = streamSpan ? signal => this.#dispatch.pauseCheck(id, checkId, streamSpan, signal) : null;
    const result = await turnDecisionWithProvenance(this.#checkTurn, pcm, timeoutMs, request, {inBand});
    checks.delete(checkId);
    if (!checks.size) this.#turnChecks.delete(graph);
    return request.signal.reason === "timeout" ? failedTurnCheck("timeout") : result;
  }

  #releaseCard(id) {
    const graph = this.#cardGraphs.get(id);
    if (this.#cardGraphs.delete(id)) graph.releaseCard(id);
  }

  #handOver(ids) {
    for (const id of ids) {
      this.#jobs.delete(id);
      if (this.#dispatch.handOver(id)) this.#handedOver.add(id);
      else this.#dispatch.omit(id);
    }
  }

  // Delivered, or let go: nothing waits behind it any more.
  #settleHandedOver() {
    if (!this.#handedOver.size) return;
    const kept = new Set(this.#store.items().flatMap(({record}) => record.ids));
    for (const id of this.#handedOver) {
      if (kept.has(id)) continue;
      this.#handedOver.delete(id);
      this.#dispatch.omit(id);
    }
  }

  #omit(ids) {
    for (const id of ids) {
      this.#jobs.delete(id);
      this.#dispatch.omit(id);
    }
  }

  async #recoverAbandoned(id) {
    const discarded = this.#store.wasDiscarded(id);
    const pending = this.#checkpointWrites.get(id);
    if (pending) await Promise.allSettled(pending);
    const checkpoint = await this.#store.recoverCheckpoint(id);
    if (this.#closed || discarded || checkpoint && this.#store.wasDiscarded(id)) return;
    if (checkpoint) this.#store.retain(checkpoint);
    else if (!this.#store.hasResendableRecovery(id)) {
      this.#onEffect({type: "not-recorded", id, reason: "missing_worker_result"});
    }
  }

  async #stage(job) {
    const {effect, graph} = job;
    if (this.#store.storageState === "lost") {
      graph.retainPublication(effect);
      return;
    }
    const ordinal = this.#dispatch.ordinal(effect.id);
    if (!ordinal || !effect.session || !graph.canPublish(effect)) return;
    const {id, owner, session, revision, rate, pcm, persona, accountId, segmentCount} = effect;
    if (segmentCount > 0) this.#dispatch.cancelProvisional(id);
    const onset = this.#dispatch.captureOnset(id);
    const captureMode = this.#dispatch.captureMode(id);
    const candidate = {id, owner, session, ordinal, revision, rate, pcm, persona, accountId, createdAt: effect.createdAt ?? Date.now(),
      ...(segmentCount > 0 ? {segmentCount} : {}),
      ...(onset ? {onset} : {}), ...(captureMode ? {captureMode} : {})};
    const intent = this.#store.storageState === "never-opened"
      ? {...candidate, digest: await pcmDigest(pcm), memoryOnly: true}
      : await this.#store.stagePublication(candidate);
    if (this.#closed || this.#jobs.get(id) !== job || !graph.canPublish(effect)) return;
    if (!intent) {
      this.#onEffect({type: "publication-storage-unavailable", id, session});
      return;
    }
    if (intent.memoryOnly) this.#onEffect({type: "memory-only-publication", id, session});
    job.intent = intent;
    if (this.#dispatch.blockedByPrior(intent)) graph.waitForTransport(effect, this.#resolutionBudgetMs);
    this.#onEffect({type: "publication-ready", id, session, owner});
    graph.retryPublications();
  }

  #publish(effect) {
    const job = this.#jobs.get(effect.id);
    if (!job?.intent || job.intent.revision !== effect.revision || !job.graph.canPublish(effect)) return false;
    const {source, first, nativeRate, replyMarks} = effect;
    const capture = this.#dispatch.canStream(effect.id) ? job.streamCapture?.() : undefined;
    return this.#dispatch.publish(job.intent, {capture, source, first, nativeRate, replyMarks});
  }

  #retryAfterBackpressure() {
    if (this.#closed || this.#backpressureRetry !== null) return;
    this.#backpressureRetry = setTimeout(() => {
      this.#backpressureRetry = null;
      this.pump();
    }, 50);
  }

  #clearBackpressureRetry() {
    clearTimeout(this.#backpressureRetry);
    this.#backpressureRetry = null;
  }

  #wireState(state) {
    if (["publication-failed", "publication-manual"].includes(state.type) && !state.memoryOnly) {
      void this.#store.failPublication(state.id, state.session, state.type === "publication-manual");
    } else if (state.type === "publication-retrying" && !state.memoryOnly) {
      void this.#store.resumePublication(state.id, state.session);
    } else if (state.type === "completed-end") {
      const card = this.#combined.get(state.id)?.selection.recoveryId;
      if (card) this.#releaseCard(card);
      queueMicrotask(() => this.#store.markRecoveryEnd(state.id));
    } else if (state.type === "attempted") {
      if (state.memoryOnly) this.#store.markMemoryPublicationAttempted(state.id);
      else void this.#store.markPublicationAttempted(state.id, state.revision, state.digest).then(saved => {
        this.#onEffect({type: "publication-attempt-recorded", id: state.id, saved});
      });
    } else if (state.type === "accepted" || state.type === "rejected") {
      this.#combined.delete(state.id);
      if (state.memoryOnly) this.#store.settleMemoryPublication(state.id);
      else void this.#store.acceptPublication(state).then(saved => {
        this.#onEffect({type: "publication-settled", id: state.id, saved});
      });
    }
    this.#onEffect(state);
    queueMicrotask(() => this.pump());
  }

  close() {
    this.#closed = true;
    this.#clearBackpressureRetry();
    this.#unsubscribe();
    this.#dispatch.setPeer(null);
    for (const graph of this.#graphs) graph.close();
    this.#graphs.clear();
    this.#jobs.clear();
    this.#cardGraphs.clear();
    this.#combined.clear();
    this.#earlyReceipts.clear();
  }
}
