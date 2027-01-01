/* capture-v62. Apply worker results and journal the dock's keyed input. */
import {InputJournal} from "./input-journal.js";
import {PCM_TRANSFER_SAMPLES, mapEffectPcm} from "./pcm-transfer.js";

export class CaptureSession {
  #worker;
  #journal;
  #route;
  #admit;
  #onEffect;
  #publish;
  #checkpoint;
  #epoch = crypto.randomUUID();
  #closed = false;
  #receiving = null;
  #source = null;
  #counters = new Map();
  #proposals = new Map();

  constructor({worker, route, admit, onEffect, publish, checkpoint = null, requestFrame, timeOriginMs, tailUs = null}) {
    this.#worker = worker;
    this.#route = route;
    this.#admit = admit;
    this.#onEffect = onEffect;
    this.#publish = publish;
    this.#checkpoint = checkpoint;
    this.#journal = new InputJournal({post: input => this.#post(input), requestFrame,
      ...(timeOriginMs === undefined ? {} : {timeOriginMs})});
    if (tailUs !== null) this.#journal.setTail(tailUs);
    worker.addEventListener("message", this.#receive);
    worker.addEventListener("error", this.#workerError);
    worker.addEventListener("messageerror", this.#workerError);
    if (checkpoint) this.#post({type: "enable-checkpoints"});
  }

  input(event) {
    const {id, type} = event;
    if (["meter-policy", "turn-check-result", "frame-mapping", "render-enable-receipt", "native-block", "native-end",
      "stream-capture", "flush-checkpoints"].includes(type)) {
      this.#post(event);
      return;
    }
    if (type === "arm" || type === "late-input") {
      this.sampleCounter(this.#source);
    } else if (["release", "cancel", "draft", "interrupt"].includes(type)) {
      for (const source of this.#counters.keys()) this.sampleCounter(source);
    }
    if (type === "arm" || type === "late-input") {
      const {owner, session, persona, accountId} = this.#route();
      this.#journal.record({...event, owner, session, persona, accountId});
      return;
    }
    this.#journal.record(event);
    if (type === "promote") {
      void this.#resolveAdmission(id, event.mode);
    }
  }

  async #resolveAdmission(id, mode) {
    let granted;
    try {
      granted = await this.#admit({id, mode}) === true;
    } catch {
      granted = false;
    }
    if (!this.#closed) {
      this.#journal.record({type: "policy", id, granted, atUs: (performance.timeOrigin + performance.now()) * 1000});
    }
  }

  releaseCard(id) { this.#post({type: "release-card", id}); }

  evidence(bounds) { this.#journal.evidence(bounds); }

  refuseClock() { this.#journal.refuseClock(); }

  get revision() { return this.#journal.revision; }

  attach(source, readable, readCounter, metadata = {}, transfer = []) {
    this.#source = source;
    const discardedFrames = this.#readDiscardedFrames(readCounter);
    if (discardedFrames !== null) {
      this.#counters.set(source, {read: readCounter, last: discardedFrames, readThroughUs: null});
    }
    this.#post({type: "attach", source, readable, discardedFrames, atUs: this.#nowUs(),
      epoch: `${this.#epoch}:${source}`, ...metadata}, readable ? [readable, ...transfer] : transfer);
  }

  detach(source) {
    this.sampleCounter(source);
    this.#counters.delete(source);
    if (this.#source === source) this.#source = null;
    this.#post({type: "detach", source});
  }

  #nowUs() { return (performance.timeOrigin + performance.now()) * 1000; }

  #readDiscardedFrames(read) {
    try {
      const count = read?.();
      return Number.isSafeInteger(count) && count >= 0 ? count : null;
    } catch {
      return null;
    }
  }

  sampleCounter(source, readThroughUs = null, cut = null) {
    const counter = this.#counters.get(source);
    if (!counter) return;
    if (Number.isFinite(readThroughUs)) {
      counter.readThroughUs = Math.max(counter.readThroughUs ?? -Infinity, readThroughUs);
    }
    const discardedFrames = this.#readDiscardedFrames(counter.read);
    const event = {type: "discard-counter", source, discardedFrames,
      atUs: this.#nowUs(), readThroughUs: counter.readThroughUs};
    if (discardedFrames !== counter.last) {
      this.#journal.record(event);
      counter.last = discardedFrames;
    }
    // A cut receipt carries the revision the worker requested. A changed
    // counter above invalidates it, so the worker asks again at the new revision.
    this.#post(cut ? {...event, id: cut.id, revisionAtCut: cut.revisionAtCut} : event);
  }

  canPublish(effect) { return !this.#closed && this.#journal.canPublish(effect); }

  waitForTransport(effect, timeoutMs) {
    if (this.canPublish(effect)) this.#post({type: "wait-for-transport", id: effect.id, timeoutMs});
  }

  retainPublication(proposal) {
    this.#checkCounter(proposal);
    if (!this.canPublish(proposal)) return false;
    this.#proposals.delete(proposal.id);
    return this.#journal.commitCut(proposal, "retain-publication");
  }

  #checkCounter(proposal) {
    const counter = this.#counters.get(proposal.source);
    if (counter && this.#readDiscardedFrames(counter.read) !== proposal.discardedAtCut) {
      this.sampleCounter(proposal.source);
    }
  }

  retryPublications() {
    for (const [id, proposal] of this.#proposals) {
      this.#checkCounter(proposal);
      if (!this.canPublish(proposal) || this.#journal.publish(proposal, this.#publish)) this.#proposals.delete(id);
    }
  }

  close() {
    if (this.#closed) return;
    this.#closed = true;
    this.#journal.close();
    this.#proposals.clear();
    this.#counters.clear();
    this.#receiving = null;
    this.#worker.removeEventListener("message", this.#receive);
    this.#worker.removeEventListener("error", this.#workerError);
    this.#worker.removeEventListener("messageerror", this.#workerError);
    this.#worker.terminate();
  }

  #post(input, transfer = []) {
    if (!this.#closed) this.#worker.postMessage(input, transfer);
  }

  #workerError = () => this.#onEffect({type: "fault", reason: "worker_error"});

  #receive = ({data: message}) => {
    try {
      switch (message.type) {
        case "native-eof": this.#post({type:"native-eof-ack", source:message.source}); break;
        case "effect": this.#apply(message.effect); break;
        case "effect-start": this.#beginEffect(message); break;
        case "pcm": this.#receivePcm(message); break;
        case "effect-end": this.#finishEffect(message.id); break;
        case "stream-pcm": this.#onEffect({type: "stream-pcm", ...message.effect}); break;
        case "stream-invalid": this.#onEffect({type: "stream-invalid", id: message.id}); break;
      }
    } catch {
      this.#onEffect({type: "fault", reason: "invalid_worker_effect"});
    }
  };

  #beginEffect({id, effect}) {
    if (this.#receiving) throw new Error("unexpected capture result");
    const parts = [];
    const result = mapEffectPcm(effect, ({length}) => {
      const pcm = new Int16Array(length);
      parts.push({pcm, received: 0});
      return pcm;
    });
    this.#receiving = {id, result, parts};
  }

  #receivePcm({id, part, offset, pcm}) {
    const active = this.#receiving;
    if (!active || active.id !== id) return;
    const span = active.parts[part];
    if (!span || span.received !== offset
      || !(pcm instanceof Int16Array) || !pcm.length || pcm.length > PCM_TRANSFER_SAMPLES
      || offset + pcm.length > span.pcm.length) throw new Error("unexpected capture PCM");
    span.pcm.set(pcm, offset);
    span.received += pcm.length;
    this.#post({type: "pcm-accepted", id});
  }

  #finishEffect(id) {
    const active = this.#receiving;
    if (!active || active.id !== id) return;
    this.#receiving = null;
    if (active.parts.some(part => part.received !== part.pcm.length)) {
      throw new Error("incomplete capture result");
    }
    this.#apply(active.result);
  }

  #apply(effect) {
    if (effect.type === "check-discard-counter") {
      this.sampleCounter(effect.source, effect.readThroughUs, effect);
      return;
    }
    if (effect.type === "checkpoint") {
      void this.#commitCheckpoint(effect);
      return;
    }
    if (effect.type === "level") {
      this.sampleCounter(effect.source, effect.readThroughUs);
      this.#post({type: "level-accepted", source: effect.source});
      if (effect.source !== this.#source) return;
    }
    if (effect.type === "source-ended") this.sampleCounter(effect.source);
    if ((effect.type === "detector" || effect.type === "calibration-width") && effect.source !== this.#source) return;
    if (effect.type === "diagnostic" && effect.name === "capture.successor_after_publish") {
      const {deliveryDelayUs, contestedWidthUs, zoneWidthUs} = effect;
      if ([deliveryDelayUs, contestedWidthUs, zoneWidthUs].every(value => Number.isFinite(value) && value >= 0)) {
        performance.mark("capture.successor_after_publish",
          {detail: {deliveryDelayUs, contestedWidthUs, zoneWidthUs}});
      }
    }
    if (effect.type === "diagnostic" && effect.name === "capture.continuity") {
      const {continuity, discardedFrames, gaps, labelGapUs} = effect;
      performance.mark("capture.continuity", {detail: {continuity, discardedFrames, gaps,
        ...(labelGapUs === undefined ? {} : {labelGapUs})}});
    }
    if (effect.type === "publication") {
      if (!this.canPublish(effect)) return;
      this.#proposals.set(effect.id, effect);
      this.#onEffect(effect);
      this.retryPublications();
      return;
    }
    if (["sealed", "draft", "discarded", "overlap", "not-recorded", "refused"].includes(effect.type)) {
      for (const id of effect.ids ?? [effect.id]) {
        this.#journal.settle(id);
        this.#proposals.delete(id);
      }
    }
    this.#onEffect(effect);
  }

  async #commitCheckpoint(effect) {
    let committed = false;
    try { committed = await this.#checkpoint?.(effect) === true; }
    catch { /* The next checkpoint can retry from the last durable sample. */ }
    this.#post({type: "checkpoint-ack", id: effect.id, checkpointRevision: effect.revision, committed});
  }
}
