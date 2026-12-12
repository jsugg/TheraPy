export function conservativeOnsetUs(lowerUs, upperUs) {
  if (!Number.isFinite(lowerUs) || !Number.isFinite(upperUs)
    || upperUs < lowerUs || upperUs - lowerUs > 250_000) return undefined;
  return Math.floor(lowerUs);
}

/* Both bounds use the worklet's corrected coordinate within one source epoch. */
export class FrameClock {
  #blocks = [];
  #origins = new Map();
  #invalidSources = new Set();
  #sequence = 0;
  #marks = new Map();

  constructor({epoch, rate, blockFrames = 128, periodMs = blockFrames * 1000 / rate}) {
    Object.assign(this, {epoch, rate, blockFrames, periodMs});
  }

  reset(epoch) {
    this.epoch = epoch;
    this.#blocks = [];
    this.#origins.clear();
    this.#marks.clear();
    this.#invalidSources.clear();
  }

  // Compatibility for diagnostic callers; page audio clocks never enter a bound.
  observe() { return true; }
  sample() { return false; }

  observeBlock({epoch, sourceEpoch = null, endFrame, arrivedMs, length}) {
    if (epoch !== this.epoch) return false;
    const previous = this.#blocks.findLast(row => row.sourceEpoch === sourceEpoch);
    if (!Number.isSafeInteger(endFrame) || endFrame < length || !Number.isFinite(arrivedMs)
      || !Number.isSafeInteger(length) || length <= 0
      || previous && (endFrame - length < previous.endFrame || arrivedMs < previous.arrivedMs)) {
      this.#invalidSources.add(sourceEpoch);
      return false;
    }
    this.blockFrames = length;
    const block = {sourceEpoch, firstFrame:endFrame-length, endFrame, arrivedMs};
    if (!this.#origins.has(sourceEpoch)) this.#origins.set(sourceEpoch,block);
    this.#blocks.push(block);
    for (const pending of this.#marks.values()) {
      if (pending.mapping.sourceEpoch === sourceEpoch) {
        const first = this.#origins.get(sourceEpoch);
        if (!pending.mapping.openingObserved && !Number.isFinite(pending.mapping.firstBlockWaitMs)) {
          pending.mapping.firstBlockWaitMs = Math.max(0, first.arrivedMs - pending.eventMs);
        }
        if (!pending.mapping.lowerKnown) Object.assign(pending.mapping,{frameLow:first.firstFrame,lowerKnown:true});
      }
    }
    if (this.#blocks.length > 2048) this.#blocks.shift();
    return true;
  }

  map(eventMs, {markId = `${this.epoch}:mark:${++this.#sequence}`, sourceEpoch = null, postedMs = null} = {}) {
    if (this.#marks.has(markId)) return this.#marks.get(markId).mapping;
    const result = {epoch:this.epoch,sourceEpoch,markId,rate:this.rate,blockFrames:this.blockFrames,
      observationPeriodMs:this.periodMs,mappingValid:false};
    if (this.#invalidSources.has(sourceEpoch) || !Number.isFinite(eventMs)) return {...result,reason:'frame-pair-inconsistent'};
    const blocks = this.#blocks.filter(row => row.sourceEpoch === sourceEpoch);
    const lower = blocks.findLast(row => row.arrivedMs < eventMs) ?? this.#origins.get(sourceEpoch);
    const openingObserved = !!lower && lower.arrivedMs < eventMs;
    const mapping = {...result,frameLow:lower?.firstFrame ?? 0,lowerKnown:!!lower,mappingPending:true,openingObserved,
      ...(!openingObserved && lower ? {firstBlockWaitMs:Math.max(0,lower.arrivedMs-eventMs)} : {})};
    this.#marks.set(markId,{mapping,eventMs,postedMs});
    return mapping;
  }

  receipt({markId, epoch, sourceEpoch = null, frame, arrivedMs, postedMs}) {
    const pending = this.#marks.get(markId);
    if (!pending?.mapping.mappingPending || epoch !== this.epoch || sourceEpoch !== pending.mapping.sourceEpoch) return null;
    const first = this.#origins.get(sourceEpoch);
    const result = {...pending.mapping,mappingPending:false,
      ...(!pending.mapping.lowerKnown && first ? {frameLow:first.firstFrame,lowerKnown:true} : {})};
    let mapping;
    if (!Number.isSafeInteger(frame) || frame < 0 || this.#invalidSources.has(sourceEpoch)) mapping = {...result,reason:'frame-pair-inconsistent'};
    else if (!result.lowerKnown) mapping = {...result,reason:'frame-opening-unobserved'};
    else {
      const frameLow = result.frameLow, frameHigh = frame;
      if (frameLow > frameHigh) mapping = {...result,reason:'frame-pair-inconsistent'};
      else mapping = {...result,mappingValid:true,frameHigh,widthFrames:frameHigh-frameLow,pairingId:`${this.epoch}:${markId}`};
    }
    const post = postedMs ?? pending.postedMs;
    if (Number.isFinite(post) && Number.isFinite(arrivedMs)) mapping.waitMs = arrivedMs - post;
    pending.mapping = mapping;
    return mapping;
  }

  forget(markId) { this.#marks.delete(markId); }
}
