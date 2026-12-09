/* Capture-time boundaries, independent of reader scheduling.
 *
 * AudioData timestamps and page gestures use different clock origins. A source
 * accepts an independently measured interval for their offset. Start admission
 * uses its lower endpoint; stop confirmation uses its upper endpoint. Reads,
 * elapsed waits and an apparently stable backlog cannot supply that evidence.
 * A usable interval plus one source frame must fit the boundary margin, so all
 * pressed audio fits without extending pre-roll before that margin.
 *
 * Runs retain records until their start can be classified. Confirmed completion
 * requires reading a frame across the stop boundary; a pending read is never a
 * producer watermark. EOF closes a source, while existing safety limits return
 * explicit uncertainty. Unclassified source history is never emitted as owned
 * turn PCM. Successors retain the predecessor's frame identity and source, so
 * their captured frames remain ordered without overlap.
 */

export const BOUNDARY_MARGIN_MS = 100;
// The calibration source delivers 160 samples at 16 kHz.
export const LOGICAL_FRAME_US = 10_000;
// Long enough for a successor to look back across a stall the queue absorbs.
export const IDLE_WINDOW_MS = 10_100;
export const CONFIRMATION_TIMEOUT_MS = 2000;
// Ends a tail whose reader never goes idle; below the ring's reach less M.
export const TAIL_HARD_CAP_MS = 11_000;
// A discontinuity is a gap above 1.5 frames; WebAudio sources jitter by ~4 ms.
export const GAP_FRAME_RATIO = 1.5;
// Bounds the idle ring of a reader that never catches up (queue holds 10 s).
export const MAX_RING_US = 12_000_000;
// How many of a run's last kept frames its report names.
const KEPT_REPORTED = 4;

function requireFinite(value, name) {
  if (!Number.isFinite(value)) throw new TypeError(`${name} must be finite`);
  return value;
}

export class CaptureClock {
  constructor(evidence = null) {
    this.lowerUs = Number.NEGATIVE_INFINITY;
    this.offsetUs = Number.POSITIVE_INFINITY;
    this.contradictory = false;
    if (evidence !== null) this.setEvidence(evidence);
  }

  get observed() {
    return !this.contradictory && Number.isFinite(this.lowerUs)
      && Number.isFinite(this.offsetUs);
  }

  get widthUs() {
    return this.observed ? this.offsetUs - this.lowerUs : Number.POSITIVE_INFINITY;
  }

  // Only independent producer-clock evidence can authorize a mapping. Read
  // latency, including a perfectly steady backlog, supplies no lower bound.
  setEvidence({ lowerUs, upperUs }) {
    requireFinite(lowerUs, "lowerUs");
    requireFinite(upperUs, "upperUs");
    if (this.contradictory) return false;
    const lower = Math.max(this.lowerUs, lowerUs);
    const upper = Math.min(this.offsetUs, upperUs);
    if (lower > upper) {
      this.contradictory = true;
      return false;
    }
    this.lowerUs = lower;
    this.offsetUs = upper;
    return true;
  }

  map(timestampUs) {
    if (!this.observed) throw new Error("capture clock has no observations");
    return requireFinite(timestampUs, "timestampUs") + this.offsetUs;
  }
}

// One source's continuous frame history: the clock, whether it is anchored,
// the idle ring every run looks back into, and the last frame read.
export class SourceTimeline {
  constructor({
    clockEvidence = null,
    clock = new CaptureClock(clockEvidence),
  } = {}) {
    this.clock = clock;
    this.ring = [];
    this.ringUs = 0;
    this.anchorWindow = [];
    this.lastRecord = null;
    this.maxDurationUs = 0;
    this.idleAtMs = Number.NEGATIVE_INFINITY;
    this.idleThroughMs = Number.NEGATIVE_INFINITY;
    this.firstTimestampsUs = []; // the source's first two frames, as reported
    this.firstDurationsUs = [];
  }

  get lastDurationUs() {
    return this.lastRecord?.durationUs ?? 0;
  }

  get anchored() {
    return this.clock.observed
      && this.clock.widthUs + this.maxDurationUs <= BOUNDARY_MARGIN_MS * 1000;
  }

  observeFrame({
    timestampUs, durationUs, readAtUs, waited = false,
    supportStartUs = timestampUs, supportEndUs = timestampUs + durationUs,
  }, payload) {
    requireFinite(durationUs, "durationUs");
    if (durationUs <= 0) throw new RangeError("durationUs must be positive");
    requireFinite(timestampUs, "timestampUs");
    requireFinite(readAtUs, "readAtUs");
    requireFinite(supportStartUs, "supportStartUs");
    requireFinite(supportEndUs, "supportEndUs");
    if (supportStartUs > supportEndUs) throw new RangeError("input support is reversed");
    this.maxDurationUs = Math.max(this.maxDurationUs, durationUs);
    const record = { timestampUs, durationUs, payload, supportStartUs, supportEndUs,
      recoveryEligible: true };
    if (this.firstTimestampsUs.length < 2) {
      this.firstTimestampsUs.push(timestampUs);
      this.firstDurationsUs.push(durationUs);
    }
    this.ring.push(record);
    this.ringUs += durationUs;
    this.lastRecord = record;
    // History is bounded in source time, never by the worker's epoch or a
    // claim that a pending read proves the native queue empty.
    while (this.ring.length && this.ringUs > MAX_RING_US) {
      this.ringUs -= this.ring.shift().durationUs;
    }
    return record;
  }

  // What a converter still owed for frames already read, placed right after the
  // last of them. It leaves the clock alone: nothing new was captured.
  observeTail(durationUs, payload) {
    const last = this.lastRecord;
    if (!last || !(requireFinite(durationUs, "durationUs") > 0)) return null;
    const timestampUs = last.timestampUs + last.durationUs;
    const record = { timestampUs, durationUs, payload, recoveryEligible: false };
    this.ring.push(record);
    this.ringUs += durationUs;
    return record;
  }

  // Consumer inactivity selects the shorter uncertainty deadline only. It says
  // nothing about queued native frames or producer completion.
  observeIdle(sinceMs, throughMs = sinceMs) {
    if (requireFinite(sinceMs, "sinceMs") > this.idleAtMs) this.idleAtMs = sinceMs;
    if (requireFinite(throughMs, "throughMs") > this.idleThroughMs) {
      this.idleThroughMs = throughMs;
    }
  }

  lastReadMappedStartUs() {
    return this.lastRecord && this.clock.observed
      ? this.clock.map(this.lastRecord.timestampUs)
      : Number.NEGATIVE_INFINITY;
  }

  mappedStartUs(record) {
    return this.clock.map(record.timestampUs);
  }

  mappedEndUs(record) {
    return this.clock.map(record.timestampUs) + record.durationUs;
  }

  snapshot() {
    return this.ring.slice();
  }

}

// One run's window over a source: held frames until its boundaries can be
// classified, then released in order through `advance`.
export class CaptureRunWindow {
  constructor({
    run,
    atMs,
    receivedAtMs,
    pressAtMs = atMs,
    marginMs = BOUNDARY_MARGIN_MS,
    confirmationTimeoutMs = CONFIRMATION_TIMEOUT_MS,
    hardCapMs = TAIL_HARD_CAP_MS,
  }) {
    this.run = run;
    this.startAtMs = requireFinite(atMs, "atMs");
    this.pressAtMs = requireFinite(pressAtMs, "pressAtMs");
    this.startReceivedAtMs = requireFinite(receivedAtMs, "receivedAtMs");
    this.marginMs = requireFinite(marginMs, "marginMs");
    this.confirmationTimeoutMs = requireFinite(
      confirmationTimeoutMs,
      "confirmationTimeoutMs",
    );
    this.hardCapMs = requireFinite(hardCapMs, "hardCapMs");
    this.timeline = null;
    this.pending = [];
    this.startResolved = false;
    this.startPassed = false;
    this.notBeforeMs = null;
    this.after = null;
    this.successor = null;
    this.ownershipUnconfirmed = false;
    this.preserveStartUncertainty = false;
    this.notAfterTimestampUs = null;
    this.stop = null;
    this.sourceEnded = false;
    this.lastEmitted = null;
    this.emittedSupportEndUs = -Infinity;
    this.gaps = 0;
    this.complete = false;
    // Reported with the run's tail: what its start boundary judged and dropped.
    this.droppedAtStart = 0;
    this.firstRecord = null;
    // How the tail completed: "data", "idle", "idle-timeout", "cap" or "ended".
    this.tailBy = null;
    // Reported, never decided on: the last frames kept, in a fixed ring so the
    // read path allocates nothing for it, and what the cut saw (`#reportCut`).
    this.recentKept = new Array(KEPT_REPORTED).fill(null);
    this.keptCount = 0;
    this.cutReport = null;
  }

  bind(timeline) {
    if (this.timeline) throw new Error("capture run is already bound");
    this.timeline = timeline;
    this.pending = timeline.snapshot();
  }

  // The run still stopping that this one succeeds: an open window, or the
  // `{timeline, lastTimestampUs}` a completed one left behind.
  follow(after, fence = true) {
    this.after = after;
    if (fence && after instanceof CaptureRunWindow) after.successor = this;
  }

  offer(record) {
    if (!this.complete) this.pending.push(record);
  }

  // `discard`: the page drops this run's audio, so it owns nothing.
  requestStop({ atMs, receivedAtMs, stop = null, awaitSeal = false, discard = false }) {
    this.stop = {
      atMs: requireFinite(atMs, "atMs"),
      receivedAtMs: requireFinite(receivedAtMs, "receivedAtMs"),
      sequence: stop,
      sealed: !awaitSeal,
      discard,
      nextPressAt: null,
    };
  }

  sealStop(nextPressAt) {
    if (!this.stop || this.complete) return;
    this.stop.sealed = true;
    this.stop.nextPressAt = nextPressAt === null ? null : requireFinite(nextPressAt, "nextPressAt");
  }

  // The usual cut includes the margin and can retain a last block crossing it.
  get sealAtMs() {
    return this.stop.atMs + this.marginMs + LOGICAL_FRAME_US / 1000;
  }

  endSource() {
    this.sourceEnded = true;
  }

  get frameMs() {
    return (this.timeline?.lastDurationUs || 10_000) / 1000;
  }

  // Terminal salvage, never normal clock authority or proof of completeness.
  // A payload's entire input support must fit inside the gesture under every
  // offset in the supplied interval. Converter tails have no such attribution.
  recoverInterior({ lowerUs, upperUs, atMs, notBeforeMs = this.startAtMs }) {
    requireFinite(lowerUs, "lowerUs");
    requireFinite(upperUs, "upperUs");
    requireFinite(atMs, "atMs");
    requireFinite(notBeforeMs, "notBeforeMs");
    if (lowerUs > upperUs) throw new RangeError("capture interval is reversed");
    if (this.complete) return [];
    const afterUs = Math.max(this.#predecessorLast()?.timestampUs ?? Number.NEGATIVE_INFINITY,
      this.lastEmitted?.timestampUs ?? Number.NEGATIVE_INFINITY);
    const startUs = Math.max(this.startAtMs, notBeforeMs) * 1000;
    const endUs = Math.min(this.stop?.atMs ?? atMs, atMs) * 1000;
    const clock = this.timeline?.clock;
    const coarseAfterStart = this.startPassed && (lowerUs < clock.lowerUs || upperUs > clock.offsetUs);
    const kept = coarseAfterStart ? [] : this.pending.filter((record) => (
      record.recoveryEligible
      && record.timestampUs > afterUs
      && record.supportStartUs + lowerUs >= startUs
      && record.supportEndUs + upperUs <= endUs
    ));
    this.complete = true;
    this.pending = [];
    for (const record of kept) this.#countGap(record);
    return kept.map(record => record.payload);
  }

  // Returns the payloads that may leave now and, once the run is complete, its
  // tail outcome. Frames are released strictly in read order.
  advance(nowMs) {
    requireFinite(nowMs, "nowMs");
    if (this.complete) return { emit: [], done: null };
    // A successor waits for its predecessor, whose last frame bounds its first.
    if (this.after instanceof CaptureRunWindow && !this.after.complete) {
      return { emit: [], done: null };
    }
    if (this.stop && !this.stop.sealed) {
      if (nowMs < this.stop.receivedAtMs + this.hardCapMs) return { emit: [], done: null };
      // With no page watermark, keep the possibly owned audio but never send it.
      this.sealStop(this.stop.atMs);
      this.ownershipUnconfirmed = true;
    }
    const timeline = this.timeline;
    const anchored = Boolean(timeline?.anchored);
    const tail = this.#tail(nowMs, anchored);
    // A run with no attached source and no records is a completed no-op, not
    // unclassified audio. This does not authorize an unknown source's history.
    if (tail === "ended" && timeline === null && this.pending.length === 0) {
      this.complete = true;
      return { emit: [], done: { tail, gaps: this.gaps, stop: this.stop.sequence } };
    }
    if (!this.startResolved && anchored) this.startResolved = true;
    if (!anchored || !this.startResolved || (this.stop && tail === null)) {
      // Retain unclassified records if evidence is merely late. A timeout is
      // not authority to clear them or to assign the idle history to a turn.
      if (tail !== null) {
        // EOF and consumer inactivity cannot resolve a still-pending clock.
        // Keep the records until independent evidence arrives or the existing
        // hard cap expires. A revoked clock cannot recover on this source.
        if (!timeline?.clock.contradictory && !anchored
          && nowMs < this.stop.receivedAtMs + this.hardCapMs) {
          return { emit: [], done: null };
        }
        this.complete = true;
        return { emit: [], done: { tail: "unconfirmed", gaps: this.gaps, stop: this.stop.sequence } };
      }
      return { emit: [], done: null };
    }
    let released = this.#passStart(this.pending);
    this.pending = [];
    let firstCut = null;
    if (tail !== null && timeline?.clock.observed) {
      const cut = this.#cutAt(released);
      if (cut >= 0) {
        firstCut = released[cut];
        released = released.slice(0, cut);
      }
    }
    for (const record of released) {
      this.#countGap(record);
      this.#keepRecent(record);
    }
    if (tail !== null) {
      this.complete = true;
      if (timeline?.clock.observed) this.cutReport = this.#reportCut(firstCut);
    }
    return {
      emit: released.map((record) => record.payload),
      done: tail === null ? null : {
        tail: this.ownershipUnconfirmed ? "unconfirmed" : tail,
        gaps: this.gaps, stop: this.stop.sequence,
      },
    };
  }

  #cutAt(records) {
    const timeline = this.timeline;
    if (this.emittedSupportEndUs + timeline.clock.offsetUs > this.sealAtMs * 1000) {
      // The reader overtook the stop command; the already-delivered prefix is draft-only.
      this.ownershipUnconfirmed = true;
    }
    const next = this.successor;
    const nextPress = this.stop.nextPressAt ?? (next?.timeline === timeline ? next.pressAtMs : null);
    if (nextPress !== null && nextPress >= this.stop.atMs && nextPress < this.sealAtMs) {
      const stopUs = this.stop.atMs * 1000;
      const pressUs = nextPress * 1000;
      const { lowerUs, offsetUs } = timeline.clock;
      // B owns from the first frame it may own. Anything still possibly A's stays
      // with A, and goes to manual review if B may own it too.
      const cut = records.findIndex(record => this.#supportEnd(record) + offsetUs > pressUs
        && (this.stop.discard || this.#supportStart(record) + lowerUs >= stopUs));
      if (this.emittedSupportEndUs + offsetUs > pressUs
        || records.some((record, index) => (
          (cut < 0 || index < cut) && this.#supportEnd(record) + offsetUs > pressUs
        ))) {
        this.ownershipUnconfirmed = true;
      }
      return cut;
    }
    return records.findIndex(record => timeline.mappedStartUs(record) >= (this.stop.atMs + this.marginMs) * 1000);
  }

  #supportStart(record) {
    return record.supportStartUs ?? record.timestampUs;
  }

  #supportEnd(record) {
    return record.supportEndUs ?? record.timestampUs + record.durationUs;
  }

  #tail(nowMs, anchored) {
    const by = this.#tailBy(nowMs, anchored);
    if (by !== null) this.tailBy = by;
    if (by === null) return null;
    if (by === "ended") return "ended";
    return by === "data" ? "confirmed" : "unconfirmed";
  }

  #tailBy(nowMs, anchored) {
    if (!this.stop) return null;
    const timeline = this.timeline;
    if (!timeline || this.sourceEnded) return "ended";
    if (anchored) {
      const stopUs = (this.stop.atMs + this.marginMs) * 1000;
      if (timeline.lastReadMappedStartUs() >= stopUs) return "data";
    }
    const deadlineMs = this.stop.receivedAtMs + this.confirmationTimeoutMs;
    if (timeline.idleThroughMs >= deadlineMs) return "idle-timeout";
    if (nowMs >= this.stop.receivedAtMs + this.hardCapMs) return "cap";
    return null;
  }

  // Drops what precedes this run until one frame passes; then all pass. A frame
  // passes at this run's own start boundary and, after a predecessor on the same
  // source, only after that predecessor's last frame: no overlap, and nothing
  // from before this run's own press.
  #passStart(records) {
    if (!this.timeline?.clock.observed) return [];
    const previous = this.after;
    const inWindow = previous?.timeline === this.timeline
      && Number.isFinite(previous.sealAtMs) && this.pressAtMs < previous.sealAtMs
      && this.pressAtMs >= previous.stop?.atMs;
    // After a discarded run, start at the first frame this press may own, whatever it kept.
    const discarded = inWindow && previous.stop.discard;
    const contested = inWindow && !previous.stop.discard;
    const strictStart = contested || discarded || this.preserveStartUncertainty;
    if (!strictStart && this.notBeforeMs !== null) {
      const { lowerUs } = this.timeline.clock;
      const cutoffUs = this.notBeforeMs * 1000;
      records = records.filter(record => record.supportStartUs + lowerUs >= cutoffUs);
    }
    if (this.startPassed) return records;
    const startUs = (this.startAtMs - this.marginMs) * 1000;
    // Read order, not timestamps: a source may stamp frames out of order.
    const last = discarded ? null : this.#predecessorLast();
    const fenced = new Set(last ? this.pending.slice(0, this.pending.indexOf(last) + 1) : []);
    if (!this.firstRecord && records.length) {
      this.firstRecord = {
        timestampUs: records[0].timestampUs,
        mappedEndUs: this.timeline.mappedEndUs(records[0]),
      };
    }
    const cutoffUs = Math.max(this.pressAtMs, this.notBeforeMs ?? -Infinity) * 1000;
    const first = records.findIndex((record) => !fenced.has(record) && (
      strictStart ? this.#supportEnd(record) + this.timeline.clock.offsetUs > cutoffUs
      // The earliest possible capture end must reach the pre-roll boundary.
      // Using the upper bound here would admit up to one interval too early.
      : record.timestampUs + record.durationUs + this.timeline.clock.lowerUs >= startUs
    ));
    this.droppedAtStart += first < 0 ? records.length : first;
    if (first < 0) return [];
    const { lowerUs, offsetUs } = this.timeline.clock;
    // Contested, the start is uncertain only if a frame this press may own may
    // also be the predecessor's, or was kept by it.
    const uncertain = this.preserveStartUncertainty
      ? this.#supportStart(records[first]) + lowerUs < cutoffUs
      : contested && records.some(record => (
        this.#supportEnd(record) + offsetUs > cutoffUs
        && (this.#supportStart(record) + lowerUs < previous.stop.atMs * 1000
          || fenced.has(record))));
    if (uncertain) {
      this.ownershipUnconfirmed = true;
    }
    this.startPassed = true;
    return records.slice(first);
  }

  // This run's held frames up to and including the predecessor's last kept one, found
  // by identity: a page-rendered track can stamp a frame later than the one read after
  // it, so a stamp comparison would hand the predecessor's tail to this run too.
  #predecessorFence() {
    const after = this.after;
    const last = after instanceof CaptureRunWindow ? after.lastEmitted : after?.lastRecord;
    if (!last || after.timeline !== this.timeline) return null;
    const index = this.pending.indexOf(last);
    return index < 0 ? null : new Set(this.pending.slice(0, index + 1));
  }

  // The last frame the predecessor kept, when it is on this source and still in
  // this run's own history; null to fall back to the start boundary.
  #predecessorLast() {
    const after = this.after;
    if (!after || after.timeline !== this.timeline) return null;
    // Frames can share a stamp, so a finished run hands over the record itself.
    const last = after instanceof CaptureRunWindow
      ? after.lastEmitted
      : after.lastRecord
        ?? this.pending.findLast((record) => record.timestampUs === after.lastTimestampUs) ?? null;
    return last && this.pending.includes(last) ? last : null;
  }

  #countGap(record) {
    const previous = this.lastEmitted;
    this.lastEmitted = record;
    this.emittedSupportEndUs = Math.max(this.emittedSupportEndUs, this.#supportEnd(record));
    if (!previous) return;
    const gapUs = record.timestampUs - (previous.timestampUs + previous.durationUs);
    if (gapUs > record.durationUs * GAP_FRAME_RATIO) this.gaps += 1;
  }

  #keepRecent(record) {
    this.recentKept[this.keptCount % KEPT_REPORTED] = record;
    this.keptCount += 1;
  }

  // What the cut saw, on the clock as it stood at the cut: the last frames kept,
  // oldest first, the first frame cut (null when none was), and how many kept
  // frames start at or past stop + M. Only a frame released before the stop
  // arrived, or an unanchored cut, keeps one.
  #reportCut(firstCut) {
    const timeline = this.timeline;
    const frame = (record) => ({
      timestampUs: record.timestampUs,
      mappedStartUs: timeline.mappedStartUs(record),
    });
    const kept = [];
    const oldest = Math.max(0, this.keptCount - KEPT_REPORTED);
    for (let index = oldest; index < this.keptCount; index += 1) {
      kept.push(frame(this.recentKept[index % KEPT_REPORTED]));
    }
    return {
      offsetUs: timeline.clock.offsetUs,
      kept,
      firstCut: firstCut ? frame(firstCut) : null,
      emittedPastStop: this.#keptPastStop(),
    };
  }

  // Walks the source's history back from this run's last kept frame; frames read
  // after it are skipped, and the walk ends at the first kept frame before stop + M.
  #keptPastStop() {
    const last = this.lastEmitted;
    if (!last) return 0;
    const stopUs = (this.stop.atMs + this.marginMs) * 1000;
    const ring = this.timeline.ring;
    let count = 0;
    for (let index = ring.length - 1; index >= 0; index -= 1) {
      const record = ring[index];
      if (record.timestampUs > last.timestampUs) continue;
      if (this.timeline.mappedStartUs(record) < stopUs) break;
      count += 1;
    }
    return count;
  }
}
