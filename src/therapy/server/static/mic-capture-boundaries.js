/* Where a capture run starts and stops, in capture time (pure; no worker APIs).
 *
 * The track-processor producer reads microphone frames from a deep queue that
 * can lag the press and the release by however long its worker was busy. So a
 * run is never cut at "whatever has been read when the command arrives": each
 * command carries the page's epoch time, and frames are classified by when they
 * were captured.
 *
 * Clock. `AudioData.timestamp` is a monotonic capture clock in microseconds,
 * not page-relative. The offset to the epoch clock is estimated as the smallest
 * (read time - timestamp) ever observed. A frame is always read after it was
 * captured, so the estimate is never below the true offset: a mapped time is
 * never EARLIER than the true capture time, and the estimate only decreases.
 *
 * Anchoring. Elapsed time proves nothing about the queue: a reader draining a
 * backlog can still wait on a busy thread. The data can: while a backlog drains,
 * every read lowers the estimate by about a frame, and once the reader keeps
 * pace it stops moving. The clock is anchored when it has held still across a
 * run of reads, one of which waited for capture. Anchored, mapping errs late by
 * at most one frame plus delivery latency.
 *
 * Why every remaining error can only over-include:
 * - Start drops frames whose mapped END is < start - M, and only until the first
 *   frame passes. Mapping errs late, so a frame captured after start - M always
 *   passes; the error can only keep extra room audio from before the press.
 * - Stop keeps frames whose mapped START is < stop + M, and only on an anchored
 *   clock, whose late error M (100 ms) covers; the error can only keep extra room
 *   audio after the release. Unanchored at the safety bound, nothing is cut
 *   except where a successor's own start boundary begins.
 * - A run completes when it has READ a frame mapped at or past stop + M: frames
 *   arrive in capture order, so every frame captured before the stop is read.
 *   A source that stops delivering completes only once a read has stayed pending
 *   across two frames' time at or past stop + M + one frame, behind a fresh read.
 * - Past the safety bound a tail gives up only on a reader proven idle, never on
 *   one still draining; a hard cap ends even that, short of the ring's reach.
 * - Classification waits for an anchored clock, so a lagging reader is never
 *   judged by its own backlog.
 *
 * Successors. A run started while another is still stopping names it `after`.
 * It holds its frames until `after` completes, then starts at the later of its
 * own start boundary and the frame after the last one `after` kept, so the two
 * runs never share a frame and neither takes audio from before its own start.
 * Across sources, or when that frame is gone, the start boundary alone applies.
 */

export const BOUNDARY_MARGIN_MS = 100;
// Long enough for a successor to look back across a stall the queue absorbs.
export const IDLE_WINDOW_MS = 10_100;
export const CONFIRMATION_TIMEOUT_MS = 2000;
// Ends a tail whose reader never goes idle; below the ring's reach less M.
export const TAIL_HARD_CAP_MS = 11_000;
// A discontinuity is a gap above 1.5 frames; WebAudio sources jitter by ~4 ms.
export const GAP_FRAME_RATIO = 1.5;
// Anchored after this many reads moved the estimate by at most this, in total.
export const ANCHOR_READS = 5;
export const ANCHOR_DRIFT_US = 3_000;
// A read is fresh when its frame is at most this many frames older than the
// freshest read ever was; WebAudio sources jitter by under one frame.
const FRESH_FRAMES = 2;
// Bounds the idle ring of a reader that never catches up (queue holds 10 s).
export const MAX_RING_US = 12_000_000;
// How many of a run's last kept frames its report names.
const KEPT_REPORTED = 4;

function requireFinite(value, name) {
  if (!Number.isFinite(value)) throw new TypeError(`${name} must be finite`);
  return value;
}

export class CaptureClock {
  constructor() {
    this.offsetUs = Number.POSITIVE_INFINITY;
  }

  get observed() {
    return Number.isFinite(this.offsetUs);
  }

  observe(timestampUs, readAtUs) {
    this.offsetUs = Math.min(
      this.offsetUs,
      requireFinite(readAtUs, "readAtUs") - requireFinite(timestampUs, "timestampUs"),
    );
    return this.offsetUs;
  }

  map(timestampUs) {
    if (!this.observed) throw new Error("capture clock has no observations");
    return requireFinite(timestampUs, "timestampUs") + this.offsetUs;
  }
}

// One source's continuous frame history: the clock, whether it is anchored,
// the idle ring every run looks back into, and the last frame read.
export class SourceTimeline {
  constructor({ idleWindowMs = IDLE_WINDOW_MS } = {}) {
    this.idleWindowUs = requireFinite(idleWindowMs, "idleWindowMs") * 1000;
    this.clock = new CaptureClock();
    this.ring = [];
    this.ringUs = 0;
    this.anchored = false;
    this.anchorWindow = [];
    this.lastRecord = null;
    this.lastRecordFresh = false;
    this.idleAtMs = Number.NEGATIVE_INFINITY;
    this.idleThroughMs = Number.NEGATIVE_INFINITY;
    this.firstTimestampsUs = []; // the source's first two frames, as reported
    this.firstDurationsUs = [];
  }

  get lastDurationUs() {
    return this.lastRecord?.durationUs ?? 0;
  }

  observeFrame({ timestampUs, durationUs, readAtUs, waited = false }, payload) {
    requireFinite(durationUs, "durationUs");
    if (durationUs <= 0) throw new RangeError("durationUs must be positive");
    const before = this.clock.offsetUs;
    this.clock.observe(timestampUs, readAtUs);
    if (!this.anchored) this.#observeAnchor(before - this.clock.offsetUs, waited);
    const record = { timestampUs, durationUs, payload };
    if (this.firstTimestampsUs.length < 2) {
      this.firstTimestampsUs.push(timestampUs);
      this.firstDurationsUs.push(durationUs);
    }
    this.ring.push(record);
    this.ringUs += durationUs;
    this.lastRecord = record;
    // Staleness at this read, against the offset as it stands at this read.
    const stalenessUs = readAtUs - timestampUs - this.clock.offsetUs;
    this.lastRecordFresh = this.anchored && stalenessUs <= FRESH_FRAMES * durationUs;
    // Trimmed only behind a fresh read: a start that arrives after a backlog
    // drained can still look back past it.
    const keepEndUs = this.lastRecordFresh
      ? timestampUs + durationUs - this.idleWindowUs
      : Number.NEGATIVE_INFINITY;
    while (
      this.ring.length
      && (
        this.ring[0].timestampUs + this.ring[0].durationUs < keepEndUs
        || this.ringUs > MAX_RING_US
      )
    ) this.ringUs -= this.ring.shift().durationUs;
    return record;
  }

  // What a converter still owed for frames already read, placed right after the
  // last of them. It leaves the clock alone: nothing new was captured.
  observeTail(durationUs, payload) {
    const last = this.lastRecord;
    if (!last || !(requireFinite(durationUs, "durationUs") > 0)) return null;
    const timestampUs = last.timestampUs + last.durationUs;
    const record = { timestampUs, durationUs, payload };
    this.ring.push(record);
    this.ringUs += durationUs;
    return record;
  }

  // A read pending since before `sinceMs` and still pending at `throughMs`, two
  // frames later or more: nothing was delivered in between, so every frame
  // captured before `sinceMs` (less delivery) was read, and the reader is idle.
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

  #observeAnchor(dropUs, waited) {
    this.anchorWindow.push({ dropUs, waited });
    if (this.anchorWindow.length > ANCHOR_READS) this.anchorWindow.shift();
    if (this.anchorWindow.length < ANCHOR_READS) return;
    const drift = this.anchorWindow.reduce((total, read) => total + read.dropUs, 0);
    this.anchored = drift <= ANCHOR_DRIFT_US && this.anchorWindow.some((read) => read.waited);
  }
}

// One run's window over a source: held frames until its boundaries can be
// classified, then released in order through `advance`.
export class CaptureRunWindow {
  constructor({
    run,
    atMs,
    receivedAtMs,
    marginMs = BOUNDARY_MARGIN_MS,
    confirmationTimeoutMs = CONFIRMATION_TIMEOUT_MS,
    hardCapMs = TAIL_HARD_CAP_MS,
  }) {
    this.run = run;
    this.startAtMs = requireFinite(atMs, "atMs");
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
    this.after = null;
    this.successor = null;
    this.notAfterTimestampUs = null;
    this.stop = null;
    this.sourceEnded = false;
    this.lastEmitted = null;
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
  follow(after) {
    this.after = after;
    if (after instanceof CaptureRunWindow) after.successor = this;
  }

  offer(record) {
    if (!this.complete) this.pending.push(record);
  }

  requestStop({ atMs, receivedAtMs, stop = null }) {
    this.stop = {
      atMs: requireFinite(atMs, "atMs"),
      receivedAtMs: requireFinite(receivedAtMs, "receivedAtMs"),
      sequence: stop,
    };
  }

  endSource() {
    this.sourceEnded = true;
  }

  get frameMs() {
    return (this.timeline?.lastDurationUs || 10_000) / 1000;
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
    const timeline = this.timeline;
    const anchored = Boolean(timeline?.anchored);
    const tail = this.#tail(nowMs, anchored);
    if (!this.startResolved && (
      anchored
      || tail !== null
      || nowMs >= this.startReceivedAtMs + this.confirmationTimeoutMs
    )) this.startResolved = true;
    if (!this.startResolved || (this.stop && tail === null)) {
      return { emit: [], done: null };
    }
    let released = this.#passStart(this.pending);
    this.pending = [];
    let firstCut = null;
    if (tail !== null && timeline?.clock.observed) {
      const cut = this.#cutAt(released, anchored);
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
      done: tail === null ? null : { tail, gaps: this.gaps, stop: this.stop.sequence },
    };
  }

  // Where a completing tail is cut: at its own stop on an anchored clock; an
  // unanchored one is cut only where its successor begins, so the successor's
  // words stay with it at the price of some duplicated room audio.
  #cutAt(records, anchored) {
    const timeline = this.timeline;
    if (anchored) {
      const stopUs = (this.stop.atMs + this.marginMs) * 1000;
      return records.findIndex((record) => timeline.mappedStartUs(record) >= stopUs);
    }
    if (!this.successor) return -1;
    const startUs = (this.successor.startAtMs - this.successor.marginMs) * 1000;
    return records.findIndex((record) => timeline.mappedEndUs(record) >= startUs);
  }

  #tail(nowMs, anchored) {
    const by = this.#tailBy(nowMs, anchored);
    if (by !== null) this.tailBy = by;
    if (by === null) return null;
    if (by === "ended") return "ended";
    return by === "data" || by === "idle" ? "confirmed" : "unconfirmed";
  }

  #tailBy(nowMs, anchored) {
    if (!this.stop) return null;
    const timeline = this.timeline;
    if (!timeline || this.sourceEnded) return "ended";
    if (anchored) {
      const stopUs = (this.stop.atMs + this.marginMs) * 1000;
      if (timeline.lastReadMappedStartUs() >= stopUs) return "data";
      if (
        timeline.lastRecordFresh
        && timeline.idleAtMs >= this.stop.atMs + this.marginMs + this.frameMs
      ) return "idle";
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
    if (this.startPassed) return records;
    if (!this.timeline?.clock.observed) return [];
    const startUs = (this.startAtMs - this.marginMs) * 1000;
    const lastTimestampUs = this.#predecessorEnd() ?? Number.NEGATIVE_INFINITY;
    if (!this.firstRecord && records.length) {
      this.firstRecord = {
        timestampUs: records[0].timestampUs,
        mappedEndUs: this.timeline.mappedEndUs(records[0]),
      };
    }
    const first = records.findIndex((record) => (
      record.timestampUs > lastTimestampUs
      && this.timeline.mappedEndUs(record) >= startUs
    ));
    this.droppedAtStart += first < 0 ? records.length : first;
    if (first < 0) return [];
    this.startPassed = true;
    return records.slice(first);
  }

  // The last frame the predecessor kept, when it is on this source and still in
  // this run's own history; null to fall back to the start boundary.
  #predecessorEnd() {
    const after = this.after;
    if (!after) return null;
    const timeline = after.timeline;
    const lastTimestampUs = after instanceof CaptureRunWindow
      ? after.lastEmitted?.timestampUs ?? null
      : after.lastTimestampUs;
    if (timeline !== this.timeline || lastTimestampUs === null) return null;
    const held = this.pending.some((record) => record.timestampUs === lastTimestampUs);
    return held ? lastTimestampUs : null;
  }

  #countGap(record) {
    const previous = this.lastEmitted;
    this.lastEmitted = record;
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
