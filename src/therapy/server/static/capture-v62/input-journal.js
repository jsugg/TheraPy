/* Page-side ordering for the ledger port. A frame advertises progress, while
 * the revision fences every input observed before a proposal can be applied.
 */
// A page that renders no frames (occluded, throttled) still advances the barrier: whichever of
// the next frame and this timer comes first.
const FRAME_FALLBACK_MS = 100;

function nextFrameOrTimer(callback) {
  let done = false;
  const run = stampMs => {
    if (done) return;
    done = true;
    callback(stampMs);
  };
  requestAnimationFrame(run);
  setTimeout(() => run(performance.now()), FRAME_FALLBACK_MS);
}

export class InputJournal {
  #post;
  #requestFrame;
  #timeOriginMs;
  #releases = new Map();
  #widthUs = null;
  #upperUs = null;
  #framePending = false;
  #frozen = false;
  #revision = 0;

  constructor({post, requestFrame = nextFrameOrTimer,
    timeOriginMs = performance.timeOrigin}) {
    this.#post = post;
    this.#requestFrame = requestFrame;
    this.#timeOriginMs = timeOriginMs;
  }

  record(event) {
    this.#post({...event, revision: ++this.#revision});
    if ((event.type === "release" || event.type === "draft") && !this.#releases.has(event.id)) {
      this.#releases.set(event.id, {atUs: event.atUs, nativeUs: event.nativeUs, frameUs: -Infinity});
      this.#scheduleFrame();
    } else if (event.type === "cancel") {
      this.#releases.delete(event.id);
    }
  }

  // A render source has no clock interval: its gestures are on its own clock, and a released
  // turn's frames run to the release plus its tail.
  setTail(tailUs) {
    this.#widthUs = tailUs;
    this.#upperUs = 0;
    this.#scheduleFrame();
  }

  get revision() { return this.#revision; }

  evidence({lowerUs, upperUs}) {
    const width = upperUs - lowerUs;
    if (Number.isFinite(width) && width >= 0) {
      this.#widthUs = width;
      this.#upperUs = upperUs;
    }
    this.record({type: "evidence", lowerUs, upperUs});
    this.#scheduleFrame();
  }

  refuseClock() { this.record({type: "clock-refused"}); }

  publish(proposal, apply) {
    if (!this.canPublish(proposal)) return false;
    // The dispatcher either accepts the immutable attempt in this task or
    // returns false. Awaiting it here would run past a queued input event.
    if (apply(proposal) !== true) return false;
    return this.commitCut(proposal, "published");
  }

  commitCut(proposal, type) {
    this.#releases.delete(proposal.id);
    this.#post({type, id: proposal.id, revision: proposal.revision});
    return true;
  }

  canPublish(proposal) {
    return proposal?.revision === this.#revision && this.#releases.has(proposal.id);
  }

  close() {
    this.#frozen = true;
    this.#releases.clear();
  }

  settle(id) {
    this.#releases.delete(id);
  }

  #frameLimit(row) {
    const release = Number.isFinite(row.nativeUs) ? row.nativeUs + this.#upperUs : row.atUs;
    return release + this.#widthUs;
  }

  #scheduleFrame() {
    if (this.#framePending || this.#frozen || this.#widthUs === null) return;
    const remaining = [...this.#releases.values()].some(row => row.frameUs <= this.#frameLimit(row));
    if (!remaining) return;
    this.#framePending = true;
    this.#requestFrame(stampMs => {
      this.#framePending = false;
      if (this.#frozen) return;
      const atUs = (this.#timeOriginMs + stampMs) * 1000;
      let advanced = false;
      for (const row of this.#releases.values()) {
        const limit = this.#frameLimit(row);
        if (row.frameUs <= limit && atUs > limit) {
          row.frameUs = atUs;
          advanced = true;
        }
      }
      if (advanced) this.#post({type: "input-barrier", atUs});
      this.#scheduleFrame();
    });
  }
}
