/* The worklet's side of the render producer, kept free of worklet APIs so it can be tested.
 *
 * Each input block is converted to PCM16 and tagged with its context frame and channel presence. Blocks go to the ledger worker in batches of about 128 ms.
 * A batch's buffers are transferred and come back once the worker has copied them; they
 * are zeroed on return, so nothing of a recording outlives its batch in the pool.
 *
 * The pool is bounded. A released turn that gets no read for the worker's idle deadline
 * (STOP_IDLE_MS, 2 s) is drafted, and a worker blocked longer than that may run that
 * timer before the batches queued behind it, so audio queued past 2 s plus the tail
 * cannot be counted on to reach its turn: 17 full batches cover 2.1 s, plus the one filling.
 * With every buffer out, a quantum is dropped and counted on the next batch, and the
 * ledger treats a turn spanning that count as not confirmed.
 */

export const BATCH_QUANTA = 16;
export const POOL_MAX = 18;
const QUANTUM = 128;
const BATCH_MS = 128;
const MAX_RATE = 192000;

export class FrameStampProof {
  lastEnd = null;
  lastRaw = null;
  pending = null;
  failedFrom = null;
  staleStamps = 0;
  runs = [];

  observe(block) {
    const {firstFrame, length, present} = block;
    const rawFirstFrame = Number.isSafeInteger(block.rawFirstFrame) ? block.rawFirstFrame : null;
    let result = this.failedFrom === null ? "none" : "failed";
    if (rawFirstFrame === null) result = "unknown";
    else if (rawFirstFrame < firstFrame) {
      this.staleStamps++;
      if (this.failedFrom === null) {
        if (!this.pending) {
          this.pending = {firstFrame, endFrame: firstFrame, staleStamps: 0, result: "pending", following: null};
          this.runs.push(this.pending);
        }
        this.pending.endFrame = firstFrame + length;
        this.pending.staleStamps++;
        result = "pending";
        if (this.lastRaw !== null && rawFirstFrame > this.lastRaw) {
          result = this.pending.result = "failed";
          this.pending.following = {rawFirstFrame, firstFrame, length, present};
          this.failedFrom = this.pending.firstFrame;
          this.pending = null;
        }
      }
    } else if (this.pending) {
      result = this.pending.result = rawFirstFrame === this.lastEnd ? "exact" : "gap";
      this.pending.endFrame = firstFrame;
      this.pending.following = {rawFirstFrame, firstFrame, length, present};
      if (result === "gap") this.pending.excessFrames = rawFirstFrame - this.lastEnd;
      this.pending = null;
    }
    this.lastEnd = firstFrame + length;
    this.lastRaw = rawFirstFrame;
    return result;
  }

  state(low, high) {
    if (this.failedFrom !== null && high > this.failedFrom) return "failed";
    if (this.pending && high > this.pending.firstFrame) return "pending";
    return "none";
  }

  snapshot(low, high, blocks) {
    const own = blocks.filter(b => b.firstFrame < high && b.firstFrame + b.length > low);
    return {staleStamps: own.filter(b => Number.isSafeInteger(b.rawFirstFrame) && b.rawFirstFrame < b.firstFrame).length,
      catchUp: this.runs.filter(r => r.firstFrame < high && (r.result === "failed" || r.result === "pending" || r.endFrame > low))
        .map(r => ({...r, following: r.following && {...r.following}})),
      blocks: own.map(b => ({rawFirstFrame: Number.isSafeInteger(b.rawFirstFrame) ? b.rawFirstFrame : null,
        firstFrame: b.firstFrame, length: b.length, present: b.present, delivered:b.first !== undefined}))};
  }
}

export class RenderBatcher {
  #post;
  #free = [];
  #allocated = 0;
  #current = null;
  #flush = false;
  #dropped = 0;
  #batchQuanta;

  constructor({post, poolMax = POOL_MAX, rate = 16000}) {
    this.#post = post;
    this.#batchQuanta = Math.ceil(Math.min(rate, MAX_RATE) * BATCH_MS / (1000 * QUANTUM));
    this.poolMax = poolMax;
  }

  // What the pool holds: buffers made, buffers free, quanta in the batch filling, drops not yet sent.
  stats() {
    return {allocated: this.#allocated, free: this.#free.length,
      filling: this.#current?.filled ?? null, pendingDropped: this.#dropped};
  }

  #take(length) {
    if (this.#free.length) {
      const free = this.#free.pop();
      if (free.pcm.length < length) free.pcm = new Int16Array(length);
      return free;
    }
    if (this.#allocated === this.poolMax) return null;
    this.#allocated++;
    const quanta = this.#batchQuanta;
    return {pcm: new Int16Array(Math.max(length, QUANTUM * quanta)), lengths: new Uint32Array(quanta),
      frames: new Float64Array(quanta), rawFrames: new Float64Array(quanta), present: new Uint8Array(quanta)};
  }

  // Missing-channel placeholders remain explicitly invalid.
  push(channel, firstFrame, length = channel?.length ?? QUANTUM, rawFirstFrame = null) {
    if (this.#current && this.#current.samples + length > this.#current.pcm.length) this.#send();
    if (!this.#current) {
      const buffers = this.#take(length);
      if (!buffers) {
        this.#dropped++;
        return false;
      }
      this.#current = {...buffers, filled: 0, samples: 0, dropped: this.#dropped};
      this.#dropped = 0;
    }
    const batch = this.#current;
    const at = batch.samples;
    for (let i = 0; i < length; i++) {
      const sample = channel ? Math.max(-1, Math.min(1, channel[i])) : 0;
      batch.pcm[at + i] = sample < 0 ? sample * 0x8000 : sample * 0x7fff;
    }
    batch.frames[batch.filled] = firstFrame;
    batch.rawFrames[batch.filled] = Number.isSafeInteger(rawFirstFrame) ? rawFirstFrame : NaN;
    batch.lengths[batch.filled] = length;
    batch.samples += length;
    batch.present[batch.filled] = channel ? 1 : 0;
    batch.filled++;
    if (batch.filled === this.#batchQuanta || this.#flush) this.#send();
    return true;
  }

  // The next quantum ends the batch: a release, a press, the tail, or a suspend.
  requestFlush() {
    this.#flush = true;
  }

  // The source ends: the quanta batched so far go out now. Returns the drops no batch carried.
  end() {
    if (this.#current) this.#send();
    const dropped = this.#dropped;
    this.#dropped = 0;
    return dropped;
  }

  #send() {
    const {pcm, frames, rawFrames, lengths, present, filled, samples, dropped} = this.#current;
    this.#current = null;
    this.#flush = false;
    this.#post({pcm, frames, rawFrames, lengths, present, filled, samples, dropped}, [pcm.buffer, frames.buffer, rawFrames.buffer, lengths.buffer, present.buffer]);
  }

  // The worker has copied a batch: its buffers come back, zeroed.
  giveBack({pcm, frames, rawFrames = new Float64Array(this.#batchQuanta), lengths, present}) {
    pcm.fill(0);
    frames.fill(0);
    rawFrames.fill(0);
    lengths.fill(0);
    present.fill(0);
    this.#free.push({pcm, frames, rawFrames, lengths, present});
  }
}
