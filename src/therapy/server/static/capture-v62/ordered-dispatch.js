/* One audio train per peer and one acceptance frontier per conversation. */
import {CAPTURE_RATE} from "./capture-pcm.js";

const CHUNK_SAMPLES = 6000;
const MAX_CHANNEL_BUFFER = 4 * 1024 * 1024;
const MAX_UNRESOLVED = 16;
const MAX_SAMPLES = CAPTURE_RATE * 600;
const MAX_AUTO_REPLAYS = 8;
const REPLAY_AGE_MS = 24 * 60 * 60 * 1000;
// A channel whose send buffer has not shrunk for this long is stalled, not slow.
const DRAIN_STALL_MS = 10_000;
// A post says nothing of how far it is: it is slow, not stuck, for as long as the slowest
// phone measured (21 KB/s) would take.
const SLOWEST_POST_BYTES_PER_MS = 20;

function validIntent(intent) {
  return typeof intent?.id === "string" && typeof intent.owner === "string"
    && typeof intent.session === "string" && Boolean(intent.session)
    && typeof intent.digest === "string" && intent.digest.length > 0
    && intent.rate === CAPTURE_RATE && intent.pcm instanceof Int16Array
    && (intent.pcm.length > 0 || intent.segmentCount > 0) && intent.pcm.length <= MAX_SAMPLES;
}

function samePayload(a, b) {
  return a.id === b.id && a.session === b.session && a.owner === b.owner && a.digest === b.digest
    && a.pcm.length === b.pcm.length && a.pcm.every((value, index) => value === b.pcm[index]);
}

function validCaptureMode(mode) {
  return mode === "manual" || mode === "hands_free" ? mode : undefined;
}

function frame(row, phase, seq, pcm = null) {
  const message = {type: "audio_turn", phase, turn_id: row.id, rate: CAPTURE_RATE, seq};
  // The empty close of a turn whose audio went over HTTP: not a turn that came to nothing.
  if (phase === "end" && seq === 1 && row.posted) message.posted = true;
  if (phase === "begin") {
    if (row.session) message.session_id = row.session;
    const captureMode = validCaptureMode(row.captureMode ?? row.intent?.captureMode);
    if (captureMode) message.capture_mode = captureMode;
    Object.assign(message, row.onset);
  }
  // Backpressure can delay the first begin past release on the same live peer.
  if (phase === "begin") message.live = row.live && !row.intent && (!row.finished || (row.captureMode === "manual" && row.liveManual === true));
  if (pcm) {
    const bytes = new Uint8Array(pcm.buffer, pcm.byteOffset, pcm.byteLength);
    let binary = "";
    for (const byte of bytes) binary += String.fromCharCode(byte);
    message.pcm = btoa(binary);
  }
  return message;
}

function record({id, owner, session, ordinal, onset, captureMode, live = false}) {
  return {id, owner, session: session ?? null, ordinal, onset, captureMode: validCaptureMode(captureMode), live,
    intent: null, attempts: new Map(), attempted: false, replay: false, settled: false, finished: false, passed: false};
}

export class OrderedDispatch {
  #rows = new Map();
  #settled = new Set();
  #conflicts = new Set();
  #peer = null;
  #slot = null;
  #expiredClosures = new Map();
  #joined = false;
  #automatic = true;
  #ordinal = 0;
  #onState;
  #onBackpressure;
  #post;
  #stream;
  #now;
  #queued = 0;

  // `post(turn)` sends a released turn's audio over HTTP, abortable by `turn.signal`, and resolves
  // true once the server holds it.
  constructor({onState = () => {}, onBackpressure = () => {}, post = null, stream = null, now = () => performance.now()} = {}) {
    this.#onState = onState;
    this.#onBackpressure = onBackpressure;
    this.#post = post;
    this.#stream = stream;
    this.#now = now;
  }

  fenceAutomatic() {
    this.#automatic = false;
    for (const row of this.#rows.values()) if (!row.intent && row.streamActive) this.#cancelStream(row);
  }

  join({v62, legacy}) {
    if (!Array.isArray(v62) || !Array.isArray(legacy)) return false;
    for (const intent of [...v62, ...legacy]) {
      if (!validIntent(intent) || !Number.isSafeInteger(intent.ordinal) || intent.ordinal <= 0) {
        if (!intent?.session) return false;
        this.#conflicts.add(intent.session);
        continue;
      }
      if (this.#settled.has(intent.id)) continue;
      const current = this.#rows.get(intent.id);
      if (current?.owner !== undefined && (current.owner !== intent.owner
        || (current.session && current.session !== intent.session)
        || (current.intent && (!samePayload(current.intent, intent) || current.ordinal !== intent.ordinal)))) {
        if (current.session) this.#conflicts.add(current.session);
        this.#conflicts.add(intent.session);
        this.#onState({type: "join-conflict", id: intent.id, session: intent.session});
        continue;
      }
      if (current?.intent) continue;
      const row = record(intent);
      row.intent = {...intent, pcm: intent.pcm.slice()};
      row.attempted = intent.attempted !== false;
      row.failed = intent.failed === true;
      row.passed = intent.passed === true;
      row.recovered = true;
      row.replay = (row.attempted || intent.resumeReleased === true) && !intent.explicit && !intent.manualOnly;
      this.#rows.set(row.id, row);
      this.#ordinal = Math.max(this.#ordinal, row.ordinal);
    }
    for (const row of this.#rows.values()) if (!row.ordinal) row.ordinal = ++this.#ordinal;
    this.#joined = true;
    this.#limitAutomaticReplay(true);
    this.pump();
    return true;
  }

  reserve({id, owner, session, onset, captureMode, accountId, ownerGeneration, live = true}) {
    if (this.#settled.has(id) || this.#rows.has(id) || this.#rows.size >= MAX_UNRESOLVED) return false;
    const ordinal = this.#joined ? ++this.#ordinal : 0;
    const row = {...record({id, owner, session, ordinal, onset, captureMode, live}), accountId, ownerGeneration};
    row.liveManual = this.#eligible(row) && this.#peer.channel.readyState === "open";
    this.#rows.set(id, row);
    this.pump();
    return true;
  }

  captureOnset(id) { return this.#rows.get(id)?.onset; }

  captureMode(id) { return this.#rows.get(id)?.captureMode; }

  reserveLegacy({id, owner, session}) {
    const current = this.#rows.get(id);
    if (current) return current.legacy === true;
    if (!this.reserve({id, owner, session, live: false})) return false;
    this.#rows.get(id).legacy = true;
    return true;
  }

  sendLegacy(message, lease) {
    const row = this.#rows.get(message.turn_id);
    if (!row?.legacy || !this.#joined || lease !== this.#peer?.lease || !this.#eligible(row)) return false;
    const slot = this.#slot;
    if (message.phase === "begin") {
      if (!this.#automatic || slot || !this.#canStartPcm(row)) return false;
      if (!this.#send(message, lease)) return false;
      this.#slot = {row, lease, phase: "legacy", seq: 1, hasPcm: false};
      return true;
    }
    if (slot?.phase !== "legacy" || slot.row !== row || slot.seq !== message.seq) return false;
    if (!this.#send(message, lease)) return false;
    slot.seq++;
    if (message.phase === "chunk") slot.hasPcm = true;
    if (message.phase === "end") {
      this.#slot = null;
      if (slot.hasPcm) row.attempts.set(lease, {ended: true});
      else this.#rows.delete(row.id);
      this.pump();
    }
    return true;
  }

  settleLegacy(id) {
    if (!this.#rows.get(id)?.legacy || this.#slot?.row.id === id) return false;
    this.#rows.delete(id);
    this.#settled.add(id);
    this.pump();
    return true;
  }

  abandonLegacy(id) {
    const row = this.#rows.get(id);
    if (!row?.legacy || row.attempts.size) return false;
    const slot = this.#slot;
    if (slot?.row === row) {
      if (slot.phase !== "legacy" || slot.hasPcm) return false;
      slot.phase = "metadata";
    }
    this.#rows.delete(id);
    row.settled = true;
    this.pump();
    return true;
  }

  bind(owner, session) {
    if (typeof session !== "string" || !session) return 0;
    // A new conversation is named by its channel after the peer was set: the peer carries it now.
    if (this.#peer && this.#peer.session === null && this.#peer.owner === owner) {
      this.#peer = {...this.#peer, session};
    }
    let bound = 0;
    for (const row of this.#rows.values()) {
      if (row.owner === owner && row.session === null) {
        row.session = session;
        bound++;
      }
    }
    this.pump();
    return bound;
  }

  ordinal(id) { return this.#rows.get(id)?.ordinal ?? 0; }

  admit(id, captureMode, provisionStream) {
    const row = this.#rows.get(id);
    if (!row || row.intent) return false;
    row.captureMode ??= validCaptureMode(captureMode);
    row.live = true;
    row.liveManual &&= row.captureMode === "manual" && this.#eligible(row)
      && this.#peer.channel.readyState === "open";
    row.provisionStream = provisionStream;
    this.pump();
    return true;
  }

  disarm(id) {
    const row = this.#rows.get(id);
    if (row) {
      row.live = false;
      if (!row.intent) this.#cancelStream(row);
    }
  }

  released(id) {
    const row = this.#rows.get(id);
    if (row) {
      row.finished = true;
      if (row.streamActive) this.#stream.release(id);
    }
  }

  setPeer(peer) {
    const sameLease = this.#peer && peer && this.#peer.lease === peer.lease;
    if (sameLease && (this.#peer.channel !== peer.channel || (this.#peer.session && this.#peer.session !== peer.session))) {
      throw new Error("audio peer lease changed routes");
    }
    const previous = this.#peer;
    this.#peer = peer;
    if (!sameLease) {
      this.#slot = null;
      this.#expiredClosures.clear();
      for (const row of this.#rows.values()) {
        // A post in flight or backed off is not waited on: the new peer retries it now.
        const hadRetry = Boolean(row.postRetryTimer);
        const posting = (this.#abortPost(row) || hadRetry) && !row.failed;
        row.postRetries = 0;
        row.liveManual = false;
        if (row.streamLease) row.streamLease = null;
        if (!peer || row.session && peer.session !== row.session) this.#endStreamBarrier(row);
        if (!row.legacy && (row.attempts.size || posting) && !row.intent?.manualOnly
          && (this.#automatic || row.intent?.explicit)) row.replay = true;
      }
      if (previous) this.#stream?.stop();
    }
    this.pump();
  }

  allowStream(lease, capabilities, stored) {
    if (this.#peer?.lease !== lease || !this.#stream) return;
    this.#peer = {...this.#peer, stored: stored || this.#peer.stored,
      firstTurnStream: Array.isArray(capabilities) && capabilities.includes("voice_stream_v2_first_turn")};
    this.#stream.negotiate(capabilities);
  }

  noteStored(session) {
    if (session && this.#peer?.session === session) this.#peer = {...this.#peer, stored: true};
  }

  canStream(id) {
    const row = this.#rows.get(id);
    return Boolean(this.#automatic && row && !row.streamActive && !row.streamExcluded
      && !(row.intent?.segmentCount > 0)
      && this.#stream?.ready && (this.#peer?.stored || this.#peer?.firstTurnStream)
      && this.#canStartPcm(row));
  }

  provisional(id, capture, stop) {
    const row = this.#rows.get(id);
    return this.canStream(id) && !row.finished && this.#slot?.row === row
      && this.#beginStream(row, capture, true, stop);
  }

  streamPcm(id, pcm, span) {
    const row = this.#rows.get(id);
    if (!row?.streamActive || row.intent) return false;
    if (span) {
      if (row.streamSpan && (row.streamSpan.source !== span.source || row.streamSpan.first !== span.first)) {
        this.#cancelStream(row);
        return false;
      }
      row.streamSpan = span;
      if (span.capture && !this.#captureChanged(row, span.capture)) return false;
    }
    if (!this.#stream.append(id, pcm)) return false;
    const nextSamples = (row.streamSamples ?? 0) + pcm.length;
    row.streamSamples = nextSamples;
    if (span) this.#trackReplyMarks(row, span.replyMarks, nextSamples);
    return true;
  }

  pauseCheck(id, checkId, span, signal) {
    const row = this.#rows.get(id);
    if (!row?.streamActive || row.intent || !this.#stream?.supportsPauseCheck || !row.streamSpan
      || !span || span.endSample > row.streamSamples) return null;
    return this.#stream.pauseCheck(id, checkId, span, signal);
  }

  #captureChanged(row, capture) {
    const next = JSON.stringify(capture);
    if (next !== row.streamCapture && !this.#stream.changeCapture(row.id, capture)) {
      this.#cancelStream(row);
      return false;
    }
    row.streamCapture = next;
    return true;
  }

  #trackReplyMarks(row, marks, chunkEnd) {
    for (const [first, end] of marks ?? []) {
      if (!(end > first)) continue;
      if (row.openReply && first <= row.openReply.end) {
        row.openReply.end = Math.max(row.openReply.end, end);
      } else {
        if (row.openReply) this.#flushReplyMark(row);
        row.openReply = {first, end};
      }
    }
    if (row.openReply && row.openReply.end < chunkEnd) {
      this.#flushReplyMark(row);
    }
  }

  #flushReplyMark(row) {
    if (!row.openReply) return;
    this.#stream.mark(row.id, "reply_playing", row.openReply.first, row.openReply.end);
    row.openReply = null;
  }

  cancelProvisional(id) {
    const row = this.#rows.get(id);
    if (!row || row.intent) return;
    row.streamExcluded = true;
    this.#cancelStream(row);
  }

  #beginStream(row, capture, live, stop, intent) {
    if (!capture) return false;
    row.streamActive = this.#stream.begin({
      ...row, capture, live, accountId: row.accountId ?? intent?.accountId,
    }, result => this.#streamResult(row, result));
    if (row.streamActive) {
      row.streamStop = stop;
      row.streamCapture = JSON.stringify(capture);
    } else {
      row.streamExcluded = true;
    }
    return row.streamActive;
  }

  #stopSource(row) {
    row.streamStop?.();
    row.streamStop = null;
  }

  #cancelStream(row) {
    if (!row.streamActive) return;
    row.streamActive = false;
    row.streamLease = null;
    row.openReply = null;
    row.streamExcluded = true;
    this.#stopSource(row);
    this.#stream.cancel(row.id);
  }

  #endStreamBarrier(row) {
    if (!row.streamBarrier) return;
    row.streamBarrier = false;
    this.#onState({type: "stream-upload-ended", id: row.id, session: row.session});
  }

  #streamResult(row, result) {
    if (this.#rows.get(row.id) !== row) return;
    this.#stopSource(row);
    row.streamActive = false;
    row.openReply = null;
    row.streamExcluded = true;
    if (result.type === "rejected") {
      row.streamLease = null;
      row.streamRejected = result;
      if (row.intent) this.#settle(row, "rejected", result.reason, result.quiet);
      else this.closeOpening(row.id);
    } else if (row.intent && result.type === "accepted") {
      row.streamLease = null;
      row.posted = true;
      this.#settle(row);
    } else if (row.intent && !row.failed) {
      row.streamFallback = true;
      if (!this.#peer) {
        row.streamLease = null;
        this.#endStreamBarrier(row);
      }
      this.pump();
    } else {
      row.streamLease = null;
      this.#endStreamBarrier(row);
    }
  }

  // The input journal calls this after staging. True pins the immutable attempt in this task.
  publish(intent, {capture, source, first, nativeRate, replyMarks} = {}) {
    if (!validIntent(intent) || !this.#joined || (!this.#automatic && !intent.explicit)) return false;
    const row = this.#rows.get(intent.id);
    if (!row || row.intent || row.owner !== intent.owner || row.session !== intent.session
      || !this.#canStartPcm(row)) return false;
    const captureMode = row.captureMode ?? validCaptureMode(intent.captureMode);
    if (captureMode) row.captureMode = captureMode;
    const pinned = {...intent, ...(captureMode ? {captureMode} : {}), ordinal: row.ordinal, pcm: intent.pcm.slice()};
    row.finished = true;
    if (row.streamRejected) {
      row.intent = pinned;
      this.#settle(row, "rejected", row.streamRejected.reason, row.streamRejected.quiet);
      return true;
    }
    if (this.#slot && (this.#slot.row !== row || this.#slot.phase !== "metadata")) return false;
    if (!this.#slot && !this.#open(row)) return false;
    const segmented = pinned.segmentCount > 0;
    if (segmented) {
      row.streamExcluded = true;
      if (row.streamActive) this.#cancelStream(row);
      if (!this.#post) return false;
      return this.#postPcm(this.#slot, pinned);
    }
    let streamFirst = 0;
    if (row.streamActive && row.streamSpan) {
      if (source !== row.streamSpan.source || nativeRate !== row.streamSpan.rate || first < row.streamSpan.first) {
        this.#cancelStream(row);
      } else {
        streamFirst = Math.round((first - row.streamSpan.first) * CAPTURE_RATE / nativeRate);
      }
    }
    if (row.streamActive || this.canStream(row.id) && this.#beginStream(row, capture, false, null, pinned)) {
      const {lease} = this.#slot;
      this.#attempt(row, pinned);
      this.#stopSource(row);
      if (row.streamActive) {
        row.streamLease = lease;
        const provisionalEnd = row.streamSamples ?? 0;
        const finalMarks = [];
        let open = row.openReply;
        row.openReply = null;
        for (const [markFirst, markEnd] of replyMarks ?? []) {
          const shiftedFirst = streamFirst + markFirst;
          const shiftedEnd = streamFirst + markEnd;
          const tailFirst = Math.max(shiftedFirst, provisionalEnd);
          if (!(shiftedEnd > tailFirst)) continue;
          if (open && tailFirst <= open.end) {
            open.end = Math.max(open.end, shiftedEnd);
          } else {
            if (open) finalMarks.push([open.first, open.end]);
            open = {first: tailFirst, end: shiftedEnd};
          }
        }
        if (open) finalMarks.push([open.first, open.end]);
        row.streamBarrier = true;
        this.#onState({type: "stream-publishing", id: row.id, session: row.session, owner: row.owner});
        void this.#stream.publish(row.id, pinned, streamFirst, finalMarks).then(sent => {
          if (this.#rows.get(row.id) !== row || !row.streamActive) return;
          if (sent) this.#onState({type: "completed-end", id: row.id, session: row.session, lease, stream: true});
          else this.#streamResult(row, {type: "fallback"});
        });
      }
      return true;
    }
    if (this.#post && (this.#peer.posts || pinned.segmentCount > 0)) return this.#postPcm(this.#slot, pinned);
    if (!this.#startPcm(this.#slot, pinned)) return false;
    this.pump();
    return true;
  }

  // The server on this peer takes released audio over HTTP.
  allowPosts(lease) {
    if (this.#peer?.lease === lease) this.#peer = {...this.#peer, posts: true};
  }

  // The page is going away, where a post may not finish: what is still posting goes on the channel
  // now, while it is open. The server stores a turn once however many copies reach it.
  stopPosting() {
    if (this.#peer) this.#peer = {...this.#peer, posts: false};
    this.#stream?.stop();
    for (const row of this.#rows.values()) {
      if (row.posting && !row.failed && !row.attempts.size && !(row.intent?.segmentCount > 0)) {
        row.replay = true;
      }
    }
    this.pump();
  }

  retry(id, manual = false) {
    const row = this.#rows.get(id);
    if (!row?.intent || (!manual && (row.intent.manualOnly || row.failed))
      || (!this.#automatic && !row.intent.explicit && !manual)
      || this.#slot?.row === row && this.#slot.phase === "pcm"
      || !manual && this.draining(id)) return false;
    // Send again while the post hangs: the channel carries it instead.
    this.#abortPost(row);
    this.#cancelStream(row);
    if (manual && row.failed) {
      row.failed = false;
      this.#onState({type: "publication-retrying", id, session: row.session, memoryOnly: row.intent.memoryOnly});
    }
    row.manualRequested = manual;
    row.replay = true;
    this.pump();
    return true;
  }

  resumeExplicit(intent) {
    const row = this.#rows.get(intent.id);
    if (!row?.intent?.explicit || !intent.explicit || !samePayload(row.intent, intent)) return false;
    return this.retry(row.id, true);
  }

  // The page let go of a held turn that has sent no audio (its capture was parked): the opening is
  // closed now, while the channel can still carry the end, and the turn does not reopen.
  closeOpening(id) {
    const row = this.#rows.get(id);
    if (row && !row.intent) this.#cancelStream(row);
    const slot = this.#slot;
    if (slot?.row.id !== id || slot.phase !== "metadata") return false;
    slot.row.live = false;
    if (!this.#send(frame(slot.row, "end", 1), slot.lease)) return false;
    slot.phase = "awaiting-empty";
    return true;
  }

  // Nobody confirmed it in its time: it is sent again, and what was said after it no longer
  // waits for it on this channel.
  letOthersPass(id) {
    const row = this.#rows.get(id);
    if (!row?.intent || row.failed) return false;
    row.passed = true;
    this.#stopHolding(row);
    this.pump();
    return true;
  }

  #stopHolding(row) {
    // A post still in flight keeps no hold on the channel past its turn's deadline.
    if (row.posting) this.closeOpening(row.id);
    if (row.streamActive) {
      this.#cancelStream(row);
      this.closeOpening(row.id);
    }
    const slot = this.#slot;
    if (slot?.phase === "awaiting-empty" && slot.waitedFor === row.id) {
      this.#expiredClosures.set(slot.row.id, slot.lease);
      this.#slot = null;
    }
  }

  expire(id) {
    const row = this.#rows.get(id);
    if (!row?.intent || row.failed) return false;
    row.failed = true;
    row.replay = false;
    row.manualRequested = false;
    row.streamBarrier = false;
    this.#stopHolding(row);
    this.#onState({type: "publication-failed", id, session: row.session, memoryOnly: row.intent.memoryOnly});
    this.pump();
    return true;
  }

  discard(id, session) {
    const row = this.#rows.get(id);
    if (!row || row.session !== session) return false;
    if (this.#slot?.row === row && this.#slot.phase === "pcm") return false;
    this.#abortPost(row);
    this.#settle(row, "omitted");
    return true;
  }

  blocksRecovery(id, draft, waitingForReplay) {
    const row = this.#rows.get(id);
    if (row?.handedOver && this.#eligible(row)) return this.#hasPrior(row, true);
    // A restored draft has no live ordinal. Once both messages go by HTTP the outbox orders them.
    const session = draft?.intent?.session ?? draft?.session;
    return Boolean(session && [...this.#rows.values()].some(prior =>
      prior.id !== id && prior.session === session && prior.intent && !prior.intent.manualOnly
      && !prior.failed && !prior.passed && prior.intent.createdAt <= draft.createdAt
      && waitingForReplay(prior.id)));
  }

  blockedByPrior({id}) {
    const row = this.#rows.get(id);
    const active = this.#slot?.row;
    return Boolean(row && (this.#hasPrior(row) || active?.ordinal < row.ordinal));
  }

  // Kept unpublished, a released turn goes out by another way: what was said after it still
  // waits for it here.
  handOver(id) {
    const row = this.#rows.get(id);
    if (!row || row.intent) return false;
    this.#cancelStream(row);
    row.live = false;
    row.handedOver = true;
    this.pump();
    return true;
  }

  // This path is for a ledger disposition with positively no published PCM.
  omit(id, {unattemptedExplicit = false} = {}) {
    const row = this.#rows.get(id);
    if (!row || row.intent && !(unattemptedExplicit && row.intent.explicit && !row.attempted)) return false;
    row.intent = null;
    this.#settle(row);
    return true;
  }

  ack(reply, lease) {
    const slot = this.#slot;
    if (reply?.type !== "audio_turn_ack") return false;
    if (reply.status === "rejected" && this.#expiredClosures.get(reply.turn_id) === lease) {
      this.#expiredClosures.delete(reply.turn_id);
      return true;
    }
    if (slot?.phase === "awaiting-empty" && slot.lease === lease && slot.row.id === reply.turn_id
      && reply.status === "rejected") {
      this.#slot = null;
      this.pump();
      return true;
    }
    const row = this.#rows.get(reply.turn_id);
    if (row?.legacy) return false;
    if (!row) return false;
    const ended = row.attempts.get(lease)?.ended;
    // Only a part arrived: the page has all of it and sends it again.
    if (ended && reply.status === "rejected" && reply.reason !== "incomplete" && lease === this.#peer?.lease
      && (!reply.session_id || reply.session_id === row.session)
      && ![...row.attempts].some(([otherLease, attempt]) => otherLease !== lease && attempt.ended)) {
      this.#settle(row, "rejected", reply.reason, reply.quiet === true);
      return true;
    }
    const restoredAttempt = row.recovered && row.attempted && lease === this.#peer?.lease
      && row.session === this.#peer?.session;
    if (!(ended || restoredAttempt) || reply.status !== "accepted" || reply.acceptance !== "durable_audio"
      || reply.session_id !== row.session) return false;
    this.#settle(row);
    return true;
  }

  // The caller only supplies an intake from authenticated session history.
  intake(session, id) {
    this.noteStored(session);
    const row = this.#rows.get(id);
    // The page can die after the first send and before persisting the attempt bit.
    if (!row?.intent || row.session !== session || row.streamActive) return false;
    this.#settle(row);
    return true;
  }

  // Its `end` is still in the open channel's send buffer and that buffer is still shrinking, or
  // its post is still going out: no answer is owed yet.
  draining(id) {
    const peer = this.#peer;
    const row = this.#rows.get(id);
    if (row?.streamActive) return this.#stream.draining(id);
    if (row?.posting) {
      return this.#now() - row.postedAt < DRAIN_STALL_MS + row.intent.pcm.byteLength / SLOWEST_POST_BYTES_PER_MS;
    }
    const attempt = row?.attempts.get(peer?.lease);
    if (!attempt?.ended || peer.channel.readyState !== "open") return false;
    const buffered = peer.channel.bufferedAmount || 0;
    if (buffered <= this.#queued - attempt.queued) return false;
    const now = this.#now();
    if (attempt.buffered === undefined || buffered < attempt.buffered) attempt.progressAt = now;
    attempt.buffered = buffered;
    return now - attempt.progressAt < DRAIN_STALL_MS;
  }

  pendingEndIds(lease) {
    return this.#ordered().filter(row =>
      row.attempts.get(lease)?.ended
      || Boolean(row.intent && !row.failed && (
        (row.streamActive || row.streamFallback) && row.streamLease === lease
        || row.posting && row.postLease === lease
      ))
    ).map(row => row.id);
  }

  #settle(row, type = row.intent ? "accepted" : "omitted", reason, quiet = false) {
    this.#abortPost(row);
    this.#cancelStream(row);
    if (type === "accepted") this.noteStored(row.session);
    row.streamBarrier = false;
    row.settled = true;
    this.#rows.delete(row.id);
    this.#settled.add(row.id);
    this.#onState({type, id: row.id, session: row.session, digest: row.intent?.digest, reason, quiet,
      memoryOnly: row.intent?.memoryOnly});
    this.pump();
  }

  #ordered() { return [...this.#rows.values()].sort((a, b) => a.ordinal - b.ordinal); }

  #eligible(row) {
    if (!this.#peer || (row.session && this.#conflicts.has(row.session))) return false;
    return row.session ? row.session === this.#peer.session : row.owner === this.#peer.owner;
  }

  #canStartPcm(row) {
    return Boolean(row.session && this.#eligible(row) && !this.#hasPrior(row));
  }

  #hasPrior(row, publishedOnly = false) {
    return [...this.#rows.values()].some(prior => prior.ordinal < row.ordinal && !prior.failed && !prior.passed
      && (!publishedOnly || prior.intent && !prior.intent.manualOnly)
      && !(row.legacy && prior.legacy)
      && (prior.session === row.session || prior.session === null && prior.owner === row.owner));
  }

  #limitAutomaticReplay(restoring = false) {
    const attempted = this.#ordered().filter(row => row.intent && !row.intent.explicit
      && (row.attempted || row.intent.resumeReleased));
    const auto = attempted.filter(row => !row.intent.manualOnly);
    const cutoff = Date.now() - REPLAY_AGE_MS;
    const retained = new Set(auto.filter(row => !(row.intent.createdAt < cutoff)).slice(-MAX_AUTO_REPLAYS));
    const demoted = auto.filter(row => !retained.has(row));
    for (const row of demoted) {
      row.intent.manualOnly = true;
      row.replay = false;
      row.failed = true;
      this.#abortPost(row);
      if (this.#slot?.row === row && this.#slot.phase === "metadata") this.closeOpening(row.id);
    }
    for (const row of restoring ? attempted.filter(row => row.intent.manualOnly) : demoted) {
      row.failed = true;
      row.streamBarrier = false;
      const {id, owner, session, createdAt, memoryOnly} = row.intent;
      this.#onState({type: "publication-manual", id, owner, session, createdAt, memoryOnly});
    }
  }

  #send(message, lease) {
    const peer = this.#peer;
    if (!peer || peer.lease !== lease || peer.channel.readyState !== "open") return false;
    if ((peer.channel.bufferedAmount || 0) > MAX_CHANNEL_BUFFER) {
      this.#onBackpressure();
      return false;
    }
    try {
      const text = JSON.stringify(message);
      peer.channel.send(text);
      this.#queued += text.length;
      return true;
    } catch {
      return false;
    }
  }

  #open(row) {
    // Every voice turn names its conversation: a turn recorded before the channel named it waits.
    if (!row.session) return false;
    const lease = this.#peer.lease;
    if (!this.#send(frame(row, "begin", 0), lease)) return false;
    row.liveManual = false;
    this.#slot = {row, lease, phase: "metadata", offset: 0, seq: 1};
    return true;
  }

  #startPcm(slot, pinned) {
    const end = Math.min(CHUNK_SAMPLES, pinned.pcm.length);
    if (!this.#send(frame(slot.row, "chunk", 1, pinned.pcm.subarray(0, end)), slot.lease)) return false;
    slot.offset = end;
    slot.seq = 2;
    slot.phase = "pcm";
    if (!slot.row.attempts.has(slot.lease)) slot.row.attempts.set(slot.lease, {ended: false});
    this.#attempt(slot.row, pinned);
    return true;
  }

  #attempt(row, pinned) {
    row.intent ??= pinned;
    row.replay = false;
    row.manualRequested = false;
    if (!row.attempted) {
      row.attempted = true;
      this.#onState({type: "attempted", id: pinned.id, session: pinned.session,
        ordinal: pinned.ordinal, revision: pinned.revision, digest: pinned.digest, memoryOnly: pinned.memoryOnly});
    }
  }

  // The audio goes over HTTP, so a slow channel cannot hold the turn up. The opening stays open
  // until the server holds the turn and is then closed empty; anything but acceptance sends the
  // audio on that opening instead, as a server without the route always got it.
  #postPcm(slot, pinned) {
    const {row} = slot;
    this.#attempt(row, pinned);
    row.posting = true;
    row.postLease = slot.lease;
    row.postedAt = this.#now();
    this.#onState({type: "completed-end", id: row.id, session: row.session, lease: slot.lease, posted: true});
    const {id, session, pcm, persona, accountId} = row.intent;
    const captureMode = validCaptureMode(row.captureMode ?? row.intent.captureMode);
    const abort = new AbortController();
    row.postAbort = abort;
    let posted;
    try {
      posted = Promise.resolve(this.#post({id, session, pcm, persona, accountId, signal: abort.signal,
        ...(row.intent.segmentCount > 0 ? {segmentCount: row.intent.segmentCount} : {}),
        ...(row.onset ? {onset: row.onset} : {}), ...(captureMode ? {captureMode} : {})}));
    } catch {
      posted = Promise.resolve(false);
    }
    posted.catch(() => false).then(accepted => {
      if (row.postAbort !== abort) return;
      row.postAbort = null;
      row.posting = false;
      row.postLease = null;
      if (this.#rows.get(id) !== row) return;
      if (accepted === true) {
        // Only a close after acceptance says the audio went over HTTP.
        row.posted = true;
        row.postRetries = 0;
        this.#settle(row);
      } else if (row.intent?.segmentCount > 0) {
        if (row.failed) {
          this.closeOpening(id);
        } else {
          // Pace segmented finalize retries with bounded backoff so offline or
          // transient HTTP errors never tight-loop fetches.
          const retries = row.postRetries ?? 0;
          const delayMs = Math.min(15_000, 1000 * (2 ** Math.min(retries, 4)));
          row.postRetries = retries + 1;
          clearTimeout(row.postRetryTimer);
          row.postRetryTimer = setTimeout(() => {
            row.postRetryTimer = null;
            if (this.#rows.get(id) !== row || row.settled || row.failed || row.posting) return;
            row.replay = true;
            this.pump();
          }, delayMs);
        }
      } else {
        if (row.failed) this.closeOpening(id);
        else if (!row.attempts.size) row.replay = true;
        this.pump();
      }
    });
    return true;
  }

  #append(slot) {
    const {row, lease, seq, offset} = slot;
    const pcm = row.intent.pcm;
    if (offset < pcm.length) {
      const end = Math.min(offset + CHUNK_SAMPLES, pcm.length);
      if (!this.#send(frame(row, "chunk", seq, pcm.subarray(offset, end)), lease)) return false;
      slot.offset = end;
      slot.seq++;
    } else {
      if (!this.#send(frame(row, "end", seq), lease)) return false;
      Object.assign(row.attempts.get(lease), {ended: true, queued: this.#queued, buffered: undefined});
      row.streamBarrier = false;
      this.#slot = null;
      this.#onState({type: "completed-end", id: row.id, session: row.session, lease});
    }
    return true;
  }

  // True when a post was in flight; its answer is ignored from now on.
  #abortPost(row) {
    if (row.postRetryTimer) {
      clearTimeout(row.postRetryTimer);
      row.postRetryTimer = null;
    }
    if (!row.posting) return false;
    row.postAbort?.abort();
    row.postAbort = null;
    row.posting = false;
    row.postLease = null;
    return true;
  }

  pump() {
    if (!this.#joined) return;
    this.#limitAutomaticReplay();
    if (!this.#peer) return;
    for (;;) {
      const rows = this.#ordered();
      const replay = rows.find(row => (row.replay || row.streamFallback && !row.failed)
        && (this.#automatic || row.intent?.explicit || row.manualRequested) && this.#canStartPcm(row));
      const slot = this.#slot;
      if (slot?.phase === "awaiting-empty" || slot?.phase === "legacy") return;
      if (slot?.phase === "pcm") {
        if (!this.#append(slot)) return;
        continue;
      }
      if (slot) {
        if (slot.row.settled || slot.row.handedOver || replay && replay !== slot.row && !replay.passed
          || replay && replay !== slot.row && slot.row.intent && !slot.row.posting && !slot.row.streamActive) {
          if (this.#send(frame(slot.row, "end", 1), slot.lease)) {
            slot.phase = "awaiting-empty";
            slot.waitedFor = replay?.id;
          }
          return;
        }
        if (replay === slot.row && replay.intent?.segmentCount > 0 && this.#post) {
          replay.streamFallback = false;
          replay.streamLease = null;
          this.#postPcm(slot, replay.intent);
        } else if (replay === slot.row && replay.streamFallback) {
          if (this.#post && this.#peer.posts) {
            replay.streamFallback = false;
            replay.streamLease = null;
            this.#postPcm(slot, replay.intent);
          } else if (this.#startPcm(slot, replay.intent)) {
            replay.streamFallback = false;
            replay.streamLease = null;
            continue;
          }
        } else if (replay === slot.row && this.#startPcm(slot, replay.intent)) continue;
        else if (slot.row.live && !slot.row.finished && slot.row.provisionStream && this.canStream(slot.row.id)) {
          slot.row.provisionStream();
        }
        return;
      }
      if (replay) {
        if (!this.#open(replay)) return;
        continue;
      }
      const next = rows.find(row => !row.intent && !row.handedOver && this.#eligible(row)
        && (!row.legacy || !row.attempts.size));
      if (this.#automatic && next?.live && this.#open(next)) continue;
      return;
    }
  }
}
