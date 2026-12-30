import {pcmDigest} from "./capture-pcm.js";
import {
  CAPABILITY, META_CAPABILITY, WIRE_VERSION, RATE, MAX_FRAME_SAMPLES, MAX_OPEN_TURNS_PER_SOCKET,
  PAUSE_CHECK_CAPABILITY, MAX_PAUSE_CHECK_SAMPLES, U32_MAX,
  MAX_TURN_SAMPLES, MAX_MARKS_PER_TURN, MAX_CAPTURES_PER_TURN, CLIENT_MARK_KINDS, EMPTY_SHA256, CLOSE_PROTOCOL_ERROR,
  CLOSE_UNSUPPORTED_VERSION, encodeText, decodeText, encodeBinary, resumeReplay,
} from "./stream-wire.js";

const CAPABILITIES = [CAPABILITY, META_CAPABILITY];
const HELLO_MS = 5000;
const STALL_MS = 10_000;
const BACKOFF_MS = [100, 300, 900];
const BUFFER_LIMIT = 1024 * 1024;
const TRANSPORT_LIMITS = new Set(["busy", "capacity", "too_long", "too_many_records", "frame_size", "idle"]);
const TERMINAL = new Set(["locked", "invalid_session", "conflict", "account_mismatch", "stale",
  "conversation_deleted", "empty"]);

const supportsStream = list => Array.isArray(list) && CAPABILITIES.every(capability => list.includes(capability));
const endMessage = (id, first_sample, end_sample, sha256) =>
  ({type: "turn_end", turn_id: id, first_sample, end_sample, sha256});
const markMessage = (id, kind, first_sample, end_sample) =>
  ({type: "turn_mark", turn_id: id, kind, first_sample, end_sample});

function streamUrl() {
  const url = new URL("/api/voice/stream", location.href);
  url.protocol = url.protocol === "https:" ? "wss:" : "ws:";
  return url.href;
}

// Check the complete provisional slice, including unsent samples. Removed ranges occupy
// timeline indices without occupying space in the publication's PCM.
function matchingPrefix(turn, pcm, first) {
  const removed = [...turn.log.map(entry => entry.message), ...turn.annotations]
    .filter(message => message?.type === "turn_mark" && message.kind !== "reply_playing")
    .sort((a, b) => a.first_sample - b.first_sample);
  let offset = 0;
  let omission = 0;
  let at = first;
  for (const {first_sample, pcm: samples} of [
    ...turn.log.flatMap(({frame}) => frame ? [frame] : []),
    {first_sample: turn.frontier, pcm: turn.pending.subarray(0, turn.pendingSize)},
  ]) {
    for (let i = Math.max(0, first - first_sample); i < samples.length; i++) {
      const index = first_sample + i;
      while (removed[omission]?.end_sample <= index) omission++;
      if (removed[omission]?.first_sample <= index) continue;
      if (offset === pcm.length) return {offset, end: at};
      if (samples[i] !== pcm[offset++]) return null;
      at = index + 1;
    }
  }
  return {offset, end: offset === pcm.length ? at : turn.frontier + turn.pendingSize};
}

export class VoiceStreamTransport {
  #socket = null;
  #ready = false;
  #pauseCheck = false;
  #offered = false;
  #disabled = false;
  #connected = false;
  #turns = new Map();
  #retry = 0;
  #connectionTimer = null;
  #helloBy = 0;
  #sendFailed = false;

  constructor({url, createSocket = address => new WebSocket(address), now = () => performance.now(),
    timers = {start: (fn, ms) => setTimeout(fn, ms), clear: id => clearTimeout(id)},
    sha256 = pcmDigest, onReady = () => {}, onOutcome = () => {}} = {}) {
    this.url = url;
    this.createSocket = createSocket;
    this.timers = timers;
    this.now = now;
    this.sha256 = sha256;
    this.onReady = onReady;
    this.onOutcome = onOutcome;
  }

  get ready() { return this.#ready && this.#socket?.readyState === 1; }
  get supportsPauseCheck() { return this.ready && this.#pauseCheck; }

  negotiate(capabilities) {
    if (!supportsStream(capabilities)) {
      this.stop();
      return;
    }
    if (this.#disabled || this.#offered) return;
    this.#offered = true;
    this.#connected = false;
    this.#retry = 0;
    this.#sendFailed = false;
    this.#connect();
  }

  begin({id, session, capture, captureMode = "manual", accountId, ownerGeneration, onset, live}, onResult) {
    if (!this.ready || this.#turns.has(id) || this.#turns.size >= MAX_OPEN_TURNS_PER_SOCKET) return false;
    const used = new Set([...this.#turns.values()].map(turn => turn.begin.slot));
    let slot = 0;
    while (used.has(slot)) slot++;
    const begin = {
      type: "turn_begin", turn_id: id, session_id: session, slot, rate: RATE, live, capture,
      ...onset, capture_mode: captureMode, account_id: accountId ?? "local",
      ...(accountId != null ? {owner_generation: ownerGeneration ?? "original"} : {}), existing: true,
    };
    try { encodeText(begin); } catch { return false; }
    const turn = {begin, onResult, log: [], pending: new Int16Array(MAX_FRAME_SAMPLES), pendingSize: 0,
      frontier: 0, sentFrontier: 0, position: 0, admitted: false, released: !live,
      progressAt: this.now(), restarts: 0, repairs: 0, marks: 0, captures: 1, annotations: []};
    this.#turns.set(id, turn);
    if (!this.#openTurn(turn)) {
      if (this.#turns.get(id) === turn) this.#finish(turn);
      return false;
    }
    return true;
  }

  append(id, pcm) {
    const turn = this.#turns.get(id);
    if (!turn || turn.closing || turn.publishing || turn.end) return false;
    return this.#append(turn, pcm);
  }

  pauseCheck(id, checkId, {firstSample, endSample}, signal) {
    const turn = this.#turns.get(id);
    if (!this.supportsPauseCheck || !turn?.admitted || turn.closing || turn.released || turn.end || signal?.aborted
      || !Number.isInteger(checkId) || checkId < 1 || checkId > U32_MAX
      || !Number.isInteger(firstSample) || !Number.isInteger(endSample) || firstSample < 0
      || endSample <= firstSample || endSample - firstSample > MAX_PAUSE_CHECK_SAMPLES
      || turn.sentFrontier < endSample || turn.replayIndex < turn.replay.length || turn.position < turn.log.length
      || this.#socket.bufferedAmount > BUFFER_LIMIT
      || turn.annotations.some(mark => mark.kind === "cancelled" && mark.first_sample < endSample
        && mark.end_sample > firstSample)) return null;
    this.#settlePauseCheck(turn, null);
    let pending;
    const promise = new Promise(resolve => { pending = {checkId, resolve}; });
    turn.pauseCheck = pending;
    const onAbort = () => {
      if (turn.pauseCheck === pending) {
        turn.pauseCheck = null;
        pending.resolve(null);
      }
    };
    signal?.addEventListener("abort", onAbort, {once: true});
    pending.sent = this.#send(encodeText({type: "turn_pause_check", turn_id: id, check_id: checkId,
      first_sample: firstSample, end_sample: endSample}));
    if (!pending.sent) onAbort();
    return promise.finally(() => signal?.removeEventListener("abort", onAbort));
  }

  #settlePauseCheck(turn, result) {
    const pending = turn.pauseCheck;
    turn.pauseCheck = null;
    // A sent check may still be running after the socket or turn goes away.
    pending?.resolve(result ?? (pending.sent ? {provenance: "unavailable"} : null));
  }

  #append(turn, pcm) {
    if (turn.frontier + turn.pendingSize + pcm.length > MAX_TURN_SAMPLES) {
      this.#abandon(turn, {type: "fallback"});
      return false;
    }
    for (let offset = 0; offset < pcm.length;) {
      const length = Math.min(MAX_FRAME_SAMPLES - turn.pendingSize, pcm.length - offset);
      turn.pending.set(pcm.subarray(offset, offset + length), turn.pendingSize);
      turn.pendingSize += length;
      offset += length;
      if (turn.pendingSize === MAX_FRAME_SAMPLES) this.#frame(turn);
    }
    this.#flush(turn);
    return true;
  }

  mark(id, kind, first, end) {
    const turn = this.#turns.get(id);
    if (!turn || turn.closing || turn.publishing || turn.end) return false;
    return this.#mark(turn, kind, first, end);
  }

  #mark(turn, kind, first, end) {
    const id = turn.begin.turn_id;
    const frontier = turn.frontier + turn.pendingSize;
    if (!CLIENT_MARK_KINDS.includes(kind) || !Number.isInteger(first) || !Number.isInteger(end)
      || first < 0 || end <= first || first > frontier
      || end > MAX_TURN_SAMPLES || (kind === "gap" && first !== frontier)
      || (kind === "reply_playing" && end > frontier)) return false;
    if (++turn.marks > MAX_MARKS_PER_TURN) {
      this.#abandon(turn, {type: "fallback"});
      return false;
    }
    const message = markMessage(id, kind, first, end);
    if (kind === "reply_playing" || kind === "cancelled" && end > turn.frontier && end < frontier) {
      turn.annotations.push(message);
      this.#annotations(turn);
    } else {
      if (kind === "gap" || end >= frontier) this.#frame(turn);
      turn.log.push({message});
      turn.frontier = Math.max(turn.frontier, end);
    }
    this.#flush(turn);
    return true;
  }

  changeCapture(id, capture, cause = "server_setting") {
    const turn = this.#turns.get(id);
    if (!turn || turn.closing || turn.publishing || turn.end) return false;
    const message = {type: "turn_capture", turn_id: id, first_sample: turn.frontier + turn.pendingSize, cause, capture};
    try { encodeText(message); } catch { return false; }
    if (++turn.captures > MAX_CAPTURES_PER_TURN) {
      this.#abandon(turn, {type: "fallback"});
      return false;
    }
    this.#frame(turn);
    turn.log.push({message});
    this.#flush(turn);
    return true;
  }

  release(id) {
    const turn = this.#turns.get(id);
    if (!turn) return;
    turn.released = true;
    this.#settlePauseCheck(turn, null);
    if (!this.ready && !turn.end) this.#abandon(turn, {type: "fallback"});
  }

  async publish(id, {pcm, digest}, first = 0, replyMarks = []) {
    const turn = this.#turns.get(id);
    if (!turn || turn.closing || turn.publishing || turn.end) return false;
    turn.released = true;
    this.#settlePauseCheck(turn, null);
    turn.publishing = true;
    if (!this.ready) {
      this.#abandon(turn, {type: "fallback"});
      return false;
    }
    let matches = null;
    try {
      if (Number.isInteger(first) && first >= 0 && first <= turn.frontier + turn.pendingSize
        && pcm.length && digest === await this.sha256(pcm)) {
        matches = matchingPrefix(turn, pcm, first);
      }
    } catch {
      // The ordered dispatcher still has the sealed bytes for its existing delivery path.
    }
    if (this.#turns.get(id) !== turn || turn.closing) return false;
    if (!matches || !this.#append(turn, pcm.subarray(matches.offset))) {
      this.#abandon(turn, {type: "fallback"});
      return false;
    }
    this.#frame(turn);
    const endSample = matches.end + pcm.length - matches.offset;
    for (const [markFirst, markEnd] of replyMarks ?? []) {
      const clampedFirst = Math.max(0, markFirst);
      const clampedEnd = Math.min(endSample, markEnd);
      if (clampedEnd > clampedFirst && !this.#mark(turn, "reply_playing", clampedFirst, clampedEnd)) {
        return false;
      }
    }
    turn.end = endMessage(id, first, endSample, digest);
    this.#flush(turn);
    return true;
  }

  cancel(id) {
    const turn = this.#turns.get(id);
    if (turn) this.#abandon(turn);
  }

  draining(id) {
    const turn = this.#turns.get(id);
    return Boolean(turn && !turn.closing && this.now() - turn.progressAt < STALL_MS);
  }

  stop() {
    this.#offered = false;
    this.#sendFailed = false;
    for (const turn of this.#turns.values()) this.#abandon(turn, {type: "fallback"});
    this.#closeSocket();
    this.#dropTurns();
  }

  #connect() {
    let socket;
    try {
      socket = this.createSocket(this.url ?? streamUrl());
    } catch {
      this.#reconnect();
      return;
    }
    this.#socket = socket;
    this.#helloBy = this.now() + HELLO_MS;
    this.#connectionTimer = this.timers.start(() => this.#loseSocket(socket), HELLO_MS);
    socket.onopen = () => {
      if (this.#socket === socket) this.#send(encodeText({type: "hello", version: WIRE_VERSION, capabilities: CAPABILITIES}));
    };
    socket.onmessage = ({data}) => {
      if (this.#socket === socket) this.#receive(data);
    };
    socket.onclose = ({code}) => this.#loseSocket(socket, code);
  }

  #receive(data) {
    let message;
    try {
      if (typeof data !== "string") throw new TypeError("server message must be text");
      message = decodeText(data);
    } catch {
      this.#loseSocket(this.#socket, CLOSE_PROTOCOL_ERROR);
      return;
    }
    if (!message) return;
    if (!this.#ready) {
      if (message.type !== "hello") return;
      if (this.now() >= this.#helloBy) {
        this.#loseSocket(this.#socket);
        return;
      }
      if (message.version !== WIRE_VERSION || !supportsStream(message.capabilities)) {
        this.#loseSocket(this.#socket, CLOSE_UNSUPPORTED_VERSION);
        return;
      }
      this.timers.clear(this.#connectionTimer);
      this.#connectionTimer = null;
      this.#ready = true;
      this.#pauseCheck = message.capabilities.includes(PAUSE_CHECK_CAPABILITY);
      this.#connected = true;
      if (!this.#turns.size && !this.#sendFailed) this.#retry = 0;
      for (const turn of this.#turns.values()) {
        if (!turn.noResume) this.#openTurn(turn, true);
      }
      if (this.ready) this.onReady();
      return;
    }
    if (message.type === "audio_turn_outcome") {
      this.onOutcome(message);
      return;
    }
    const turn = this.#turns.get(message.turn_id);
    if (!turn) return;
    if (message.type === "turn_progress") this.#progress(turn, message);
    if (message.type === "audio_turn_ack") this.#ack(turn, message);
    if (message.type === "turn_pause_result" && turn.pauseCheck?.checkId === message.check_id) {
      this.#settlePauseCheck(turn, message.status === "ok"
        ? {decision: message.decision, probability: message.probability, provenance: "model"} : {provenance: message.status});
    }
  }

  #openTurn(turn, resume = false) {
    this.#settlePauseCheck(turn, null);
    turn.admitted = false;
    turn.resuming = resume;
    turn.position = 0;
    turn.replay = [];
    turn.replayIndex = 0;
    turn.endSent = false;
    turn.sentFrontier = 0;
    this.#watch(turn);
    const {turn_id, session_id, slot} = turn.begin;
    return this.#send(encodeText(resume ? {type: "turn_resume", turn_id, session_id, slot} : turn.begin));
  }

  #progress(turn, {acked_samples: acked, refused}) {
    this.#watch(turn);
    if (refused === "warming") {
      this.#finish(turn, {type: "fallback"});
      return;
    }
    if (refused === "unknown_turn") {
      if (turn.closing || turn.released || turn.restarts++) this.#finish(turn, {type: "fallback"});
      else this.#openTurn(turn);
      return;
    }
    if (refused && (TERMINAL.has(refused) || TRANSPORT_LIMITS.has(refused))) {
      if (turn.closing) {
        this.#empty(turn);
        return;
      }
      const result = TERMINAL.has(refused) ? {type: "rejected", reason: refused} : {type: "fallback"};
      this.#abandon(turn, result, {refused: true});
      return;
    }
    if (refused && !["gap", "overlap", "incomplete"].includes(refused)) {
      this.#abandon(turn, {type: "fallback"}, {refused: true});
      return;
    }
    if (!turn.admitted && refused) return;
    const admittedNow = !turn.admitted;
    // A resume can acknowledge the same prefix on every socket without accepting another sample.
    const advanced = acked > (turn.acked ?? 0);
    if (!refused && ((admittedNow && !turn.resuming) || advanced)) {
      this.#retry = 0;
      this.#sendFailed = false;
    }
    turn.admitted = true;
    turn.sentFrontier = Math.max(turn.sentFrontier, acked);
    if (advanced) turn.repairs = 0;
    turn.acked = acked;
    if (turn.closing) {
      this.#empty(turn);
      return;
    }
    if (refused && ++turn.repairs > 3) {
      this.#abandon(turn, {type: "fallback"});
      return;
    }
    if (refused || admittedNow && (turn.resuming || acked > 0)) {
      if (admittedNow) turn.position = turn.log.length;
      turn.replay = resumeReplay(turn.log.slice(0, turn.position), acked);
      turn.replayIndex = 0;
      turn.endSent = false;
    }
    this.#flush(turn);
  }

  #ack(turn, reply) {
    if (turn.closing) {
      this.#finish(turn);
    } else if (reply.status === "accepted" && reply.acceptance === "durable_audio"
      && reply.session_id === turn.begin.session_id && (turn.endSent || turn.resuming)) {
      this.#retry = 0;
      this.#sendFailed = false;
      this.#finish(turn, {type: "accepted"});
    } else if (TERMINAL.has(reply.reason)) {
      this.#finish(turn, {type: "rejected", reason: reply.reason, quiet: reply.quiet});
    } else {
      this.#finish(turn, {type: "fallback"});
    }
  }

  #frame(turn) {
    if (!turn.pendingSize) return;
    const pcm = turn.pending.slice(0, turn.pendingSize);
    turn.log.push({frame: {first_sample: turn.frontier, pcm}});
    turn.frontier += pcm.length;
    turn.pendingSize = 0;
    this.#annotations(turn);
  }

  #annotations(turn) {
    const waiting = [];
    for (const message of turn.annotations) {
      if (message.end_sample <= turn.frontier) turn.log.push({message});
      else waiting.push(message);
    }
    turn.annotations = waiting;
  }

  #sendEntry(turn, {frame, message}) {
    if (!this.#send(frame ? encodeBinary({slot: turn.begin.slot, ...frame}) : encodeText(message))) return false;
    turn.sentFrontier = Math.max(turn.sentFrontier, frame ? frame.first_sample + frame.pcm.length
      : message.end_sample ?? message.first_sample);
    return true;
  }

  #flush(turn) {
    if (!this.ready || !turn.admitted || turn.closing) return;
    while (turn.replayIndex < turn.replay.length) {
      if (this.#socket.bufferedAmount > BUFFER_LIMIT || !this.#sendEntry(turn, turn.replay[turn.replayIndex])) return;
      turn.replayIndex++;
    }
    turn.replay = [];
    turn.replayIndex = 0;
    while (turn.position < turn.log.length && !(this.#socket.bufferedAmount > BUFFER_LIMIT)) {
      if (!this.#sendEntry(turn, turn.log[turn.position])) return;
      turn.position++;
    }
    if (turn.position === turn.log.length && turn.end && !turn.endSent) {
      turn.endSent = this.#send(encodeText(turn.end));
    }
  }

  #empty(turn) {
    if (!this.ready || turn.endSent) return;
    const {turn_id: id} = turn.begin;
    if (turn.erase && turn.sentFrontier > 0
      && !this.#send(encodeText(markMessage(id, "cancelled", 0, turn.sentFrontier)))) return;
    turn.endSent = this.#send(encodeText(endMessage(id, 0, 0, EMPTY_SHA256)));
  }

  #abandon(turn, result, {refused = false} = {}) {
    if (this.#turns.get(turn.begin.turn_id) !== turn) return;
    this.#settlePauseCheck(turn, null);
    if (!this.ready && (!this.#offered || this.#disabled)) {
      this.#finish(turn, result);
      return;
    }
    if (!turn.closing) {
      turn.closing = true;
      turn.erase = !refused;
      turn.noResume = refused;
      turn.log = [];
      turn.replay = [];
      turn.annotations = [];
      turn.pendingSize = 0;
      if (this.ready) {
        if (turn.admitted || refused) this.#empty(turn);
        if (this.#turns.get(turn.begin.turn_id) === turn) this.#watch(turn);
      }
    }
    this.#report(turn, result);
  }

  #report(turn, result) {
    const callback = turn.onResult;
    turn.onResult = null;
    if (result) callback?.(result);
  }

  #finish(turn, result) {
    this.#settlePauseCheck(turn, null);
    this.timers.clear(turn.timer);
    this.#turns.delete(turn.begin.turn_id);
    this.#report(turn, result);
  }

  #watch(turn) {
    turn.progressAt = this.now();
    this.timers.clear(turn.timer);
    turn.timer = this.timers.start(() => {
      if (turn.closing || !turn.admitted || turn.endSent) this.#loseSocket(this.#socket);
      else this.#abandon(turn, {type: "fallback"});
    }, STALL_MS);
  }

  #send(data) {
    const socket = this.#socket;
    if (!socket) return false;
    if (socket.readyState !== 1) {
      // Let the close event supply its code before deciding whether to reconnect.
      return false;
    }
    try {
      socket.send(data);
      return true;
    } catch {
      this.#sendFailed = true;
      this.#loseSocket(socket);
      return false;
    }
  }

  #closeSocket(code) {
    this.timers.clear(this.#connectionTimer);
    this.#connectionTimer = null;
    const socket = this.#socket;
    this.#ready = false;
    this.#pauseCheck = false;
    this.#socket = null;
    for (const turn of this.#turns.values()) this.#settlePauseCheck(turn, null);
    try { socket?.close(code); } catch { /* The connection is already unusable. */ }
  }

  #dropTurns() {
    for (const turn of this.#turns.values()) this.#finish(turn, {type: "fallback"});
  }

  #loseSocket(socket, code) {
    if (!socket || socket !== this.#socket) return;
    this.#closeSocket(code === CLOSE_PROTOCOL_ERROR || code === CLOSE_UNSUPPORTED_VERSION ? code : undefined);
    if (code === CLOSE_PROTOCOL_ERROR || code === CLOSE_UNSUPPORTED_VERSION) this.#disabled = true;
    for (const turn of [...this.#turns.values()]) {
      this.timers.clear(turn.timer);
      if (turn.closing) {
        if (turn.noResume || turn.endSent) this.#finish(turn);
      } else if (turn.released && !turn.end) {
        this.#abandon(turn, {type: "fallback"});
      }
    }
    this.#reconnect();
  }

  #reconnect() {
    if (this.#disabled || !this.#offered || !this.#connected && !this.#turns.size || this.#retry >= BACKOFF_MS.length) {
      this.#dropTurns();
      return;
    }
    this.#connectionTimer = this.timers.start(() => this.#connect(), BACKOFF_MS[this.#retry++]);
  }
}
