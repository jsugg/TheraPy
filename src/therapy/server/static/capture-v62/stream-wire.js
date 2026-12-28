/* Voice stream v2 wire codec; the contract is docs/voice-stream-v2.md.
 * The Python twin is therapy/voice/stream_wire.py. Both must produce and accept exactly
 * the golden vectors in tests/fixtures/voice_stream_v2/. */

export const WIRE_VERSION = 1;
export const CAPABILITY = "voice_stream_v2";
export const META_CAPABILITY = "voice_stream_v2_meta";
export const PAUSE_CHECK_CAPABILITY = "voice_stream_v2_pause_check";
export const RATE = 16000;
export const MAX_PAUSE_CHECK_SAMPLES = 8 * RATE;
export const HEADER_BYTES = 8;
export const MAX_FRAME_SAMPLES = RATE / 10;
export const MAX_TEXT_BYTES = 8192;
export const MAX_TURN_SAMPLES = RATE * 600;
export const MAX_JSON_DEPTH = 8;
export const MAX_SAFE_INTEGER = Number.MAX_SAFE_INTEGER;
export const MAX_MARKS_PER_TURN = 16384;
export const MARK_BYTES = 32;
export const MAX_CAPTURES_PER_TURN = 16;
export const MAX_OPEN_TURNS_PER_SOCKET = 4;
export const MAX_OPEN_TURNS_PER_SESSION = 8;
export const MAX_SPOOLED_BYTES = 64 * 1024 * 1024;
export const U32_MAX = 2 ** 32 - 1;
export const EMPTY_SHA256 = "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855";
export const RECOVERABLE_REFUSALS = Object.freeze(["gap", "overlap", "incomplete", "unknown_turn"]);
export const CLIENT_MARK_KINDS = Object.freeze(["gap", "reply_playing", "cancelled"]);
export const CAPTURE_MODES = Object.freeze(["manual", "hands_free"]);
export const CLOSE_PROTOCOL_ERROR = 4400;
export const CLOSE_UNSUPPORTED_VERSION = 4426;

const TURN_ID = /^[\x20-\x7e]{1,256}$/;
const SESSION_ID = /^[0-9a-f]{32}$/;
const SHA256 = /^[0-9a-f]{64}$/;
const CAPABILITY_NAME = /^[\x20-\x7e]{1,64}$/;
const LABEL = /^[\x20-\x7e]{1,128}$/;
const WORD = /^[a-z_]{1,64}$/;
const EXTRA_KEY = /^[A-Za-z][A-Za-z0-9_]{0,63}$/;
const FORBIDDEN_CAPTURE_KEYS = new Set(["deviceId", "groupId"]);
const OUTCOME_STATUSES = new Set(["unheard", "failed", "audio_failed"]);
const encoder = new TextEncoder();

export class WireError extends Error {
  constructor(code, field = null) {
    super(field === null ? code : `${code}: ${field}`);
    this.code = code;
    this.field = field;
  }
}

function checkPcm(firstSample, samples) {
  if (samples === 0) throw new WireError("pcm_empty");
  if (samples > MAX_FRAME_SAMPLES) throw new WireError("pcm_too_long");
  if (!(firstSample >= 0) || firstSample + samples > U32_MAX) throw new WireError("offset_range");
}

/** {slot, first_sample, pcm: Int16Array} to the binary frame bytes. */
export function encodeBinary({slot, first_sample, pcm}) {
  if (!(pcm instanceof Int16Array)) throw new WireError("pcm_odd");
  checkPcm(first_sample, pcm.length);
  if (!Number.isInteger(first_sample)) throw new WireError("offset_range");
  if (!Number.isInteger(slot) || slot < 0 || slot > 255) throw new WireError("slot");
  const bytes = new Uint8Array(HEADER_BYTES + 2 * pcm.length);
  const view = new DataView(bytes.buffer);
  view.setUint8(0, WIRE_VERSION);
  view.setUint8(1, slot);
  view.setUint16(2, 0, true);
  view.setUint32(4, first_sample, true);
  for (let index = 0; index < pcm.length; index += 1) view.setInt16(HEADER_BYTES + 2 * index, pcm[index], true);
  return bytes;
}

/** Binary frame bytes (ArrayBuffer or view) to {slot, first_sample, pcm: Int16Array}. */
export function decodeBinary(data) {
  const bytes = data instanceof ArrayBuffer
    ? new Uint8Array(data) : new Uint8Array(data.buffer, data.byteOffset, data.byteLength);
  if (bytes.length < HEADER_BYTES) throw new WireError("header");
  const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  if (view.getUint8(0) !== WIRE_VERSION) throw new WireError("version");
  if (view.getUint16(2, true) !== 0) throw new WireError("reserved");
  const slot = view.getUint8(1);
  const firstSample = view.getUint32(4, true);
  const length = bytes.length - HEADER_BYTES;
  if (length % 2) throw new WireError("pcm_odd");
  checkPcm(firstSample, length / 2);
  const pcm = new Int16Array(length / 2);
  for (let index = 0; index < pcm.length; index += 1) pcm[index] = view.getInt16(HEADER_BYTES + 2 * index, true);
  return {slot, first_sample: firstSample, pcm};
}

/** What to resend after `turn_resume` answers `ackedSamples`: the turn's log of frames
 * ({frame: {first_sample, pcm}}) and messages ({message}) in its original order, minus the
 * frames the server already holds. Marks and capture records all go again; the server
 * ignores the ones it has. */
export function resumeReplay(log, ackedSamples) {
  return log.filter(item => !item.frame || item.frame.first_sample + item.frame.pcm.length > ackedSamples);
}

/** The validated message in canonical form, or null for a type this version does not know. */
export function decodeText(text) {
  if (encoder.encode(text).length > MAX_TEXT_BYTES) throw new WireError("too_large");
  checkDepth(text);
  let value;
  try {
    value = JSON.parse(text);
  } catch {
    throw new WireError("json");
  }
  return normalize(value);
}

export function encodeText(message) {
  if (valueDepth(message) > MAX_JSON_DEPTH) throw new WireError("depth");
  const normalized = normalize(message);
  if (normalized === null) throw new WireError("type");
  const text = JSON.stringify(normalized);
  if (encoder.encode(text).length > MAX_TEXT_BYTES) throw new WireError("too_large");
  return text;
}

function checkDepth(text) {
  let depth = 0;
  let inString = false;
  let escaped = false;
  for (const char of text) {
    if (inString) {
      if (escaped) escaped = false;
      else if (char === "\\") escaped = true;
      else if (char === '"') inString = false;
    } else if (char === '"') {
      inString = true;
    } else if (char === "[" || char === "{") {
      depth += 1;
      if (depth > MAX_JSON_DEPTH) throw new WireError("depth");
    } else if (char === "]" || char === "}") {
      depth -= 1;
    }
  }
}

function valueDepth(value) {
  let deepest = 0;
  const stack = [[value, 1]];
  while (stack.length) {
    const [item, depth] = stack.pop();
    if (item === null || typeof item !== "object") continue;
    deepest = Math.max(deepest, depth);
    if (deepest > MAX_JSON_DEPTH) break;
    for (const child of Object.values(item)) stack.push([child, depth + 1]);
  }
  return deepest;
}

function isObject(value) {
  return value !== null && typeof value === "object" && !Array.isArray(value);
}

function normalize(value) {
  if (!isObject(value)) throw new WireError("not_object");
  const kind = Object.hasOwn(value, "type") ? value.type : undefined;
  if (typeof kind !== "string") throw new WireError("type");
  const shape = SHAPES.get(kind);
  return shape ? {type: kind, ...shape(new Reader(value, ""))} : null;
}

class Reader {
  constructor(source, path) {
    this.source = source;
    this.path = path;
  }

  field(key) { return `${this.path}${key}`; }

  has(key) { return Object.hasOwn(this.source, key); }

  get(key) {
    if (!this.has(key)) throw new WireError("field", this.field(key));
    return this.source[key];
  }

  matching(key, pattern) {
    const value = this.get(key);
    if (typeof value !== "string" || !pattern.test(value)) throw new WireError("field", this.field(key));
    return value;
  }

  integer(key, low = 0, high = U32_MAX) {
    const value = this.get(key);
    if (!Number.isInteger(value) || value < low || value > high) throw new WireError("field", this.field(key));
    return value === 0 ? 0 : value;
  }

  boolean(key) {
    const value = this.get(key);
    if (typeof value !== "boolean") throw new WireError("field", this.field(key));
    return value;
  }

  nullable(key, read) {
    return this.get(key) === null ? null : read.call(this, key);
  }

  child(key) {
    const value = this.get(key);
    if (!isObject(value)) throw new WireError("field", this.field(key));
    return new Reader(value, `${this.field(key)}.`);
  }

  extras(known) {
    return extraObject(this.source, this.path, known);
  }
}

function extraObject(source, path, known = []) {
  const keys = Object.keys(source).filter(key => !known.includes(key));
  for (const key of [...keys].sort()) {
    if (!EXTRA_KEY.test(key) || FORBIDDEN_CAPTURE_KEYS.has(key)) throw new WireError("field", `${path}${key}`);
  }
  const extra = {};
  for (const key of keys) extra[key] = extraValue(source[key], `${path}${key}`);
  return extra;
}

function extraValue(value, path) {
  if (value === null || typeof value === "boolean") return value;
  if (typeof value === "number") {
    if (Number.isSafeInteger(value)) return value === 0 ? 0 : value;
  } else if (typeof value === "string") {
    if (!/\p{Cs}/u.test(value)) return value;
  } else if (Array.isArray(value)) {
    return value.map((item, index) => extraValue(item, `${path}.${index}`));
  } else if (isObject(value)) {
    return extraObject(value, `${path}.`);
  }
  throw new WireError("field", path);
}

function hello(r) {
  const version = r.integer("version", 1);
  const capabilities = r.get("capabilities");
  if (!Array.isArray(capabilities)) throw new WireError("field", "capabilities");
  for (const item of capabilities) {
    if (typeof item !== "string" || !CAPABILITY_NAME.test(item)) throw new WireError("field", "capabilities");
  }
  return {version, capabilities: [...capabilities]};
}

const SETTINGS_FLAGS = ["echoCancellation", "noiseSuppression", "autoGainControl"];
const SETTINGS_COUNTS = ["sampleRate", "channelCount"];
const CAPTURE_KEYS = ["kind", "settings", "browser", "resampler", "build"];

function capture(r) {
  const kind = r.get("kind");
  if (kind !== "mstp" && kind !== "worklet") throw new WireError("field", r.field("kind"));
  const s = r.child("settings");
  const settings = {};
  for (const key of SETTINGS_FLAGS) settings[key] = s.nullable(key, s.boolean);
  for (const key of SETTINGS_COUNTS) settings[key] = s.nullable(key, s.integer);
  Object.assign(settings, s.extras([...SETTINGS_FLAGS, ...SETTINGS_COUNTS]));
  const b = r.child("browser");
  const browser = {family: b.matching("family", LABEL), version: b.matching("version", LABEL),
    ...b.extras(["family", "version"])};
  const z = r.child("resampler");
  const resampler = {id: z.matching("id", LABEL), version: z.matching("version", LABEL),
    ...z.extras(["id", "version"])};
  return {kind, settings, browser, resampler, build: r.matching("build", LABEL), ...r.extras(CAPTURE_KEYS)};
}

function turnBegin(r) {
  const turnId = r.matching("turn_id", TURN_ID);
  const sessionId = r.matching("session_id", SESSION_ID);
  const slot = r.integer("slot", 0, 255);
  if (r.integer("rate") !== RATE) throw new WireError("field", "rate");
  const message = {turn_id: turnId, session_id: sessionId, slot, rate: RATE, live: r.boolean("live"),
    capture: capture(r.child("capture"))};
  if (r.has("client_session_epoch_id") || r.has("onset_mono_ms")) {
    message.client_session_epoch_id = r.matching("client_session_epoch_id", /^[A-Za-z0-9:_-]{1,128}$/);
    const onset = r.get("onset_mono_ms");
    if (!Number.isFinite(onset) || onset < 0 || onset > MAX_SAFE_INTEGER) {
      throw new WireError("field", r.field("onset_mono_ms"));
    }
    message.onset_mono_ms = onset;
  }
  if (r.has("capture_mode")) {
    const mode = r.get("capture_mode");
    if (!CAPTURE_MODES.includes(mode)) throw new WireError("field", "capture_mode");
    message.capture_mode = mode;
  }
  if (r.has("account_id")) message.account_id = r.matching("account_id", LABEL);
  if (r.has("owner_generation")) message.owner_generation = r.matching("owner_generation", LABEL);
  if (r.has("existing")) message.existing = r.boolean("existing");
  return message;
}

function turnMark(r) {
  const turnId = r.matching("turn_id", TURN_ID);
  const kind = r.get("kind");
  if (typeof kind !== "string" || !CLIENT_MARK_KINDS.includes(kind)) throw new WireError("field", "kind");
  const firstSample = r.integer("first_sample");
  return {turn_id: turnId, kind, first_sample: firstSample, end_sample: r.integer("end_sample", firstSample + 1)};
}

function turnCapture(r) {
  const message = {turn_id: r.matching("turn_id", TURN_ID), first_sample: r.integer("first_sample")};
  if (r.has("cause")) message.cause = r.matching("cause", WORD);
  message.capture = capture(r.child("capture"));
  return message;
}

function turnEnd(r) {
  const turnId = r.matching("turn_id", TURN_ID);
  const firstSample = r.integer("first_sample");
  const endSample = r.integer("end_sample", firstSample);
  return {turn_id: turnId, first_sample: firstSample, end_sample: endSample, sha256: r.matching("sha256", SHA256)};
}

function turnResume(r) {
  return {turn_id: r.matching("turn_id", TURN_ID), session_id: r.matching("session_id", SESSION_ID),
    slot: r.integer("slot", 0, 255)};
}

function turnPauseCheck(r) {
  const turnId = r.matching("turn_id", TURN_ID);
  const checkId = r.integer("check_id", 1);
  const firstSample = r.integer("first_sample");
  return {turn_id: turnId, check_id: checkId, first_sample: firstSample,
    end_sample: r.integer("end_sample", firstSample + 1, Math.min(U32_MAX, firstSample + MAX_PAUSE_CHECK_SAMPLES))};
}

function turnPauseResult(r) {
  const turnId = r.matching("turn_id", TURN_ID);
  const checkId = r.integer("check_id", 1);
  const status = r.get("status");
  if (!["ok", "incomplete", "unavailable"].includes(status)) throw new WireError("field", "status");
  const message = {turn_id: turnId, check_id: checkId, status};
  if (status === "ok") {
    const decision = r.get("decision");
    if (decision !== "commit" && decision !== "extend") throw new WireError("field", "decision");
    const probability = r.get("probability");
    if (!Number.isFinite(probability) || probability < 0 || probability > 1) {
      throw new WireError("field", "probability");
    }
    Object.assign(message, {decision, probability});
  } else {
    for (const key of ["decision", "probability"]) {
      if (r.has(key)) throw new WireError("field", key);
    }
  }
  return message;
}

function turnProgress(r) {
  const message = {turn_id: r.matching("turn_id", TURN_ID), acked_samples: r.integer("acked_samples")};
  if (r.has("refused")) message.refused = r.matching("refused", WORD);
  return message;
}

function audioTurnAck(r) {
  const message = {turn_id: r.matching("turn_id", TURN_ID), status: r.matching("status", WORD)};
  if (r.has("reason")) message.reason = r.matching("reason", WORD);
  if (r.has("quiet")) message.quiet = r.boolean("quiet");
  if (r.has("session_id")) message.session_id = r.matching("session_id", SESSION_ID);
  if (r.has("acceptance")) message.acceptance = r.matching("acceptance", WORD);
  return message;
}

function audioTurnOutcome(r) {
  const message = {turn_id: r.matching("turn_id", TURN_ID), session_id: r.matching("session_id", SESSION_ID)};
  const status = r.get("status");
  if (typeof status !== "string" || !OUTCOME_STATUSES.has(status)) throw new WireError("field", "status");
  message.status = status;
  message.revision = r.integer("revision");
  if (r.has("reason")) message.reason = r.matching("reason", WORD);
  if (r.has("retryable")) message.retryable = r.boolean("retryable");
  if (r.has("quiet")) message.quiet = r.boolean("quiet");
  return message;
}

const SHAPES = new Map([
  ["hello", hello],
  ["turn_begin", turnBegin],
  ["turn_mark", turnMark],
  ["turn_capture", turnCapture],
  ["turn_end", turnEnd],
  ["turn_resume", turnResume],
  ["turn_pause_check", turnPauseCheck],
  ["turn_pause_result", turnPauseResult],
  ["turn_progress", turnProgress],
  ["audio_turn_ack", audioTurnAck],
  ["audio_turn_outcome", audioTurnOutcome],
]);
