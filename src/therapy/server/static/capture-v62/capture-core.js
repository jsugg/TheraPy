/* capture-v62. The capture worker's logic, host-agnostic: the worker runs it, and the page
 * runs the same module when a worker cannot be created or never comes up. */
import {NativeFrameAssembler} from "./native-frame-marker.js";
import {TurnLedger} from "./turn-ledger.js";
import {PCM_TRANSFER_SAMPLES, mapEffectPcm} from "./pcm-transfer.js";
import {CAPTURE_RATE, normalizePcm, TURN_CHECK_SAMPLES} from "./capture-pcm.js";
import {PcmResampler, floatToPcm16} from "../capture-v61/mic-capture-pcm.js";

// The relay feeds the render graph at its own rate, so no WebAudio resampler touches the source
// marker, in fixed 10 ms blocks, and at most this far ahead of real time: the WebAudio sink's FIFO
// holds about 50 ms and drops what overflows it.
const RELAY_RATE = 16000;
const RELAY_BLOCK = 160;
const RELAY_AHEAD_MS = 40;
const RELAY_INFLIGHT_SAMPLES = RELAY_BLOCK * 3;
const RELAY_RENDER_FRESH_MS = 25;
const MARKER_MODULUS = 2 ** 24;
const SECOND_US = 1_000_000;
const RAW_CLOCK_ALLOWANCE_US = 20_000;
const RAW_REALM_TOLERANCE_US = 200;
const RAW_BURST_US = 4 * 128 * SECOND_US / RELAY_RATE;
const STAGED_SETTLEMENTS = new Set(["release", "draft", "interrupt", "cancel", "deadline", "idle-deadline",
  "proposal-deadline", "eof", "native-raw-eof", "fault", "source-cutoff", "relay-track-ended"]);

// PCM16 as floats that the capture quantizer (floatToPcm16) maps back to the same samples.
function pcm16ToFloat(pcm) {
  return Float32Array.from(pcm, value => value === 0 ? 0 : value < 0 ? (value - 0.5) / 0x8000 : (value + 0.5) / 0x7fff);
}

// Chromium can retimestamp the same processor's queue when its readable moves from the page
// to the worker. Only the clock moves; raw PCM and the sinc history belong to the same source.
function relayClock(offsetUs, attachedUs, canCalibratePage = false) {
  let firstReadUs = null, previous = null;
  let timestampRealm = "page", realmTransitions = 0, certain = offsetUs === 0;

  return {
    read(timestamp, durationUs, count, receivedUs) {
      firstReadUs ??= receivedUs;
      const workerTimestamp = timestamp + offsetUs;
      const plausible = value => value >= attachedUs - RAW_CLOCK_ALLOWANCE_US
        && value <= receivedUs + RAW_CLOCK_ALLOWANCE_US;
      if (!previous && !plausible(timestamp) && !plausible(workerTimestamp)) timestampRealm = "ticks";
      const prefixRealm = timestampRealm;
      let reanchored = previous && timestampRealm === "ticks"
        && !plausible(timestamp) && plausible(workerTimestamp);
      if (reanchored) {
        timestampRealm = "worker";
        certain = true;
        realmTransitions++;
      }
      if (Math.abs(offsetUs) > RAW_REALM_TOLERANCE_US && timestampRealm === "page" && plausible(workerTimestamp)) {
        const workerFirst = !previous && !plausible(timestamp);
        const rawStep = previous ? timestamp - previous.timestamp - previous.durationUs : 0;
        const shiftedStep = offsetUs + rawStep;
        const lostPackets = previous ? Math.round(shiftedStep / previous.durationUs) : 0;
        const exactStep = previous && previous.timestamp <= firstReadUs + RAW_BURST_US
          && lostPackets >= 0 && lostPackets <= count
          && Math.abs(shiftedStep - lostPackets * previous.durationUs) <= RAW_REALM_TOLERANCE_US;
        // A page label before this processor could have captured anything cannot be its clock.
        // In that case the residual can include normal WebAudio capture jitter at handoff.
        const countedPackets = Math.max(0, Math.min(count, lostPackets));
        const causalStep = previous && timestamp < attachedUs - RAW_CLOCK_ALLOWANCE_US
          && Math.abs(shiftedStep - countedPackets * previous.durationUs) <= RAW_CLOCK_ALLOWANCE_US;
        const reorigin = exactStep || causalStep;
        if (workerFirst || reorigin) {
          timestampRealm = "worker";
          certain = true;
          if (reorigin) realmTransitions++;
        } else if (canCalibratePage && previous && !plausible(timestamp) && rawStep < -RAW_CLOCK_ALLOWANCE_US) {
          timestampRealm = "worker";
          certain = true;
          realmTransitions++;
          reanchored = true;
        }
      }
      if (!previous && !plausible(workerTimestamp)) certain = true;
      previous = {timestamp, durationUs};
      const normalized = timestampRealm === "worker" ? workerTimestamp : timestamp;
      // Two plausible origins define a bracket. Its earlier time cannot prove coverage early.
      const ticks = timestampRealm === "ticks";
      return {timestamp:normalized, usable:ticks || plausible(normalized),
        earlierUs:ticks || certain ? 0 : Math.min(0, offsetUs), timestampRealm, realmTransitions, reanchored, prefixRealm};
    },
    preview(...args) {
      const state = [firstReadUs, previous, timestampRealm, realmTransitions, certain];
      try { return this.read(...args); }
      finally { [firstReadUs, previous, timestampRealm, realmTransitions, certain] = state; }
    },
    edge() {
      return previous && {...previous, timestamp:timestampRealm === "worker" ? previous.timestamp + offsetUs : previous.timestamp,
        timestampRealm};
    },
  };
}

const loadSileroVad = () => import("./silero-vad.js").then(module => module.loadSileroVad());

export function createCaptureCore({post, host, loadVad = loadSileroVad}) {
  const STOP_DEADLINE_MS = 11_000;
  const STOP_IDLE_MS = 2_000;
  const METER_STALE_MS = 150;
  const CHECKPOINT_INTERVAL_MS = 2000;
  const FIRST_CHECKPOINT_DELAY_MS = 100;
  const FLOOR_HEARTBEAT_S = 2.0;
  const DEFAULT_MANUAL_SEGMENT_S = 540; // 9 min (< 600 s per-segment upload cap)
  // Hands-free onset runs on a 180 Hz high-passed copy, never on the recorded PCM. A turn opens
  // only after sustained voiced windows, louder and longer while a reply plays from the speaker.
  const SPEECH_HPF_HZ = 180;
  const NOISE_FLOOR_START = 0.01;
  const NOISE_FLOOR_MAX = 0.08;
  const IDLE_THRESHOLD_MIN = 0.055;
  const BARGE_IN_THRESHOLD_MIN = 0.11;
  const VOICED_MAX_ZCR = 0.38;
  // Scale active-turn ZCR by sample rate (~10 kHz, matching 0.42 at 48 kHz) and cap below
  // Nyquist so 16 kHz trailing fricatives (/s/ at 4.5-6 kHz) are not dropped as silence
  // while high-frequency hiss (~1.0 ZCR) still ends an open turn.
  const ACTIVE_MAX_ZCR_HZ = 10_000;
  const ACTIVE_MAX_ZCR_CAP = 0.78;
  const IDLE_ONSET_WINDOWS = 3;
  const BARGE_IN_ONSET_WINDOWS = 7;
  const MAX_DIP_WINDOWS = 1;
  const DUCK_WINDOWS = 2;
  // In hands-free, Silero VAD decides instead once its model is running: 32 ms frames of a 16 kHz
  // copy. Until then, and whenever it cannot keep up or fails, the energy detector above decides.
  const VAD_RATE = 16000;
  const VAD_FRAME = 512;
  const VAD_IDLE_PROB = 0.55;
  const VAD_BARGE_IN_PROB = 0.8;
  const VAD_BARGE_IN_RMS = 0.06;
  const VAD_ACTIVE_PROB = 0.4;
  const VAD_IDLE_ONSET_FRAMES = 5;
  const VAD_BARGE_IN_ONSET_FRAMES = 10;
  const VAD_MAX_PENDING = 8;
  // A hands-free pause asks the page's Smart Turn check whether the thought is complete before
  // the turn ends. The check hears a 16 kHz copy of at most 8 s; the cut stays at the pause.
  const TURN_CHECK_RATE = 16000;
  const TURN_CHECK_RING_SAMPLES = 8 * TURN_CHECK_RATE;
  // Keep 600 ms before confirmed onset (covers 320 ms barge-in onset + pre-roll) without uploading
  // seconds of pre-speech room silence on short turns.
  const TURN_CHECK_PREROLL_SAMPLES = Math.round(0.6 * TURN_CHECK_RATE);
  const TURN_CHECK_LIMIT = 8;
  const ledger = new TurnLedger();
  const readers = new Map();
  const meters = new Map();
  const nativeFrames = new Map();
  const relays = new Map();
  const displayLevels = new Map();
  const armedIds = new Set();
  const deadlines = new Map();
  const proposalDeadlines = new Map();
  const erasureDeadlines = new Map();
  const lastReadAt = new Map();
  const checkpoints = new Map();
  const relayPendingCheckpoints = new Map();
  const streams = new Map();
  const transfers = [];
  let transferId = 0;
  let endpointUs = 1_200_000;
  let endpointCapUs = 3_200_000;
  let earlyCommitThreshold = null;
  let smartTurn = false;
  let turnCheckId = 0;
  const handsFreeIds = new Set();
  const tapIds = new Set();
  const turnChecks = new Map();
  const replySpans = new Map();
  let replyPlaying = false;
  let handsFree = false;
  let vadRunner = null;
  let vadLoading = false;
  let vadFailed = false;
  let checkpointsEnabled = false;

  const nowUs = () => (performance.timeOrigin + performance.now()) * 1000;

  function replyRangesFor(source, nativeStart, nativeEnd, nativeRate, originNativeFirst, outStart, outEnd) {
    const history = replySpans.get(source);
    if (!history || !(nativeEnd > nativeStart) || !(outEnd > outStart) || !nativeRate) return [];
    const intervals = history.active !== null
      ? [...history.spans, {first: history.active, end: Math.max(history.active, nativeEnd)}]
      : history.spans;
    const ranges = [];
    for (const {first, end} of intervals) {
      const start = Math.max(first, nativeStart);
      const stop = Math.min(end, nativeEnd);
      if (!(stop > start)) continue;
      const mappedFirst = Math.max(outStart, Math.floor((start - originNativeFirst) * CAPTURE_RATE / nativeRate));
      const mappedEnd = Math.min(outEnd, Math.ceil((stop - originNativeFirst) * CAPTURE_RATE / nativeRate));
      if (!(mappedEnd > mappedFirst)) continue;
      const previous = ranges.at(-1);
      if (previous && mappedFirst <= previous[1]) previous[1] = Math.max(previous[1], mappedEnd);
      else ranges.push([mappedFirst, mappedEnd]);
    }
    return ranges;
  }

  const segmentResamplers = new Map();

  function resampleContinuous(id, inputPcm, nativeRate, {preview = false} = {}) {
    if (nativeRate === CAPTURE_RATE) return inputPcm;
    let resampler = segmentResamplers.get(id);
    if (!resampler) {
      resampler = new PcmResampler(nativeRate, CAPTURE_RATE);
      segmentResamplers.set(id, resampler);
    }
    if (preview) {
      // Non-destructive tail preview: preserves converter state across revised proposals
      // or drafts without dropping withheld FIR samples until terminal settlement.
      const slices = [];
      for (let offset = 0; offset < inputPcm.length; offset += PCM_TRANSFER_SAMPLES) {
        slices.push(inputPcm.subarray(offset, offset + PCM_TRANSFER_SAMPLES));
      }
      return resampler.previewTail(slices);
    }
    const chunks = [];
    let total = 0;
    for (let offset = 0; offset < inputPcm.length; offset += PCM_TRANSFER_SAMPLES) {
      const piece = resampler.push(inputPcm.subarray(offset, offset + PCM_TRANSFER_SAMPLES));
      if (piece.length) {
        chunks.push(piece);
        total += piece.length;
      }
    }
    const out = new Int16Array(total);
    let written = 0;
    for (const piece of chunks) {
      out.set(piece, written);
      written += piece.length;
    }
    return out;
  }

  function postEffect(effect) {
    const arrays = [];
    if (effect.pcm && (effect.type === "publication" || effect.type === "segment-ready"
      || effect.type === "draft" && !effect.missingPcm?.length)) {
      const nativeRate = effect.rate;
      const pcm = effect.type === "segment-ready"
        ? resampleContinuous(effect.id, effect.pcm, nativeRate, {preview: false})
        : (effect.type === "publication" || effect.type === "draft") && effect.segmentCount > 0 && segmentResamplers.has(effect.id)
          ? resampleContinuous(effect.id, effect.pcm, nativeRate, {preview: true})
          : normalizePcm(effect.pcm, nativeRate);
      const replyMarks = effect.type === "publication"
        ? replyRangesFor(effect.source, effect.first, effect.end, nativeRate,
            effect.first - (effect.coldPrefixSamples ?? 0), 0, pcm.length)
        : undefined;
      effect = {...effect, nativeRate, rate: CAPTURE_RATE, pcm, ...(replyMarks?.length ? {replyMarks} : {})};
    }
    const manifest = mapEffectPcm(effect, pcm => {
      arrays.push(pcm);
      return {length: pcm.length};
    });
    if (!arrays.length) {
      post({type: "effect", effect});
      return;
    }
    transfers.push({id: ++transferId, manifest, arrays, part: 0, offset: 0, waiting: false, started: false});
    sendNextPacket();
  }

  function sendNextPacket() {
    const transfer = transfers[0];
    if (!transfer || transfer.waiting) return;
    if (!transfer.started) {
      post({type: "effect-start", id: transfer.id, effect: transfer.manifest});
      transfer.started = true;
    }
    while (transfer.part < transfer.arrays.length && transfer.offset === transfer.arrays[transfer.part].length) {
      transfer.part++;
      transfer.offset = 0;
    }
    if (transfer.part === transfer.arrays.length) {
      post({type: "effect-end", id: transfer.id});
      transfers.shift();
      sendNextPacket();
      return;
    }
    const offset = transfer.offset;
    const pcm = transfer.arrays[transfer.part].slice(offset, offset + PCM_TRANSFER_SAMPLES);
    transfer.offset += pcm.length;
    transfer.waiting = true;
    post({type: "pcm", id: transfer.id, part: transfer.part, offset, pcm}, [pcm.buffer]);
  }

  function clearDeadline(id) {
    const drain = deadlines.get(id);
    if (!drain) return;
    clearTimeout(drain.hard);
    clearTimeout(drain.idle);
    deadlines.delete(id);
  }

  let manualSegmentSeconds = DEFAULT_MANUAL_SEGMENT_S;
  let segmentUploadEnabled = false;
  const floorBeatSent = new Map();

  function observeCaptureProgress(source) {
    const progress = ledger.activeFloorProgress(source);
    if (!progress) return;
    const {id, rate, sampleOffset, latched} = progress;
    const interval = Math.max(1, Math.round(FLOOR_HEARTBEAT_S * rate));
    const prev = floorBeatSent.get(id);
    if (prev === undefined ? sampleOffset > 0 : sampleOffset - prev >= interval) {
      floorBeatSent.set(id, sampleOffset);
      postEffect({type: "floor-heartbeat", id, sampleOffset, latched});
    }
    if (segmentUploadEnabled && latched && Number.isFinite(manualSegmentSeconds) && manualSegmentSeconds > 0) {
      const segmentSamples = Math.max(1, Math.round(manualSegmentSeconds * rate));
      const segment = ledger.rolloverLatched(source, segmentSamples);
      if (segment) {
        // Multi-segment recordings finalize via /voice-segments/, not single-turn WS v2.
        streams.delete(id);
        postEffect(segment);
      }
    }
  }

  function advance(event) {
    if (STAGED_SETTLEMENTS.has(event.type) || event.type === "flush" && event.reason === "suspend") {
      const sources = event.id !== undefined ? [ledger.sourceForTurn(event.id)]
        : event.source !== undefined ? [event.source] : relays.keys();
      for (const source of sources) relays.get(source)?.preflightStaged?.();
    }
    const effects = ledger.accept(event);
    for (const effect of effects) {
      if (effect.type === "armed") {
        armedIds.add(effect.id);
        if (checkpointsEnabled) scheduleCheckpoint(effect.id);
      }
      if (effect.type === "sound" && checkpointsEnabled && armedIds.has(effect.id)) {
        scheduleCheckpoint(effect.id, FIRST_CHECKPOINT_DELAY_MS);
      }
      if (effect.type === "checkpoint") {
        if (
          effect.safe === null &&
          effect.releaseUs === null &&
          ledger.nativeRelayCheckpointProofState(effect.id) === "pending"
        ) {
          relayPendingCheckpoints.set(effect.id, {
            source: effect.source,
            revision: effect.revision,
            writing: true,
          });
        } else {
          relayPendingCheckpoints.delete(effect.id);
        }
      }
      if (effect.type === "publication") {
        clearTimeout(proposalDeadlines.get(effect.id));
        proposalDeadlines.set(effect.id, setTimeout(() => {
          proposalDeadlines.delete(effect.id);
          advance({type: "proposal-deadline", id: effect.id, proposalRevision: effect.revision, atUs: nowUs()});
        }, STOP_DEADLINE_MS));
      }
      if (effect.type === "release-source") {
        lastReadAt.delete(effect.source);
        replySpans.delete(effect.source);
        clearRelayPendingForSource(effect.source);
      }
      const terminalEffect = ["sealed", "draft", "discarded", "overlap", "not-recorded"].includes(effect.type);
      if (terminalEffect) {
        for (const id of effect.ids ?? [effect.id]) {
          clearDeadline(id);
          clearTimeout(proposalDeadlines.get(id));
          proposalDeadlines.delete(id);
          clearTimeout(checkpoints.get(id));
          checkpoints.delete(id);
          relayPendingCheckpoints.delete(id);
          streams.delete(id);
          armedIds.delete(id);
          handsFreeIds.delete(id);
          tapIds.delete(id);
          floorBeatSent.delete(id);
        }
      }
      postEffect(effect);
      // Release continuous resampler state only AFTER postEffect has consumed it (e.g., for drafts).
      if (terminalEffect) {
        for (const id of effect.ids ?? [effect.id]) segmentResamplers.delete(id);
      }
    }
    if (event.type === "read" && !effects.some(effect => effect.type === "fault")) {
      observeCaptureProgress(event.source);
    }
    const pending = new Map(ledger.pendingErasures().map(e => [e.key, e]));
    for (const [key, timer] of erasureDeadlines) if (!pending.has(key)) {
      clearTimeout(timer);
      erasureDeadlines.delete(key);
    }
    for (const [key, erasure] of pending) if (!erasureDeadlines.has(key)) {
      erasureDeadlines.set(key, setTimeout(() => {
        erasureDeadlines.delete(key);
        advance({type:"erasure-deadline", ...erasure, atUs:nowUs()});
      }, STOP_DEADLINE_MS));
    }
    for (const relay of relays.values()) trimNativeTail(relay);
    if (streams.size && event.type !== "read") streamPcm();
    return effects;
  }

  function streamPcm(onlySource) {
    for (const [id, stream] of streams) {
      const source = ledger.sourceForTurn(id);
      if (onlySource !== undefined && source !== onlySource) continue;
      const through = Math.min(stream.end ?? Infinity, meters.get(source)?.streamThrough() ?? Infinity);
      const span = ledger.provisionalPcm(id, stream.span, through);
      if (!span) continue;
      if (span.unsafe) {
        streams.delete(id);
        post({type: "stream-invalid", id});
        continue;
      }
      const {pcm: input, ...bounds} = span;
      stream.span = bounds;
      stream.resampler ??= new PcmResampler(span.rate, CAPTURE_RATE);
      const outStart = stream.resampler.produced;
      const pcm = stream.resampler.push(input);
      const outEnd = stream.resampler.produced;
      if (pcm.length) {
        stream.ring ??= new Int16Array(TURN_CHECK_RING_SAMPLES);
        for (let i = 0; i < pcm.length; i++) stream.ring[(outStart + i) % stream.ring.length] = pcm[i];
        stream.produced = outEnd;
        const nativeStart = span.first + Math.floor(outStart * span.rate / CAPTURE_RATE);
        const nativeEnd = span.first + Math.ceil(outEnd * span.rate / CAPTURE_RATE);
        const replyMarks = replyRangesFor(source, nativeStart, nativeEnd, span.rate, span.first, outStart, outEnd);
        post({type: "stream-pcm", effect: {id, ...bounds, pcm, replyMarks}}, [pcm.buffer]);
      }
    }
  }

  function scheduleCheckpoint(id, delayMs = CHECKPOINT_INTERVAL_MS) {
    clearTimeout(checkpoints.get(id));
    checkpoints.set(id, setTimeout(() => {
      if (!armedIds.has(id)) return;
      advance({type: "checkpoint", id, atUs: nowUs()});
      if (armedIds.has(id)) scheduleCheckpoint(id);
    }, delayMs));
  }

  function clearRelayPendingForSource(source) {
    for (const [id, pending] of relayPendingCheckpoints) {
      if (pending.source === source) relayPendingCheckpoints.delete(id);
    }
  }

  function refreshRelayCheckpoints(source) {
    if (!checkpointsEnabled) return;
    for (const [id, pending] of [...relayPendingCheckpoints]) {
      if (pending.source !== source || !armedIds.has(id)) continue;
      const state = ledger.nativeRelayCheckpointProofState(id);
      if (state === "proved" || state === "none") {
        relayPendingCheckpoints.delete(id);
        continue;
      }
      if (state !== "ready" || pending.writing) continue;
      const refreshed = advance({type: "checkpoint", id, atUs: nowUs()});
      if (armedIds.has(id) && refreshed.some(effect => effect.type === "checkpoint")) {
        scheduleCheckpoint(id);
      }
    }
  }

  function deadline(id, released = false) {
    if (!armedIds.has(id) || deadlines.has(id)) return;
    const drain = {startedAt: performance.now(), hard: null, idle: null};
    deadlines.set(id, drain);
    const expire = () => {
      clearDeadline(id);
      const relay = relays.get(ledger.idleDrainSource(id));
      if (relay?.stopTimer !== undefined) endRelayRead(relay);
      advance({type: "deadline", id, atUs: nowUs()});
    };
    drain.hard = setTimeout(() => {
      const left = (drain.transportUntil ?? 0) - performance.now();
      if (left > 0 && ledger.hasPublicationProposal(id)) drain.hard = setTimeout(expire, left);
      else expire();
    }, STOP_DEADLINE_MS);
    if (released) drain.idle = setTimeout(() => checkIdleDrain(id, drain), STOP_IDLE_MS);
  }

  function checkIdleDrain(id, drain) {
    const source = ledger.idleDrainSource(id);
    // A successor on a replacement source cannot keep this drain alive.
    // The relay also renders padding when the mic stalls. Only raw or marked PCM renews the drain.
    const relay = relays.get(source);
    const started = Math.max(drain.startedAt, relay?.lastProgressMs ?? lastReadAt.get(source) ?? drain.startedAt);
    const left = started + STOP_IDLE_MS - performance.now();
    if (source !== null && left <= 0) {
      if (relay?.stopTimer === undefined) advance({type: "idle-deadline", id, source, atUs: nowUs()});
    } else {
      drain.idle = setTimeout(() => checkIdleDrain(id, drain), source === null ? STOP_IDLE_MS : left);
    }
  }

  function handsFreeTurn(source) {
    for (const id of handsFreeIds) if (ledger.sourceForTurn(id) === source) return id;
    return null;
  }

  function hasTap(source) {
    for (const id of tapIds) if (ledger.sourceForTurn(id) === source) return true;
    return false;
  }

  function sendLevel(source, level, readThroughUs) {
    const display = displayLevels.get(source);
    if (!display) return;
    if (display.pending) {
      display.latest = {level, readThroughUs};
      return;
    }
    display.pending = true;
    postEffect({type: "level", source, level, readThroughUs});
  }

  function startVad() {
    if (vadRunner || vadLoading || vadFailed) return;
    const failed = () => {
      vadFailed = true;
      postEffect({type: "diagnostic", name: "capture.vad", state: "failed"});
    };
    let loading;
    try {
      loading = loadVad();
    } catch {
      failed();
      return;
    }
    vadLoading = true;
    Promise.resolve(loading).then(runner => {
      vadLoading = false;
      vadRunner = runner;
      postEffect({type: "diagnostic", name: "capture.vad", state: "ready"});
    }, () => {
      vadLoading = false;
      failed();
    });
  }

  // A render source's edges also carry their sample index: its hands-free turns are cut by index.
  function meterSource(source, render = false) {
    let levelSquares = 0;
    let levelSamples = 0;
    let speechSquares = 0;
    let crossings = 0;
    let previousX = 0;
    let previousY = 0;
    let previousSign = 0;
    let noiseFloor = NOISE_FLOOR_START;
    let candidate = null;
    let lastVoiceUs = null;
    let lastVoiceSample = null;
    let idle = null;
    let neural = null;
    let neuralFailed = false;
    let heard = null;
    let hold = null;
    const checks = new Set();
    const clearChecks = () => {
      for (const id of checks) turnChecks.delete(id);
      checks.clear();
    };
    const sampleAt = back => render ? ledger.sourceSampleCount(source) - back : undefined;
    const edge = (name, nativeUs, sample) => {
      const effect = {type: "detector", source, edge: name, nativeUs};
      if (render) effect.sample = sample;
      if (render && name === "onset") effect.nativeOnsetBounds = ledger.nativeOnsetBounds(source, sample);
      postEffect(effect);
    };
    const duck = active => postEffect({type: "detector", source, edge: "barge-candidate", active});
    const endCandidate = () => {
      if (candidate?.ducked) duck(false);
      candidate = null;
    };
    const dropHold = (expired = false) => {
      if (!hold) return;
      if (turnChecks.has(hold.checkId)) {
        postEffect({type: "turn-check-cancel", checkId: hold.checkId, expired});
      }
      hold = null;
    };
    const endpoint = (nativeUs, sample) => {
      if (streams.size && Number.isSafeInteger(sample)) {
        for (const [id, stream] of streams) {
          if (ledger.sourceForTurn(id) === source && (handsFreeIds.has(id) || tapIds.has(id))) stream.end = sample;
        }
      }
      lastVoiceUs = null;
      lastVoiceSample = null;
      dropHold();
      clearChecks();
      if (heard) heard.floor = heard.total;
      edge("endpoint", nativeUs, sample);
    };
    const quietFor = (nativeUs, sample, rate, spanUs = endpointUs) => {
      // The relay strips render padding. Only captured samples count as silence.
      const quiet = Number.isSafeInteger(sample) && Number.isSafeInteger(lastVoiceSample)
        ? sample - lastVoiceSample
        : Math.round(nativeUs * rate / SECOND_US) - Math.round(lastVoiceUs * rate / SECOND_US);
      return quiet >= Math.ceil(spanUs * rate / SECOND_US);
    };
    // The check's read-only 16 kHz copy of this source; the recorded PCM never passes through here.
    const keepTurnAudio = (channel, rate, readThroughUs) => {
      if (!handsFree || !smartTurn) {
        heard = null;
        return;
      }
      if (heard?.rate !== rate) {
        heard = {rate, resampler: rate === TURN_CHECK_RATE ? null : new PcmResampler(rate, TURN_CHECK_RATE),
          ring: new Int16Array(TURN_CHECK_RING_SAMPLES), total: 0, floor: 0};
      }
      const pcm = Int16Array.from(channel, x => Math.max(-32768, Math.min(32767, Math.round(x * 32768))));
      for (const value of heard.resampler ? heard.resampler.push(pcm) : pcm) {
        heard.ring[heard.total++ % heard.ring.length] = value;
      }
      heard.throughUs = readThroughUs;
    };
    const turnAudio = () => {
      const behind = Math.max(0, Math.round((heard.throughUs - lastVoiceUs) * TURN_CHECK_RATE / 1_000_000));
      const end = heard.total - behind;
      const first = Math.max(heard.floor, heard.total - heard.ring.length, end - TURN_CHECK_SAMPLES);
      const count = Math.max(0, end - first);
      const pcm = new Int16Array(count);
      for (let i = 0; i < count; i++) pcm[i] = heard.ring[(first + i) % heard.ring.length];
      return pcm.buffer;
    };
    const commitEarly = check => {
      if (!check?.quiet || check.boundary || earlyCommitThreshold === null || endpointUs !== 1_200_000
        || check.provenance !== "model" || check.decision !== "commit"
        || !Number.isFinite(check.probability) || check.probability < earlyCommitThreshold) return false;
      const [nativeUs, sample, rate] = check.quiet;
      if (!quietFor(nativeUs, sample, rate, 700_000)) return false;
      endpoint(nativeUs, sample);
      return true;
    };

    const probe = (timeoutMs) => {
      const id = heard && checks.size < TURN_CHECK_LIMIT ? handsFreeTurn(source) : null;
      if (id === null) return;
      let streamSpan;
      let pcm = null;
      const stream = streams.get(id);
      if (stream?.span?.source === source && stream.resampler && stream.ring) {
        const {first, rate} = stream.span;
        const voiceSample = lastVoiceSample ?? ledger.sourceSampleCount(source)
          - Math.round((heard.throughUs - lastVoiceUs) * rate / SECOND_US);
        const endSample = Math.round((voiceSample - first) * CAPTURE_RATE / rate);
        const produced = stream.produced ?? 0;
        const oldest = Math.max(0, produced - stream.ring.length);
        if (endSample > 0 && endSample <= produced) {
          const firstSample = Math.max(oldest, endSample - TURN_CHECK_SAMPLES);
          if (endSample > firstSample) {
            streamSpan = {firstSample, endSample};
            const slice = new Int16Array(endSample - firstSample);
            for (let i = 0; i < slice.length; i++) {
              slice[i] = stream.ring[(firstSample + i) % stream.ring.length];
            }
            pcm = slice.buffer;
          }
        }
      }
      pcm ??= turnAudio();
      if (!pcm.byteLength) return;
      const check = {checkId: ++turnCheckId, boundary: null, decision: null};
      checks.add(check.checkId);
      hold = check;
      turnChecks.set(check.checkId, ({decision, probability, provenance = "legacy"}) => {
        turnChecks.delete(check.checkId);
        // Speech cancels the decision, but a skipped request still refunds its slot.
        if (provenance === "circuit_open") checks.delete(check.checkId);
        if (hold !== check) return;
        if (provenance !== "model" && provenance !== "legacy") return;
        check.decision = decision;
        check.probability = probability;
        check.provenance = provenance;
        if (check.boundary && decision === "commit") endpoint(...check.boundary);
        else commitEarly(check);
      });
      post({type: "effect", effect: {type: "turn-check", id, checkId: check.checkId, source, pcm, timeoutMs,
        ...(streamSpan && {streamSpan})}}, [pcm]);
    };
    // One window or frame of an open turn. Voice drops any check of the pause it ends.
    const openTurn = (voice, nativeUs, sample, rate) => {
      if (voice) {
        lastVoiceUs = nativeUs;
        lastVoiceSample = sample;
        dropHold();
        return;
      }
      const probeUs = Math.max(0, Math.min(500_000, endpointUs - 200_000));
      const fallbackEndpointUs = Math.min(endpointCapUs, endpointUs + 800_000);
      if (!hold && quietFor(nativeUs, sample, rate, probeUs)) probe((fallbackEndpointUs - probeUs) / 1000);
      if (hold) {
        hold.quiet = [nativeUs, sample, rate];
        if (commitEarly(hold)) return;
      }
      if (!quietFor(nativeUs, sample, rate)) return;
      if (!hold) return endpoint(nativeUs, sample);
      hold.boundary ??= [nativeUs, sample];
      if (hold.decision === "commit" || quietFor(nativeUs, sample, rate, endpointCapUs)) {
        endpoint(...hold.boundary);
      } else if (hold.decision !== "extend" && quietFor(nativeUs, sample, rate, fallbackEndpointUs)) {
        const boundary = hold.boundary;
        dropHold(true);
        endpoint(...boundary);
      }
    };
    // One voiced window or frame of a candidate turn; it opens once enough of them hold.
    const advanceCandidate = (voiced, nativeUs, sample, onsetCount, duckReady) => {
      if (!candidate) {
        if (!voiced) return;
        // The opening syllable is in the first voiced window: the turn starts there, not at confirmation.
        candidate = {startUs: nativeUs, startSample: sample, voiced: 0, dips: 0, ducked: false};
      }
      if (voiced) candidate.voiced++;
      else if (++candidate.dips > MAX_DIP_WINDOWS) {
        endCandidate();
        return;
      }
      if (candidate.voiced >= onsetCount) {
        if (heard) heard.floor = Math.max(heard.floor, heard.total - TURN_CHECK_PREROLL_SAMPLES);
        edge("onset", candidate.startUs, candidate.startSample);
        endCandidate();
        lastVoiceUs = nativeUs;
        lastVoiceSample = sample;
      } else if (replyPlaying && !candidate.ducked && candidate.voiced >= DUCK_WINDOWS && duckReady) {
        candidate.ducked = true;
        duck(true);
      }
    };
    const detect = (speechLevel, zcr, nativeUs, back, rate) => {
      const idleThreshold = Math.max(IDLE_THRESHOLD_MIN, noiseFloor * 3);
      const bargeInThreshold = Math.max(BARGE_IN_THRESHOLD_MIN, noiseFloor * 4.5);
      const activeThreshold = replyPlaying ? bargeInThreshold : idleThreshold;
      const voiced = speechLevel >= activeThreshold && zcr <= VOICED_MAX_ZCR;
      if (lastVoiceUs === null && !candidate && !voiced) {
        if (speechLevel < noiseFloor) noiseFloor += 0.15 * (speechLevel - noiseFloor);
        else if (!replyPlaying && speechLevel < activeThreshold) {
          noiseFloor = Math.min(NOISE_FLOOR_MAX, noiseFloor + 0.02 * (speechLevel - noiseFloor));
        }
      }
      if (neural?.deciding) return;
      if (lastVoiceUs !== null) {
        const activeMaxZcr = Math.min(ACTIVE_MAX_ZCR_CAP, (ACTIVE_MAX_ZCR_HZ * 2) / rate);
        openTurn(speechLevel >= idleThreshold * 0.75 && zcr <= activeMaxZcr, nativeUs, sampleAt(back), rate);
        return;
      }
      advanceCandidate(voiced, nativeUs, sampleAt(back), replyPlaying ? BARGE_IN_ONSET_WINDOWS : IDLE_ONSET_WINDOWS, true);
    };
    const detectSpeech = (prob, speechLevel, nativeUs, sample, rate) => {
      // The energy detector hands over between candidates, never inside one.
      if (!neural.deciding) {
        if (candidate) return;
        neural.deciding = true;
      }
      if (lastVoiceUs !== null) {
        openTurn(prob >= VAD_ACTIVE_PROB, nativeUs, sample, rate);
        return;
      }
      const voiced = replyPlaying ? prob >= VAD_BARGE_IN_PROB && speechLevel >= VAD_BARGE_IN_RMS : prob >= VAD_IDLE_PROB;
      advanceCandidate(voiced, nativeUs, sample, replyPlaying ? VAD_BARGE_IN_ONSET_FRAMES : VAD_IDLE_ONSET_FRAMES,
        voiced);
    };
    const stopNeural = reason => {
      if (neural?.deciding) endCandidate();
      neural = null;
      if (reason) {
        neuralFailed = true;
        postEffect({type: "diagnostic", name: "capture.vad", state: "fallback", reason, source});
      }
    };
    // Nothing read for an endpoint ends an open turn, whichever detector opened it.
    const armStall = readThroughUs => {
      clearTimeout(idle);
      if (lastVoiceUs === null) return;
      idle = setTimeout(() => {
        if (!readers.has(source)) return;
        sendLevel(source, 0, readThroughUs);
        if (hold?.boundary) endpoint(...hold.boundary);
        else endpoint(readThroughUs, sampleAt(0));
      }, endpointUs / 1000 + METER_STALE_MS);
    };
    // Silero hears a read-only 16 kHz copy; the recorded PCM never passes through here.
    const listen = (channel, readThroughUs, rate) => {
      if (!handsFree || !vadRunner || neuralFailed) {
        if (neural) stopNeural();
        return;
      }
      try {
        hear(channel, readThroughUs, rate);
      } catch {
        stopNeural("error");
      }
    };
    const hear = (channel, readThroughUs, rate) => {
      neural ??= {stream: vadRunner.stream(), rate, deciding: false, pending: 0, fed: 0, framed: 0,
        resampler: rate === VAD_RATE ? null : new PcmResampler(rate, VAD_RATE), frame: new Float32Array(VAD_FRAME),
        filled: 0, squares: 0, previousX: 0, previousY: 0, alpha: 1 / (1 + (2 * Math.PI * SPEECH_HPF_HZ) / VAD_RATE)};
      const state = neural;
      if (state.rate !== rate) {
        stopNeural("rate");
        return;
      }
      const copy = state.resampler ? Float32Array.from(state.resampler.push(floatToPcm16(channel)), v => v / 32768) : channel;
      state.fed += channel.length;
      state.readThroughUs = readThroughUs;
      for (const x of copy) {
        const y = state.alpha * (state.previousY + x - state.previousX);
        state.previousX = x;
        state.previousY = y;
        state.squares += y * y;
        state.frame[state.filled++] = x;
        if (state.filled < VAD_FRAME) continue;
        state.framed += VAD_FRAME;
        const back = Math.max(0, state.fed - Math.round(state.framed * rate / VAD_RATE));
        const nativeUs = readThroughUs - back * 1_000_000 / rate;
        const sample = sampleAt(back);
        const speechLevel = Math.sqrt(state.squares / VAD_FRAME);
        const frame = state.frame.slice();
        state.filled = 0;
        state.squares = 0;
        if (state.pending >= VAD_MAX_PENDING) {
          stopNeural("backlog");
          return;
        }
        state.pending++;
        state.stream.run(frame).then(prob => {
          state.pending--;
          if (neural !== state) return;
          const opening = lastVoiceUs === null;
          detectSpeech(prob, speechLevel, nativeUs, sample, rate);
          if (opening && lastVoiceUs !== null) armStall(state.readThroughUs);
        }, () => {
          state.pending--;
          if (neural === state) stopNeural("inference");
        });
      }
    };
    const read = (channel, readThroughUs, rate) => {
      keepTurnAudio(channel, rate, readThroughUs);
      const window = Math.round(rate / 20);
      const alpha = 1 / (1 + (2 * Math.PI * SPEECH_HPF_HZ) / rate);
      for (let i = 0; i < channel.length; i++) {
        const x = channel[i];
        levelSquares += x * x;
        levelSamples++;
        const y = alpha * (previousY + x - previousX);
        previousX = x;
        previousY = y;
        speechSquares += y * y;
        const sign = Math.sign(y);
        if (sign !== 0) {
          if (previousSign !== 0 && sign !== previousSign) crossings++;
          previousSign = sign;
        }
        if (levelSamples !== window) continue;
        const back = channel.length - i - 1;
        const nativeUs = readThroughUs - back * 1_000_000 / rate;
        sendLevel(source, Math.sqrt(levelSquares / levelSamples), readThroughUs);
        detect(Math.sqrt(speechSquares / window), crossings / window, nativeUs, back, rate);
        levelSquares = 0;
        levelSamples = 0;
        speechSquares = 0;
        crossings = 0;
      }
      listen(channel, readThroughUs, rate);
      armStall(readThroughUs);
    };
    const reset = () => {
      clearTimeout(idle);
      idle = null;
      lastVoiceUs = null;
      lastVoiceSample = null;
      dropHold();
      clearChecks();
      endCandidate();
      if (heard) heard.floor = heard.total;
    };
    return {read, reset, stopNeural, streamThrough: () => {
      const lookahead = neural ? Math.ceil((VAD_MAX_PENDING + 1) * VAD_FRAME * neural.rate / VAD_RATE) : 0;
      return Math.min(hold?.boundary?.[1] ?? Infinity, ledger.sourceSampleCount(source) - lookahead);
    }, close: () => {
      reset();
      neural = null;
    }};
  }

  async function readSource(source, reader, metadata) {
    displayLevels.set(source, {pending: false, latest: null});
    const meter = meterSource(source, metadata.nativeFrames);
    meters.set(source, meter);
    let firstPcm = true;
    const relay = metadata.relay;
    const adapter = metadata.nativeFrames ? new NativeFrameAssembler({frameEpoch:metadata.frameEpoch,
      sourceEpoch:metadata.sourceEpoch,anchor:metadata.frameAnchor,sourceAnchor:metadata.relay ? 0 : null,
      onGap(block) {
        if (!block.producerBlock) advance({...block,type:"frame-gap",source,frameEpoch:metadata.frameEpoch});
      },
      onPadding(blocks) {
        const effects = advance({type:"frame-padding",source,blocks,frameEpoch:metadata.frameEpoch,sourceEpoch:metadata.sourceEpoch});
        if (effects.some(effect => effect.type === "fault")) throw new Error("native frame proof");
      },
      onRead(channel,frameBlocks,frameGaps) {
        const before = firstPcm ? ledger.sourceSampleCount(source) : null;
        const recoveredPcm = [];
        let offset = 0;
        for (const block of frameBlocks) {
          if (relay && block.sourceGap) {
            const first = block.relayFirst - block.sourceGap;
            const hole = cachedNativeHole(relay, first, block.relayFirst);
            if (hole) recoveredPcm.push({at:offset, first:hole.first, pcm:hole.pcm});
          }
          offset += block.length;
        }
        const effects = advance({type:"read",source,rate:metadata.rate,pcm:floatToPcm16(channel),
          frameBlocks,frameGaps,recoveredPcm,frameEpoch:metadata.frameEpoch,sourceEpoch:metadata.sourceEpoch});
        if (effects.some(effect => effect.type === "fault")) throw new Error("native frame proof");
        if (firstPcm && ledger.sourceSampleCount(source) > before) {
          firstPcm = false;
          postEffect({type:"native-first-pcm", source, sourceEpoch:metadata.sourceEpoch, frameEpoch:metadata.frameEpoch,
            producer:"native-marked", inputRate:relay?.inputRate ?? metadata.rate, rate:metadata.rate});
        }
        if (relay) {
          relay.lastProgressMs = performance.now();
          relay.delivered += channel.length;
          const last = frameBlocks.at(-1);
          if (last.relayFirst !== undefined) {
            relay.renderedThrough = last.relayFirst + last.length;
            relay.renderedAt = performance.now();
            relay.wakeWriter?.();
          }
          trimNativeTail(relay);
          finishRelayDrain(relay);
        }
        meter.read(channel,ledger.sourceReadEnd(source),metadata.rate);
        if (streams.size) streamPcm(source);
      }}) : null;
    const markedReader = adapter ? {adapter, reader, detached:false} : null;
    if (markedReader) nativeFrames.set(source, markedReader);
    if (relay) relay.adapter = adapter;
    let checkCutoff = false;
    let previousDurationUs = 0;
    let stableDurationUs = 0;
    try {
      while (readers.get(source) === reader) {
        const {done, value: frame} = await reader.read();
        if (done) {
          checkCutoff = relay && adapter?.pendingSamples && !relay.stopped && !relay.fault;
          break;
        }
        try {
          if (readers.get(source) !== reader) break;
          const rate = frame.sampleRate;
          const durationUs = frame.numberOfFrames * 1_000_000 / rate;
          if (durationUs === previousDurationUs && durationUs !== stableDurationUs) {
            stableDurationUs = durationUs;
            const widthUs = 100_000 - Math.max(10_000, durationUs);
            if (widthUs > 0) postEffect({type: "calibration-width", source, widthUs});
          }
          previousDurationUs = durationUs;
          const channel = new Float32Array(frame.numberOfFrames);
          frame.copyTo(channel, {planeIndex: 0, format: "f32-planar"});
          if (!relay) lastReadAt.set(source, performance.now());
          if (adapter) {
            if (rate !== metadata.rate || frame.numberOfChannels !== (metadata.sourceMarkers ? 3 : 2)) {
              throw new Error("native marker format");
            }
            const markers = new Float32Array(frame.numberOfFrames);
            frame.copyTo(markers,{planeIndex:1,format:"f32-planar"});
            let sources = null;
            if (metadata.sourceMarkers) {
              sources = new Float32Array(frame.numberOfFrames);
              frame.copyTo(sources,{planeIndex:2,format:"f32-planar"});
            }
            adapter.push(channel,markers,sources);
            if (adapter.finished) { await reader.cancel(); break; }
            continue;
          }
          const effects = advance({type: "read", source, rate, timestampUs: frame.timestamp, pcm: floatToPcm16(channel)});
          if (effects.some(effect => effect.type === "fault")) {
            await reader.cancel();
            break;
          }
          meter.read(channel, ledger.sourceReadEnd(source), rate);
          if (streams.size) streamPcm(source);
        } finally {
          frame.close();
        }
      }
    } catch {
      advance({type: "fault", source});
      postEffect({type: "fault", source, reason: "readable_error"});
    } finally {
      fenceRelayRead(relay);
      try {
        // Drain the final partial quantum before checking for missing marker metadata.
        adapter?.finish({allowUnmatchedSuffix:checkCutoff || relay?.hardCutoff || markedReader?.detached});
        if (checkCutoff && adapter.pendingSamples) {
          // Track EOF can overtake source-cutoff. The page's reply on the input channel
          // follows any cutoff posted before the page stopped the tracks.
          relay.finishClockWait?.("source-end");
          relay.stop();
          await new Promise(resolve => {
            const timer = setTimeout(resolve, STOP_IDLE_MS);
            relay.finishEof = () => { clearTimeout(timer); resolve(); };
            post({type:"native-eof", source});
          });
          relay.finishEof = null;
          adapter.finish({allowUnmatchedSuffix:relay.hardCutoff || markedReader.detached});
        }
      } catch {
        advance({type:"fault",source,reason:"native_frame_marker"});
        postEffect({type:"fault",source,reason:"native_frame_marker"});
      }
      if (relay) {
        relay.finishClockWait?.("source-end");
        clearTimeout(relay.stopTimer);
        clearTimeout(relay.idleTimer);
        relay.stop();
        if (relays.get(source) === relay) relays.delete(source);
        const undeliveredSamples = Math.max(0, relay.expected - relay.delivered);
        const unknownRawRemainder = !relay.rawEof || !relay.counterFinalized || relay.rawDiscardedTail > 0;
        if (undeliveredSamples || unknownRawRemainder || relay.fault) {
          postEffect({type:"diagnostic", name:"capture.native_relay_tail", source, sourceEpoch:metadata.sourceEpoch,
            undeliveredSamples, unknownRawRemainder, ...(relay.rawDiscardedTail ? {rawDiscardedFrames:relay.rawDiscardedTail} : {})});
        }
        if (relay.fault) {
          advance({type:"fault", source, reason:relay.fault});
          if (!markedReader?.detached && !(relay.fault === "relay_clock_changed" && relay.clockFaultReported)) {
            postEffect({type:"fault", source, reason:relay.fault});
          }
        }
      }
      meter.close();
      if (meters.get(source) === meter) meters.delete(source);
      nativeFrames.delete(source);
      if (readers.get(source) === reader) readers.delete(source);
      displayLevels.delete(source);
      reader.releaseLock();
      advance({type: "eof", source, ...(adapter ? {frameEpoch:metadata.frameEpoch} : {})});
      postEffect({type: "source-ended", source});
    }
  }

  function finishRelayDrain(relay) {
    if (!relay.finished || relay.renderedThrough < relay.written) return;
    relay.closeWriter?.();
    if (relay.fault || relay.stopTimer !== undefined && relay.counterFinalized) {
      void relay.outputReader?.cancel().catch(() => {});
    }
  }

  function fenceRelayRead(relay) {
    if (relay?.stopTimer === undefined || relay.fenced
      || relay.rawEof && relay.counterFinalized && relay.delivered >= relay.expected) return;
    relay.fenced = true;
    advance({type:"relay-read-fenced", source:relay.source});
  }

  function endRelayRead(relay) {
    fenceRelayRead(relay);
    try {
      relay.adapter?.finish({allowUnmatchedSuffix:relay.hardCutoff});
    } catch {
      relay.fault ??= "native_frame_marker";
    }
    void relay.outputReader?.cancel().catch(() => {});
  }

  function armRelayDrain(relay, atUs) {
    if (relay.stopTimer !== undefined) return;
    const elapsedMs = Math.max(0, (nowUs() - atUs) / 1000);
    const startedMs = performance.now() - elapsedMs;
    relay.stopTimer = setTimeout(() => endRelayRead(relay), Math.max(0, STOP_DEADLINE_MS - elapsedMs));
    const checkIdle = () => {
      const lastProgressMs = Math.max(startedMs, relay.lastProgressMs ?? -Infinity);
      const remainingMs = STOP_IDLE_MS - (performance.now() - lastProgressMs);
      if (remainingMs <= 0) endRelayRead(relay);
      else relay.idleTimer = setTimeout(checkIdle, remainingMs);
    };
    relay.idleTimer = setTimeout(checkIdle, Math.max(0, STOP_IDLE_MS - elapsedMs));
    finishRelayDrain(relay);
  }

  function cachedNativeHole(relay, first, end) {
    const chunks = relay.tail?.chunks ?? [];
    const start = chunks.length && chunks[0].first > first && chunks[0].first < end
      && chunks[0].first <= (relay.tail?.idleFloor ?? 0) ? chunks[0].first : first;
    let cursor = start;
    for (const chunk of chunks) {
      if (chunk.first + chunk.pcm.length <= cursor) continue;
      if (chunk.first > cursor) return null;
      cursor = Math.min(end, chunk.first + chunk.pcm.length);
      if (cursor === end) break;
    }
    if (cursor !== end || !(end > start)) return null;
    const pcm = new Int16Array(end - start);
    for (const chunk of chunks) {
      const low = Math.max(start, chunk.first), high = Math.min(end, chunk.first + chunk.pcm.length);
      if (low < high) pcm.set(chunk.pcm.subarray(low - chunk.first, high - chunk.first), low - start);
    }
    return {first: start, pcm};
  }

  function trimNativeTail(relay) {
    const tail = relay.tail;
    if (!tail) return;
    const state = ledger.nativeRelayTailState(relay.source);
    if (!state.needed) tail.idleFloor = Math.max(tail.idleFloor ?? 0, state.retainedThrough, relay.expected - state.idleSamples);
    const through = Math.max(relay.renderedThrough, state.retainedThrough, tail.idleFloor ?? 0);
    tail.chunks = tail.chunks.filter(chunk => chunk.first + chunk.pcm.length > through)
      .map(chunk => chunk.first >= through ? chunk
        : {first:through, pcm:chunk.pcm.slice(through - chunk.first)});
    tail.reads = tail.reads.filter(read => read.end > through);
    if (!state.needed && (!state.idleSamples || relay.rawEof || relay.stopped)) {
      tail.chunks.length = 0;
      tail.reads.length = 0;
      tail.packets.clear();
    }
  }

  // Source timing is measured before conversion or pacing. Relay indices name the PCM that can
  // reach the render input; the ledger gets the raw spans and loss evidence before those samples.
  async function relaySource(source, readable, writable, relay, timeOriginUs, atUs, counterPort, clockTimeoutMs) {
    const reader = readable.getReader();
    const writer = writable.getWriter();
    relay.stop = () => {
      if (relay.stopped) return;
      relay.preflightStaged?.();
      relay.stopped = true;
      relay.wakeWriter?.();
      trimNativeTail(relay);
      relay.finishClockWait?.("retired");
      counterPort?.postMessage("close");
      counterPort?.close();
      relay.closeWriter?.();
      void reader.cancel().catch(() => {});
    };
    relays.set(source, relay);
    const tail = relay.tail = {chunks:[], reads:[], packets:new Map(), produced:0};
    tail.frameAnchor = () => {
      const anchor = relay.adapter?.anchor;
      if (anchor === null || typeof anchor !== "object" && typeof anchor !== "function") return anchor;
      try { return structuredClone(anchor); } catch { return undefined; }
    };
    tail.sourcePoint = () => relay.adapter?.sourcePoint();
    tail.readNow = nowUs;
    ledger.setNativeRelayTail(source, tail);

    // Count receipts fence publication, not ordinary PCM. Only a possible discontinuity is
    // held before the sinc, for at most one burst of raw input while the evidence catches up.
    let inFlight = null, latest = null, lastAsked = null, finalAsked = false;
    let lastCounterFirst = 0, lastCounterThrough = null, discarded = 0;
    let readPackets = 0, lastTotal = 0, pendingLoss = null;
    let wakeReader;
    const waiting = [];
    function requestCounter() {
      if (!counterPort || relay.stopped || inFlight || (!relay.rawEof && lastAsked === latest)
        || (relay.rawEof && finalAsked)) return;
      lastAsked = latest;
      finalAsked = relay.rawEof;
      inFlight = {packet:latest, through:relay.expected, final:relay.rawEof};
      counterPort.postMessage("snapshot");
    }
    function attest({through, count, losses = [], final = false, tailDiscarded = 0}) {
      advance({type:"native-raw-counter", source, through, discardedFrames:count, losses, final, tailDiscarded,
        pendingLossFirst:pendingLoss?.first ?? null});
      refreshRelayCheckpoints(source);
    }
    if (counterPort) counterPort.onmessage = ({data}) => {
      const count = typeof data === "number" ? data : data?.count;
      const snapshot = inFlight;
      inFlight = null;
      if (!snapshot || relay.stopped) return;
      if (Number.isSafeInteger(count) && count >= discarded) {
        const increase = count - discarded;
        const {packet, through, final} = snapshot;
        const first = lastCounterFirst;
        const accounted = (packet?.ordinal ?? 0) + count;
        const total = Number.isSafeInteger(data?.total) && data.total >= Math.max(lastTotal, accounted) ? data.total : null;
        if (total !== null) lastTotal = total;
        // Live Chromium audio evicts the oldest frame. Equality leaves no later survivor
        // that could have pushed a frame out after this packet.
        const located = data?.live === true && total === accounted && packet?.first === lastCounterThrough;
        const candidate = !final && packet?.candidate && !packet.processed;
        discarded = count;
        tail.discardedFrames = count;
        lastCounterFirst = packet?.first ?? lastCounterFirst;
        lastCounterThrough = through;
        if (!pendingLoss && candidate && (!increase || located)) {
          packet.counterRise = increase;
          packet.counterReceipt = {through, count, first};
          if (increase && packet.rawGapUs < -RAW_CLOCK_ALLOWANCE_US) {
            const clock = timing.preview(packet.timestamp, packet.durationUs, increase, nowUs() - timeOriginUs);
            const edge = timing.edge();
            if (edge && !clock.reanchored && clock.timestamp - edge.timestamp - edge.durationUs < -RAW_CLOCK_ALLOWANCE_US) reportClockFault();
          }
        } else {
          if (increase) {
            pendingLoss = {first:pendingLoss?.first ?? first, count:(pendingLoss?.count ?? 0) + increase,
              total:pendingLoss?.total === null ? null : total};
          }
          const losses = [];
          // The later request must already have read through the earlier receipt's bound.
          if (pendingLoss && (final || !increase && data?.live === true && total !== null
            && pendingLoss.total !== null && accounted >= pendingLoss.total)) {
            losses.push({first:pendingLoss.first, end:final ? relay.expected : through, count:pendingLoss.count});
            pendingLoss = null;
          }
          if (final) {
            relay.counterFinalized = true;
            relay.rawDiscardedTail = increase;
          }
          attest({through, count, final, losses, tailDiscarded:final ? increase : 0});
        }
        wakeReader?.();
      }
      requestCounter();
      finishRelayDrain(relay);
    };

    let resampler = null, pending = new Float32Array(0), due = -Infinity, start = null;
    let epochTimestamp = null, epochFirst = 0, inputCount = 0, pendingInput = 0, channels = null;
    let clockUsable = false, clockUnproved = false, clockEpoch = 0, previous = null, previousRaw = null;
    let clockHandoff = null;
    let clockFaultReported = false;
    let clockWait = null;
    const canWaitForClock = Number.isFinite(clockTimeoutMs) && clockTimeoutMs > 0;
    const realmOffsetUs = host === "worker" && Number.isFinite(timeOriginUs)
      ? Math.round(performance.timeOrigin * 1000 - timeOriginUs) : 0;
    const timing = relayClock(realmOffsetUs, atUs - timeOriginUs, canWaitForClock);
    let reason = "relay_read_error";

    function reportClockFault() {
      if (clockFaultReported) return;
      clockFaultReported = true;
      relay.clockFaultReported = true;
      ledger.recordNativeRelayFault(source, "relay_clock_changed");
      postEffect({type:"fault", source, reason:"relay_clock_changed"});
    }

    function finishClockWait(outcome) {
      if (!clockWait) return;
      const durationMs = performance.now() - clockWait.started;
      clearTimeout(clockWait.timer);
      clockWait = null;
      relay.clockReply = null;
      relay.finishClockWait = null;
      if (outcome !== "accepted") {
        relay.clockRejected = true;
        clearRelayPendingForSource(source);
        advance({type:"native-relay-clock-failed", source});
        if (outcome !== "retired") reportClockFault();
      }
      postEffect({type:"diagnostic", name:"capture.native_clock_wait", source, durationMs, outcome});
    }

    function waitForClock() {
      if (clockWait || relay.clockRejected) return;
      clockWait = {started:performance.now(), timer:setTimeout(() => finishClockWait("timeout"), clockTimeoutMs)};
      relay.finishClockWait = finishClockWait;
      relay.clockReply = () => finishClockWait(ledger.nativeRelayClockStatus(source) === "proved" ? "accepted" : "rejected");
    }

    function waitWriteSlot(ms) {
      return new Promise(resolve => {
        const done = () => {
          if (relay.wakeWriter === done) relay.wakeWriter = null;
          clearTimeout(timer);
          resolve();
        };
        const timer = setTimeout(done, Math.max(1, ms));
        relay.wakeWriter = done;
      });
    }

    async function write(pcm, boundary = false) {
      const first = tail.produced;
      tail.produced += pcm.length;
      if (pcm.length) tail.chunks.push({first, pcm:floatToPcm16(pcm)});
      trimNativeTail(relay);
      const joined = new Float32Array(pending.length + pcm.length);
      joined.set(pending);
      joined.set(pcm, pending.length);
      let offset = 0;
      while (!relay.stopped && (joined.length - offset >= RELAY_BLOCK || boundary && offset < joined.length)) {
        const length = Math.min(RELAY_BLOCK, joined.length - offset);
        const blockMs = length * 1000 / RELAY_RATE;
        while (!relay.stopped) {
          const now = performance.now();
          const aheadWait = Math.max(due, now) + blockMs - now - RELAY_AHEAD_MS;
          const inflight = relay.written - relay.renderedThrough;
          const renderFresh = relay.renderedAt !== undefined && now - relay.renderedAt < RELAY_RENDER_FRESH_MS;
          const backpressured = !relay.rawEof && relay.renderedThrough > 0 && inflight >= RELAY_INFLIGHT_SAMPLES && renderFresh;
          if (aheadWait <= 0 && !backpressured) break;
          const waitMs = backpressured
            ? Math.max(aheadWait, Math.min(blockMs, RELAY_RENDER_FRESH_MS - (now - relay.renderedAt)))
            : aheadWait;
          await waitWriteSlot(waitMs);
        }
        if (relay.stopped) break;
        if (!relay.rawEof && relay.renderedThrough > 0 && relay.written - relay.renderedThrough >= RELAY_INFLIGHT_SAMPLES) {
          due = Math.max(due, performance.now() + RELAY_AHEAD_MS - blockMs);
        }
        const data = new Float32Array(2 * length);
        data.set(joined.subarray(offset, offset + length));
        for (let i = 0; i < length; i++) data[length + i] = ((relay.written + i) % MARKER_MODULUS + 1) / MARKER_MODULUS;
        const audio = new AudioData({format:"f32-planar", sampleRate:RELAY_RATE, numberOfFrames:length,
          numberOfChannels:2, timestamp:start + Math.round(relay.written * SECOND_US / RELAY_RATE), data});
        try {
          await writer.write(audio);
        } catch (error) {
          audio.close();
          reason = "relay_write_error";
          if (!relay.stopped) ledger.recordNativeRelayFault(source, reason);
          throw error;
        }
        offset += length;
        relay.written += length;
        due = Math.max(due, performance.now()) + blockMs;
      }
      pending = joined.slice(offset);
    }

    const outputCount = rawSamples => Math.round(rawSamples * RELAY_RATE / relay.inputRate);
    const updateExpected = () => { relay.expected = epochFirst + outputCount(inputCount + pendingInput); };
    async function flushEpoch() {
      const tail = resampler ? pcm16ToFloat(resampler.flush()) : new Float32Array(0);
      await write(tail, true);
      resampler = null;
      if (relay.inputRate !== null) epochFirst += outputCount(inputCount);
      inputCount = 0;
    }

    async function pcmPacket(packet, {matched = 0, count = 0, labelGapUs = 0, timestampLoss = false, unproved = false} = {}) {
      const {pcm, rate, timestamp, durationUs, timestampRealm, realmTransitions, earlierUs, observedUs} = packet;
      packet.retentionOptions = {matched, timestampLoss};
      const located = matched > 0 || timestampLoss;
      if (located && previous) {
        await flushEpoch();
        epochTimestamp = timestamp;
      }
      const first = epochFirst + outputCount(inputCount);
      pendingInput -= pcm.length;
      inputCount += pcm.length;
      const end = epochFirst + outputCount(inputCount);
      updateExpected();
      if (Number.isFinite(timeOriginUs)) {
        clockUnproved ||= unproved;
        // A late label cannot make more audio exist than has been read at this sample cadence.
        const clockEndUs = clockUsable && !clockUnproved ? Math.min(timestamp + durationUs,
          epochTimestamp + inputCount * SECOND_US / rate) + earlierUs : null;
        const losses = [];
        if (located) losses.push({first, end:first, count:matched, labelGapUs,
          fromUs:previous ? previous.timestamp + previous.durationUs : timestamp, untilUs:timestamp});
        if (count > matched || unproved) losses.push({
          first:packet.counterReceipt?.first ?? previous?.first ?? first, end, count:count - matched});
        advance({type:"native-raw-span", source, first, end, timestampUs:timestamp, clockEndUs,
          rate, losses, labelGapUs:located ? 0 : labelGapUs, timestampRealm, realmTransitions, observedUs,
          readAtUs:packet.readAtUs, ordinal:packet.ordinal, clockEpoch, clockHandoff});
        if (packet.counterReceipt) attest(packet.counterReceipt);
        if (packet.needsClock) waitForClock();
        if (clockWait) {
          const status = ledger.nativeRelayClockStatus(source);
          if (status !== "pending") relay.clockReply?.();
          else if (relay.rawEof) finishClockWait("eof");
          else if (!clockWait.requested) {
            clockWait.requested = true;
            postEffect({type:"native-relay-clock-needed", source});
          }
        }
      }
      previous = {first, timestamp, durationUs};
      const converted = rate === RELAY_RATE ? pcm : pcm16ToFloat(
        (resampler ??= new PcmResampler(rate, RELAY_RATE)).push(floatToPcm16(pcm)));
      tail.packets.delete(packet.ordinal);
      await write(converted);
    }

    tail.preview = (throughOrdinal = Infinity, untrimmed = false) => {
      const all = [...tail.packets.values()];
      const packets = all.filter(packet => packet.ordinal <= throughOrdinal);
      let converter = resampler && !resampler.flushed ? resampler : new PcmResampler(relay.inputRate, RELAY_RATE);
      let inputs = [], edge = previous;
      const parts = [];
      let unsettled = false;
      const duration = all.reduce((sum, packet) => sum + packet.durationUs, 0);
      const last = all.at(-1);
      const caughtUp = edge && last && Math.abs(last.timestamp + last.durationUs
        - edge.timestamp - edge.durationUs - duration) < RAW_CLOCK_ALLOWANCE_US;
      for (const packet of packets) {
        const gap = edge ? packet.timestamp - edge.timestamp - edge.durationUs : 0;
        const located = packet.retentionOptions
          ? packet.retentionOptions.matched > 0 || packet.retentionOptions.timestampLoss
          : edge && (matchCount(packet.counterRise ?? 0, gap, edge.durationUs) > 0
            || !caughtUp && gap > RAW_BURST_US);
        if (located && !packet.retentionOptions && !(untrimmed || relay.rawEof || relay.finished || relay.stopped)) { unsettled = true; break; }
        if (located && (inputs.length || converter === resampler)) {
          parts.push(converter.previewTail(inputs));
          converter = new PcmResampler(relay.inputRate, RELAY_RATE);
          inputs = [];
        }
        inputs.push(floatToPcm16(packet.pcm));
        edge = packet;
      }
      const lastPart = converter.previewTail(inputs);
      const supported = converter.supportedOutputCount(inputs.reduce((length, input) => length + input.length, 0)) - converter.produced;
      parts.push(untrimmed || relay.rawEof || relay.finished || relay.stopped ? lastPart : lastPart.subarray(0, Math.max(0, supported)));
      const pcm = new Int16Array(parts.reduce((length, part) => length + part.length, 0));
      let offset = 0;
      for (const part of parts) { pcm.set(part, offset); offset += part.length; }
      pcm.unsettled = unsettled;
      return pcm;
    };

    // A label can jump forward and then catch up over a rebuffering burst. Keep a suspect
    // packet out of the sinc until the count or a sustained timestamp hole settles it.
    const suspect = [];
    let suspectGapUs = 0, suspectDurationUs = 0;
    function matchCount(count, gapUs, durationUs) {
      const packets = Math.round(gapUs / durationUs);
      return packets > 0 && Math.abs(gapUs - packets * durationUs) <= 500 ? Math.min(count, packets) : 0;
    }
    function stagedPlan({caughtUp = false, count, eof = false} = {}) {
      let edge = previous;
      return suspect.map((packet, index) => {
        const gapUs = packet.timestamp - edge.timestamp - edge.durationUs;
        const rise = count === undefined ? packet.counterRise ?? 0 : index === 0 ? count : 0;
        const matched = matchCount(rise, gapUs, edge.durationUs);
        const rollback = !caughtUp && gapUs < -RAW_CLOCK_ALLOWANCE_US;
        const options = {matched, count:rise, labelGapUs:caughtUp && !matched ? 0 : gapUs,
          timestampLoss:!caughtUp && gapUs > RAW_BURST_US, unproved:rollback || eof && index === 0};
        edge = packet;
        if (rollback) reportClockFault();
        return {packet, options};
      });
    }
    relay.preflightStaged = () => { stagedPlan(); };

    async function drainSuspect(options) {
      const plan = stagedPlan(options);
      suspect.splice(0, plan.length);
      for (const {packet, options} of plan) await pcmPacket(packet, options);
    }

    async function observed(packet) {
      const count = packet.counterRise ?? 0;
      if (!Number.isFinite(timeOriginUs)) return pcmPacket(packet);
      const observedUs = nowUs();
      const clock = timing.read(packet.timestamp, packet.durationUs, count, observedUs - timeOriginUs);
      Object.assign(packet, clock);
      if (clock.reanchored) {
        await drainSuspect();
        clockEpoch++;
        clockHandoff = {fromUs:previous.timestamp + previous.durationUs, untilUs:packet.timestamp};
        epochTimestamp = packet.timestamp - inputCount * SECOND_US / packet.rate;
        previous = {...previous, timestamp:packet.timestamp - previous.durationUs};
        if (canWaitForClock) packet.needsClock = true;
      }
      if (epochTimestamp === null) packet.observedUs = observedUs;
      if (epochTimestamp === null && clock.timestampRealm === "ticks") {
        if (canWaitForClock) packet.needsClock = true;
        else postEffect({type:"native-relay-clock-needed", source});
      }
      epochTimestamp ??= packet.timestamp;
      clockUsable ||= clock.usable;
      const edge = suspect.at(-1) ?? previous;
      const gapUs = edge ? packet.timestamp - edge.timestamp - edge.durationUs : 0;
      if (count && !suspect.length) {
        const matched = previous ? matchCount(count, gapUs, previous.durationUs) : 0;
        const rollback = gapUs < -RAW_CLOCK_ALLOWANCE_US;
        if (rollback) reportClockFault();
        await pcmPacket(packet, {matched, count, labelGapUs:matched ? gapUs : 0, unproved:rollback});
        return;
      }
      if (!suspect.length && Math.abs(gapUs) <= RAW_CLOCK_ALLOWANCE_US) return pcmPacket(packet);
      if (!suspect.length) {
        suspectGapUs = gapUs;
        suspectDurationUs = 0;
      }
      suspect.push(packet);
      suspectDurationUs += packet.durationUs;
      const caughtUp = Math.abs(packet.timestamp + packet.durationUs
        - (previous.timestamp + previous.durationUs + suspectDurationUs)) < RAW_CLOCK_ALLOWANCE_US;
      if (!caughtUp && !count && suspectDurationUs < RAW_BURST_US) return;
      await drainSuspect({caughtUp, count});
      if (!caughtUp && suspectGapUs < -RAW_CLOCK_ALLOWANCE_US && clock.timestampRealm === "ticks") {
        reason = "relay_clock_changed";
        throw new Error(reason);
      }
    }

    async function readStaged(force = false) {
      let durationUs = waiting.reduce((total, packet) => total + packet.durationUs, 0);
      while (!relay.stopped && waiting.length) {
        const packet = waiting[0];
        if (packet.candidate && packet.first >= lastCounterThrough && durationUs < RAW_BURST_US && !force) break;
        waiting.shift();
        durationUs -= packet.durationUs;
        packet.processed = true;
        await observed(packet);
      }
    }

    function copyRawPacket(frame) {
        let packet;
        try {
          if (relay.stopped) return null;
          const {sampleRate:rate, numberOfChannels, numberOfFrames, timestamp} = frame;
          if (!Number.isSafeInteger(rate) || rate <= 0 || !Number.isFinite(timestamp)
            || relay.inputRate !== null && (rate !== relay.inputRate || numberOfChannels !== channels)) {
            reason = "relay_format_changed";
            throw new Error(reason);
          }
          relay.inputRate ??= rate;
          channels ??= numberOfChannels;
          start ??= timestamp;
          const pcm = new Float32Array(numberOfFrames);
          frame.copyTo(pcm, {planeIndex:0, format:"f32-planar"});
          const readAtUs = nowUs();
          for (let plane = 1; plane < channels; plane++) {
            const other = new Float32Array(numberOfFrames);
            frame.copyTo(other, {planeIndex:plane, format:"f32-planar"});
            for (let i = 0; i < pcm.length; i++) pcm[i] += other[i];
          }
          if (channels > 1) for (let i = 0; i < pcm.length; i++) pcm[i] /= channels;
          packet = {pcm, rate, timestamp, durationUs:numberOfFrames * SECOND_US / rate};
          packet.readAtUs = readAtUs;
        } catch (error) {
          if (!relay.stopped) ledger.recordNativeRelayFault(source, reason);
          throw error;
        } finally {
          frame.close();
        }
        relay.lastProgressMs = performance.now();
        packet.ordinal = ++readPackets;
        packet.first = relay.expected;
        pendingInput += packet.pcm.length;
        updateExpected();
        tail.reads.push({end:relay.expected, atUs:packet.readAtUs, ordinal:packet.ordinal});
        tail.packets.set(packet.ordinal, packet);
        trimNativeTail(relay);
        const gapUs = previousRaw ? packet.timestamp - previousRaw.timestamp - previousRaw.durationUs : 0;
        packet.rawGapUs = gapUs;
        packet.candidate = !!counterPort && !waiting.length
          && (gapUs >= packet.durationUs - 500 || gapUs < -RAW_CLOCK_ALLOWANCE_US);
        previousRaw = {timestamp:packet.timestamp, durationUs:packet.durationUs};
        latest = packet;
        requestCounter();
        return packet;
    }

    let reading = null;
    try {
      while (!relay.stopped) {
        reading ??= reader.read().then(result => {
          try {
            if (result.done && !relay.stopped) {
              relay.rawEof = true;
              finishClockWait("eof");
              if (counterPort) advance({type:"native-raw-eof", source});
            }
            return result.done ? result : {done:false, value:copyRawPacket(result.value)};
          } catch (error) {
            if (!relay.stopped) ledger.recordNativeRelayFault(source, reason);
            return {failed:true, error};
          }
        }, error => {
          reason = "relay_read_error";
          if (!relay.stopped) ledger.recordNativeRelayFault(source, reason);
          return {failed:true, error};
        });
        // The same read stays pending if a receipt wakes the staged writer first.
        const result = waiting.length ? await Promise.race([reading, new Promise(resolve => { wakeReader = resolve; })])
          : await reading;
        wakeReader = null;
        if (!result) {
          await readStaged();
          continue;
        }
        reading = null;
        if (result.failed) throw result.error;
        if (result.done) break;
        const packet = result.value;
        if (!packet) break;
        waiting.push(packet);
        await readStaged();
      }
      if (relay.rawEof) {
        requestCounter();
        await readStaged(true);
        await drainSuspect({eof:true});
        await flushEpoch();
        finishClockWait("eof");
      }
    } catch {
      if (!relay.stopped) {
        relay.fault = reason;
        ledger.recordNativeRelayFault(source, reason);
        if (reason === "relay_format_changed" || reason === "relay_clock_changed") {
          try { await flushEpoch(); } catch { relay.fault = reason; }
        }
      }
    } finally {
      reader.releaseLock();
      if (reading) await reading;
      relay.finished = true;
      relay.closeWriter = () => {
        relay.closeWriter = null;
        void (relay.rawEof && !relay.fault ? writer.close() : writer.abort()).catch(() => {});
      };
      if (relay.stopped || !Number.isFinite(timeOriginUs)) {
        relay.closeWriter();
        if (relay.fault && !relay.stopped) {
          advance({type:"fault", source, reason:relay.fault});
          postEffect({type:"fault", source, reason:relay.fault});
        }
      } else if (relay.fault) armRelayDrain(relay, nowUs());
      else finishRelayDrain(relay);
    }
  }

  // The worklet producer's batches arrive on their own port; each is copied into the ledger and
  // its buffers go straight back to the worklet's pool.
  function readRender(source, port, rate) {
    displayLevels.set(source, {pending: false, latest: null});
    const meter = meterSource(source, true);
    meters.set(source, meter);
    let sequence = 0;
    let firstPcm = true;
    port.onmessage = ({data}) => {
      if (readers.get(source) !== port) return;
      if (data?.protocolVersion === 4 && data.sequence !== ++sequence) {
        advance({type:"fault",source,reason:"delivery_sequence"});
        postEffect({type:"fault",source,reason:"delivery_sequence"});
        endRender(source);
        return;
      }
      if (data?.type === "render-open") return;
      if (data?.type === "render-end" && readers.get(source) === port) {
        endRender(source, data.dropped, data);
        return;
      }
      if (data?.type === "render-gap" && readers.get(source) === port) {
        advance({...data, type: "frame-gap", source});
        return;
      }
      if (data?.type !== "render-batch" || readers.get(source) !== port) return;
      try {
        const pcm = data.pcm.slice(0, data.samples);
        const frameBlocks = Array.from(data.frames.subarray(0, data.filled), (firstFrame, i) =>
          ({firstFrame, length: data.lengths[i], present: data.present[i] === 1,
            ...(data.rawFrames ? {rawFirstFrame:Number.isSafeInteger(data.rawFrames[i]) ? data.rawFrames[i] : null} : {})}));
        port.postMessage({type: "give-back", pcm: data.pcm, frames: data.frames, rawFrames: data.rawFrames, lengths: data.lengths, present: data.present},
          [data.pcm.buffer, data.frames.buffer, ...(data.rawFrames ? [data.rawFrames.buffer] : []), data.lengths.buffer, data.present.buffer]);
        lastReadAt.set(source, performance.now());
        const effects = advance({type: "read", source, rate, pcm, frameBlocks, frameEpoch: data.frameEpoch,
          sourceEpoch: data.sourceEpoch, dropped: data.dropped});
        if (effects.some(effect => effect.type === "fault")) {
          endRender(source);
          return;
        }
        if (firstPcm && frameBlocks.some(block => block.present)) {
          firstPcm = false;
          postEffect({type:"render-first-pcm", source, sourceEpoch:data.sourceEpoch,
            frameEpoch:data.frameEpoch, producer:"render", rate});
        }
        meter.read(Float32Array.from(pcm, sample => sample / 32768), ledger.sourceReadEnd(source), rate);
        if (streams.size) streamPcm(source);
      } catch {
        advance({type: "fault", source});
        postEffect({type: "fault", source, reason: "readable_error"});
        endRender(source);
      }
    };
    port.meter = meter;
  }

  function endRender(source, dropped = 0, end = {}) {
    const port = readers.get(source);
    if (!(port instanceof MessagePort)) return;
    readers.delete(source);
    port.meter?.close();
    if (meters.get(source) === port.meter) meters.delete(source);
    port.close();
    displayLevels.delete(source);
    advance({type: "eof", source, dropped, frameEpoch: end.frameEpoch, processedThrough: end.processedThrough});
    postEffect({type: "source-ended", source});
  }

  function receive(event) {
    try {
      if (event.type === "stream-capture") {
        if (event.enabled) {
          if (!streams.has(event.id)) streams.set(event.id, {});
          streamPcm();
        } else streams.delete(event.id);
        return;
      }
      if (event.type === "enable-checkpoints") {
        checkpointsEnabled = true;
        return;
      }
      if (event.type === "flush-checkpoints") {
        if (checkpointsEnabled) {
          for (const id of armedIds) {
            clearTimeout(checkpoints.get(id));
            checkpoints.delete(id);
            advance({type: "checkpoint", id, atUs: nowUs()});
          }
        }
        return;
      }
      if (event.type === "meter-policy") {
        const wasHandsFree = handsFree;
        if (Number.isFinite(event.segmentSeconds) && event.segmentSeconds > 0) {
          manualSegmentSeconds = event.segmentSeconds;
        }
        if (Number.isFinite(event.endpointMs)) endpointUs = event.endpointMs * 1000;
        if (Number.isFinite(event.endpointCapMs)) endpointCapUs = event.endpointCapMs * 1000;
        if (Object.hasOwn(event, "earlyCommitThreshold")) {
          const threshold = event.earlyCommitThreshold;
          earlyCommitThreshold = Number.isFinite(threshold) && threshold > 0 && threshold <= 1 ? threshold : null;
        }
        if (typeof event.smartTurn === "boolean") smartTurn = event.smartTurn;
        if (typeof event.replyPlaying === "boolean" && event.replyPlaying !== replyPlaying) {
          replyPlaying = event.replyPlaying;
          for (const [source, history] of replySpans) {
            const at = ledger.sourceSampleCount(source);
            if (replyPlaying) {
              history.active = at;
            } else if (history.active !== null) {
              if (at > history.active) history.spans.push({first: history.active, end: at});
              history.active = null;
            }
          }
        }
        if (typeof event.handsFree === "boolean") handsFree = event.handsFree;
        if (wasHandsFree !== handsFree) {
          for (const [source, meter] of meters) {
            if (!hasTap(source)) meter.reset();
            if (!handsFree) meter.stopNeural();
          }
        }
        if (handsFree && !wasHandsFree) vadFailed = false;
        if (handsFree) startVad();
        return;
      }
      if (event.type === "segment-policy") {
        segmentUploadEnabled = event.enabled === true;
        return;
      }
      if (event.type === "turn-check-result") {
        turnChecks.get(event.checkId)?.(event);
        return;
      }
      if (event.type === "level-accepted") {
        const display = displayLevels.get(event.source);
        if (display) {
          const latest = display.latest;
          display.pending = false;
          display.latest = null;
          if (latest !== null) sendLevel(event.source, latest.level, latest.readThroughUs);
        }
        return;
      }
      if (event.type === "wait-for-transport") {
        const drain = deadlines.get(event.id);
        if (drain && drain.transportUntil === undefined && ledger.hasPublicationProposal(event.id)) {
          drain.transportUntil = performance.now() + Math.min(event.timeoutMs, 25_000);
        }
        return;
      }
      if (event.type === "pcm-accepted") {
        const transfer = transfers[0];
        if (transfer?.id === event.id && transfer.waiting) {
          transfer.waiting = false;
          sendNextPacket();
        }
        return;
      }
      if (event.type === "native-block" || event.type === "native-end") {
        const state = nativeFrames.get(event.source);
        if (!state) return;
        const {adapter,reader} = state;
        try {
          if (event.type === "native-block") adapter.block(event.block);
          else if (event.frameEpoch === adapter.frameEpoch && event.sourceEpoch === adapter.sourceEpoch) {
            fenceRelayRead(relays.get(event.source));
            adapter.end(event.processedThrough);
          }
          if (adapter.finished) void reader.cancel().catch(() => {});
        } catch {
          advance({type:"fault",source:event.source,reason:"native_frame_marker"});
          postEffect({type:"fault",source:event.source,reason:"native_frame_marker"});
          void reader.cancel().catch(() => {});
        }
        return;
      }
      if (event.type === "attach") {
        const {source, readable, port, relayReadable, relayWritable, ...metadata} = event;
        if (readers.has(source)) return;
        const {relayCounterPort, ...sourceMetadata} = metadata;
        advance({...sourceMetadata, source, rawCounterRequired:!!relayCounterPort});
        replySpans.set(source, {active: replyPlaying ? ledger.sourceSampleCount(source) : null, spans: []});
        if (relayReadable && relayWritable) {
          metadata.relay = {source, inputRate:null, expected:0, written:0, delivered:0, renderedThrough:0,
            rawEof:false, counterFinalized:!relayCounterPort, rawDiscardedTail:0};
          void relaySource(source, relayReadable, relayWritable, metadata.relay, metadata.relayTimeOriginUs, metadata.atUs, relayCounterPort, metadata.relayClockTimeoutMs);
        }
        if (port) {
          readers.set(source, port);
          readRender(source, port, metadata.rate);
        } else if (readable) {
          const reader = readable.getReader();
          readers.set(source, reader);
          if (metadata.relay) metadata.relay.outputReader = reader;
          void readSource(source, reader, metadata);
        } else advance({type: "eof", source});
        return;
      }
      if (event.type === "relay-track-ended") {
        advance(event);
        const relay = relays.get(event.source);
        if (relay) armRelayDrain(relay, event.atUs);
        return;
      }
      if (event.type === "native-eof-ack") {
        relays.get(event.source)?.finishEof?.();
        return;
      }
      if (event.type === "source-cutoff" && event.hardRelayCutoff) {
        const relay = relays.get(event.source);
        if (relay) {
          relay.finishClockWait?.("hide");
          relay.hardCutoff = true;
          relay.finishEof?.();
          relay.stop();
        }
      }
      if (event.type === "detach") {
        clearRelayPendingForSource(event.source);
        const markedReader = nativeFrames.get(event.source);
        if (markedReader) markedReader.detached = true;
        const relay = relays.get(event.source);
        relays.delete(event.source);
        relay?.finishEof?.();
        relay?.stop();
        if (readers.get(event.source) instanceof MessagePort) {
          endRender(event.source);
          return;
        }
        const reader = readers.get(event.source);
        readers.delete(event.source);
        void reader?.cancel().catch(() => {});
        return;
      }
      if (event.type === "native-relay-clock") {
        const relay = relays.get(event.source);
        if (relay?.clockRejected) return;
        if (event.rejected || event.reason && event.reason !== "capture_clock_uncertain") {
          clearRelayPendingForSource(event.source);
          relay?.finishClockWait?.("rejected");
          return;
        }
        const wasPending = ledger.nativeRelayClockStatus(event.source) === "pending";
        advance(event);
        relay?.clockReply?.();
        if (wasPending && ledger.nativeRelayClockStatus(event.source) === "proved") {
          refreshRelayCheckpoints(event.source);
        }
        return;
      }
      if (event.type === "fault" && event.reason === "clock_unavailable") {
        clearRelayPendingForSource(event.source);
        relays.get(event.source)?.finishClockWait?.("rejected");
      }
      const endedHandsFreeSource = (event.type === "cancel" || (event.type === "release" && !Number.isSafeInteger(event.releaseSample) && !Number.isFinite(event.nativeUs)))
        && handsFreeIds.has(event.id)
        ? ledger.sourceForTurn(event.id) : null;
      if (event.type === "promote" && event.mode === "hands-free") handsFreeIds.add(event.id);
      else if (["promote", "release", "cancel", "draft"].includes(event.type)) handsFreeIds.delete(event.id);
      if (event.type === "promote" && event.mode === "tap") tapIds.add(event.id);
      else if (["promote", "release", "cancel", "draft"].includes(event.type)) tapIds.delete(event.id);
      if (event.type === "interrupt") {
        streams.clear();
        relayPendingCheckpoints.clear();
      } else if (["release", "cancel", "draft"].includes(event.type)) {
        streams.delete(event.id);
        relayPendingCheckpoints.delete(event.id);
      }
      if (endedHandsFreeSource !== null && !hasTap(endedHandsFreeSource)) {
        meters.get(endedHandsFreeSource)?.reset();
      }
      advance(event);
      if (event.type === "checkpoint-ack") {
        const pending = relayPendingCheckpoints.get(event.id);
        if (pending && pending.revision === event.checkpointRevision) {
          pending.writing = false;
          const state = ledger.nativeRelayCheckpointProofState(event.id);
          if (state === "proved" || state === "none") {
            relayPendingCheckpoints.delete(event.id);
          } else if (state === "ready" && checkpointsEnabled && armedIds.has(event.id)) {
            const refreshed = advance({type: "checkpoint", id: event.id, atUs: nowUs()});
            if (armedIds.has(event.id) && refreshed.some(effect => effect.type === "checkpoint")) {
              scheduleCheckpoint(event.id);
            }
          }
        }
      }
      if (event.type === "release" || event.type === "draft") deadline(event.id, true);
      if (event.type === "interrupt") for (const id of armedIds) deadline(id);
    } catch {
      postEffect({type: "fault", reason: "command_error"});
    }
  }

  postEffect({type: "ready", host});
  postEffect({type: "diagnostic", name: "capture.ledger_host", host});
  return {receive, fault: reason => postEffect({type: "fault", reason})};
}
