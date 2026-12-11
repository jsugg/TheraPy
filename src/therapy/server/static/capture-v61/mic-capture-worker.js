/* Captures voice turns from microphone track processors, off the main thread.
 *
 * The page transfers each attached microphone clone's `MediaStreamTrackProcessor`
 * readable here. Its queue holds ten seconds of frames, so this thread or the
 * page stalling for less than the safety bounds below neither drops nor pads
 * audio, and a release is cut in capture time (`mic-capture-boundaries.js`)
 * rather than at whatever had been read.
 *
 * Protocol, page to worker: `attach {source, readable}`, `start {run, at, after}`,
 * `stop {run, at}`, `detach`, `cancel`. Every start opens a new run; runs are
 * open side by side, each reading the frames of the source it was bound to, and
 * a run started with `after` begins no earlier than where that run ends.
 * Worker to page: `ready`, `level {source}`, PCM16 batches
 * `{pcm, run, source}`, then `{done, run, stop, tail, gaps}` strictly after a
 * run's last batch;
 * `release {source}` once a clone is no longer read; and `failure {reason}`.
 */
import { BOUNDARY_MARGIN_MS, CaptureClock, CaptureRunWindow, LOGICAL_FRAME_US, SourceTimeline } from "./mic-capture-boundaries.js";
import { CAPTURE_RATE, PcmResampler, floatToPcm16 } from "./mic-capture-pcm.js";

// The capture worklet's batch, so the page buffers both producers alike.
const BATCH_SAMPLES = 2048;
const LEVEL_INTERVAL_MS = 50;
// Measured on Chromium 149: a read served from queued frames resolves within
// 0.1 ms and one that waits for capture after at least 4 ms. Report this only;
// consumer timing authorizes neither the clock nor producer completion.
const CAPTURE_WAIT_MS = 2;
const TAIL_POLL_MS = 10;
// Completed runs a late `after` can still find; a successor names the newest.
const FINISHED_RUNS_KEPT = 8;

const epochNowMs = () => performance.timeOrigin + performance.now();

const sources = new Map();
// All sources in this worker share the document's independently measured
// native-to-page offset. A worker's separately sampled epoch is not that clock.
const captureClock = new CaptureClock();
let current = null; // the newest attached source; the next run reads it
const runs = new Map(); // run id -> { id, window, source, batch, filled }, in start order
const finishedRuns = new Map(); // run id -> { timeline, lastTimestampUs }
let tailTimer = null;
let scratch = new Float32Array(0);
let retired = false;

function fail(reason, error, source = null) {
  // These samples were already classified before authority was rejected. The
  // page preserves them as an uncertain draft, never as a completed message.
  if (reason === "clock_error") {
    for (const open of runs.values()) flushBatch(open);
  }
  self.postMessage({
    failure: reason,
    source: source?.id ?? null,
    message: String(error?.message || error || reason).slice(0, 256),
  });
}

function inUse(source) {
  for (const open of runs.values()) if (open.source === source) return true;
  return false;
}

function release(source) {
  if (!source || source.released) return;
  source.released = true;
  sources.delete(source.id);
  if (current === source) current = null;
  void source.reader?.cancel().catch(() => {});
  self.postMessage({ release: true, source: source.id });
}

// A source nobody reads any more and nobody will: not current, no open run.
function releaseIfUnused(source) {
  if (source && source !== current && !inUse(source)) release(source);
}

function postBatch(open, pcm) {
  self.postMessage(
    { pcm, run: open.id, source: open.source?.id ?? null },
    [pcm.buffer],
  );
}

function appendToBatch(open, payload) {
  for (let offset = 0; offset < payload.length;) {
    const copied = Math.min(BATCH_SAMPLES - open.filled, payload.length - offset);
    open.batch.set(payload.subarray(offset, offset + copied), open.filled);
    open.filled += copied;
    offset += copied;
    if (open.filled === BATCH_SAMPLES) {
      postBatch(open, open.batch);
      open.batch = new Int16Array(BATCH_SAMPLES);
      open.filled = 0;
    }
  }
}

function endRun(open) {
  runs.delete(open.id);
  releaseIfUnused(open.source);
  if (![...runs.values()].some((other) => other.window.stop)) clearTail();
}

// What a run's boundaries saw: the records its start dropped, the first record
// it judged, its own start, how its tail completed, whether its clock anchored
// and on what, its source's first frames and reads, and its stop as sent and
// received with the frames either side of its cut (`stopCommand`: the `done`
// message's own `stop` is the stop's sequence).
function runReport(open = null) {
  const runWindow = open?.window ?? null;
  const timeline = runWindow?.timeline ?? null;
  const source = open?.source ?? null;
  return {
    droppedAtStart: runWindow?.droppedAtStart ?? 0,
    firstRecord: runWindow?.firstRecord ?? null,
    startAt: runWindow?.startAtMs ?? null,
    tailBy: runWindow?.tailBy ?? null,
    anchored: Boolean(timeline?.anchored),
    anchorWindow: timeline?.anchorWindow.map(
      ({ dropUs, waited }) => ({ dropUs, waited }),
    ) ?? [],
    sourceFirstTimestampsUs: timeline?.firstTimestampsUs.slice() ?? [],
    sourceFirstDurationsUs: timeline?.firstDurationsUs.slice() ?? [],
    sourceSampleRates: source?.sampleRates.slice() ?? [],
    readsTotal: source?.reads ?? 0,
    readsWaited: source?.readsWaited ?? 0,
    stopCommand: runWindow?.stop
      ? { atMs: runWindow.stop.atMs, receivedAtMs: runWindow.stop.receivedAtMs }
      : null,
    cut: runWindow?.cutReport ?? null,
  };
}

function finishRun(open, done) {
  flushBatch(open);
  self.postMessage({
    done: true,
    run: open.id,
    source: open.source?.id ?? null,
    stop: done.stop,
    tail: done.tail,
    gaps: done.gaps,
    ...runReport(open),
  });
  finishedRuns.set(open.id, {
    timeline: open.window.timeline,
    lastTimestampUs: open.window.lastEmitted?.timestampUs ?? null,
    lastRecord: open.window.lastEmitted,
    stop: open.window.stop,
    sealAtMs: open.window.sealAtMs,
  });
  while (finishedRuns.size > FINISHED_RUNS_KEPT) {
    finishedRuns.delete(finishedRuns.keys().next().value);
  }
  endRun(open);
}

function flushBatch(open) {
  if (open.filled) postBatch(open, open.batch.slice(0, open.filled));
  open.filled = 0;
}

// In start order, so a run completes before the successor that waits on it.
function advanceRuns() {
  for (const source of sources.values()) {
    if (!clockFits(source, source.timeline.maxDurationUs)) return;
  }
  const nowMs = epochNowMs();
  for (const open of [...runs.values()]) {
    if (!runs.has(open.id) || open.awaitingAdmission) continue;
    const { emit, done } = open.window.advance(nowMs);
    for (const payload of emit) appendToBatch(open, payload);
    if (done) finishRun(open, done);
  }
}

function clockFits(source, durationUs) {
  if (!captureClock.observed
    || captureClock.widthUs + durationUs <= BOUNDARY_MARGIN_MS * 1000) return true;
  fail("clock_error", "capture clock cannot classify this frame duration", source);
  return false;
}

function clearTail() {
  if (tailTimer !== null) clearTimeout(tailTimer);
  tailTimer = null;
}

// Between a stop and its completion a source may stop delivering. The same read
// still pending two frames after a tick saw it means nothing arrived: a single
// tick proves nothing, as a timer can run before an already-queued frame's task.
function probeIdle(source) {
  const nowMs = epochNowMs();
  const frameMs = (source.timeline.lastDurationUs || 10_000) / 1000;
  if (source.readIssuedAtMs === null) {
    source.idleProbe = null;
  } else if (source.idleProbe?.issuedAtMs !== source.readIssuedAtMs) {
    source.idleProbe = { issuedAtMs: source.readIssuedAtMs, seenAtMs: nowMs };
  } else if (nowMs - source.idleProbe.seenAtMs >= 2 * frameMs) {
    source.timeline.observeIdle(source.idleProbe.seenAtMs, nowMs);
  }
}

function scheduleTail() {
  if (tailTimer !== null) return;
  tailTimer = setTimeout(() => {
    tailTimer = null;
    const probed = new Set();
    for (const open of runs.values()) {
      if (open.window.stop && open.source && !probed.has(open.source)) {
        probed.add(open.source);
        probeIdle(open.source);
      }
    }
    advanceRuns();
    if ([...runs.values()].some((open) => open.window.stop)) scheduleTail();
  }, TAIL_POLL_MS);
}

function bindRun(open, source) {
  open.source = source;
  open.window.bind(source.timeline);
}

function meter(source, channel, nowMs, timestampUs) {
  for (let index = 0; index < channel.length; index += 1) {
    source.levelSquares += channel[index] * channel[index];
  }
  source.levelSamples += channel.length;
  if (nowMs - source.levelSinceMs < LEVEL_INTERVAL_MS) return;
  const level = source.levelSamples ? Math.sqrt(source.levelSquares / source.levelSamples) : 0;
  self.postMessage({ level, source: source.id, timestampUs });
  source.levelSquares = 0;
  source.levelSamples = 0;
  source.levelSinceMs = nowMs;
}

function observe(source, frame, readAtMs, waited) {
  const frames = frame.numberOfFrames;
  const rate = frame.sampleRate;
  const durationUs = (frames * 1_000_000) / rate;
  if (durationUs === source.lastNativeDurationUs && durationUs !== source.reportedNativeDurationUs) {
    source.reportedNativeDurationUs = durationUs;
    // Clock uncertainty and one observed frame must fit the boundary margin.
    const calibrationWidthUs = BOUNDARY_MARGIN_MS * 1000 - Math.max(LOGICAL_FRAME_US, durationUs);
    if (source === current && calibrationWidthUs > 0) {
      self.postMessage({ source: source.id, calibrationWidthUs });
    }
  }
  source.lastNativeDurationUs = durationUs;
  if (scratch.length < frames) scratch = new Float32Array(frames);
  const channel = scratch.subarray(0, frames);
  // Channel 0, as the worklet records it.
  frame.copyTo(channel, { planeIndex: 0, format: "f32-planar" });
  if (source === current) meter(source, channel, readAtMs, frame.timestamp);
  if (source.resampler?.inputRate !== rate) {
    source.resampler = new PcmResampler(rate, CAPTURE_RATE);
    source.inputSpans = [];
  }
  const blockFrames = Math.floor(rate * LOGICAL_FRAME_US / 1_000_000);
  if (blockFrames < 1) throw new RangeError("capture sample rate cannot be framed");
  for (let start = 0; start < frames; start += blockFrames) {
    const end = Math.min(start + blockFrames, frames);
    const timestampUs = frame.timestamp + Math.round(start * 1_000_000 / rate);
    const endUs = frame.timestamp + Math.round(end * 1_000_000 / rate);
    const duration = endUs - timestampUs;
    if (!clockFits(source, duration)) return false;
    observeBlock(source, channel.subarray(start, end), timestampUs, duration, readAtMs, waited);
  }
  return true;
}

function observeBlock(source, channel, timestampUs, durationUs, readAtMs, waited) {
  const firstInput = source.resampler.consumed;
  source.inputSpans.push({
    first: firstInput, last: firstInput + channel.length - 1,
    startUs: timestampUs, endUs: timestampUs + durationUs,
  });
  const payload = source.resampler.push(floatToPcm16(channel));
  const support = source.resampler.lastInputRange;
  let supportStartUs = timestampUs;
  let supportEndUs = timestampUs + durationUs;
  if (support) {
    supportStartUs = Number.POSITIVE_INFINITY;
    supportEndUs = Number.NEGATIVE_INFINITY;
    for (const span of source.inputSpans) {
      if (span.last < support.first || span.first > support.last) continue;
      supportStartUs = Math.min(supportStartUs, span.startUs);
      supportEndUs = Math.max(supportEndUs, span.endUs);
    }
  }
  // Retain actual timestamp spans, since a small sinc history can straddle a
  // large device gap. A fixed lookahead duration cannot prove input ownership.
  const oldest = source.resampler.oldestInputNeeded;
  while (source.inputSpans.length && source.inputSpans[0].last < oldest) source.inputSpans.shift();
  const record = source.timeline.observeFrame({
    timestampUs,
    durationUs,
    readAtUs: readAtMs * 1000,
    waited,
    supportStartUs,
    supportEndUs,
  }, payload);
  for (const open of runs.values()) {
    if (open.source === source && !open.awaitingAdmission) open.window.offer(record);
  }
}

// The resampler holds back its filter's lookahead; a source that ends owes
// those samples, for frames already read, to every run still reading it.
function flushResampler(source) {
  const tail = source.resampler?.flush();
  if (!tail?.length) return;
  const durationUs = (tail.length * 1_000_000) / CAPTURE_RATE;
  const record = source.timeline.observeTail(durationUs, tail);
  if (!record) return;
  for (const open of runs.values()) {
    if (open.source === source && !open.awaitingAdmission) open.window.offer(record);
  }
}

function endSource(source) {
  if (current === source) current = null;
  flushResampler(source);
  // A run still open on this clone keeps it until its stop; nothing more arrives.
  for (const open of runs.values()) {
    if (open.source === source) open.window.endSource();
  }
  advanceRuns();
  releaseIfUnused(source);
}

async function pump(source) {
  for (;;) {
    const issuedAtMs = epochNowMs();
    source.readIssuedAtMs = issuedAtMs;
    let result;
    try {
      result = await source.reader.read();
    } catch (error) {
      source.readIssuedAtMs = null;
      if (!source.released) fail("readable_error", error, source);
      return;
    }
    source.readIssuedAtMs = null;
    if (result.done) {
      if (!source.released) endSource(source);
      return;
    }
    const frame = result.value;
    if (source.released) {
      frame.close();
      return;
    }
    const readAtMs = epochNowMs();
    try {
      const waited = readAtMs - issuedAtMs >= CAPTURE_WAIT_MS;
      source.reads += 1;
      if (waited) source.readsWaited += 1;
      if (source.sampleRates.length < 2) source.sampleRates.push(frame.sampleRate);
      if (!observe(source, frame, readAtMs, waited)) return;
    } catch (error) {
      fail("frame_error", error, source);
      return;
    } finally {
      frame.close();
    }
    if (inUse(source)) advanceRuns();
  }
}

function attach({ source: id, readable }) {
  if (readable !== null && typeof readable?.getReader !== "function") {
    throw new TypeError("attach requires a readable stream or null");
  }
  const source = {
    id,
    reader: readable ? readable.getReader() : null,
    timeline: new SourceTimeline({ clock: captureClock }),
    resampler: null,
    inputSpans: [],
    reads: 0,
    readsWaited: 0,
    sampleRates: [], // of its first two frames
    readIssuedAtMs: null,
    idleProbe: null,
    released: false,
    levelSquares: 0,
    levelSamples: 0,
    levelSinceMs: epochNowMs(),
  };
  sources.set(id, source);
  const previous = current;
  current = source;
  for (const open of runs.values()) if (!open.source) bindRun(open, source);
  // No mid-run source switch: an open run keeps reading its own clone.
  releaseIfUnused(previous);
  // A null readable is a microphone that had already ended: it is over at once.
  if (readable) void pump(source);
  else endSource(source);
}

function start({ run: id, at, after = null, awaitAdmission = false, notBeforeMs = null, pressAt = at }) {
  if (runs.has(id)) return;
  const open = {
    id,
    window: new CaptureRunWindow({ run: id, atMs: at, receivedAtMs: epochNowMs(), pressAtMs: pressAt }),
    source: null,
    batch: new Int16Array(BATCH_SAMPLES),
    filled: 0,
    awaitingAdmission: awaitAdmission === true,
  };
  open.window.notBeforeMs = notBeforeMs;
  if (after !== null) {
    const predecessor = runs.get(after)?.window ?? finishedRuns.get(after) ?? null;
    if (predecessor) open.window.follow(predecessor, !open.awaitingAdmission);
  }
  runs.set(id, open);
  if (current) bindRun(open, current);
  advanceRuns();
}

function stop({ run: id, stop: sequence = null, at, awaitSeal = false, discard = false }) {
  const open = runs.get(id);
  if (!open) {
    // Nothing is recording for this run, so its tail is already complete.
    self.postMessage({
      done: true,
      run: id ?? null,
      source: null,
      stop: sequence,
      tail: "ended",
      gaps: 0,
      ...runReport(),
    });
    return;
  }
  open.window.requestStop({ atMs: at, receivedAtMs: epochNowMs(), stop: sequence, awaitSeal, discard });
  if (open.awaitingAdmission) {
    open.window.complete = true;
    finishRun(open, { stop: sequence, tail: "ended", gaps: 0 });
    return;
  }
  if (awaitSeal) self.postMessage({ run: id, sealAtMs: open.window.sealAtMs });
  advanceRuns();
  if (runs.has(id)) scheduleTail();
}

function detach() {
  clearTail();
  runs.clear();
  for (const source of [...sources.values()]) release(source);
  current = null;
}

// One terminal task sees only frames already consumed before this command.
// It never promotes coarse bounds into normal clock authority or drains a
// producer queue. A later stop cannot turn this snapshot into a confirmed end.
function recover({ recovery, lowerUs, upperUs, atMs, runs: requested }) {
  try {
    if (!Number.isSafeInteger(recovery) || recovery <= 0
      || !Number.isFinite(atMs) || !Array.isArray(requested)
      || !requested.every(id => Number.isSafeInteger(id) && id > 0)) {
      throw new TypeError("invalid capture recovery request");
    }
    const interval = new CaptureClock({ lowerUs, upperUs });
    if (!interval.observed) throw new RangeError("capture recovery interval is reversed");
    const wanted = new Set(requested);
    const recovered = [];
    for (const open of runs.values()) {
      if (!wanted.has(open.id)) continue;
      const parts = [];
      if (open.filled) parts.push(open.batch.slice(0, open.filled));
      parts.push(...open.window.recoverInterior({ lowerUs, upperUs, atMs,
        notBeforeMs: open.window.notBeforeMs ?? undefined }));
      const length = parts.reduce((total, part) => total + part.length, 0);
      const pcm = new Int16Array(length);
      let offset = 0;
      for (const part of parts) { pcm.set(part, offset); offset += part.length; }
      recovered.push({ run: open.id, source: open.source?.id ?? null, pcm });
    }
    self.postMessage({ recovery, runs: recovered }, recovered.map(row => row.pcm.buffer));
  } catch (error) {
    self.postMessage({ recovery, error: String(error?.message || error).slice(0, 256) });
  } finally {
    retired = true;
    detach();
  }
}

self.onmessage = (event) => {
  const message = event.data;
  if (retired) return;
  try {
    if (message?.cmd === "recover") recover(message);
    else if (message?.cmd === "freeze") {
      // Keep the run windows, not their live microphone, while calibration finishes.
      clearTail();
      for (const source of [...sources.values()]) release(source);
    } else if (message?.cmd === "evidence") {
      if (!captureClock.setEvidence(message)) fail("clock_error", "contradictory capture clock");
      advanceRuns();
    } else if (message?.cmd === "attach") attach(message);
    else if (message?.cmd === "start") start(message);
    else if (message?.cmd === "stop") stop(message);
    else if (message?.cmd === "seal") {
      runs.get(message.run)?.window.sealStop(message.nextPressAt);
      advanceRuns();
    }
    else if (message?.cmd === "admit") {
      if (!Number.isFinite(message.notBeforeMs)) throw new TypeError("admit requires a capture boundary");
      const open = runs.get(message.run);
      if (open) {
        open.window.notBeforeMs = message.notBeforeMs;
        if (Number.isFinite(message.pressAt)) open.window.pressAtMs = message.pressAt;
        open.window.preserveStartUncertainty = message.manual === true;
        if (open.awaitingAdmission) {
          open.awaitingAdmission = false;
          open.window.pending = open.window.timeline?.snapshot() ?? [];
        }
        advanceRuns();
      }
    }
    else if (message?.cmd === "detach" || message?.cmd === "cancel") detach();
  } catch (error) {
    fail("command_error", error);
  }
};

self.onmessageerror = () => { if (!retired) fail("message_error", null); };

self.postMessage({ ready: true });
