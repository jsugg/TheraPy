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
import { CaptureRunWindow, SourceTimeline } from "./mic-capture-boundaries.js";
import { CAPTURE_RATE, PcmResampler, floatToPcm16 } from "./mic-capture-pcm.js";

// The capture worklet's batch, so the page buffers both producers alike.
const BATCH_SAMPLES = 2048;
const LEVEL_INTERVAL_MS = 50;
// Measured on Chromium 149: a read served from queued frames resolves within
// 0.1 ms and one that waits for capture after at least 4 ms. A wait is evidence
// for anchoring the clock, never proof of an empty queue on its own.
const CAPTURE_WAIT_MS = 2;
const TAIL_POLL_MS = 10;
// Completed runs a late `after` can still find; a successor names the newest.
const FINISHED_RUNS_KEPT = 8;

const epochNowMs = () => performance.timeOrigin + performance.now();

const sources = new Map();
let current = null; // the newest attached source; the next run reads it
const runs = new Map(); // run id -> { id, window, source, batch, filled }, in start order
const finishedRuns = new Map(); // run id -> { timeline, lastTimestampUs }
let tailTimer = null;
let scratch = new Float32Array(0);

function fail(reason, error, source = null) {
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
  if (open.filled) postBatch(open, open.batch.slice(0, open.filled));
  open.filled = 0;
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
  });
  while (finishedRuns.size > FINISHED_RUNS_KEPT) {
    finishedRuns.delete(finishedRuns.keys().next().value);
  }
  endRun(open);
}

// In start order, so a run completes before the successor that waits on it.
function advanceRuns() {
  const nowMs = epochNowMs();
  for (const open of [...runs.values()]) {
    if (!runs.has(open.id)) continue;
    const { emit, done } = open.window.advance(nowMs);
    for (const payload of emit) appendToBatch(open, payload);
    if (done) finishRun(open, done);
  }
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

function meter(source, channel, nowMs) {
  for (let index = 0; index < channel.length; index += 1) {
    source.levelSquares += channel[index] * channel[index];
  }
  source.levelSamples += channel.length;
  if (nowMs - source.levelSinceMs < LEVEL_INTERVAL_MS) return;
  const level = source.levelSamples ? Math.sqrt(source.levelSquares / source.levelSamples) : 0;
  self.postMessage({ level, source: source.id });
  source.levelSquares = 0;
  source.levelSamples = 0;
  source.levelSinceMs = nowMs;
}

function observe(source, frame, readAtMs, waited) {
  const frames = frame.numberOfFrames;
  if (scratch.length < frames) scratch = new Float32Array(frames);
  const channel = scratch.subarray(0, frames);
  // Channel 0, as the worklet records it.
  frame.copyTo(channel, { planeIndex: 0, format: "f32-planar" });
  if (source === current) meter(source, channel, readAtMs);
  if (source.resampler?.inputRate !== frame.sampleRate) {
    source.resampler = new PcmResampler(frame.sampleRate, CAPTURE_RATE);
  }
  const payload = source.resampler.push(floatToPcm16(channel));
  const record = source.timeline.observeFrame({
    timestampUs: frame.timestamp,
    durationUs: frame.duration || (frames * 1_000_000) / frame.sampleRate,
    readAtUs: readAtMs * 1000,
    waited,
  }, payload);
  for (const open of runs.values()) {
    if (open.source === source) open.window.offer(record);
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
    if (open.source === source) open.window.offer(record);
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
      observe(source, frame, readAtMs, waited);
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
    timeline: new SourceTimeline(),
    resampler: null,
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

function start({ run: id, at, after = null }) {
  if (runs.has(id)) return;
  const open = {
    id,
    window: new CaptureRunWindow({ run: id, atMs: at, receivedAtMs: epochNowMs() }),
    source: null,
    batch: new Int16Array(BATCH_SAMPLES),
    filled: 0,
  };
  if (after !== null) {
    const predecessor = runs.get(after)?.window ?? finishedRuns.get(after) ?? null;
    if (predecessor) open.window.follow(predecessor);
  }
  runs.set(id, open);
  if (current) bindRun(open, current);
  advanceRuns();
}

function stop({ run: id, stop: sequence = null, at }) {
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
  open.window.requestStop({ atMs: at, receivedAtMs: epochNowMs(), stop: sequence });
  advanceRuns();
  if (runs.has(id)) scheduleTail();
}

function detach() {
  clearTail();
  runs.clear();
  for (const source of [...sources.values()]) release(source);
  current = null;
}

self.onmessage = (event) => {
  const message = event.data;
  try {
    if (message?.cmd === "attach") attach(message);
    else if (message?.cmd === "start") start(message);
    else if (message?.cmd === "stop") stop(message);
    else if (message?.cmd === "detach" || message?.cmd === "cancel") detach();
  } catch (error) {
    fail("command_error", error);
  }
};

self.onmessageerror = () => fail("message_error", null);

self.postMessage({ ready: true });
