import {normalizePcm} from "./capture-pcm.js";
import {FrameStampProof} from "./render-batcher.js";
import {CAPTURE_RATE, PcmResampler} from "../capture-v61/mic-capture-pcm.js";

/* The worker owns native sample ranges. The page owns event delivery and I/O.
 * A publication is a proposal until the page consumes it at its input revision.
 * All timestamps are microseconds in the page epoch or the native source epoch.
 */

const SECOND_US = 1_000_000;
const MANUAL_MARGIN_US = 100_000;
// v61's LOGICAL_FRAME_US: its window closes at sealAtMs, one frame past the margin.
const MARGIN_FRAME_US = 10_000;
const AUTO_LOOKBACK_US = 400_000;
const IDLE_REACH_US = 12 * SECOND_US;
const MAX_BYTES = 128 * 1024 * 1024;
const MAX_ROWS = 16;
const MAX_CHECKPOINT_US = 2_048_000;
// capture_native_grid_probe.py measured 19,651 µs of intact-frame jitter; round up to 20 ms.
const FRAME_JITTER_US = 20_000;
const LEGACY_GAP_RATIO = 1.5;
// Buffer indices identify retained PCM. Worklet clock positions are absolute context frames.
const QUANTUM = 128;
// The longest a WebAudio-fed track's frame labels can jump without losing a sample: one rebuffering
// burst of four 128-sample pushes at 16 kHz (webaudio_media_stream_source.cc DeliverRebufferedAudio;
// the "burst" schedules of capture_turn_ledger_cases.js). A longer hole is lost capture (R46 Q1).
const REBUFFER_BURST_US = 4 * QUANTUM * SECOND_US / CAPTURE_RATE;
// The render ring: the auto look-back plus one 2048-sample batch at 16 kHz.
const RENDER_RING_US = 528_000;
// The capture sink's start-up window (spec Decisions 2026-10-09, AC-1 option C).
const STARTUP_WINDOW_SAMPLES = 800;
// What T must cover on Chromium's worklet path, from source: one 10 ms source buffer, the
// WebAudio sink FIFO (at most 5 * ceil(P / S) * S, webaudio_media_stream_audio_sink.cc:89-99)
// and one platform buffer of render-ahead. Device latency is what is left of T.
const SOURCE_BUFFER_US = 10_000;
const PLATFORM_BUFFER_MAX_US = 10_000;
// A processor frame can be stamped up to about 10 ms after its audio was captured, so a released
// turn's end keeps twice that past the release's latest mapping (offset lower). Not more: a quick
// re-press's opening audio would go to this turn or be contested.
const PROCESSOR_END_LATENCY_US = 20_000;

// The first sample, in source order, whose own frame places it at or after nativeUs.
function sampleAt(source, nativeUs, round) {
  const anchors = source.anchors;
  for (let i = 0; i < anchors.length; i++) {
    const {first, atUs} = anchors[i];
    const index = first + round((nativeUs - atUs) * source.rate / SECOND_US);
    if (index < (anchors[i + 1]?.first ?? Infinity)) return i === 0 ? index : Math.max(index, first);
  }
  return source.count;
}

function cut(source, pageUs, offsetUs) {
  return sampleAt(source, pageUs - offsetUs, Math.ceil);
}

function boundary(source, pageUs, nativeUs, offsetUs) {
  return nativeUs === null ? cut(source, pageUs, offsetUs)
    : sampleAt(source, nativeUs, Math.round);
}

function released(row) {
  return row.releaseUs !== null || row.nativeReleaseUs !== null || row.releaseSample !== null;
}

// Whether T covers the capture-to-render delay here, from what the platform reports at attach.
function tailClaim(engine, tailUs, baseLatencyUs, inputLatencyUs) {
  const claim = (verified, reason) => ({type: "diagnostic", name: "capture.tail_claim", engine: engine ?? null,
    verified, reason, tailUs, baseLatencyUs: baseLatencyUs ?? null, inputLatencyUs: inputLatencyUs ?? null});
  if (engine !== "chromium") return claim(false, "engine-unmeasured");
  if (!Number.isFinite(baseLatencyUs)) return claim(false, "platform-buffer-unknown");
  if (baseLatencyUs > PLATFORM_BUFFER_MAX_US) return claim(false, "platform-buffer-over-10ms");
  if (!Number.isFinite(inputLatencyUs)) return claim(false, "device-latency-unknown");
  const browserBoundUs = SOURCE_BUFFER_US + 5 * SOURCE_BUFFER_US + PLATFORM_BUFFER_MAX_US;
  if (inputLatencyUs > tailUs - browserBoundUs) return claim(false, "device-latency-over-allowance");
  return claim(true, "verified");
}

function validMapping(source, mapping) {
  return mapping?.mappingValid === true && mapping.epoch === source.frameEpoch
    && Number.isSafeInteger(mapping.frameLow) && Number.isSafeInteger(mapping.frameHigh)
    && mapping.frameLow >= 0 && mapping.frameLow <= mapping.frameHigh;
}

function nativeStartupOpening(row) {
  const source = row.source;
  return source?.nativeFrames && row.armedBeforeSource && !row.releasedBeforeSource
    && row.pressFrames?.sourceEpoch === null && source.attachedUs !== null && source.attachedUs >= row.pressUs;
}

function nativeOpeningKnown(row) {
  const source = row.source, mapping = row.pressFrames;
  return !source?.nativeFrames || row.pressSample !== null || nativeStartupOpening(row)
    || validMapping(source, mapping) && mapping.lowerKnown !== false
      && !mapping.mappingPending && !mapping.mappingUnavailable
      && mapping.frameLow === mapping.frameHigh && mapping.sourceEpoch === source.sourceEpoch;
}

function observeProducerBlock(source, block) {
  const producer = source.nativeFrames ? block.producerBlock ?? block : block;
  if (!source.nativeFrames || source.lastProducerFrame !== producer.firstFrame) {
    source.stampProof.observe(producer);
    source.lastProducerFrame = producer.firstFrame;
  }
}

function mappingTooWide(source, mapping) {
  return validMapping(source, mapping)
    && (mapping.frameHigh - mapping.frameLow) * SECOND_US / source.rate > AUTO_LOOKBACK_US;
}

// Whether frames [low, high) are stall fill: rendered with no source sample, so neither PCM nor loss.
function paddingCovers(source, low, high) {
  let at = low;
  for (const block of source.padding) {
    if (block.firstFrame + block.length <= at) continue;
    if (block.firstFrame > at) return false;
    at = block.firstFrame + block.length;
    if (at >= high) return true;
  }
  return at >= high;
}

// A physical hole has no PCM index. The next delivered block is its upper buffer boundary.
function frameCut(source, frame) {
  for (const block of source.blocks) {
    if (frame <= block.firstFrame) return block.first;
    if (frame < block.firstFrame + block.length) return block.first + frame - block.firstFrame;
  }
  return source.count;
}

function frameAt(source, index) {
  const block = source.blocks.find(b => b.first <= index && index < b.first + b.length);
  if (block) return block.firstFrame + index - block.first;
  const last = source.blocks.at(-1);
  return last ? last.firstFrame + last.length : 0;
}

function nativeCutAccounted(source, frame) {
  if (source.ended || source.stopped) return true;
  let through = frameAt(source, source.count);
  for (const block of [...source.padding, ...source.missingBlocks].sort((a, b) => a.firstFrame - b.firstFrame)) {
    if (block.firstFrame > through) break;
    through = Math.max(through, block.firstFrame + block.length);
  }
  return through >= frame;
}

function renderPressCut(source, mapping) {
  // The opening is its known lower frame; its receipt only fixes the width and ownership interval.
  const known = mapping?.lowerKnown !== false && (mapping?.mappingPending || mapping?.mappingUnavailable || validMapping(source, mapping))
    && mapping.epoch === source.frameEpoch && Number.isSafeInteger(mapping.frameLow) && mapping.frameLow >= 0;
  return known ? frameCut(source, mapping.frameLow) : null;
}

function frameTarget(source, mapping, atUs, observedSample = 0) {
  // Before the first PCM read the source has no rate, so a tail cannot be measured yet.
  if (!source.rate || !validMapping(source, mapping)) return null;
  const block = [...source.blocks, ...source.missingBlocks, ...source.padding].find(b => b.firstFrame <= mapping.frameHigh
    && mapping.frameHigh < b.firstFrame + b.length);
  if (!block) return null;
  const quantum = source.nativeFrames ? block.producerBlock ?? block : block;
  const target = quantum.firstFrame + quantum.length + Math.ceil(source.tailUs * source.rate / SECOND_US);
  const quantumEnd = block => {
    const quantum = source.nativeFrames ? block.producerBlock ?? block : block;
    return quantum.firstFrame + quantum.length;
  };
  const end = [...source.blocks, ...source.missingBlocks, ...source.padding]
    .filter(b => quantumEnd(b) >= target)
    .sort((a, b) => quantumEnd(a) - quantumEnd(b))[0];
  const frame = end ? quantumEnd(end) : target;
  if (source.raw && Number.isFinite(atUs)) {
    const bounds = rawClockBounds(source.raw);
    if (!bounds) return {frame, end:source.count, delivered:false};
    const release = atUs - bounds.lowerUs;
    const timedSample = rawReleaseSample(source, release);
    const sample = timedSample === null ? null : Math.max(timedSample, observedSample);
    const delivered = sample !== null && source.blocks.find(block => block.relayFirst !== undefined
      && block.relayFirst + block.length >= sample);
    if (!end || !delivered || source.raw.tailFenced) return {frame, end:source.count, delivered:false};
    const through = Math.max(frame, quantumEnd(delivered));
    // A proved release owns its audio. Its optional tail stops before a located counted loss.
    const loss = source.raw.losses.find(loss => loss.first === loss.end && loss.count > 0
      && loss.fromUs >= release && loss.first >= sample);
    const prefix = loss && source.blocks.find(block => block.relayFirst < loss.first
      && block.relayFirst + block.length >= loss.first);
    const cut = prefix ? Math.min(through, prefix.firstFrame + loss.first - prefix.relayFirst) : through;
    const cutEnd = frameCut(source, cut);
    if (!nativeCutAccounted(source, cut)) return {frame:cut, end:source.count, delivered:false};
    if (!rawCounterCovers(source, cutEnd)) return {frame:cut, end:source.count, delivered:false, counterPending:true};
    return {frame:cut, end:cutEnd, delivered:true};
  }
  if (source.nativeFrames && end && !nativeCutAccounted(source, frame)) return {frame, end:source.count, delivered:false};
  return {frame, end: end ? frameCut(source, frame) : source.count, delivered: !!end};
}

function renderedThrough(source, mapping, atUs, observedSample) {
  return frameTarget(source, mapping, atUs, observedSample)?.delivered === true;
}

function nativeReadOrdinal(source, atUs, before = false) {
  const raw = source?.raw;
  const covers = time => before ? time < atUs : time <= atUs;
  return Math.max(raw?.tail?.reads.filter(read => covers(read.atUs)).at(-1)?.ordinal ?? 0,
    raw?.spans.filter(span => covers(span.readAtUs)).at(-1)?.ordinal ?? 0);
}

function rememberInterruptedEnd(row, atUs, mapping) {
  if (!Number.isFinite(atUs) || Number.isFinite(row.interruptedUs) && row.interruptedUs <= atUs) return;
  row.interruptedUs = atUs;
  row.interruptFrames = mapping;
  if (row.source?.raw && (row.releaseUs === null || atUs < row.releaseUs)) {
    row.rawReleaseOrdinal = nativeReadOrdinal(row.source, atUs);
  }
}

function nativeReadEnd(source, ordinal) {
  if (!ordinal) return 0;
  const raw = source.raw, span = raw.spans.findLast(span => span.ordinal === ordinal);
  return span?.end ?? (raw.tail ? raw.tail.produced + raw.tail.preview(ordinal, true).length : 0);
}

function nativeTailBoundary(source, atUs) {
  return nativeReadEnd(source, nativeReadOrdinal(source, atUs));
}

function nativeRetainedFloor(source) {
  const through = source.raw?.retainedThrough ?? 0;
  return through ? renderRawCut(source, through) : 0;
}

function recoveredParts(row, first, end, atUs, successor = null) {
  const {source} = row;
  const {floor, recoveredCap} = nativeExclusion(row);
  const cutUs = row.interruptedUs ?? atUs;
  const pressFloor = Number.isSafeInteger(row.coldRawFirst)
    ? row.coldRawFirst : nativeReadEnd(source, row.rawPressOrdinal);
  const retainedFloor = source.raw?.retainedThrough ?? 0;
  const low = Math.max(pressFloor, floor, retainedFloor);
  const high = nativeReadEnd(source, row.rawReleaseOrdinal ?? nativeReadOrdinal(source, Number.isFinite(cutUs) ? cutUs : Infinity));
  const bounds = source.raw && Number.isFinite(row.releaseUs) ? rawClockBounds(source.raw) : null;
  // A busy worker reads what was said before the release only after it.
  const said = Math.max(high, bounds && rawReleaseSample(source, row.releaseUs - bounds.lowerUs) || 0);
  let successorCap = Infinity;
  if (successor && source.raw) {
    const index = successor.pressSample ?? renderPressCut(source, successor.pressFrames);
    if (index !== null) {
      const frame = successor.assignedFrame ?? successor.pressFrames?.frameLow;
      const boundary = nativeRawBoundary(successor, index, frame, true);
      successorCap = boundary ?? Math.min(nativeReadEnd(source, successor.rawPressOrdinal), nativeRawBoundary(successor, index, frame) ?? Infinity);
    }
  }
  const sampledStart = Number.isSafeInteger(row.pressSample);
  const sampledEnd = Number.isSafeInteger(row.releaseSample)
    || (sampledStart && row.releaseUs === null && row.interruptedUs === null);
  return source.frames.flatMap(frame => frame.recovered ?? []).flatMap(part => {
    // A turn that starts before its press owns what lies after its first sample. A turn cut at a
    // sample says no time: only what lies between its own sample edges is its own.
    const opening = part.at === first;
    if (part.at < first || part.at > end || sampledStart && opening || sampledEnd && part.at === end) return [];
    const start = Math.max(part.first, opening ? low : Math.max(floor, retainedFloor));
    const limit = Math.min(part.first+part.pcm.length, recoveredCap, successorCap, opening ? high : said);
    return start < limit ? [{at:part.at, first:start, pcm:part.pcm.subarray(start-part.first,limit-part.first)}] : [];
  });
}

function nativeSourcePoint(source) {
  const pending = source.raw?.tail?.sourcePoint?.();
  if (pending) return pending;
  const last = source.blocks.at(-1);
  return last?.relayFirst === undefined ? null : {frame:last.firstFrame+last.length, sourceSample:last.relayFirst+last.length};
}

function nativeFrameBoundary(source, frame, exact = false) {
  if (!Number.isSafeInteger(frame)) return null;
  const block = source.blocks.find(block => block.relayFirst !== undefined
    && block.firstFrame <= frame && frame < block.firstFrame + block.length);
  if (block) return block.relayFirst + frame - block.firstFrame;
  let point = nativeSourcePoint(source);
  if (!point) {
    const anchor = source.raw?.tail?.frameAnchor?.();
    if (!Number.isSafeInteger(anchor)) return null;
    if (frame <= anchor) return 0;
    if (exact) return null;
    point = {frame:anchor, sourceSample:0};
  }
  const delivered = source.blocks.at(-1);
  if (exact && frame > point.frame && frame > (delivered ? delivered.firstFrame+delivered.length : -Infinity)) return null;
  const padding = source.padding.reduce((sum, block) => sum
    + Math.max(0, Math.min(frame, block.firstFrame+block.length)-Math.max(point.frame, block.firstFrame)), 0);
  return Math.max(0, point.sourceSample + Math.max(0, frame-point.frame) - padding);
}

function nativeRawBoundary(row, index, frame = row.assignedFrame ?? row.pressFrames?.frameLow, exact = false) {
  const {source} = row;
  if (index < source.count) return relayIndexAt(source, index);
  if (row.pressSample === null) return nativeFrameBoundary(source, frame, exact);
  const last = source.blocks.at(-1);
  const through = last?.relayFirst === undefined ? 0 : last.relayFirst + last.length;
  return through + Math.max(0, index-source.count);
}

function nativeErasureLimit(erasure, source) {
  const {releaseSample} = erasure;
  if (!Number.isSafeInteger(releaseSample) || Number.isFinite(erasure.rawEndLimit)) return erasure.rawEndLimit ?? Infinity;
  let limit = null;
  if (releaseSample < source.count) limit = relayIndexAt(source, releaseSample);
  else if (releaseSample === source.count) {
    const last = relayIndexAt(source, releaseSample - 1);
    limit = last === null ? null : last + 1;
  }
  // The ring reclaims the END's block after a short idle; the resolved bound must outlive it.
  if (limit !== null) erasure.rawEndLimit = limit;
  return limit;
}

function nativeErasureReadEnd(erasure, source, limit = nativeErasureLimit(erasure, source)) {
  if (limit === null) return null;
  let readEnd = 0;
  if (source && Number.isFinite(erasure.rawEndUs)) {
    const cache = source.raw?.erasureReadEnds;
    readEnd = cache?.get(erasure)?.readEnd;
    if (readEnd === undefined) {
      readEnd = nativeTailBoundary(source, erasure.rawEndUs);
      cache?.set(erasure, {readEnd});
    }
  }
  return Math.min(limit, Math.max(erasure.rawEnd ?? 0, readEnd));
}

function nativeErasureEnd(erasure, source) {
  const first = erasure.rawFirst && typeof erasure.rawFirst === "object" ? erasure.rawFirst.before : erasure.rawFirst;
  const cache = source.raw?.erasureReadEnds;
  const saved = cache?.get(erasure);
  if (saved?.count === source.count && saved.first === first) return saved.end;
  const readEnd = nativeErasureReadEnd(erasure, source);
  const end = readEnd > first ? readEnd : 0;
  const entry = cache?.get(erasure);
  if (entry) Object.assign(entry, {count:source.count, first, end});
  return end;
}

function nativePrecedesErasure(row, erasure) {
  return Number.isFinite(row.pressUs) && Number.isFinite(erasure.pressUs)
    ? row.pressUs <= erasure.pressUs
    : (row.pressSample ?? renderPressCut(row.source, row.pressFrames)) <= erasure.first;
}

function nativeErasurePending(source, erasure) {
  const first = erasure.rawFirst && typeof erasure.rawFirst === "object" ? erasure.rawFirst.before : erasure.rawFirst;
  const limit = nativeErasureLimit(erasure, source);
  if (limit === null) return true;
  if (source.ended || source.stopped) return false;
  return Number.isFinite(erasure.rawEndUs)
    && !(Number.isFinite(limit) && (limit <= first || nativeErasureReadEnd(erasure, source, limit) >= limit))
    && !(source.raw?.tail?.readNow?.() > erasure.rawEndUs);
}

// Where a copy places an undelivered sample index: after the last delivered block.
function nativeUndeliveredRaw(source, index) {
  const last = source.blocks.at(-1);
  return (last?.relayFirst === undefined ? 0 : last.relayFirst + last.length) + index - source.count;
}

function nativeExclusion(row) {
  const {source} = row;
  let floor = source.raw?.cancelledThrough ?? 0;
  let cap = Infinity, recoveredCap = Infinity, unknownCap = Infinity;
  if (!source.raw) return {floor, cap, recoveredCap, unknownCap};
  for (const erasure of new Set([...source.erasures, ...(row.priorCancels ?? [])])) {
    const end = nativeErasureEnd(erasure, source);
    if (row.priorCancels?.includes(erasure) || !nativePrecedesErasure(row, erasure)) {
      const rawEnd = nativeErasureLimit(erasure, source) === null
        ? nativeErasureReadEnd(erasure, source, nativeUndeliveredRaw(source, erasure.releaseSample)) : end;
      if (rawEnd > (typeof erasure.rawFirst === "object" ? erasure.rawFirst.before : erasure.rawFirst)) {
        floor = Math.max(floor, rawEnd);
      }
      continue;
    }
    if (!end && !nativeErasurePending(source, erasure)) continue;
    const first = erasure.rawFirst;
    const tagged = first && typeof first === "object";
    const boundary = tagged && end ? nativeFrameBoundary(source, first.frame, true) : null;
    const limit = tagged ? Math.max(first.before, boundary ?? 0) : first;
    if (!Number.isFinite(limit)) continue;
    cap = Math.min(cap, limit);
    const exactEnd = row.releaseSample === null ? null : nativeRawBoundary(row, row.releaseSample);
    recoveredCap = Math.min(recoveredCap, Math.max(erasure.rawReadFirst ?? limit, exactEnd ?? 0));
    if (tagged && end && boundary === null) unknownCap = Math.min(unknownCap, limit);
  }
  return {floor, cap, recoveredCap, unknownCap};
}

function renderRawCut(source, sample) {
  const block = source.blocks.find(block => block.relayFirst !== undefined && block.relayFirst + block.length > sample);
  return block ? block.first + Math.max(0, sample - block.relayFirst) : source.count;
}

// A stalled relay may have neither read nor rendered the packets captured before a second press.
// Only whole packets whose latest possible end precedes that press can advance its floor.
function nativePressFloor(row) {
  const {source, pressSample} = row;
  const pressUs = Number.isFinite(row.coldCutoffUs) ? row.coldCutoffUs : row.pressUs;
  if (!source.raw || pressSample !== null || !Number.isFinite(pressUs)) return 0;
  const bounds = rawClockBounds(source.raw);
  if (!bounds) return 0;
  const before = pressUs - bounds.upperUs - PROCESSOR_END_LATENCY_US;
  const packet = source.raw.spans.findLast(span => span.clockEpoch === source.raw.clockEpoch
    && Number.isFinite(span.clockEndUs)
    && span.timestampUs + (span.end - span.first) * SECOND_US / source.rate <= before);
  return packet?.readAtUs > pressUs ? packet.end : 0;
}

function nativeLaterPressCut(row) {
  const {source} = row;
  const start = row.pressSample ?? renderPressCut(source, row.pressFrames);
  const boundary = start === null ? null
    : nativeRawBoundary(row, start, row.assignedFrame ?? row.pressFrames?.frameLow, true);
  const readFirst = nativeReadEnd(source, row.rawPressOrdinal);
  return renderRawCut(source, Math.max(readFirst, boundary ?? 0, nativePressFloor(row)));
}

function nativeCopyRange(row, range) {
  const {source} = row;
  if (!source.raw) return range;
  const {floor, cap} = nativeExclusion(row);
  if (!floor && cap === Infinity) return range;
  const end = cap < Infinity ? Math.min(range.end, renderRawCut(source, cap)) : range.end;
  const first = floor ? Math.max(range.first, renderRawCut(source, floor)) : range.first;
  return {...range, first:Math.min(first, end), end};
}

function nativeTailForTurn(row, first, end, atUs, successor, provedEnd) {
  const {source} = row, raw = source.raw, tail = raw?.tail;
  const cutUs = row.releaseUs ?? row.interruptedUs ?? atUs;
  if (!tail || end !== source.count || !tail.preview || !Number.isFinite(cutUs) && row.pressSample === null) return null;
  const knownRelease = row.releaseSample !== null || released(row) && validMapping(source, row.endFrames);
  let cap = nativeReadEnd(source, knownRelease ? nativeReadOrdinal(source, Infinity)
    : row.rawReleaseOrdinal ?? nativeReadOrdinal(source, Number.isFinite(cutUs) ? cutUs : Infinity));
  let trailingUnknown = false;
  if (row.releaseSample !== null) {
    const ownEnd = nativeRawBoundary(row, row.releaseSample);
    if (ownEnd === null) return null;
    cap = Math.min(cap, ownEnd);
  } else if (knownRelease) {
    const target = frameTarget(source, row.endFrames, row.releaseUs, nativeReadEnd(source, row.rawReleaseOrdinal))?.frame
      ?? (Math.floor(row.endFrames.frameHigh / QUANTUM) + 1) * QUANTUM
        + Math.ceil(source.tailUs * source.rate / SECOND_US);
    const frame = Math.ceil(target / QUANTUM) * QUANTUM;
    const cut = frameCut(source, frame);
    const ownEnd = cut < source.count ? relayIndexAt(source, cut) : nativeFrameBoundary(source, frame);
    if (ownEnd === null) return null;
    const readEnd = nativeReadEnd(source, row.rawReleaseOrdinal);
    cap = Math.min(cap, Math.max(ownEnd, readEnd));
    if (!nativeSourcePoint(source)) {
      const limit = readEnd + Math.max(0, frame-row.endFrames.frameHigh);
      trailingUnknown ||= cap > limit;
      cap = Math.min(cap, limit);
    }
  }
  if (Number.isFinite(row.interruptedUs)) {
    const ordinal = !Number.isFinite(row.releaseUs) || row.interruptedUs < row.releaseUs ? row.rawReleaseOrdinal : null;
    cap = Math.min(cap, nativeReadEnd(source, ordinal ?? nativeReadOrdinal(source, row.interruptedUs)));
  }
  const delivered = source.blocks.at(-1);
  const through = delivered?.relayFirst === undefined ? 0 : delivered.relayFirst + delivered.length;
  const mappedOpening = end > first ? through : nativeRawBoundary(row, first);
  if (mappedOpening === null) return null;
  if (provedEnd) cap = Math.min(cap, through);
  if (successor) {
    const index = successor.pressSample ?? renderPressCut(source, successor.pressFrames);
    if (index !== null) {
      const frame = successor.assignedFrame ?? successor.pressFrames?.frameLow;
      const boundary = nativeRawBoundary(successor, index, frame, true);
      const limit = boundary ?? Math.min(nativeReadEnd(source, successor.rawPressOrdinal), nativeRawBoundary(successor, index, frame) ?? Infinity);
      trailingUnknown ||= boundary === null && cap >= limit;
      cap = Math.min(cap, limit);
    }
  }
  const exclusion = nativeExclusion(row);
  trailingUnknown ||= cap >= exclusion.unknownCap;
  cap = Math.min(cap, exclusion.cap);
  const retainedFloor = Math.max(raw.retainedThrough ?? 0, exclusion.floor);
  const opening = Math.max(mappedOpening, retainedFloor);
  const start = Math.max(opening, tail.idleFloor ?? 0);
  const leadingUnknown = row.pressSample === null && end <= first
    && nativeRawBoundary(row, first, row.assignedFrame ?? row.pressFrames?.frameLow, true) === null
    && mappedOpening > retainedFloor;
  if (cap <= start) {
    if (exclusion.floor > 0 && cap <= exclusion.floor) return null;
    if (trailingUnknown) return {first:cap, end:cap, pcm:new Int16Array(0), trailingUnknown};
    if (leadingUnknown && tail.produced <= through && cap > Math.max(through, retainedFloor)) {
      return {first:cap, end:cap, pcm:new Int16Array(0), leadingUnknown:true, trailingUnknown:true};
    }
    return null;
  }
  const pending = tail.preview();
  const chunks = [...tail.chunks, {first:tail.produced, pcm:pending}];
  const pcm = new Int16Array(cap - start);
  let cursor = start;
  for (const chunk of chunks) {
    if (chunk.first + chunk.pcm.length <= cursor) continue;
    if (chunk.first > cursor) break;
    const limit = Math.min(cap, chunk.first + chunk.pcm.length);
    pcm.set(chunk.pcm.subarray(cursor - chunk.first, limit - chunk.first), cursor - start);
    cursor = limit;
    if (cursor === cap) break;
  }
  trailingUnknown ||= !!pending.unsettled && cursor === tail.produced + pending.length && cursor < cap;
  let missingTailSamples = !trailingUnknown && (released(row) || Number.isFinite(row.interruptedUs)) && cursor >= tail.produced + pending.length ? cap-cursor : 0;
  if (leadingUnknown && missingTailSamples && cursor === start) {
    trailingUnknown = true;
    missingTailSamples = 0;
  }
  return cursor > start ? {first:start, end:cursor, pcm:pcm.slice(0, cursor-start), missingSamples:start-opening,
    missingTailSamples, leadingUnknown, trailingUnknown}
    : trailingUnknown || missingTailSamples ? {first:start, end:start, pcm:new Int16Array(0), missingSamples:start-opening, missingTailSamples, leadingUnknown, trailingUnknown} : null;
}

function rawClockBounds(raw) {
  if (raw.clockRejected) return null;
  if ((raw.clockRequired || raw.clockHandoff) && !raw.clockBounds) return null;
  if (raw.clockHandoff) {
    const {fromUs, untilUs} = raw.clockHandoff;
    const start = raw.timeOriginUs + untilUs;
    if (start > fromUs + raw.clockBounds.lowerUs + PROCESSOR_END_LATENCY_US
      || start < fromUs + raw.clockBounds.upperUs - PROCESSOR_END_LATENCY_US) return null;
  }
  return raw.timestampRealm === "ticks" ? raw.clockBounds : {lowerUs:raw.timeOriginUs, upperUs:raw.timeOriginUs};
}

function rawReleaseSample(source, release) {
  const span = source.raw.spans.find(({clockEndUs, clockEpoch}) => clockEpoch === source.raw.clockEpoch
    && clockEndUs !== null && clockEndUs >= release);
  if (!span) return null;
  return Math.max(span.first + 1, span.end - Math.floor((span.clockEndUs - release) * source.rate / SECOND_US));
}

function relayIndexAt(source, index) {
  const block = source.blocks.find(b => b.relayFirst !== undefined && b.first <= index && index < b.first + b.length);
  return block ? block.relayFirst + index - block.first : null;
}

function nativeColdOpening(row) {
  const {source, coldStart} = row;
  const grantedUs = source?.microphoneGrantedUs;
  if (!coldStart || row.mode !== "manual" || !source?.nativeFrames || !source.raw || source.ended || source.stopped
    || coldStart.source !== source.id || coldStart.sourceEpoch !== source.sourceEpoch
    || coldStart.frameEpoch !== source.frameEpoch || !Number.isFinite(coldStart.pressUs)
    || !Number.isFinite(grantedUs) || grantedUs < coldStart.pressUs
    || grantedUs > row.pressUs || source.attachedUs < coldStart.pressUs) return null;
  const bounds = rawClockBounds(source.raw);
  if (!bounds) return null;
  const cutoffUs = Math.max(coldStart.pressUs, grantedUs);
  let floor = Math.max(source.frontier, source.frames[0]?.first ?? source.count);
  for (const erasure of row.priorCancels ?? []) {
    const high = validMapping(source, erasure.mapping) ? erasure.mapping.frameHigh : erasure.privacyHigh;
    if (!Number.isSafeInteger(high)) return null;
    floor = Math.max(floor, frameCut(source, high));
  }
  floor = Math.max(floor, frameCut(source, row.cancelFloorFrame ?? 0));
  let coldRawFirst = null;
  for (const span of source.raw.spans) {
    const spanBounds = span.clockEpoch === source.raw.clockEpoch ? bounds : source.raw.clockBounds;
    if (!spanBounds || !Number.isFinite(span.clockEndUs)) continue;
    // The earliest possible raw time must be after this contact's grant.
    const rawFirst = Math.max(span.first, span.end - Math.floor(
      (span.clockEndUs + spanBounds.lowerUs - cutoffUs) * source.rate / SECOND_US));
    if (rawFirst < span.end) {
      coldRawFirst = rawFirst;
      break;
    }
  }
  for (const block of source.blocks) {
    if (!block.present || !Number.isSafeInteger(block.relayFirst)) continue;
    for (const span of source.raw.spans) {
      const spanBounds = span.clockEpoch === source.raw.clockEpoch ? bounds : source.raw.clockBounds;
      if (!spanBounds || !Number.isFinite(span.clockEndUs)) continue;
      // The earliest possible raw time must be after this contact's grant.
      const rawFirst = Math.max(span.first, span.end - Math.floor(
        (span.clockEndUs + spanBounds.lowerUs - cutoffUs) * source.rate / SECOND_US));
      const first = Math.max(floor, block.first, block.first + rawFirst - block.relayFirst);
      const raw = block.relayFirst + first - block.first;
      if (first >= block.first + block.length || raw >= span.end) continue;
      const frame = block.firstFrame + first - block.first;
      const gapFloor = first === block.first ? Math.max(0, block.relayFirst - (block.sourceGap ?? 0)) : raw;
      return {epoch:source.frameEpoch, sourceEpoch:source.sourceEpoch, markId:`cold:${row.id}`,
        rate:source.rate, frameLow:frame, frameHigh:frame, lowerKnown:true,
        mappingPending:false, mappingValid:true, openingObserved:true,
        coldCutoffUs:cutoffUs, coldRawFirst:Math.max(gapFloor, coldRawFirst ?? raw)};
    }
  }
  return null;
}

function rawCounterCovers(source, end) {
  if (!source.raw) return true;
  if (source.raw.finalCounterPending) return false;
  if (end === 0) return true;
  const last = relayIndexAt(source, end - 1);
  return last !== null && last < source.raw.counterThrough
    && (source.raw.pendingLossFirst == null || last < source.raw.pendingLossFirst);
}

function rawLossIn(row, first, end) {
  const {source} = row;
  if (!source.raw || first >= end) return false;
  const low = relayIndexAt(source, first), high = (relayIndexAt(source, end - 1) ?? -1) + 1;
  const release = row.releaseUs ?? row.interruptedUs;
  const bounds = rawClockBounds(source.raw);
  return source.raw.pendingLossFirst != null && source.raw.pendingLossFirst < high || source.raw.losses.some(loss => {
    if (loss.first < loss.end) return loss.first < high && low < loss.end;
    if (low < loss.first && loss.first < high) return true;
    const pressUs = Number.isFinite(row.coldCutoffUs) ? row.coldCutoffUs : row.pressUs;
    return release !== null && bounds && Number.isFinite(loss.fromUs)
      && loss.fromUs + bounds.lowerUs < release && pressUs < loss.untilUs + bounds.upperUs
      && high >= loss.first && low <= loss.first;
  }) || release !== null && source.raw.spans.some(span => {
    const spanBounds = span.clockEpoch === source.raw.clockEpoch ? bounds : source.raw.clockBounds;
    return spanBounds && span.labelGapUs > PROCESSOR_END_LATENCY_US
      && low < span.first && span.first < high
      && span.timestampUs + spanBounds.lowerUs <= release + source.tailUs
      && span.timestampUs + spanBounds.upperUs >= release - source.tailUs;
  });
}

function rawTailLossIn(raw, first, end) {
  return raw.pendingLossFirst != null && raw.pendingLossFirst < end || raw.losses.some(loss =>
    loss.first < loss.end ? loss.first < end && first < loss.end : first <= loss.first && loss.first < end)
    || [...(raw.tail?.packets.values() ?? [])].some(packet => packet.counterRise > 0 && first <= packet.first && packet.first < end);
}

function nativeDraftReason(row, endReason, producerLoss) {
  const explicit = row.faultReason;
  if (explicit && explicit !== "source_ended") return explicit;
  return producerLoss ? "producer_drop" : endReason ?? explicit ?? "source_ended";
}

function leadingLossIn(row, loss, first) {
  if (!loss.leading || first !== loss.at) return false;
  const {source} = row, {raw} = source;
  if (row.pressSample !== null || !validMapping(source, row.pressFrames)
    || row.pressFrames.frameLow < loss.frameHigh) return true;
  const relayFirst = source.blocks.find(block => block.first === first)?.relayFirst;
  const span = raw?.spans.find(span => span.first <= relayFirst && relayFirst < span.end);
  const bounds = span && (span.clockEpoch === raw.clockEpoch ? rawClockBounds(raw) : raw.clockBounds);
  const openingUs = Number.isFinite(row.coldCutoffUs) ? row.coldCutoffUs : row.pressUs;
  return !bounds || openingUs < span.timestampUs + bounds.upperUs + (relayFirst - span.first) * SECOND_US / source.rate;
}

function missingPcmRanges(row, first, end, recovered = []) {
  const {source} = row;
  const missing = [];
  const {floor, recoveredCap} = nativeExclusion(row);
  const offset = (at, inclusive = true) => at-first + recovered
    .filter(part => inclusive ? part.at <= at : part.at < at).reduce((sum, part) => sum+part.pcm.length, 0);
  for (const loss of source.renderLoss) {
    const partsAtLoss = loss.recovered ? recovered.filter(part => part.at === loss.at) : [];
    const restored = partsAtLoss.reduce((sum, part) => sum+part.pcm.length, 0);
    let eligible = loss.undeliveredSamples ?? 0;
    const lossFloor = loss.leading && first === loss.at && Number.isSafeInteger(row.coldRawFirst)
      ? Math.max(floor, row.coldRawFirst) : floor;
    const block = eligible ? source.blocks.find(block => block.first === loss.at && block.sourceGap === eligible) : null;
    const gapLow = block?.relayFirst !== undefined ? Math.max(lossFloor, block.relayFirst - eligible) : null;
    if (block?.relayFirst !== undefined && (lossFloor || recoveredCap < Infinity)) {
      eligible = Math.max(0, Math.min(recoveredCap, block.relayFirst) - gapLow);
    }
    const undelivered = eligible-restored;
    if (loss.undeliveredSamples && undelivered <= 0) continue;
    if (undelivered > 0 && (first < loss.at || leadingLossIn(row, loss, first)) && loss.at < end) {
      const beforePart = restored > 0 && gapLow !== null && partsAtLoss[0].first > gapLow;
      const at = offset(loss.at, !beforePart);
      missing.push({first:at, end:at, undeliveredSamples:undelivered});
      continue;
    }
    const start = offset(Math.max(first, loss.first));
    const limit = offset(Math.min(end, loss.end), false);
    if (start >= limit) continue;
    const previous = missing.at(-1);
    if (previous?.end === start && !previous.undeliveredSamples) previous.end = limit;
    else missing.push({first:start, end:limit});
  }
  return missing;
}

// What the audio thread lost and the page still has is known. Digital silence there takes nothing
// from the proof that the whole hold was silent.
function soundingLosses(source) {
  const parts = source.frames.flatMap(frame => frame.recovered ?? []);
  return source.renderLoss.filter(loss => !loss.recovered
    || !parts.some(part => part.at === loss.at && part.pcm.length === loss.undeliveredSamples && part.pcm.every(sample => sample === 0)));
}

// The audio thread can be behind when capture ends. The page's own copy then shows whether what it
// had not played yet, up to the end of the hold, was digital silence.
function silentUntilCut(row) {
  const {source} = row, {raw} = source, atUs = row.releaseUs ?? row.interruptedUs;
  const bounds = raw?.tail && Number.isFinite(atUs) ? rawClockBounds(raw) : null;
  const endUs = bounds && atUs - bounds.lowerUs, last = raw?.spans.at(-1);
  // Capture can end before its last few milliseconds are read.
  const cut = bounds && (rawReleaseSample(source, endUs)
    ?? (last && last.clockEpoch === raw.clockEpoch && Number.isFinite(last.clockEndUs) && last.clockEndUs + PROCESSOR_END_LATENCY_US >= endUs ? last.end : null));
  const played = source.blocks.at(-1);
  if (!cut || played?.relayFirst === undefined || raw.tailFenced || raw.finalCounterPending || cut > raw.counterThrough) return false;
  let cursor = played.relayFirst + played.length;
  if (rawTailLossIn(raw, cursor, cut)) return false;
  for (const {first, pcm} of raw.tail.chunks) {
    if (cursor >= cut || first > cursor) break;
    if (first + pcm.length <= cursor) continue;
    if (pcm.subarray(cursor - first, cut - first).some(sample => sample !== 0)) return false;
    cursor = first + pcm.length;
  }
  return cursor >= cut;
}

// A cold native hold's opening relay drop that is completely recovered from the raw tail
// (covering every eligible post-grant sample before block 0) is exact raw microphone audio
// and can join the clean publication prefix without degrading the hold into a draft.
function recoveredColdPrefix(row, first, end, atUs) {
  if (!Number.isSafeInteger(row.coldRawFirst) || first !== 0) return null;
  const {source} = row;
  const loss = source.renderLoss.find(entry => entry.leading && entry.at === 0 && entry.recovered && entry.undeliveredSamples > 0);
  if (!loss) return null;
  const block = source.blocks.find(entry => entry.first === 0 && entry.sourceGap === loss.undeliveredSamples);
  if (block?.relayFirst === undefined) return null;
  const {floor, recoveredCap} = nativeExclusion(row);
  const gapLow = Math.max(floor, row.coldRawFirst, block.relayFirst - loss.undeliveredSamples);
  const eligible = Math.max(0, Math.min(recoveredCap, block.relayFirst) - gapLow);
  const parts = recoveredParts(row, first, end, atUs).filter(part => part.at === 0);
  const restored = parts.reduce((sum, part) => sum + part.pcm.length, 0);
  if (restored !== eligible) return null;
  if (parts.length <= 1) return {loss, pcm: parts[0]?.pcm ?? new Int16Array(0)};
  const pcm = new Int16Array(restored);
  let offset = 0;
  for (const part of parts) { pcm.set(part.pcm, offset); offset += part.pcm.length; }
  return {loss, pcm};
}

function renderLossIn(row, first, end, losses = row.source.renderLoss) {
  return losses.some(loss => loss.unlocated
    || leadingLossIn(row, loss, first) && loss.at < end
    || loss.first < end && first < loss.end || first < loss.at && loss.at < end);
}

function frameLossIn(source, low, high, enableOpening, losses = source.renderLoss) {
  return losses.some(loss => loss.unlocated || loss.frameLow < high && low < loss.frameHigh
    && !(enableOpening && loss.absentChannel && enableOpening.low <= loss.frameLow
      && loss.frameHigh <= enableOpening.high));
}

function renderEnableOpening(row) {
  const {source, pressFrames: mapping} = row;
  if (!row.renderEnabledAtPress || source.nativeFrames || source.attachedUs === null
    || source.attachedUs >= row.pressUs || !validMapping(source, mapping)) return null;
  const low = mapping.frameLow;
  let high = low;
  for (const block of source.blocks) {
    if (block.firstFrame + block.length <= low) continue;
    if (block.firstFrame !== high) return null;
    if (block.present) {
      if (high === low) return null;
      // The ownership lower bound can precede the enable by many quanta.
      const renderMinFrames = Math.max(0, high - mapping.frameHigh);
      const receiptMs = row.renderEnableReceipts?.get(high);
      const maxFrames = receiptMs === undefined ? high - low
        : Math.min(high - low, Math.floor(receiptMs * source.rate / 1000));
      // Bursts can advance render frames faster than elapsed page time.
      const minFrames = renderMinFrames <= maxFrames ? renderMinFrames : 0;
      const windowFrames = STARTUP_WINDOW_SAMPLES * source.rate / CAPTURE_RATE;
      return {low, high, first: block.first, minFrames, maxFrames,
        proved: receiptMs !== undefined, late: minFrames > windowFrames};
    }
    high += block.length;
  }
  return null;
}

function renderEnableReport(opening, rate) {
  if (!opening) return {};
  return {enableLatencyFrames: opening.minFrames, enableLatencyUs: opening.minFrames * SECOND_US / rate,
    enableLatencyMaxFrames: opening.maxFrames, enableLatencyMaxUs: opening.maxFrames * SECOND_US / rate};
}

function renderLossAtEnd(source, dropped) {
  return {at: source.count, first: source.count, end: source.count,
    frameLow: source.blocks.at(-1)?.firstFrame + source.blocks.at(-1)?.length,
    frameHigh: Infinity, unlocated: true, dropped};
}

function releaseInPage(row, offsetUs) {
  return row.nativeReleaseUs === null ? row.releaseUs : row.nativeReleaseUs + offsetUs;
}

// Whether any sample in [first, end) is not exactly zero. A source that has not
// delivered sound yet (a disabled track, a device still starting) gives exact zeros;
// a quiet room never does (spec decisions, 2026-11-26, push-to-talk enable).
// What is judged is what is sent: the range's 16 kHz 16-bit samples, which zeros resample to.
function lossy(continuity) {
  return continuity?.continuity === "unconfirmed" || continuity?.gaps > 0;
}

function greaterGapReport(a, b) {
  const {gaps, labelGapUs} = a && (a.gaps > b.gaps
    || a.gaps === b.gaps && (a.labelGapUs ?? 0) > (b.labelGapUs ?? 0)) ? a : b;
  return {gaps, ...(labelGapUs === undefined ? {} : {labelGapUs})};
}

function hasSound(source, first, end) {
  if (!(end > first)) return false;
  const pcm = readRange(source, first, end);
  return pcm.some(sample => sample !== 0) && normalizePcm(pcm, source.rate).some(sample => sample !== 0);
}

// Sink fills appear as packet-sized zeros even when the render indices are continuous.
function countRenderDropouts(pcm, rate) {
  const minLength = Math.ceil(rate * 0.008);
  const maxLength = Math.floor(rate * 0.012);
  const shoulder = Math.round(rate * 0.003);
  const minEnergy = 64 ** 2 * shoulder;
  const sounded = first => {
    let energy = 0;
    for (let i = first; i < first + shoulder; i++) energy += pcm[i] ** 2;
    return energy >= minEnergy;
  };
  let count = 0;
  let end = 0;
  while (count < 10_000) {
    const first = pcm.indexOf(0, end);
    if (first < 0) break;
    end = first + 1;
    while (end < pcm.length && pcm[end] === 0) end++;
    const length = end - first;
    if (length >= minLength && length <= maxLength
      && first >= shoulder && end + shoulder <= pcm.length
      && sounded(first - shoulder) && sounded(end)) count++;
  }
  return count;
}

function ownership({render, first, end, endFrame, frontier, outcome, priorPending, successorFirst, successorFrame, bothUnmapped,
  nativeCut, nativeWait, nativeSilent, handOff}) {
  if (nativeWait) return {wait:true};
  if (nativeSilent) return {silentPair:nativeSilent};
  if (priorPending) return {wait:true};
  if (bothUnmapped) return {card:true};
  if (render) first = Math.max(first, frontier);
  if (render && outcome === "unsent" && successorFirst !== null) end = Math.min(end, successorFirst);
  if (!render && nativeCut !== null) end = Math.min(end, nativeCut);
  return {first, end, handOff, successorOpening:render && outcome === "sent"
    ? Math.max(endFrame,successorFrame ?? endFrame) : null};
}

// The first sample that is sound in what would be sent, as an index of the source: a raw sample
// that rounds to zero at 16 kHz is not (R46 4).
function firstHeard(source, first, end) {
  if (!(end > first)) return -1;
  const at = normalizePcm(readRange(source, first, end), source.rate).findIndex(sample => sample !== 0);
  return at < 0 ? -1 : first + Math.floor(at * source.rate / CAPTURE_RATE);
}

function readRange(source, first, end) {
  const pcm = new Int16Array(end - first);
  for (const frame of source.frames) {
    const start = Math.max(first, frame.first);
    const limit = Math.min(end, frame.first + frame.pcm.length);
    if (start < limit) {
      pcm.set(frame.pcm.subarray(start - frame.first, limit - frame.first), start - first);
    }
    if (limit === end) break;
  }
  return pcm;
}

// Strict contiguous range read: returns null if any sample in [first, end) is
// uncovered by a delivered frame, preventing silent zero-fill across gaps.
function readRangeStrict(source, first, end) {
  if (!(end > first)) return null;
  const pcm = new Int16Array(end - first);
  let coveredThrough = first;
  for (const frame of source.frames) {
    const frameEnd = frame.first + frame.pcm.length;
    if (frameEnd <= first) continue;
    if (frame.first > coveredThrough) return null;
    const start = Math.max(coveredThrough, frame.first);
    const limit = Math.min(end, frameEnd);
    if (start < limit) {
      pcm.set(frame.pcm.subarray(start - frame.first, limit - frame.first), start - first);
      coveredThrough = limit;
    }
    if (coveredThrough === end) return pcm;
  }
  return null;
}

export class TurnLedger {
  #sources = new Map();
  #rows = new Map();
  #quarantines = new Map();
  #source = null;
  #clock = null;
  #barrierUs = -Infinity;
  #revision = 0;
  #bytes = 0;
  #frozen = false;
  #erasureSequence = 0;

  accept(event) {
    for (const source of this.#sources.values()) {
      if (source.raw && source.erasures.length) source.raw.erasureReadEnds = new Map();
    }
    try {
      return this.#accept(event);
    } finally {
      for (const source of this.#sources.values()) {
        if (source.raw?.erasureReadEnds) delete source.raw.erasureReadEnds;
      }
    }
  }

  #accept(event) {
    const effects = [];
    const row = this.#rows.get(event.id);
    if (event.revision !== undefined && !["published", "retain-publication"].includes(event.type)) {
      if (event.revision <= this.#revision) return effects;
      this.#revision = event.revision;
    }
    switch (event.type) {
      case "attach": this.#attach(event, effects); break;
      case "read": this.#read(event, effects); break;
      case "frame-mapping": {
        const mapping = event.frameMapping;
        if (!mapping || mapping.markId !== event.markId) break;
        for (const pending of this.#rows.values()) {
          const source = pending.source;
          if (source && !source.render) continue;
          for (const field of ["pressFrames", "endFrames", "interruptFrames"]) {
            const original = pending[field];
            if (original?.mappingPending && original.markId === event.markId
              && original.epoch === mapping.epoch
              && (original.sourceEpoch ?? null) === (mapping.sourceEpoch ?? null)) pending[field] = mapping;
          }
        }
        for (const source of this.#sources.values()) {
          if (!source.render || source.frameEpoch !== mapping.epoch
            || source.sourceEpoch !== undefined && source.sourceEpoch !== mapping.sourceEpoch) continue;
          for (const erasure of source.erasures) {
            if (!erasure.expired && erasure.mapping?.mappingPending && erasure.mapping.markId === event.markId) erasure.mapping = mapping;
          }
          for (const field of ["cutoffFrames", "microphoneDeliveredFrames"]) {
            if (source[field]?.mappingPending && source[field].markId === event.markId) source[field] = mapping;
          }
        }
        break;
      }
      case "render-enable-receipt": {
        const source = row?.source;
        if (row?.renderEnabledAtPress && source?.id === event.source
          && source.frameEpoch === event.frameEpoch && source.sourceEpoch === event.sourceEpoch
          && Number.isSafeInteger(event.first) && event.first >= 0
          && Number.isFinite(event.elapsedMs) && event.elapsedMs >= 0
          && event.elapsedMs <= STARTUP_WINDOW_SAMPLES * 1000 / CAPTURE_RATE) {
          (row.renderEnableReceipts ??= new Map()).set(event.first, event.elapsedMs);
        }
        break;
      }
      case "discard-counter": this.#observeDiscards(event, row); break;
      case "native-raw-span": {
        const raw = this.#sources.get(event.source)?.raw;
        if (!raw) break;
        const {first, end, timestampUs, clockEndUs, rate, labelGapUs, losses,
          timestampRealm, realmTransitions, observedUs, readAtUs, ordinal, clockEpoch, clockHandoff} = event;
        raw.spans.push({first, end, timestampUs, clockEndUs, labelGapUs, readAtUs, ordinal, clockEpoch});
        raw.clockEpoch = clockEpoch;
        raw.clockRequired ||= timestampRealm === "ticks" || !!clockHandoff;
        raw.clockHandoff = clockHandoff;
        raw.rate = rate;
        raw.firstTimestampUs ??= timestampUs;
        raw.firstObservedUs ??= observedUs;
        raw.lastTimestampUs = timestampUs;
        raw.timestampRealm = timestampRealm;
        raw.realmTransitions = realmTransitions;
        raw.losses.push(...losses);
        break;
      }
      case "native-relay-clock": {
        const source = this.#sources.get(event.source);
        const raw = source?.raw;
        if (!raw?.clockRequired || raw.clockRejected || !Number.isFinite(event.lowerUs)
          || !Number.isFinite(event.upperUs)) break;
        // The independent clock must place this packet between source attachment and first read.
        const lowerUs = Math.max(event.lowerUs, source.attachedUs - PROCESSOR_END_LATENCY_US - raw.firstTimestampUs);
        const upperUs = Math.min(event.upperUs, raw.firstObservedUs + PROCESSOR_END_LATENCY_US - raw.firstTimestampUs);
        if (lowerUs <= upperUs) raw.clockBounds = {lowerUs, upperUs};
        break;
      }
      case "native-relay-clock-failed": {
        const raw = this.#sources.get(event.source)?.raw;
        if (raw) raw.clockRejected = true;
        break;
      }
      case "native-raw-eof": {
        const raw = this.#sources.get(event.source)?.raw;
        if (raw) raw.finalCounterPending = true;
        break;
      }
      case "native-raw-counter": {
        const raw = this.#sources.get(event.source)?.raw;
        if (!raw) break;
        raw.discardedFrames = Math.max(raw.discardedFrames ?? 0, event.discardedFrames);
        raw.counterThrough = Math.max(raw.counterThrough, event.through);
        raw.pendingLossFirst = event.pendingLossFirst;
        raw.losses.push(...event.losses);
        if (event.final) {
          raw.finalCounterPending = false;
          if (event.tailDiscarded > 0) raw.tailFenced = true;
        }
        break;
      }
      case "relay-track-ended": break;
      case "relay-read-fenced": {
        const raw = this.#sources.get(event.source)?.raw;
        if (raw) raw.tailFenced = true;
        break;
      }
      case "evidence": this.#evidence(event, effects); break;
      case "clock-refused": this.#clock = false; break;
      case "arm":
      case "late-input": this.#arm(event, effects); break;
      case "promote":
        if (row) {
          row.promoted = true;
          if (event.latched === true) row.latched = true;
        }
        break;
      case "policy":
        if (row && row.granted === null) {
          row.granted = event.granted === true;
          if (!row.granted) this.#cancel(row, event.atUs ?? row.pressUs, effects, "sender_not_ready");
          else effects.push({type: "admitted", ...this.#identity(row)});
        }
        break;
      case "bind-session":
        for (const pending of this.#rows.values()) {
          if (pending.owner === event.owner && pending.session === null) {
            pending.session = event.session;
          }
        }
        break;
      case "release":
        if (row && !released(row)) {
          this.#release(row, event);
          if (released(row) && !row.source && (row.terminalEmptySource || event.sourceless && row.promoted)) {
            this.#draft(row, event.atUs, effects);
          }
        }
        break;
      case "cancel":
        if (row) this.#cancel(row, event.atUs, effects, event.reason, event.frameMapping);
        else this.#cancelQuarantine(event.id, effects);
        break;
      case "draft":
        if (!row || (row.promoted && released(row))) break;
        if (!row.promoted) {
          this.#cancel(row, event.atUs, effects, event.reason, event.frameMapping);
          break;
        }
        if (row.source?.render && row.pressSample !== null && event.frameMapping) {
          rememberInterruptedEnd(row, event.atUs, event.frameMapping);
          row.draftAtCut = {reason:event.reason ?? null};
          row.pageDraft = true;
          break;
        }
        // Cut where a release would be, once what was said up to it has arrived, but kept.
        if (row.pressSample === null) this.#release(row, event);
        if (released(row)) row.draftAtCut = {reason: event.reason ?? null};
        else this.#draft(row, event.atUs, effects, {reason: event.reason ?? null, composer: true});
        break;
      case "release-card": this.#releaseCard(event.id); break;
      case "input-barrier": this.#barrierUs = Math.max(this.#barrierUs, event.atUs); break;
      case "published":
      case "retain-publication":
        this.#commitCut(row, event.revision, effects, event.type === "retain-publication");
        break;
      case "checkpoint":
        if (row) this.#checkpoint(row, event.atUs, effects);
        break;
      case "checkpoint-ack":
        if (row?.writing && row.writing.checkpointRevision === event.checkpointRevision) {
          if (event.committed) row.checkpoint = row.writing;
          row.writing = null;
        }
        break;
      case "interrupt":
        this.#frozen = true;
        for (const pending of this.#rows.values()) {
          if (pending.source) {
            if (!released(pending)) rememberInterruptedEnd(pending, event.atUs, event.frameMapping);
          } else if (pending.promoted) this.#draft(pending, event.atUs, effects);
          else this.#cancel(pending, event.atUs, effects);
        }
        break;
      case "flush": {
        const source = this.#sources.get(event.source);
        // A suspend flush ends the wait for samples, even when the release is unproved.
        if (source?.render && event.reason === "suspend" && !source.ended) {
          source.stopped = true;
          // The seal carries the quanta dropped with no batch to count them, as an end does (R46 Q2).
          if (Number.isSafeInteger(event.dropped) && event.dropped > 0) source.renderLoss.push(renderLossAtEnd(source, event.dropped));
        }
        break;
      }
      case "source-cutoff": {
        const source = this.#sources.get(event.source);
        if (source?.render) {
          source.cutoffFrames = event.frameMapping ?? {mappingValid:false};
          for (const pending of this.#rows.values()) if (pending.source === source && (!source.nativeFrames || !pending.faultReason)) pending.faultReason = "source_ended";
        }
        break;
      }
      case "frame-padding": {
        const source = this.#sources.get(event.source);
        if (!source?.nativeFrames || event.frameEpoch !== source.frameEpoch
          || source.sourceEpoch !== undefined && event.sourceEpoch !== source.sourceEpoch) break;
        const previous = source.blocks.at(-1);
        let after = Math.max(previous ? previous.firstFrame + previous.length : 0,
          source.padding.length ? source.padding.at(-1).firstFrame + source.padding.at(-1).length : 0);
        for (const block of event.blocks) {
          if (!Number.isSafeInteger(block.firstFrame) || block.firstFrame < after
            || !Number.isSafeInteger(block.length) || block.length <= 0) {
            source.ended = true;
            effects.push({type: "fault", source: source.id, reason: "invalid_frame"});
            break;
          }
          observeProducerBlock(source, block);
          source.padding.push({firstFrame:block.firstFrame,length:block.length,present:block.present,
            rawFirstFrame:Number.isSafeInteger(block.rawFirstFrame) ? block.rawFirstFrame : null,
            ...(block.producerBlock ? {producerBlock:block.producerBlock} : {})});
          after = block.firstFrame + block.length;
        }
        break;
      }
      case "frame-gap": {
        const source = this.#sources.get(event.source);
        if (source?.render && event.frameEpoch === source.frameEpoch
          && Number.isSafeInteger(event.firstFrame) && event.firstFrame >= 0
          && Number.isSafeInteger(event.length) && event.length > 0) {
          const block = {firstFrame:event.firstFrame,length:event.length,
            rawFirstFrame:Number.isSafeInteger(event.rawFirstFrame) ? event.rawFirstFrame : null,
            present:typeof event.present === "boolean" ? event.present : null,
            ...(source.nativeFrames && event.producerBlock ? {producerBlock:event.producerBlock} : {})};
          observeProducerBlock(source, block);
          source.missingBlocks.push(block);
          source.renderLoss.push({at: source.count, first: source.count, end: source.count,
            frameLow: event.firstFrame, frameHigh: event.firstFrame + event.length});
        }
        break;
      }
      case "eof":
      case "fault": {
        const source = this.#sources.get(event.source);
        if (source?.render && event.frameEpoch !== undefined && event.frameEpoch !== source.frameEpoch) break;
        if (source) source.ended = true;
        if (event.type === "fault" && source?.render) {
          for (const pending of this.#rows.values()) {
            if (pending.source === source) {
              rememberInterruptedEnd(pending, event.atUs ?? (source.raw
                ? source.raw.tail?.reads.at(-1)?.atUs ?? source.raw.spans.at(-1)?.readAtUs
                : source.readEndUs), event.frameMapping);
              if (!source.nativeFrames || !pending.faultReason || pending.faultReason === "source_ended") pending.faultReason = event.reason ?? "readable_error";
            }
          }
        }
        // Quanta the worklet dropped with no batch left to count them on (R46 2).
        if (source?.render && Number.isSafeInteger(event.dropped) && event.dropped > 0) {
          const last = source.blocks.at(-1);
          const low = last ? last.firstFrame + last.length : null;
          const high = event.processedThrough;
          source.renderLoss.push(Number.isSafeInteger(low) && Number.isSafeInteger(high)
            && high - low >= event.dropped * QUANTUM
            ? {at: source.count, first: source.count, end: source.count, frameLow: low, frameHigh: high}
            : renderLossAtEnd(source, event.dropped));
        }
        break;
      }
      case "erasure-deadline": {
        const source = this.#sources.get(event.source);
        const erasure = source?.erasures.find(e => e.key === event.key || event.key === undefined && e.mapping?.markId === event.markId);
        if (erasure && !erasure.expired) {
          erasure.expired = true;
          erasure.deadlineEnd = source.count;
          effects.push({type:"diagnostic", name:"capture.cancel_erasure_timeout", source:source.id,
            markId:erasure.mapping?.markId ?? null});
        }
        break;
      }
      case "idle-deadline":
        if (row && event.source !== null && this.idleDrainSource(event.id) === event.source) {
          // Reads that stop short of the allowance end it at what was delivered.
          if (!row.source.render && this.#readThrough(row, false)) row.tailClosed = true;
          else this.#draft(row, event.atUs, effects, {reason: "idle-timeout"});
        }
        break;
      case "proposal-deadline":
        if (row?.proposal?.revision === event.proposalRevision) {
          this.#draft(row, event.atUs, effects, {proved: row.proposal, reason: "deadline"});
        }
        break;
      case "deadline":
        if (row) {
          const rowsForSource = [...this.#rows.values()].filter(other => other.source === row.source);
          const pos = rowsForSource.indexOf(row);
          const prior = pos > 0 ? rowsForSource[pos - 1] : null;
          if (prior && !released(row)) {
            this.#release(row, event);
            row.draftAtCut = {reason: "deadline"};
            row.draftDeadlineUs = event.atUs;
            break;
          }
          // At the deadline a held successor no longer contests the released turn's cut.
          if (released(row) && !row.resolveAlone && !row.proposal
            && rowsForSource.slice(pos + 1).some(other => !released(other))) {
            row.resolveAlone = true;
            this.#advance(effects);
            if (!this.#rows.has(row.id) || row.proposal?.revision === this.#revision) break;
          }
          const proved = row.proposal?.revision === this.#revision ? row.proposal : null;
          this.#draft(row, event.atUs, effects, {proved, reason: "deadline"});
        }
        break;
      default: throw new TypeError(`Unknown turn ledger event: ${event.type}`);
    }
    let pending;
    do {
      pending = this.#rows.size;
      this.#advance(effects);
    } while (this.#rows.size < pending);
    // A successor whose start just became known scans what was already read.
    for (const source of this.#sources.values()) this.#noteSound(source, source.count, new Int16Array(0), effects);
    this.#reclaim(effects);
    this.#signalLive(effects);
    return effects;
  }

  pendingErasures() {
    return [...this.#sources.values()].flatMap(source => source.erasures
      .filter(e => e.waiting && !e.expired).map(e => ({key:e.key, source:source.id})));
  }

  recordNativeRelayFault(id, reason) {
    const source = this.#sources.get(id);
    if (!source?.raw) return;
    for (const pending of this.#rows.values()) if (pending.source === source) {
      if (!pending.faultReason || pending.faultReason === "source_ended") pending.faultReason = reason;
      pending.proposal = null;
    }
  }

  setNativeRelayTail(id, tail) {
    const raw = this.#sources.get(id)?.raw;
    if (raw) raw.tail = tail;
  }

  nativeRelayTailState(id) {
    const source = this.#sources.get(id);
    const needed = [...this.#rows.values()].some(row => row.source === source);
    return {needed,
      retainedThrough:Math.max(source?.raw?.retainedThrough ?? 0, ...(needed ? [] : source?.erasures ?? []).map(erasure => nativeErasureEnd(erasure, source))),
      idleSamples:source && source === this.#source && !this.#frozen && !source.ended && !source.stopped && !source.releaseRequested
        ? Math.ceil(CAPTURE_RATE * RENDER_RING_US / SECOND_US) : 0};
  }

  sourceForTurn(id) { return this.#rows.get(id)?.source?.id ?? null; }

  sourceReadEnd(id) { return this.#sources.get(id)?.readEndUs ?? null; }

  sourceSampleCount(id) { return this.#sources.get(id)?.count ?? 0; }

  provisionalPcm(id, previous, through = Infinity) {
    const row = this.#rows.get(id);
    const source = row?.source;
    if (!source?.rate || !row.granted || !row.promoted || released(row) || row.interruptedUs !== null
      || source.stopped || source.ended || row.terminalRequest
      || [...this.#rows.values()].some(other => other !== row && other.source === source)
      || source.erasures.length || !nativeOpeningKnown(row)) return null;

    const count = Math.ceil(source.rate / 10);
    if (previous && source.count - previous.next < count) return null;
    const range = this.#range(row);
    if (!range || range.enableOpening?.proved === false) return null;
    let end = Math.min(through, source.count - Math.ceil(source.rate * (source.tailUs ?? MANUAL_MARGIN_US) / SECOND_US));
    const raw = source.raw;
    if (raw) {
      if (!rawClockBounds(raw) || raw.finalCounterPending || raw.tailFenced) return null;
      const proved = Math.min(raw.counterThrough, raw.pendingLossFirst ?? Infinity);
      if (Number.isFinite(proved)) end = Math.min(end, renderRawCut(source, proved));
    } else if (!source.render && source.counter !== null) end = Math.min(end, source.countAtClean);

    const owned = nativeCopyRange(row, {...range, end});
    const {first} = owned;
    const next = previous?.next ?? first;
    if (previous && (previous.first !== first || previous.source !== source.id)) return {unsafe: true};
    if (!(owned.end - next >= count)) return null;
    end = next + Math.floor((owned.end - next) / count) * count;
    if (source.render) {
      if (row.pressSample === null && row.pressFrames?.mappingPending) return null;
      const endFrame = frameAt(source, end - 1) + 1;
      if (this.#renderProofFailure(row, {first, end, endFrame},
        source.stampProof.state(frameAt(source, first), endFrame), true)) return null;
    } else if (!range.startProved || range.width > MANUAL_MARGIN_US || !this.#covered(source, first, end, row)
      || this.#gapped(source, first, end) || lossy(this.#continuity(row, first, end))) return null;
    return {source: source.id, rate: source.rate, first, next: end, pcm: readRange(source, next, end)};
  }

  nativeOnsetBounds(id, sample) {
    const source = this.#source;
    if (!source || source.id !== id || source.ended || !source.raw || !Number.isSafeInteger(sample)) return undefined;
    const {raw, frameEpoch, sourceEpoch} = source;
    const bounds = rawClockBounds(raw);
    const index = relayIndexAt(source, sample);
    if (!bounds || index === null) return undefined;
    const span = raw.spans.find(({first, end}) => first <= index && index < end);
    if (span?.clockEpoch !== raw.clockEpoch || !Number.isFinite(span?.clockEndUs)
      || !Number.isFinite(span.readAtUs)) return undefined;
    // A rendered block can be delayed by the relay. Bound its original microphone sample.
    return {frameEpoch, sourceEpoch, lowerUs: span.clockEndUs + bounds.lowerUs
      - (span.end - index) * SECOND_US / source.rate, upperUs: span.readAtUs};
  }

  nativeRelayClockStatus(id) {
    const raw = this.#sources.get(id)?.raw;
    if (!raw?.clockBounds) return "pending";
    return rawClockBounds(raw) ? "proved" : "rejected";
  }

  nativeRelayCheckpointProofState(id) {
    const row = this.#rows.get(id);
    const source = row?.source;
    if (!row || !source?.render || !source.raw || !source.epoch || !source.frames.length) return "none";
    if (released(row) || !row.granted || !row.session || !row.promoted || row.interruptedUs !== null) return "none";
    if (source.raw.clockRejected || source.raw.tailFenced) return "none";
    if (![...this.#rows.values()].every(other => other === row || other.source !== source)) return "none";
    const prior = row.writing ?? row.checkpoint;
    if (prior?.safe) return "proved";
    let range = this.#range(row);
    if (!range) return "none";
    range = nativeCopyRange(row, {...range, end: range.end ?? source.count});
    if ((row.checkpoint && row.checkpoint.end < range.first) || range.first >= range.end) return "none";
    const first = row.checkpoint?.end ?? Math.max(source.frontier, source.frames[0].first, range.first);
    const available = Math.min(source.count, range.end ?? source.count);
    const maxSamples = Math.ceil(source.rate * MAX_CHECKPOINT_US / SECOND_US);
    let end = Math.max(first, Math.min(available, first + maxSamples));
    if (!row.checkpoint && !hasSound(source, first, end)) {
      const at = firstHeard(source, first, available);
      if (at < 0) return "none";
      end = Math.min(available, at + maxSamples);
    }
    if (!row.checkpoint && end <= first) return "none";
    const start = Math.max(row.checkpoint?.first ?? first, range.first);
    if (end <= start) return "none";
    const endFrame = frameAt(source, end - 1) + 1;
    const stampState = source.stampProof.state(frameAt(source, start), endFrame);
    const failure = this.#renderProofFailure(row, {first: start, end, endFrame}, stampState);
    if (!failure) return "ready";
    if (failure === "unproved_capture" && !rawClockBounds(source.raw)) return "pending";
    if (failure === "producer_drop" && !rawCounterCovers(source, end)) return "pending";
    return "none";
  }

  hasPublicationProposal(id) { return this.#rows.get(id)?.proposal?.revision === this.#revision; }

  idleDrainSource(id) {
    const row = this.#rows.get(id);
    if (!row || !released(row) || !row.granted || (!this.#clock && !row.source?.render)
      || !row.source?.frames.length || this.#readThrough(row)) return null;
    return row.source.id;
  }

  // Whether the source was read through all the released turn needs; a later revision does not undo it.
  #readThrough(row, tail = true) {
    const {source} = row;
    if (source.render) {
      if (row.proposal) return true;
      if (row.pressSample !== null && row.releaseSample !== null) {
        return row.releaseSample <= source.count && (!source.raw || rawClockBounds(source.raw))
          && rawCounterCovers(source, row.releaseSample);
      }
      return renderedThrough(source, row.endFrames, row.releaseUs, nativeReadEnd(source, row.rawReleaseOrdinal));
    }
    const range = this.#range(row);
    return !!range && source.readEndUs >= this.#readsUs(row, range, tail);
  }

  // The read end a released processor turn waits for: the latest the release can be, and the
  // allowance while it is open. A native endpoint has one place; once the tail is closed, the page
  // barrier asks for no more reads (R48 1). The advance and the idle drain wait for the same.
  #readsUs(row, range, tail = true) {
    const tailUs = tail ? this.#tailUs(row) : -Infinity;
    if (row.nativeReleaseUs !== null) return row.nativeReleaseUs;
    if (this.#tailUs(row) === -Infinity || !tail) return Math.max(row.releaseUs - this.#clock.lower, tailUs);
    return Math.max(releaseInPage(row, this.#clock.upper) + range.width - this.#clock.lower, tailUs);
  }

  // The read end a processor turn's allowance waits for. The allowance is a best-effort tail: an end
  // in source time has no stamp lag to cover, and an ended source or stopped reads end it.
  #tailUs(row) {
    return row.nativeReleaseUs !== null || row.tailClosed || row.source.ended ? -Infinity
      : row.releaseUs - this.#clock.lower + PROCESSOR_END_LATENCY_US;
  }

  // A frame stamped more than the allowance past where every earlier frame places it, between the
  // release's earliest mapping and its latest plus the allowance, leaves the cut unproved. A render
  // burst's stamps fall behind and catch up within that envelope, so they are not a jump. The end
  // is then the latest sample any frame places before that, and never before the end of the jump's
  // frame. It settles once a later frame is stamped past that point.
  #stall(row, releaseUs = row.releaseUs) {
    const {source, nativeReleaseUs} = row;
    if (nativeReleaseUs !== null || !Number.isFinite(releaseUs) || !source?.rate || !this.#clock) return null;
    const from = releaseUs - this.#clock.upper;
    const to = releaseUs - this.#clock.lower + PROCESSOR_END_LATENCY_US;
    const anchors = source.anchors;
    const limit = i => anchors[i + 1]?.first ?? source.count;
    let jumped = null;
    let pacedEnd = -Infinity;
    let prior = -Infinity;
    for (let i = 1; i < anchors.length; i++) {
      const step = (anchors[i].first - anchors[i - 1].first) * SECOND_US / source.rate;
      prior = Math.max(prior, anchors[i - 1].atUs) + step;
      if (anchors[i].atUs - prior > PROCESSOR_END_LATENCY_US && prior < to && anchors[i].atUs > from) {
        jumped = i;
        pacedEnd = Math.max(pacedEnd, anchors[i].first + Math.ceil((to - prior) * source.rate / SECOND_US));
      }
    }
    if (jumped === null) return null;
    let end = Math.min(source.count, Math.max(limit(jumped), pacedEnd));
    let settled = false;
    for (let i = 0; i < anchors.length; i++) {
      const {first, atUs} = anchors[i];
      end = Math.max(end, Math.min(limit(i), first + Math.ceil((to - atUs) * source.rate / SECOND_US)));
      if (i > jumped && atUs + (limit(i) - first) * SECOND_US / source.rate >= to) settled = true;
    }
    return {end, settled};
  }

  #attach({source: id, epoch, discardedFrames, atUs, timeKind, tailUs, engine, baseLatencyUs, inputLatencyUs,
    microphoneDeliveredUs, microphoneDeliveredFrames, microphoneGrantedUs = microphoneDeliveredUs, frameEpoch, sourceEpoch, rate, nativeFrames = false, relayTimeOriginUs, rawCounterRequired}, effects) {
    if (this.#frozen || this.#sources.has(id)) return;
    if (timeKind === "render") effects.push(tailClaim(engine, tailUs, baseLatencyUs, inputLatencyUs));
    const counter = Number.isSafeInteger(discardedFrames) && discardedFrames >= 0 ? discardedFrames : null;
    const source = {
      id, epoch, rate: null, count: 0, frames: [], frontier: 0, anchors: [],
      readEndUs: null, rawEndUs: null, firstTimestampUs: null, firstDurationUs: null, gaps: [], holes: [], skips: [],
      counter, pacedReadUs: null, countAtClean: 0, observedReadUs: null, loss: counter > 0 ? [{from: null, until: atUs, count: counter}] : [],
      ended: false, releaseRequested: false, published: null, omissions: [],
      nativeFrames: timeKind === "render" && nativeFrames === true,
      ...(nativeFrames && Number.isFinite(relayTimeOriginUs) ? {raw:{timeOriginUs:relayTimeOriginUs,
        spans:[], losses:[], rate:null, discardedFrames:null, counterThrough:rawCounterRequired ? 0 : Infinity}} : {}),
      render: timeKind === "render", tailUs: timeKind === "render" ? tailUs : null, blocks: [], missingBlocks: [], padding: [], frameEpoch, sourceEpoch,
      stampProof: timeKind === "render" ? new FrameStampProof() : null,
      firstPresentSample: null,
      microphoneDeliveredUs: Number.isFinite(microphoneDeliveredUs) ? microphoneDeliveredUs : null, microphoneDeliveredFrames,
      microphoneGrantedUs: Number.isFinite(microphoneGrantedUs) ? microphoneGrantedUs : null,
      attachedUs: Number.isFinite(atUs) ? atUs : null, stopped: false, erasures: [], cancelFloorFrame:0, live: false, renderLoss: [],
    };
    this.#source = source;
    this.#sources.set(id, source);
    for (const row of this.#rows.values()) {
      // Released with no microphone, a turn has no place on the clock and owns none of its sound.
      if (row.source || released(row) && (row.endFrames?.sourceEpoch === null
        || timeKind === "render" && row.pressSample === null && !row.endFrames)) continue;
      row.source = source;
      row.armedBeforeSource = true;
      row.releasedBeforeSource = released(row);
    }
  }

  #read(event, effects) {
    const {source: id, timestampUs, rate, pcm} = event;
    const source = this.#sources.get(id);
    if (!source || source.ended || source.stopped) return;
    if (source.render) {
      this.#readRender(source, event, effects);
      return;
    }
    if (!Number.isSafeInteger(rate) || rate < 8000 || rate > 192000
      || !Number.isFinite(timestampUs) || !(pcm instanceof Int16Array) || !pcm.length) {
      source.ended = true;
      effects.push({type: "fault", source: id, reason: "invalid_frame"});
      return;
    }
    if (source.rate !== null && source.rate !== rate) {
      source.ended = true;
      effects.push({type: "fault", source: id, reason: "discontinuous_source", timestampUs, rate, pcm});
      return;
    }
    if (this.#bytes + pcm.byteLength > MAX_BYTES) {
      source.ended = true;
      effects.push({type: "fault", source: id, reason: "capture_capacity", timestampUs, rate, pcm});
      return;
    }
    source.rate ??= rate;
    const durationUs = pcm.length * SECOND_US / rate;
    source.firstTimestampUs ??= timestampUs;
    source.firstDurationUs ??= durationUs;
    // Each frame's own timestamp labels its first sample (frameStart + i/F).
    source.anchors.push({first: source.count, atUs: timestampUs});
    const anchor = source.anchors.at(-1);
    // Recorded with or without a discard counter (R46 2).
    const paced = source.pacedReadUs ?? timestampUs;
    const missing = Math.floor((timestampUs - paced + 0.5) / durationUs);
    if (missing > 0) source.skips.push({first: source.count, count: missing});
    source.pacedReadUs = Math.max(paced, timestampUs) + durationUs;
    if (source.rawEndUs !== null) {
      const labelGapUs = timestampUs - source.rawEndUs;
      if (labelGapUs > durationUs * LEGACY_GAP_RATIO) source.gaps.push(source.count);
      if (labelGapUs > REBUFFER_BURST_US) source.holes.push({first: source.count, labelGapUs});
    }
    source.frames.push({first: source.count, pcm});
    this.#noteSound(source, source.count, pcm, effects);
    source.count += pcm.length;
    source.rawEndUs = timestampUs + durationUs;
    source.readEndUs = Math.max(source.readEndUs ?? -Infinity,
      anchor.atUs + (source.count - anchor.first) * SECOND_US / rate);
    this.#bytes += pcm.byteLength;
  }

  #readRender(source, event, effects) {
    const {rate, pcm, frameBlocks, frameEpoch, sourceEpoch, dropped = 0, recoveredPcm = []} = event;
    if (frameEpoch !== source.frameEpoch || source.sourceEpoch !== undefined && sourceEpoch !== source.sourceEpoch) return;
    const valid = Number.isSafeInteger(rate) && rate >= 8000 && rate <= 192000
      && (source.rate === null || source.rate === rate) && pcm instanceof Int16Array && pcm.length
      && Array.isArray(frameBlocks) && frameBlocks.length
      && frameBlocks.every(b => Number.isSafeInteger(b.firstFrame) && b.firstFrame >= 0
        && Number.isSafeInteger(b.length) && b.length > 0 && typeof b.present === "boolean")
      && frameBlocks.reduce((n, b) => n + b.length, 0) === pcm.length;
    let previousEnd = source.blocks.at(-1);
    previousEnd = previousEnd ? previousEnd.firstFrame + previousEnd.length : -Infinity;
    const recoveredBytes = recoveredPcm.reduce((bytes, part) => bytes+(part.pcm?.byteLength ?? 0), 0);
    if (!valid || this.#bytes + pcm.byteLength + recoveredBytes > MAX_BYTES
      || frameBlocks.some(b => {const bad = b.firstFrame < previousEnd; previousEnd = b.firstFrame + b.length; return bad;})) {
      source.ended = true;
      effects.push({type: "fault", source: source.id, reason: "invalid_frame"});
      return;
    }
    source.rate ??= rate;
    if (!source.blocks.length) source.firstQuantumSilent = frameBlocks[0].present
      && pcm.subarray(0, frameBlocks[0].length).every(sample => sample === 0);
    let offset = 0, locatedDrops = 0;
    const recovered = [];
    for (const block of frameBlocks) {
      const first = source.count + offset;
      if (!source.nativeFrames && block.present) source.firstPresentSample ??= first;
      const previous = source.blocks.at(-1);
      const preceding = previous ? previous.firstFrame + previous.length : block.firstFrame;
      if (block.firstFrame > preceding && !paddingCovers(source, preceding, block.firstFrame)) {
        source.renderLoss.push({at: first, first, end: first,
          frameLow: preceding, frameHigh: block.firstFrame});
        locatedDrops += block.firstFrame - preceding;
      }
      // Source samples the relay delivered that never reached the render input.
      if (block.sourceGap) {
        const gapFirst = block.relayFirst - block.sourceGap;
        const part = recoveredPcm.find(part => part.at === offset && part.pcm instanceof Int16Array
          && part.pcm.length > 0 && part.first >= gapFirst && part.first + part.pcm.length === block.relayFirst);
        if (part) recovered.push({at:first, first:part.first, pcm:part.pcm});
        source.renderLoss.push({at:first, first, end:first, frameLow:block.firstFrame, frameHigh:block.firstFrame,
          undeliveredSamples:block.sourceGap, leading:!previous, ...(part ? {recovered:true} : {})});
      }
      if (source.nativeFrames && !source.raw && block.present) source.nativeFallbackPresentSample ??= first;
      if (!block.present) source.renderLoss.push({at: first, first, end: first + block.length,
        frameLow: block.firstFrame, frameHigh: block.firstFrame + block.length, absentChannel:true});
      observeProducerBlock(source, block);
      source.blocks.push({...block, rawFirstFrame:Number.isSafeInteger(block.rawFirstFrame) ? block.rawFirstFrame : null, first});
      offset += block.length;
    }
    for (const gap of source.nativeFrames ? event.frameGaps ?? [] : []) {
      observeProducerBlock(source, gap);
      source.missingBlocks.push(gap);
      source.renderLoss.push({at:source.count+pcm.length,first:source.count+pcm.length,end:source.count+pcm.length,
        frameLow:gap.firstFrame,frameHigh:gap.firstFrame+gap.length});
    }
    if (dropped * QUANTUM > locatedDrops) source.renderLoss.push(renderLossAtEnd(source, dropped));
    source.frames.push({first:source.count, pcm, ...(recovered.length ? {recovered} : {})});
    this.#noteSound(source, source.count, pcm, effects);
    source.count += pcm.length;
    source.readEndUs = source.blocks.at(-1).firstFrame * SECOND_US / rate;
    this.#bytes += pcm.byteLength + recovered.reduce((bytes, part) => bytes+part.pcm.byteLength, 0);
  }

  // The turn's first real sound: the dock's live cue waits for it.
  #noteSound(source, first, pcm, effects) {
    for (const row of this.#rows.values()) {
      if (row.source !== source || row.sounded || !source.rate || !nativeOpeningKnown(row)) continue;
      const lastBlock = source.blocks.at(-1);
      const openingFrame = nativeStartupOpening(row) ? source.blocks[0]?.firstFrame : row.pressFrames?.frameLow;
      if (source.nativeFrames && row.pressSample === null
        && (!lastBlock || lastBlock.firstFrame + lastBlock.length <= openingFrame)) continue;
      // Judged on the 16 kHz samples the turn would send, from its own start. An earlier turn on
      // this source can still move that start (its cut sets the frontier), so the scan waits for
      // its outcome.
      if (!row.soundScan) {
        const rowsForSource = [...this.#rows.values()].filter(other => other.source === source);
        if (rowsForSource.indexOf(row) > 0) continue;
        const start = source.render
          ? row.pressSample ?? (nativeStartupOpening(row) ? source.frames[0]?.first ?? first : renderPressCut(source, row.pressFrames))
          : this.#clock ? boundary(source, row.pressUs, row.nativePressUs, this.#clock.upper) : null;
        if (start === null || start === undefined) continue;
        row.soundScan = {next: Math.max(start, source.frontier, source.frames[0]?.first ?? first),
          resampler: new PcmResampler(source.rate, CAPTURE_RATE)};
      }
      const scan = row.soundScan;
      const end = first + pcm.length;
      if (scan.next >= end) continue;
      // Each frame is scanned once: the incoming one directly, retained ones only to catch up.
      const sent = scan.resampler.push(scan.next >= first
        ? pcm.subarray(scan.next - first) : readRange(source, scan.next, end));
      scan.next = end;
      if (sent.some(sample => sample !== 0)) {
        row.sounded = true;
        row.soundScan = null;
        effects.push({type: "sound", ...this.#identity(row), sample: first});
      }
    }
  }

  #observeDiscards({source: id, discardedFrames, atUs, readThroughUs, revisionAtCut}, row) {
    const source = this.#sources.get(id);
    if (!source || source.counter === null || !Number.isFinite(atUs)) return;
    if (!Number.isSafeInteger(discardedFrames) || discardedFrames < source.counter) {
      source.loss.push({from: source.observedReadUs, until: atUs, count: null});
    } else {
      const increase = discardedFrames - source.counter;
      if (increase > 0) {
        const from = source.countAtClean;
        const candidates = source.skips.filter(skip => skip.first >= from);
        const matched = Math.min(increase, candidates.reduce((total, skip) => total + skip.count, 0));
        if (matched) source.loss.push({until: atUs, count: matched, at: candidates.map(skip => skip.first)});
        if (matched < increase) source.loss.push({until: atUs, count: increase - matched,
          interval: [from, Math.max(from + 1, source.count)]});
      }
      source.counter = discardedFrames;
      source.countAtClean = source.count;
    }
    if (Number.isFinite(readThroughUs)) {
      source.observedReadUs = Math.max(source.observedReadUs ?? -Infinity, readThroughUs);
    }
    if (row?.source === source && revisionAtCut === this.#revision) row.counterRevision = revisionAtCut;
  }

  // `atUs` ends a turn that was never released: its hide or deadline (R46 2).
  #continuity(row, first, end, atUs = Infinity) {
    const {source} = row;
    const holes = source.holes.filter(hole => first <= hole.first && hole.first <= end);
    const gaps = holes.length;
    const labelGapUs = holes.reduce((total, hole) => total + hole.labelGapUs, 0);
    const gapReport = {gaps, ...(gaps ? {labelGapUs} : {})};
    if (source.counter === null) return {continuity: gaps ? "unconfirmed" : "unverified", ...gapReport, discardedFrames: null};
    const {lower, upper} = this.#clock;
    const earliestPress = row.nativePressUs === null ? row.pressUs : row.nativePressUs + lower;
    const earliest = earliestPress - (row.mode === "auto" ? AUTO_LOOKBACK_US : 0);
    const latest = released(row) ? releaseInPage(row, upper) : atUs;
    // A loss placed at label gaps counts where one falls before or among the turn's samples.
    const losses = source.loss.filter(({from, until, at, interval}) => {
      if (at) return at.some(i => first <= i && i < end);
      if (interval) return first < interval[1] && interval[0] < end;
      return earliest <= until && (from === null || from + lower - FRAME_JITTER_US < latest);
    });
    return {continuity: losses.length || gaps ? "unconfirmed" : "confirmed", ...gapReport,
      discardedFrames: losses.some(loss => loss.count === null) ? null
        : losses.reduce((count, loss) => count + loss.count, 0)};
  }

  // Any timestamp hole, a rebuffering burst's included, means silence is not proved (R46 2).
  #gapped(source, first, end) {
    return source.gaps.some(at => first <= at && at <= end);
  }

  #evidence({lowerUs, upperUs}, effects) {
    if (this.#clock === false) return;
    const lower = Math.max(lowerUs, this.#clock?.lower ?? -Infinity);
    const upper = Math.min(upperUs, this.#clock?.upper ?? Infinity);
    if (!Number.isFinite(lower) || !Number.isFinite(upper) || lower > upper) {
      this.#clock = false;
      effects.push({type: "fault", reason: "invalid_clock"});
    } else {
      this.#clock = {lower, upper, width: upper - lower};
    }
  }

  #arm(event, effects) {
    const {id, owner, session, persona, accountId, mode, pressUs, deliveredUs} = event;
    const nativePressUs = event.nativeUs ?? null;
    if (this.#rows.has(id) || this.#quarantines.has(id)) return;
    if (this.#frozen || this.#rows.size >= MAX_ROWS
      || (nativePressUs !== null && (this.#source?.id !== event.source || this.#source?.ended))
      || [...this.#rows.values()].some(row => !released(row) && row.interruptedUs === null)) {
      effects.push({type: "refused", id});
      return;
    }
    const source = this.#source?.ended ? null : this.#source;
    const last = source?.published;
    let lateFirst = null;
    const zoneUs = last ? last.width + (source.render ? 0 : PROCESSOR_END_LATENCY_US) : 0;
    if (last && !source.render && nativePressUs === null && last.owner === owner && source.frontier === last.end
      && ![...this.#rows.values()].some(row => row.source === source)
      && pressUs >= last.releaseUs
      && (pressUs <= last.releaseUs + zoneUs || pressUs < last.releaseUs + this.#marginUs())) {
      lateFirst = last.end;
    }
    if (lateFirst !== null && pressUs <= last.releaseUs + zoneUs) {
      // For R <= P <= R + W the cut at R - lower lies between P - upper and P - lower; a processor
      // end runs the allowance further, so a press up to R + W + allowance can precede it.
      // contestedWidthUs is what the clock leaves ambiguous, zoneWidthUs what is left of the zone.
      const sinceReleaseUs = pressUs - last.releaseUs;
      effects.push({type: "diagnostic", name: "capture.successor_after_publish",
        deliveryDelayUs: deliveredUs - pressUs, contestedWidthUs: Math.max(0, last.width - sinceReleaseUs),
        zoneWidthUs: zoneUs - sinceReleaseUs});
    }
    const row = {
      id, owner, session: session ?? null, persona, accountId, source, mode, pressUs, nativePressUs, lateFirst, deliveredUs,
      pressFrames: event.frameMapping, endFrames: null, interruptFrames: null,
      coldStart: event.coldStart ?? null,
      coldRenderOpening: event.coldRenderOpening ?? null,
      terminalEmptySource: this.#source?.ended && this.#source.count === 0,
      armedCount: source?.count ?? 0,
      ...(source?.raw ? {rawPressOrdinal:nativeReadOrdinal(source, pressUs, true)} : {}),
      pressSample: Number.isSafeInteger(event.pressSample) ? event.pressSample : null, releaseSample: null,
      replayed: event.replayed === true, renderEnabledAtPress: event.renderEnabledAtPress === true,
      promoted: false, latched: event.latched === true, granted: null, releaseUs: null, nativeReleaseUs: null, interruptedUs: null, proposal: null,
      segmentStart: null, segmentCount: 0, totalSegmentSamples: 0, segmentFault: null, checkpointReset: false,
      checkpointRevision: 0, checkpoint: null, writing: null,
    };
    if (source?.render) {
      row.cancelFloorFrame = source.cancelFloorFrame;
      row.priorCancels = [...source.erasures];
      for (const erasure of source.erasures) erasure.successor ??= row;
    }
    this.#rows.set(id, row);
    effects.push({type: "armed", ...this.#identity(row)});
  }

  #release(row, event) {
    if (event.afterSourceEnded === true) row.releasedAfterSourceEnded = true;
    if (event.frameMapping !== undefined) row.endFrames = event.frameMapping;
    if (row.pressSample !== null) {
      if (Number.isSafeInteger(event.releaseSample) && event.releaseSample > row.pressSample) {
        row.releaseSample = event.releaseSample;
        return;
      }
      if (Number.isFinite(event.atUs)) {
        row.releaseUs = event.atUs;
        if (row.source?.raw) row.rawReleaseOrdinal ??= nativeReadOrdinal(row.source, event.atUs);
      }
      return;
    }
    if (Number.isFinite(event.nativeUs)) {
      if (row.source?.id !== event.source) return;
      if (row.nativePressUs !== null && event.nativeUs <= row.nativePressUs) return;
      if (row.nativePressUs === null && this.#clock && event.nativeUs + this.#clock.upper < row.pressUs) return;
      row.nativeReleaseUs = event.nativeUs;
    } else if (Number.isFinite(event.atUs) && (row.nativePressUs !== null || event.atUs >= row.pressUs)) {
      row.releaseUs = event.atUs;
      if (row.source?.raw) row.rawReleaseOrdinal ??= nativeReadOrdinal(row.source, event.atUs);
    }
  }

  #range(row, frontier = row.source?.frontier) {
    if (row.source?.render) return this.#renderRange(row);
    const {source, pressUs, nativePressUs, releaseUs, nativeReleaseUs, lateFirst, mode} = row;
    const clock = this.#clock;
    if (!source?.rate || !clock) return null;
    const {lower, upper, width} = clock;
    let coreFirst = lateFirst ?? Math.max(0, boundary(source, pressUs, nativePressUs, upper));
    // A committed predecessor that ends inside this press's mapping has already settled who owns
    // what lies before it: the turn starts there, short of nothing it can prove.
    if (lateFirst === null && frontier > coreFirst
      && frontier <= boundary(source, pressUs, nativePressUs, lower)) coreFirst = frontier;
    const startProved = this.#startProved(row, source);
    let first = coreFirst;
    if (mode === "auto" && lateFirst === null) {
      const lookback = nativePressUs === null
        ? cut(source, pressUs - AUTO_LOOKBACK_US, lower) : cut(source, nativePressUs - AUTO_LOOKBACK_US, 0);
      if (lookback <= first) first = Math.max(frontier, source.frames[0]?.first ?? 0, lookback);
    }
    let end = released(row) ? boundary(source, releaseUs, nativeReleaseUs, lower - PROCESSOR_END_LATENCY_US) : null;
    // A tail that can no longer arrive ends at what was delivered, never before the release's cut.
    if (end !== null && this.#tailUs(row) === -Infinity) {
      end = Math.max(boundary(source, releaseUs, nativeReleaseUs, lower), Math.min(end, source.count));
    }
    const stall = end === null ? null : this.#stall(row);
    if (stall) end = Math.max(end, stall.end);
    if (row.segmentStart !== null) {
      first = Math.max(first, row.segmentStart);
      coreFirst = Math.max(coreFirst, row.segmentStart);
    }
    return {first, coreFirst, end, width, stall, startProved};
  }

  #openingMissing(row) {
    const attached = row.source.attachedUs;
    return nativeStartupOpening(row) || attached !== null && attached > row.pressUs || row.source.render
      && row.pressFrames?.epoch === row.source.frameEpoch
      && (row.pressFrames?.reason === "frame-opening-unobserved" || row.pressFrames?.lowerKnown === false);
  }

  // Whether capture began by the hold's start: the latest of its press and the browser's delivery
  // of the microphone (2026-10-09, option C), at the latest the clock places it, within the start-up
  // window (R46 1). The clock's width is the margin a publication already carries.
  #startProved(row, source) {
    if (this.#openingMissing(row)) return false;
    if (row.lateFirst !== null) return true;
    const {lower} = this.#clock;
    const delivered = source.microphoneDeliveredUs;
    const asked = row.nativePressUs === null && delivered > row.pressUs
      ? cut(source, delivered, lower) : boundary(source, row.pressUs, row.nativePressUs, lower);
    return asked + Math.round(STARTUP_WINDOW_SAMPLES * source.rate / CAPTURE_RATE)
      >= (source.frames[0]?.first ?? source.count);
  }

  #lookbackFloor(row, own) {
    const source = row.source;
    if (source.raw) {
      const {floor} = nativeExclusion(row);
      return floor ? renderRawCut(source, floor) : 0;
    }
    let floor = frameCut(source, row.cancelFloorFrame ?? 0);
    for (const erasure of row.priorCancels ?? []) {
      const high = validMapping(source, erasure.mapping) ? erasure.mapping.frameHigh : erasure.privacyHigh;
      if (high === undefined) return own;
      floor = Math.max(floor, frameCut(source, high));
    }
    return Math.min(own, floor);
  }

  #renderRange(row) {
    const opening = nativeColdOpening(row);
    if (opening) {
      const {coldCutoffUs, coldRawFirst, ...pressFrames} = opening;
      row.pressFrames = pressFrames;
      row.coldCutoffUs = coldCutoffUs;
      row.coldRawFirst = coldRawFirst;
      row.coldStart = null;
    }
    if (!nativeOpeningKnown(row)) return null;
    const {source} = row;
    if (!source.rate) return null;
    if (row.pressSample !== null) {
      const first = Math.max(nativeRetainedFloor(source), source.nativeFallbackPresentSample ?? 0,
        frameCut(source,row.assignedFrame ?? 0), source.frames[0]?.first ?? 0,
        source.firstPresentSample ?? 0,
        row.pressSample - Math.round(AUTO_LOOKBACK_US * source.rate / SECOND_US), this.#lookbackFloor(row, row.pressSample));
      if (row.releaseSample === null && row.releaseUs !== null) {
        const target = frameTarget(source, row.endFrames, row.releaseUs, nativeReadEnd(source, row.rawReleaseOrdinal));
        const covered = target?.delivered === true;
        const endProved = covered && (source.cutoffFrames === undefined
          || validMapping(source, source.cutoffFrames) && target.frame <= source.cutoffFrames.frameLow);
        const end = covered ? target.end : source.stopped || source.ended ? source.count : null;
        return {first, coreFirst: first, end, width: source.tailUs, endProved,
          counterPending: target?.counterPending === true,
          clockPending: Boolean(source.raw && !rawClockBounds(source.raw))};
      }
      const end = row.releaseSample !== null && row.releaseSample <= source.count ? row.releaseSample : null;
      if (source.raw && end !== null) {
        const counterPending = !rawCounterCovers(source, end);
        const clockPending = !rawClockBounds(source.raw);
        return {first, coreFirst:first, end, width:0, endProved:!counterPending && !clockPending && !source.raw.tailFenced,
          counterPending, clockPending};
      }
      return {first, coreFirst: first, end, width: 0, endProved: end !== null};
    }
    const mapped = nativeStartupOpening(row) ? source.frames[0]?.first ?? source.count : renderPressCut(source, row.pressFrames);
    if (mapped === null) return null;
    const floor = Math.max(nativeExclusion(row).floor, nativePressFloor(row));
    let first = Math.max(nativeRetainedFloor(source), row.assignedFrame === undefined ? mapped : frameCut(source,row.assignedFrame),
      floor ? renderRawCut(source, floor) : 0);
    const enableOpening = renderEnableOpening(row);
    if (enableOpening?.proved) first = Math.max(first, enableOpening.first);
    if (row.segmentStart !== null) first = Math.max(first, row.segmentStart);
    const target = frameTarget(source, row.endFrames, row.releaseUs, nativeReadEnd(source, row.rawReleaseOrdinal));
    const covered = target?.delivered === true;
    const endProved = covered && (source.cutoffFrames === undefined
      || validMapping(source, source.cutoffFrames) && target.frame <= source.cutoffFrames.frameLow);
    const end = released(row) ? covered ? target.end : source.stopped || source.ended ? source.count : null : null;
    return {first, coreFirst: first, end, width: source.tailUs, endProved, enableOpening};
  }

  #advanceRender(source, a, b, effects) {
    const stopped = source.stopped || source.ended;
    if (a.releasedBeforeSource && validMapping(source, a.endFrames)
      && (a.endFrames.sourceEpoch === undefined || a.endFrames.sourceEpoch === source.sourceEpoch)
      && source.blocks[0]?.firstFrame > a.endFrames.frameHigh) {
      this.#rows.delete(a.id);
      effects.push({type:"not-recorded",...this.#identity(a),reason:"unproved_capture"});
      return;
    }
    if (stopped && source.count === 0) {
      this.#draft(a, a.releaseUs ?? a.interruptedUs, effects);
      return;
    }
    const stamp = source.stampProof.runs.length ? this.#stampRange(a) : {state:"none"};
    if ((released(a) || a.interruptedUs !== null || stopped) && stamp.state !== "none") {
      if (stamp.state === "failed" || stopped) this.#draft(a, a.releaseUs ?? a.interruptedUs, effects,
        {reason:stamp.state === "failed" ? "frame_stamp_no_catchup" : "frame_stamp_unresolved",
          continuity:{continuity:"unconfirmed",gaps:0,discardedFrames:null}});
      return;
    }
    const pendingEnd = released(a) ? a.endFrames : a.interruptFrames;
    const last = source.blocks.at(-1);
    if (source.ended && last && pendingEnd?.mappingPending && pendingEnd.lowerKnown !== false
      && pendingEnd.epoch === source.frameEpoch
      && (pendingEnd.sourceEpoch === undefined || pendingEnd.sourceEpoch === source.sourceEpoch)
      && Number.isSafeInteger(pendingEnd.frameLow)
      && pendingEnd.frameLow + Math.ceil(source.tailUs * source.rate / SECOND_US) > last.firstFrame + last.length) {
      this.#draft(a, a.releaseUs ?? a.interruptedUs, effects, {reason:"source_ended"});
      return;
    }
    if (a.pressSample === null && a.pressFrames?.mappingPending && !nativeStartupOpening(a)
      || (released(a) ? a.endFrames : a.interruptFrames)?.mappingPending || source.cutoffFrames?.mappingPending) return;
    if (a.interruptedUs !== null) {
      if (stopped || a.pageDraft && renderedThrough(source, a.interruptFrames, a.interruptedUs)) this.#draft(a, a.interruptedUs, effects);
      return;
    }
    if (a.draftDeadlineUs !== undefined) {
      this.#draft(a, a.draftDeadlineUs, effects);
      return;
    }
    if (!a.promoted || !a.granted || !released(a)) return;
    // A source that ended before it delivered anything recorded nothing for this turn.
    if (stopped && !source.rate) {
      this.#draft(a, a.releaseUs, effects, {reason: "producer_ended"});
      return;
    }
    // The last partial batch still belongs to this turn when the page saw the end first.
    if (a.releasedAfterSourceEnded && !source.ended) return;
    const range = this.#range(a);
    if (!range) {
      if (stopped || renderedThrough(source, a.endFrames, a.releaseUs, nativeReadEnd(source, a.rawReleaseOrdinal))) this.#draft(a, a.releaseUs, effects, {reason: "frame_mapping_unknown"});
      return;
    }
    if (range.end === null || (range.counterPending || range.clockPending) && !stopped) return;
    if (!range.endProved || a.releasedAfterSourceEnded) {
      this.#draft(a, a.releaseUs, effects, {reason: a.releasedAfterSourceEnded || (source.ended && !source.stopped) ? "source_ended" : null});
      return;
    }
    const assigned = this.#settleOutcome(a, range, "send", effects);
    if (!assigned) return;
    const {first, end} = assigned, {width} = range;
    const manual = a.pressSample === null;
    const timedRelease = manual || a.releaseSample === null;
    if (timedRelease && !stopped && this.#barrierUs <= a.releaseUs + width) return;
    const coldPrefix = recoveredColdPrefix(a, first, end, a.releaseUs);
    const problem = a.segmentFault || this.#renderProofFailure(a, {first, end, endMapping: a.endFrames,
      endFrame: timedRelease ? frameTarget(source, a.endFrames, a.releaseUs, nativeReadEnd(source, a.rawReleaseOrdinal))?.frame ?? Infinity : null},
      stamp.state, false, coldPrefix, b);
    if (problem) {
      this.#draft(a, a.releaseUs ?? a.interruptedUs, effects, problem === "unproved_capture" ? {}
        : {reason: problem, continuity: {continuity: "unconfirmed", gaps: 0, discardedFrames: null}});
      return;
    }
    if (a.draftAtCut) {
      const proved = end < range.end ? {first, end} : null;
      if (proved) effects.push({type: "diagnostic", name: "capture.composer_end_set_by_successor",
        id: a.id, successor: b.id, end, widestEnd: range.end});
      this.#draft(a, a.releaseUs, effects, {...a.draftAtCut, proved});
      return;
    }
    if (a.proposal?.revision === this.#revision && a.proposal.first === first && a.proposal.end === end) return;
    const prefixPcm = a.segmentCount > 0 ? new Int16Array(0) : (coldPrefix?.pcm ?? new Int16Array(0));
    // Only digital silence from the press on: the microphone never delivered sound to this turn.
    if (!(a.segmentCount > 0) && !hasSound(source, first, end) && !prefixPcm.some(sample => sample !== 0)) {
      this.#silent(a, end, effects);
      return;
    }
    const report = {continuity: "unverified", gaps: 0, discardedFrames: null};
    const {raw} = source;
    const bodyPcm = readRange(source, first, end);
    const pcm = prefixPcm.length ? new Int16Array(prefixPcm.length + bodyPcm.length) : bodyPcm;
    if (prefixPcm.length) {
      pcm.set(prefixPcm, 0);
      pcm.set(bodyPcm, prefixPcm.length);
    }
    const dropoutCount = source.nativeFrames ? 0 : countRenderDropouts(pcm, source.rate);
    a.proposal = {first, end, width, revision: this.#revision, discardedAtCut: null, report,
      ...(a.segmentCount > 0 ? {segmentCount: a.segmentCount} : {}),
      ...(prefixPcm.length ? {coldPrefixSamples: prefixPcm.length} : {}),
      ...(dropoutCount ? {dropoutCount} : {}),
      ...(raw ? {rawCapture:{rate:raw.rate, firstTimestampUs:raw.firstTimestampUs,
        lastTimestampUs:raw.lastTimestampUs, discardedFrames:raw.tail?.discardedFrames ?? raw.discardedFrames,
        timestampRealm:raw.timestampRealm, realmTransitions:raw.realmTransitions}} : {}),
      frameClock:this.#stampRange(a, true).frameClock,
      ...renderEnableReport(range.enableOpening, source.rate),
      sourceFirstTimestampUs: source.firstTimestampUs, sourceFirstDurationUs: source.firstDurationUs,
      tail: stopped && !timedRelease ? "endpoint" : stopped ? "stopped" : timedRelease ? "rendered" : "endpoint"};
    effects.push({type: "publication", ...this.#identity(a), ...a.proposal, pcm});
  }

  #renderProofFailure(row, {first, end, endMapping, endFrame}, stampState, provisional = false, coldPrefix = null, successor = null) {
    const {source} = row;
    if (source.raw && row.faultReason && row.faultReason !== "source_ended") return row.faultReason;
    const recovered = provisional ? [] : recoveredParts(row, first, end, row.releaseUs, successor);
    if (recovered.some(part => !(coldPrefix && part.at === 0))) {
      return "producer_drop";
    }
    if (this.#openingMissing(row) || !(first >= source.frontier
      && first >= (source.frames[0]?.first ?? source.count)
      && (row.segmentCount > 0 ? end >= first : end > first) && end <= source.count)) {
      return "unproved_capture";
    }
    if (stampState !== "none") return stampState === "failed" ? "frame_stamp_no_catchup" : "frame_stamp_unresolved";
    if (source.raw && !rawClockBounds(source.raw)) return "unproved_capture";
    if (source.raw?.tailFenced || !rawCounterCovers(source, end)) return "producer_drop";
    const manual = row.pressSample === null;
    if (manual) {
      if (mappingTooWide(source, row.pressFrames) || mappingTooWide(source, endMapping)) return "frame_mapping_wide";
      if (this.#lateStart(row)) return row.replayed ? "replayed_press" : "late_source";
      const enableOpening = renderEnableOpening(row);
      if (enableOpening?.late) return "late_source";
      if (enableOpening && !enableOpening.proved) return "unproved_capture";
      const startFrame = row.segmentCount > 0 ? frameAt(source, first) : row.pressFrames.frameLow;
      if (endMapping && !validMapping(source, endMapping)
        || frameLossIn(source, startFrame, endFrame, row.segmentCount > 0 ? null : enableOpening)) {
        return "producer_drop";
      }
    } else if (row.releaseSample === null && row.releaseUs !== null) {
      if (mappingTooWide(source, endMapping)) return "frame_mapping_wide";
      if (endMapping && !validMapping(source, endMapping)
        || frameLossIn(source, frameAt(source, first), endFrame)) {
        return "producer_drop";
      }
    }
    const losses = coldPrefix ? source.renderLoss.filter(loss => loss !== coldPrefix.loss) : source.renderLoss;
    return renderLossIn(row, first, end, losses) || rawLossIn(row, first, end) ? "producer_drop" : null;
  }

  #stampRange(row, diagnostics = false) {
    const source = row.source, range = this.#range(row);
    const low = range ? frameAt(source, range.first) : row.pressFrames?.frameLow ?? source.blocks[0]?.firstFrame ?? 0;
    const mapping = released(row) ? row.endFrames : row.interruptFrames;
    const high = frameTarget(source, mapping, row.releaseUs ?? row.interruptedUs, nativeReadEnd(source, row.rawReleaseOrdinal))?.frame ?? frameAt(source, range?.end ?? source.count);
    const result = {state:source.stampProof.state(low, high)};
    if (diagnostics) {
      const delivered = [...source.blocks, ...source.missingBlocks];
      const blocks = source.nativeFrames ? [...new Map(delivered.map(block => block.producerBlock ?? block)
        .map(block => [block.firstFrame,block])).values()] : delivered;
      result.frameClock = {epoch:source.frameEpoch,sourceEpoch:source.sourceEpoch,
        ...source.stampProof.snapshot(low, high, blocks.sort((a,b)=>a.firstFrame-b.firstFrame))};
    }
    return result;
  }

  #lateStart(a) {
    if (a.segmentCount > 0) return false;
    const {source} = a;
    const start = Math.max(a.pressFrames?.frameHigh ?? Infinity,
      validMapping(source, source.microphoneDeliveredFrames) ? source.microphoneDeliveredFrames.frameHigh : -Infinity);
    const startingUp = source.firstQuantumSilent && !a.armedBeforeSource
      && source.attachedUs <= a.pressUs;
    const startupMs = STARTUP_WINDOW_SAMPLES * 1000 / CAPTURE_RATE;
    const opening = a.coldRenderOpening;
    const capturedOnTime = !source.nativeFrames && !a.armedBeforeSource && opening
      && opening.sourceEpoch === source.sourceEpoch && opening.frameEpoch === source.frameEpoch
      && opening.firstFrame === source.blocks[0].firstFrame && opening.firstFrame === a.pressFrames?.frameLow
      && Number.isFinite(opening.waitMs) && opening.waitMs >= 0 && opening.waitMs <= startupMs;
    const openingUnproved = a.pressFrames?.openingObserved === false && !capturedOnTime
      && (!Number.isFinite(a.pressFrames.firstBlockWaitMs) || a.pressFrames.firstBlockWaitMs > startupMs);
    return a.replayed || !validMapping(source, a.pressFrames)
      || !startingUp && (openingUnproved
        || source.blocks[0].firstFrame > start + STARTUP_WINDOW_SAMPLES * source.rate / CAPTURE_RATE);
  }

  // Only two finally unmappable ownership bounds need a shared card.
  #renderOverlap(a, left, b, right, effects) {
    const source = a.source;
    const originalLeft = left, originalRight = right;
    left = nativeCopyRange(a, left);
    right = nativeCopyRange(b, right);
    const clipped = left.first !== originalLeft.first || left.end !== originalLeft.end
      || right.first !== originalRight.first || right.end !== originalRight.end;
    const first = left.first;
    const end = Math.max(left.end, right.end);
    const sounded = clipped ? hasSound(source, left.first, left.end) || hasSound(source, right.first, right.end)
      : hasSound(source, first, end);
    if (!sounded) {
      const target = frameTarget(source, b.endFrames, b.releaseUs, nativeReadEnd(source, b.rawReleaseOrdinal));
      const unproved = !target?.delivered || this.#renderProofFailure(a,
        {first, end, endMapping:b.endFrames, endFrame:target.frame},
        source.stampProof.state(frameAt(source, first), target.frame)) !== null;
      for (const row of [a, b]) this.#rows.delete(row.id);
      for (const row of [a, b]) {
        if (unproved) this.#unproved(row, end, effects);
        else this.#silent(row, end, effects);
      }
      return;
    }
    const boundaries = [...new Set([left.first, right.first, left.end, right.end])]
      .filter(at => at >= first && at <= end).sort((x, y) => x - y);
    const parts = boundaries.slice(0, -1).map((start, i) => {
      const limit = boundaries[i + 1];
      const candidates = [[a.id, left], [b.id, right]].filter(([, range]) =>
        start >= range.first && limit <= range.end).map(([id]) => id);
      return {first:start, end:limit, candidates};
    }).filter(part => !clipped || part.candidates.length).map(part => ({
      ...part, pcm:readRange(source, part.first, part.end),
    }));
    const audible = [[a, left], [b, right]].map(([row, range]) => ({
      first: range.first, end: validMapping(source, row.endFrames)
        ? Math.min(clipped ? range.end : Infinity, frameCut(source, row.endFrames.frameHigh)) : range.end,
    }));
    const pair = {a, b, parts, clock: null, render: true};
    this.#quarantine(pair);
    source.frontier = end;
    const gapMs = (b.pressUs - a.releaseUs) / 1000;
    effects.push({type: "diagnostic", name: "capture.overlap_card", kind: "worklet",
      gapBucket: gapMs < 10 ? "0-10" : gapMs < 25 ? "10-25" : gapMs < 50 ? "25-50" : gapMs < 100 ? "50-100" : "100+"});
    effects.push({type: "overlap", ...this.#identity(a), ids: [a.id, b.id], parts, audible,
      merge: Boolean(a.session && a.session === b.session && a.owner === b.owner)});
  }

  #advance(effects) {
    for (const row of this.#rows.values()) {
      if (!nativeOpeningKnown(row) && (row.source.ended || row.source.stopped || !row.pressFrames?.mappingPending)) {
        this.#draft(row, row.releaseUs ?? row.interruptedUs, effects, {reason:"frame_mapping_unknown"});
        continue;
      }
      if (!row.source && released(row) && row.endFrames?.sourceEpoch === null
        && row.endFrames.mappingValid === true && !row.endFrames.mappingPending) {
        this.#draft(row, row.releaseUs, effects);
      }
    }
    for (const source of this.#sources.values()) {
      const pending = [...this.#rows.values()].filter(row => row.source === source);
      const [a, b] = pending;
      if (!a) continue;
      if (a.terminalRequest) {
        const {atUs, options} = a.terminalRequest;
        delete a.terminalRequest;
        this.#draft(a, atUs, effects, options);
        continue;
      }
      if (source.render) {
        this.#advanceRender(source, a, b, effects);
        continue;
      }
      if (source.ended && source.count === 0 && released(a)) {
        this.#unproved(a, 0, effects);
        continue;
      }
      if (source.ended && this.#clock === false && (released(a) || a.interruptedUs !== null)) {
        this.#draft(a, a.interruptedUs, effects, {reason: "invalid_clock"});
        continue;
      }
      if (a.interruptedUs !== null) {
        if (source.ended && (this.#clock || !source.frames.length)) {
          this.#draft(a, a.interruptedUs, effects);
        } else if (!source.ended && !source.releaseRequested && this.#clock
          && boundary(source, a.interruptedUs, null, this.#clock.lower) <= source.count
          && pending.every(row => row.interruptedUs !== null && !released(row))) {
          // Read up to the latest the hide can be: the source may end now (R46 1).
          source.releaseRequested = true;
          effects.push({type: "release-source", source: source.id});
        }
        continue;
      }
      if (a.draftDeadlineUs !== undefined) {
        this.#draft(a, a.draftDeadlineUs, effects);
        continue;
      }
      if (!a.promoted || !a.granted || !released(a)) continue;
      const range = this.#range(a);
      if (!range) continue;
      const {first, width} = range;
      let {end} = range;
      const barrierUs = releaseInPage(a, this.#clock.upper) + width;
      if (this.#barrierUs <= barrierUs || source.readEndUs < this.#readsUs(a, range)
        || (range.stall && !range.stall.settled && this.#tailUs(a) !== -Infinity)) continue;
      if (this.#openingMissing(a)) {
        this.#draft(a, releaseInPage(a, this.#clock.lower), effects);
        continue;
      }
      const assigned = this.#settleOutcome(a, range, "send", effects);
      if (!assigned) continue;
      end = assigned.end;
      if (!this.#covered(source, first, end, a) || width > MANUAL_MARGIN_US || !range.startProved) {
        this.#draft(a, releaseInPage(a, this.#clock.lower), effects);
        continue;
      }
      if (range.stall) {
        this.#draft(a, a.releaseUs, effects,
          {...a.draftAtCut, reason: a.draftAtCut?.reason ?? "stamp_discontinuity", proved: {first, end}});
        continue;
      }
      // Loss evidence is read before silence is judged: zeros around a loss prove nothing.
      if (!this.#counterRead(a, source, effects)) continue;
      const continuity = this.#continuity(a, first, end);
      if (lossy(a.nativeAssignment?.continuity)) {
        const assigned = a.nativeAssignment.continuity;
        continuity.continuity = "unconfirmed";
        Object.assign(continuity, greaterGapReport(continuity, assigned));
        continuity.discardedFrames = assigned.discardedFrames;
      }
      if (!(a.segmentCount > 0) && !hasSound(source, first, end)) {
        if (lossy(continuity) || this.#gapped(source, first, end)) this.#unproved(a, end, effects);
        else this.#silent(a, end, effects);
        continue;
      }
      if (a.segmentFault) {
        this.#draft(a, releaseInPage(a, this.#clock.lower), effects, {
          reason: a.segmentFault,
          continuity: {continuity: "unconfirmed", gaps: 0, discardedFrames: null},
        });
        continue;
      }
      if (continuity.continuity === "unconfirmed") {
        this.#draft(a, releaseInPage(a, this.#clock.lower), effects, {continuity});
        continue;
      }
      if (a.draftAtCut) {
        this.#draft(a, a.releaseUs, effects, {...a.draftAtCut, proved: {first, end}});
        continue;
      }
      if (a.proposal?.revision === this.#revision && a.proposal.first === first && a.proposal.end === end) continue;
      a.proposal = {first, end, width, revision: this.#revision, discardedAtCut: source.counter, report: continuity,
        ...(a.segmentCount > 0 ? {segmentCount: a.segmentCount} : {}),
        sourceFirstTimestampUs: source.firstTimestampUs, sourceFirstDurationUs: source.firstDurationUs};
      effects.push({type: "publication", ...this.#identity(a), ...a.proposal,
        pcm: readRange(source, first, end)});
    }
  }

  // The latest sample the turn's frames place by its end's latest mapping plus the allowance, each
  // frame placed on its label unless that rises more than a rebuffering burst past where the frame
  // before it places it (a jump), where it stays on that pacing; short of the latest mapping of a
  // later press on the source.
  #pacedEnd(row, source, endUs, endIndex = source.count, startIndex = source.frontier) {
    if (!Number.isFinite(endUs) || !source.rate) return -Infinity;
    const to = endUs - this.#clock.lower + PROCESSOR_END_LATENCY_US;
    const later = [...this.#rows.values()].filter(other => other !== row && other.source === source
      && other.pressUs > row.pressUs).map(other => boundary(source, other.pressUs, other.nativePressUs, this.#clock.lower));
    // Rebuffering may span two adjacent four-push bursts when input frames straddle them.
    // Measure each rise against that recent range; steady labels reset it after one burst.
    const anchors = source.anchors;
    const spanUs = first => first * SECOND_US / source.rate;
    let ahead = 0;
    let jumped = false;
    let keep = -Infinity;
    for (let i = 0; i < anchors.length; i++) {
      const limit = anchors[i + 1]?.first ?? source.count;
      const drift = anchors[i].atUs - spanUs(anchors[i].first);
      let priorHigh = -Infinity;
      let priorLow = Infinity;
      let recentHigh = -Infinity;
      let recentLow = Infinity;
      for (let k = i - 1; k >= 0 && spanUs(anchors[i].first - anchors[k + 1].first) < 2 * REBUFFER_BURST_US; k--) {
        const prior = anchors[k].atUs - spanUs(anchors[k].first);
        priorHigh = Math.max(priorHigh, prior);
        priorLow = Math.min(priorLow, prior);
        if (spanUs(anchors[i].first - anchors[k + 1].first) < REBUFFER_BURST_US) {
          recentHigh = Math.max(recentHigh, prior);
          recentLow = Math.min(recentLow, prior);
        }
      }
      // A full burst steady within integer-microsecond rounding ends the previous excursion.
      if (recentHigh - recentLow <= 1 && spanUs(anchors[i].first - anchors[0].first) >= REBUFFER_BURST_US) {
        priorHigh = recentHigh;
        priorLow = recentLow;
      }
      // Catch-up at the end of a rebuffering burst can reestablish the same raised envelope.
      let next = -Infinity;
      let lowest = Infinity;
      let observedUs = 0;
      for (let k = i + 1; k < anchors.length && spanUs(anchors[k].first - anchors[i + 1].first) <= REBUFFER_BURST_US; k++) {
        const following = anchors[k].atUs - spanUs(anchors[k].first);
        next = Math.max(next, following);
        lowest = Math.min(lowest, following);
        observedUs = spanUs((anchors[k + 1]?.first ?? source.count) - anchors[i].first);
      }
      const rise = drift - priorHigh;
      if (observedUs >= REBUFFER_BURST_US && anchors[i].first >= startIndex && priorHigh !== -Infinity
        && rise > PROCESSOR_END_LATENCY_US && next >= drift
        && lowest >= drift - (priorHigh - priorLow)
        && limit > source.frontier && anchors[i].first < endIndex) {
        ahead += rise;
        jumped = true;
      }
      if (limit <= source.frontier) continue;
      const paced = anchors[i].atUs - ahead;
      keep = Math.max(keep, Math.min(limit, anchors[i].first + Math.ceil((to - paced) * source.rate / SECOND_US)));
    }
    // Only a lasting rise moves the end: without one the frames sit on their labels.
    return jumped ? Math.min(source.count, keep, ...later) : -Infinity;
  }

  // Whether both turns of a split are covered and continuous: null while B's reads, barrier or
  // counter are still due (R48 4).
  #splitProof(a, left, b, right, effects) {
    const source = a.source;
    const {upper} = this.#clock;
    const read = right.end !== null && source.readEndUs >= this.#readsUs(b, right);
    // Reads an ended source can no longer give leave the split unproved.
    if (!read && (source.ended || source.stopped)) return false;
    if (!read || this.#barrierUs <= releaseInPage(b, upper) + right.width) return null;
    // Both counters are asked for at once: one answer can cover both cuts.
    const counted = [this.#counterRead(a, source, effects), this.#counterRead(b, source, effects)];
    if (!counted.every(Boolean)) return null;
    const split = Math.max(left.first, right.coreFirst);
    const proved = (row, range, first, end) => this.#covered(source, first, end, row) && range.startProved
      && !range.stall && range.width <= MANUAL_MARGIN_US && !lossy(this.#continuity(row, first, end));
    return proved(a, left, left.first, split) && proved(b, right, split, right.end);
  }

  // Whether the discard counter was read at this cut; if not, it is asked for.
  #counterRead(row, source, effects) {
    if (source.counter === null || row.counterRevision === this.#revision) return true;
    if (row.counterRequestedRevision !== this.#revision) {
      row.counterRequestedRevision = this.#revision;
      effects.push({type: "check-discard-counter", id: row.id, source: source.id,
        revisionAtCut: this.#revision, readThroughUs: source.readEndUs});
    }
    return false;
  }

  // A cancel erases its own press's span. A turn pressed after the cancel owns from the earliest
  // sample its press may map to, so the erased span ends there.
  #covered(source, first, end, row = null) {
    return first >= source.frontier && first >= (source.frames[0]?.first ?? source.count)
      && (row?.segmentCount > 0 ? end >= first : end > first) && end <= source.count
      && !source.omissions.some(gap => {
        if (!this.#clock) return true;
        const {lower, upper} = this.#clock;
        const from = Math.max(boundary(source, gap.startUs, gap.nativeStartUs, upper), gap.prior && released(gap.prior)
          ? boundary(source, gap.prior.releaseUs, gap.prior.nativeReleaseUs, lower - PROCESSOR_END_LATENCY_US)
          : -Infinity);
        let until = cut(source, gap.endUs, lower);
        if (row && row.lateFirst === null && gap.endUs <= row.pressUs) {
          until = Math.min(until, boundary(source, row.pressUs, row.nativePressUs, upper));
        }
        return first < until && end > from;
      });
  }

  #identity(row) {
    return {id: row.id, source: row.source?.id, rate: row.source?.rate,
      owner: row.owner, session: row.session, createdAt: Math.floor(row.deliveredUs / 1000),
      ...(row.persona ? {persona: row.persona} : {}), ...(row.accountId ? {accountId: row.accountId} : {}),
      releaseUs: this.#clock ? releaseInPage(row, this.#clock.lower) : row.releaseUs};
  }

  #checkpoint(row, atUs, effects) {
    const {source, checkpoint} = row;
    if (!source?.epoch || !source.frames.length || row.writing) return;
    // A checkpoint claims its audio belongs to the hold: only a proved range may be persisted.
    let range = this.#range(row);
    if (!range) return;
    if (source.raw) {
      range = nativeCopyRange(row, {...range, end:range.end ?? source.count});
      let earlier = true;
      for (const other of this.#rows.values()) {
        if (other === row) {
          earlier = false;
          continue;
        }
        if (other.source !== source) continue;
        if (earlier) {
          const boundary = other.releaseSample !== null ? nativeRawBoundary(other, other.releaseSample)
            : nativeTailBoundary(source, other.releaseUs ?? other.interruptedUs ?? Infinity);
          range.first = Math.max(range.first, boundary === null ? source.count : renderRawCut(source, boundary));
        } else {
          range.end = Math.min(range.end, nativeLaterPressCut(other));
        }
      }
      if ((checkpoint && checkpoint.end < range.first) || range.first >= range.end) return;
    }
    // On the clock, from the latest the press can be to the earliest the release can be: the
    // hold's own samples, none from before the press (R46 3). A hands-free turn keeps its look-back.
    const ownFirst = source.render || row.mode === "auto" ? range.first
      : Math.max(row.lateFirst ?? 0, boundary(source, row.pressUs, row.nativePressUs, this.#clock.lower));
    const ownEnd = source.render || !released(row) ? range.end
      : boundary(source, row.releaseUs, row.nativeReleaseUs, this.#clock.upper);
    const first = row.checkpoint?.end ?? Math.max(source.frontier, source.frames[0].first, ownFirst);
    const available = Math.min(source.count, ownEnd ?? source.count);
    const maxSamples = Math.ceil(source.rate * MAX_CHECKPOINT_US / SECOND_US);
    let end = Math.max(first, Math.min(available, first + maxSamples));
    // The first checkpoint is what a reload finds: it reaches the first sound rather than leave
    // an all-zero prefix that recovery would judge silent.
    if (!checkpoint && !hasSound(source, first, end)) {
      const at = firstHeard(source, first, available);
      if (at < 0) return;
      end = Math.min(available, at + maxSamples);
    }
    const {releaseUs} = this.#identity(row);
    let safe = null;
    const alone = [...this.#rows.values()].every(other => other === row || other.source !== source);
    const canRetry = !released(row) && row.granted && row.session && Number.isFinite(atUs) && alone;
    if (source.render && canRetry && row.promoted && row.interruptedUs === null) {
      const start = Math.max(checkpoint?.first ?? first, range.first);
      const endFrame = frameAt(source, end - 1) + 1;
      const stampState = source.stampProof.state(frameAt(source, start), endFrame);
      if (!this.#renderProofFailure(row, {first: start, end, endFrame}, stampState)) safe = {first: start, end};
    } else if (!source.render && this.#clock && canRetry && !this.#openingMissing(row)) {
      const {lower, upper} = this.#clock;
      const start = Math.max(checkpoint?.first ?? first, row.lateFirst ?? 0,
        boundary(source, row.pressUs, row.nativePressUs, lower));
      const limit = Math.min(end, cut(source, atUs, upper));
      if (this.#covered(source, start, limit, row)) safe = {first: start, end: limit};
    }
    // Nothing durable while the turn holds only digital silence (lead ruling on R11), and the
    // first checkpoint has sound in what recovery would offer (lead ruling on R39 4).
    if (!checkpoint && (!hasSound(source, first, end) || safe && !hasSound(source, safe.first, safe.end))) return;
    if (checkpoint && checkpoint.end === end && checkpoint.releaseUs === releaseUs
      && checkpoint.session === row.session && checkpoint.granted === row.granted
      && checkpoint.safe?.first === safe?.first && checkpoint.safe?.end === safe?.end) return;
    if (!checkpoint && end === first) return;
    const checkpointRevision = ++row.checkpointRevision;
    const rolloverReset = row.checkpointReset === true;
    row.checkpointReset = false;
    row.writing = {checkpointRevision, first: checkpoint?.first ?? first, end, releaseUs,
      session: row.session, granted: row.granted, safe};
    effects.push({type: "checkpoint", ...this.#identity(row), epoch: source.epoch, revision: checkpointRevision,
      ...(row.segmentCount > 0 ? {segmentCount: row.segmentCount} : {}),
      ...(row.latched ? {latched: true} : {}),
      ...(rolloverReset ? {rolloverReset: true} : {}),
      pressUs: row.pressUs, nativePressUs: row.nativePressUs, nativeReleaseUs: row.nativeReleaseUs, granted: row.granted, safe,
      retryProved: safe !== null, raw: {first, end, pcm: readRange(source, first, end)}});
  }

  #settleOutcome(row, range, outcome, effects, atDeadline = false) {
    const source = row.source;
    const rows = [...this.#rows.values()].filter(other => other.source === source);
    const position = rows.indexOf(row), priorPending = source.render && position > 0;
    const next = rows[position + 1];
    let right = next && this.#range(next);
    let successorFirst = source.render
      ? next ? next.pressSample ?? renderPressCut(source, next.pressFrames) : null
      : right?.coreFirst ?? null;
    // The next press starts at the same place in its own range: what was said before it stays here.
    const heardBefore = source.render && successorFirst !== null ? nativePressFloor(next) : 0;
    if (heardBefore) successorFirst = Math.max(successorFirst, renderRawCut(source, heardBefore));
    const successorFrame = source.render && next ? next.pressSample !== null
      ? right && frameAt(source,right.first) : successorFirst !== null ? next.pressFrames.frameLow : null : null;
    const endMapping = released(row) ? row.endFrames : row.interruptFrames;
    const finalInvalid = mapping => mapping && !mapping.mappingPending && !validMapping(source, mapping);
    const bothUnmapped = source.render && next && finalInvalid(endMapping) && finalInvalid(next.pressFrames);
    let nativeCut = null, nativeWait = false, nativeSilent = null, handOff = null;
    if (!source.render && outcome === "send" && right && (next.interruptedUs === null || released(next))) {
      if (row.draftAtCut) nativeCut = Math.max(
        boundary(source, row.releaseUs, row.nativeReleaseUs, this.#clock.lower),
        boundary(source, next.pressUs, next.nativePressUs, this.#clock.lower));
      else if (range.end > right.coreFirst && !row.resolveAlone && !next.draftAtCut) {
        const eligible = released(next) && next.promoted && next.granted;
        const proof = eligible ? this.#splitProof(row, range, next, right, effects) : null;
        nativeWait = !eligible || proof === null;
        if (proof === true) nativeCut = Math.max(range.first, right.coreFirst);
        else if (proof === false) {
          for (const [hold, own] of [[row,range],[next,right]]) {
            const continuity = this.#continuity(hold,own.first,own.end ?? source.count);
            if (own.width > MANUAL_MARGIN_US) continuity.continuity = "unconfirmed";
            hold.nativeAssignment = {continuity};
          }
          const paced = next.releaseUs !== null ? this.#pacedEnd(next, source, next.releaseUs, right.end) : -Infinity;
          const pairEnd = Math.min(source.count, Math.max(range.end, right.end ?? source.count, paced));
          if (!hasSound(source, Math.min(range.first,right.first), pairEnd)) nativeSilent = {
            end:pairEnd, unproved:!right.end || Math.max(range.end,right.end) > source.count
              || !range.startProved || !right.startProved
              || [row,next].some(r=>lossy(this.#continuity(r,range.first,pairEnd)))
              || this.#gapped(source,range.first,pairEnd)};
        }
      }
    }

    const afterCommit = next && outcome === "sent" ? this.#range(next, range.end) : right;
    if (!source.render && outcome === "sent" && next && next.nativePressUs === null
      && next.lateFirst === null && next.owner === row.owner
      && next.pressUs >= releaseInPage(row, this.#clock.lower)
      && next.pressUs - releaseInPage(row, this.#clock.lower) < Math.max(this.#marginUs(), 1)
      && afterCommit && (row.resolveAlone || afterCommit.first >= range.end)) handOff = range.end;
    let copy = nativeCopyRange(row, range);
    if (source.raw && next && (outcome === "send" || outcome === "sent")) {
      const end = rows.slice(position + 1).reduce((end, later) => Math.min(end, nativeLaterPressCut(later)), copy.end);
      if (end < copy.end) copy = {...copy, first:Math.min(copy.first, end), end};
    }
    const assigned = ownership({render:source.render, ...copy, endFrame:source.render ? frameAt(source,copy.end) : null,
      frontier:source.frontier, outcome, priorPending,
      successorFirst, successorFrame, bothUnmapped, nativeCut, nativeWait, nativeSilent, handOff});
    if (assigned.wait) return null;
    if (assigned.silentPair) {
      for (const hold of [row,next]) {
        if (assigned.silentPair.unproved) this.#unproved(hold,assigned.silentPair.end,effects);
        else this.#silent(hold,assigned.silentPair.end,effects);
      }
      return null;
    }
    if (assigned.card) {
      const target = frameTarget(source, next.endFrames, next.releaseUs, nativeReadEnd(source, next.rawReleaseOrdinal));
      if (next.endFrames?.mappingPending && !atDeadline) return null;
      if (!released(next) || !target?.delivered && !source.stopped && !source.ended) return null;
      const following = rows[position + 2];
      const opening = following ? this.#range(following)?.first : null;
      const end = Math.min(target?.end ?? source.count, opening ?? source.count);
      right ??= {first:range.first,end};
      this.#renderOverlap(row, {...range,end:Math.min(range.end,end)}, next, {...right,end:Math.min(right.end,end)}, effects);
      return null;
    }
    if (next && assigned.successorOpening !== null) next.assignedFrame = assigned.successorOpening;
    if (outcome === "sent" && assigned.handOff !== null) next.lateFirst = assigned.handOff;
    if ((!source.render || outcome !== "send") && row.draftAtCut && next && assigned.end < range.end) effects.push({
      type:"diagnostic",name:"capture.composer_end_set_by_successor",id:row.id,successor:next.id,
      end:assigned.end,widestEnd:range.end});
    return assigned;
  }

  #commitCut(row, revision, effects, memoryOnly) {
    const proposal = row?.proposal;
    if (!proposal || revision !== proposal.revision || revision !== this.#revision) return;
    const source = row.source;
    const copy = nativeCopyRange(row, proposal);
    if (copy.first !== proposal.first || copy.end !== proposal.end) {
      row.proposal = null;
      return;
    }
    const assigned = this.#settleOutcome(row, copy, memoryOnly ? "unsent" : "sent", effects);
    if (!assigned) return;
    const {first, end} = assigned;
    if (!memoryOnly) {
      source.published = {...proposal, owner: row.owner,
        releaseUs: source.render ? row.releaseUs : releaseInPage(row, this.#clock.lower)};
    }
    source.frontier = end;
    this.#rows.delete(row.id);
    effects.push({type: "diagnostic", name: "capture.continuity", ...proposal.report});
    if (memoryOnly) {
      const prefix = proposal.coldPrefixSamples ? recoveredColdPrefix(row, first, end, row.releaseUs)?.pcm : null;
      const body = readRange(source, first, end);
      const pcm = prefix?.length ? new Int16Array(prefix.length + body.length) : body;
      if (prefix?.length) {
        pcm.set(prefix, 0);
        pcm.set(body, prefix.length);
      }
      effects.push({type: "draft", ...this.#identity(row), first, end,
        disposition: "unsent-complete", granted: true, memoryOnly: true,
        ...(row.segmentCount > 0 ? {segmentCount: row.segmentCount} : {}),
        ...(row.latched ? {latched: true} : {}),
        pcm});
    } else effects.push({type: "sealed", ...this.#identity(row), ...proposal});
  }

  // A press inside the stop's margin starts where the turn before it ended (v61's
  // BOUNDARY_MARGIN_MS): what neither gesture owns opens it instead of being dropped.
  // The stop margin's ownership window, on both producers apart from the render tail (R48 3).
  #marginUs() {
    return MANUAL_MARGIN_US + MARGIN_FRAME_US;
  }

  #quarantine(pair) {
    if (this.#quarantines.size >= MAX_ROWS) this.#releaseCard(this.#quarantines.keys().next().value);
    for (const row of [pair.a, pair.b]) {
      this.#rows.delete(row.id);
      this.#quarantines.set(row.id, pair);
    }
  }

  #releaseCard(id) {
    const pair = this.#quarantines.get(id);
    if (!pair) return;
    this.#quarantines.delete(pair.a.id);
    this.#quarantines.delete(pair.b.id);
  }

  #cancelQuarantine(id, effects) {
    const pair = this.#quarantines.get(id);
    if (!pair || pair.render) return;
    const {a, b, parts} = pair;
    this.#releaseCard(id);
    const other = a.id === id ? b : a;
    const {source, pressUs, nativePressUs, releaseUs, nativeReleaseUs} = other;
    const clock = pair.clock;
    const safeStart = boundary(source, pressUs, nativePressUs, clock.lower);
    const safeEnd = boundary(source, releaseUs, nativeReleaseUs, clock.upper);
    for (const part of parts) {
      if (part.candidates.includes(id)) continue;
      const first = Math.max(part.first, safeStart);
      const end = Math.min(part.end, safeEnd);
      if (first < end) effects.push({type: "draft", ...this.#identity(other), first, end,
        disposition: "unsent-incomplete", pcm: part.pcm.slice(first - part.first, end - part.first)});
    }
    effects.push({type: "discarded", id, ids: [a.id, b.id]});
  }

  #cancel(row, atUs, effects, reason, mapping) {
    const {source} = row;
    if (source?.render) {
      const start = row.pressSample ?? renderPressCut(source, row.pressFrames) ?? (source.frames[0]?.first ?? 0);
      const pressRawFirst = Number.isSafeInteger(row.coldRawFirst)
        ? row.coldRawFirst : nativeReadEnd(source, row.rawPressOrdinal);
      const rawReadFirst = source.raw ? row.pressSample === null
        ? pressRawFirst : nativeRawBoundary(row, start) ?? 0 : 0;
      const endUs = atUs ?? source.raw?.tail?.readNow?.() ?? row.deliveredUs;
      const rawEndUs = Math.min(row.releaseUs ?? Infinity, row.interruptedUs ?? Infinity, endUs ?? Infinity);
      source.erasures.push({key:++this.#erasureSequence, pressUs:row.pressUs, first:start, next:start,
        ...(source.raw ? {rawFirst:nativeRawBoundary(row, start, row.assignedFrame ?? row.pressFrames?.frameLow, true) === null
          ? {frame:row.assignedFrame ?? row.pressFrames?.frameLow, before:Math.max(nativeReadEnd(source, row.rawPressOrdinal), source.raw.retainedThrough ?? 0)}
          : Math.max(nativeRawBoundary(row, start), nativeReadEnd(source, row.rawPressOrdinal), source.raw.retainedThrough ?? 0),
          rawReadFirst, rawEnd:nativeTailBoundary(source, rawEndUs), rawEndUs,
          releaseSample:row.releaseSample} : {}),
        mapping:mapping ?? {epoch:source.frameEpoch, sourceEpoch:source.sourceEpoch,
          frameLow:frameAt(source, start), lowerKnown:true, mappingValid:false, mappingPending:true}, successor:null});
    } else if (source) {
      // The turn pressed before this one keeps its whole cut, latency allowance included: the
      // erased span starts after it.
      const prior = [...this.#rows.values()].filter(other => other !== row && other.source === source
        && other.pressUs <= row.pressUs).at(-1) ?? null;
      source.omissions.push({startUs: row.pressUs, nativeStartUs: row.nativePressUs, endUs: atUs, prior});
    }
    this.#rows.delete(row.id);
    if (reason === "sender_not_ready") {
      effects.push({type: "not-recorded", ...this.#identity(row), reason});
    } else effects.push({type: "discarded", id: row.id});
  }

  // A turn of only digital silence is neither kept nor sent (spec decisions, 2026-11-26,
  // push-to-talk enable): the page says no sound reached the microphone.
  #silent(row, end, effects) {
    if (row.source.render && this.#rows.has(row.id)) {
      const assigned = this.#settleOutcome(row, {...this.#range(row),end}, "unsent", effects);
      if (!assigned) return;
      end = assigned.end;
    }
    const frameClock = row.source.render ? this.#stampRange(row, true).frameClock : null;
    this.#rows.delete(row.id);
    row.source.frontier = Math.max(row.source.frontier, end);
    const identity = this.#identity(row);
    effects.push({type: "not-recorded", ...identity, reason: "no_sound",
      heldUs: Number.isFinite(row.pressUs) && Number.isFinite(identity.releaseUs) ? identity.releaseUs - row.pressUs : null,
      ...(frameClock ? {frameClock, ...renderEnableReport(renderEnableOpening(row), row.source.rate)} : {})});
  }

  // Zeros whose range is not proved (loss evidence, no clock, a range that is not the hold's)
  // say nothing about the microphone: capture failed and nothing is kept.
  #unproved(row, end, effects) {
    if (row.source.render && this.#rows.has(row.id)) {
      const assigned = this.#settleOutcome(row, {...this.#range(row),end}, "unsent", effects);
      if (!assigned) return;
      end = assigned.end;
    }
    const frameClock = row.source.render ? this.#stampRange(row, true).frameClock : null;
    this.#rows.delete(row.id);
    row.source.frontier = Math.max(row.source.frontier, end);
    effects.push({type: "not-recorded", ...this.#identity(row), reason: "unproved_capture",
      ...(frameClock ? {frameClock} : {})});
  }

  #draft(row, atUs, effects, {continuity = null, proved = null, reason = null, composer = false} = {}) {
    if (!nativeOpeningKnown(row)) {
      this.#rows.delete(row.id);
      effects.push({type:"not-recorded",...this.#identity(row),reason:"unproved_capture"});
      return;
    }
    const rowsForSource = [...this.#rows.values()].filter(other => other.source === row.source);
    if (row.source?.render && rowsForSource.indexOf(row) > 0) {
      row.terminalRequest = {atUs, options:{continuity, proved, reason, composer}};
      return;
    }
    const atDeadline = reason === "deadline";
    const {source, pressUs, nativePressUs, releaseUs, nativeReleaseUs} = row;
    const clock = this.#clock;
    reason ??= row.faultReason ?? null;
    if (lossy(row.nativeAssignment?.continuity)) continuity ??= row.nativeAssignment.continuity;
    if (source?.render && reason === "deadline"
      && [row.pressFrames, row.endFrames, row.interruptFrames].some(mapping => mapping?.mappingPending)) reason = "frame_mapping_unknown";
    composer ||= Boolean(row.draftAtCut);
    const lateSource = source && this.#openingMissing(row);
    if (lateSource) {
      if (!row.replayed) reason = "late_source";
      if (source.render) continuity ??= {continuity: "unconfirmed", gaps: 0, discardedFrames: null};
    }
    if (!source?.render) this.#rows.delete(row.id);
    const disposition = released(row) && !row.draftAtCut ? "unsent-incomplete" : "unsent-partial";
    if (!source?.frames.length && !source?.raw?.tail) {
      this.#rows.delete(row.id);
      if (row.segmentCount > 0) {
        effects.push({type: "draft", ...this.#identity(row), first: row.segmentStart ?? 0, end: row.segmentStart ?? 0,
          granted: row.granted === true, disposition, reason, continuity: continuity?.continuity ?? "unverified",
          segmentCount: row.segmentCount,
          ...(row.latched ? {latched: true} : {}),
          ...(row.segmentFault ? {segmentFault: row.segmentFault} : {}),
          pcm: new Int16Array(0)});
        return;
      }
      effects.push({type: "not-recorded", ...this.#identity(row), reason: "unproved_capture"});
      return;
    }
    if (source.render) {
      source.rate ??= source.raw?.tail ? CAPTURE_RATE : null;
      const range = this.#range(row);
      if (range?.enableOpening && !range.enableOpening.proved) {
        reason ??= range.enableOpening.late ? "late_source" : "unproved_capture";
      }
      const stamp = this.#stampRange(row, true);
      let first = Math.max(source.frames[0]?.first ?? source.count, proved?.first ?? range?.first ?? 0);
      const mapping = released(row) ? row.endFrames : row.interruptFrames;
      const wideMapping = [row.pressFrames, mapping].some(value => mappingTooWide(source, value));
      if (wideMapping) reason = "frame_mapping_wide";
      const target = frameTarget(source, mapping, row.releaseUs ?? row.interruptedUs, nativeReadEnd(source, row.rawReleaseOrdinal));
      if ((target?.counterPending || range?.counterPending) && !row.faultReason && !rawLossIn(row, first, source.count)
        && (reason === null || reason === "deadline" || reason === "idle-timeout" || reason === "source_ended")) {
        reason = "native_counter_pending";
      }
      let end = Math.min(source.count, proved?.end ?? range?.end ?? target?.end ?? source.count);
      const assigned = this.#settleOutcome(row, {first,end}, "unsent", effects, atDeadline);
      if (!assigned) return;
      ({first,end} = assigned);
      const rows = [...this.#rows.values()].filter(other => other.source === source);
      const successor = rows[rows.indexOf(row)+1];
      const retained = nativeTailForTurn(row, first, end, atUs, successor, Boolean(proved || range?.endProved));
      const recovered = recoveredParts(row, first, end, atUs, successor);
      const pcm = first < end ? readRange(source, first, end) : new Int16Array(0);
      const kept = retained || recovered.length ? new Int16Array(pcm.length + (retained?.pcm.length ?? 0)
        + recovered.reduce((length, part) => length + part.pcm.length, 0)) : pcm;
      let cursor = first, offset = 0;
      for (const part of recovered) {
        kept.set(pcm.subarray(cursor-first,part.at-first),offset);
        offset += part.at-cursor;
        kept.set(part.pcm,offset);offset += part.pcm.length;cursor = part.at;
      }
      kept.set(pcm.subarray(cursor-first),offset);offset += Math.max(0,end-cursor);
      if (retained) kept.set(retained.pcm,offset);
      const manual = row.pressSample === null;
      const losses = soundingLosses(source);
      let unsure = continuity?.continuity === "unconfirmed";
      if (unsure && reason === "producer_drop") unsure = !!source.raw?.tailFenced || !rawCounterCovers(source, end);
      if (source.nativeFrames) {
        const firstFrame = manual ? row.assignedFrame ?? row.pressFrames?.frameLow ?? frameAt(source, first)
          : frameAt(source, first);
        const low = first > (range?.first ?? first) ? Math.max(firstFrame, frameAt(source, first)) : firstFrame;
        const high = end < (range?.end ?? source.count) ? frameAt(source, end) : target?.frame ?? frameAt(source, end);
        const tailLoss = retained?.missingSamples > 0 || retained && rawTailLossIn(source.raw, retained.first, retained.end);
        unsure ||= tailLoss;
        const producerLoss = recovered.length > 0 || tailLoss
          || rawLossIn(row, first, end) || renderLossIn(row, first, end)
          || (manual || row.releaseSample === null && row.releaseUs !== null) && frameLossIn(source, low, high);
        reason = nativeDraftReason(row, reason, producerLoss);
        if (producerLoss) continuity = {continuity:"unconfirmed", gaps:0, discardedFrames:null};
      }
      this.#rows.delete(row.id);
      const complete = !wideMapping && !lateSource && range !== null && target && (target.delivered || silentUntilCut(row))
        && stamp.state === "none"
        && (source.cutoffFrames === undefined || validMapping(source, source.cutoffFrames)
          && target.frame <= source.cutoffFrames.frameLow)
        && !unsure && !renderLossIn(row, first, end, losses) && !rawLossIn(row, first, end)
        && (!manual || validMapping(source, row.pressFrames)
          && !frameLossIn(source, row.pressFrames.frameLow, target.frame,
            range.enableOpening?.proved ? range.enableOpening : null, losses));
      if (!(row.segmentCount > 0) && kept.length && !(source.raw ? kept.some(sample => sample !== 0) : hasSound(source, first, end))) {
        if (complete) this.#silent(row, end, effects);
        else this.#unproved(row, end, effects);
      } else if (kept.length || retained?.leadingUnknown || retained?.trailingUnknown || retained?.missingTailSamples || row.segmentCount > 0) {
        if (retained?.trailingUnknown && successor) {
          const index = successor.pressSample ?? renderPressCut(source, successor.pressFrames);
          if (index !== null && nativeRawBoundary(successor, index, successor.assignedFrame ?? successor.pressFrames?.frameLow, true) === null) {
            successor.nativeAssignment = {...successor.nativeAssignment, leadingUnknown:true};
          }
        }
        source.frontier = end;
        const claimed = Math.max((retained?.end ?? 0) + (retained?.missingTailSamples ?? 0), ...recovered.map(part => part.first+part.pcm.length));
        if (claimed) source.raw.retainedThrough = Math.max(source.raw.retainedThrough ?? 0, claimed);
        const bound = target && validMapping(source, mapping) && (!source.raw || target.delivered) ? {overrunBoundUs:
          (target.frame - mapping.frameLow) * SECOND_US / source.rate} : {};
        const missingPcm = missingPcmRanges(row, first, end, recovered);
        if (retained?.missingSamples) {
          const at = kept.length-retained.pcm.length;
          missingPcm.push({first:at, end:at, undeliveredSamples:retained.missingSamples});
        }
        if (retained?.missingTailSamples) missingPcm.push({first:kept.length, end:kept.length, undeliveredSamples:retained.missingTailSamples});
        if (retained?.leadingUnknown || row.nativeAssignment?.leadingUnknown) missingPcm.unshift({first:0, end:0, unknown:true});
        if (retained?.trailingUnknown) missingPcm.push({first:kept.length, end:kept.length, unknown:true});
        const keptFirst = recovered[0]?.at === first ? recovered[0].first
          : !pcm.length && retained ? retained.first
          : source.raw && pcm.length && source.raw.cancelledThrough === relayIndexAt(source, first) ? source.raw.cancelledThrough : first;
        effects.push({type: "draft", ...this.#identity(row), first:keptFirst, end:keptFirst + kept.length, granted: row.granted === true,
          ...(row.segmentCount > 0 ? {segmentCount: row.segmentCount} : {}),
          ...(row.latched ? {latched: true} : {}),
          ...(row.segmentFault ? {segmentFault: row.segmentFault} : {}),
          frameClock:stamp.frameClock,
          ...renderEnableReport(range?.enableOpening, source.rate),
          reason: reason ?? (manual && !validMapping(source, row.pressFrames) || !validMapping(source, mapping) ? "frame_mapping_unknown" : null),
          disposition, continuity: missingPcm.length ? "unconfirmed" : continuity?.continuity ?? "unverified",
          ...(source.raw ? {rawCapture:{rate:source.raw.rate, firstTimestampUs:source.raw.firstTimestampUs,
            lastTimestampUs:source.raw.lastTimestampUs, discardedFrames:source.raw.tail?.discardedFrames ?? source.raw.discardedFrames,
            timestampRealm:source.raw.timestampRealm, realmTransitions:source.raw.realmTransitions}} : {}),
          ...bound, missingPcm, pcm:kept});
      } else effects.push({type: "not-recorded", ...this.#identity(row), reason: "unproved_capture"});
      return;
    }
    if (!clock) {
      this.#rows.delete(row.id);
      // Without a clock, frames received after the press may all have been captured before it:
      // zeros here prove nothing about the hold, so they are never `no_sound`.
      const first = Math.max(source.frontier, source.frames[0].first, row.checkpoint?.first ?? 0);
      const end = source.count;
      if (end <= row.armedCount || !hasSound(source, first, end)) {
        effects.push({type: "not-recorded", ...this.#identity(row), reason: "unproved_capture"});
      } else if (first < end && !source.omissions.length) {
        source.frontier = end;
        effects.push({type: "draft", ...this.#identity(row), disposition, reason, granted: false,
          raw: {first, end, pcm: readRange(source, first, end)}});
      } else effects.push({type: "not-recorded", ...this.#identity(row), reason: "unproved_capture"});
      return;
    }
    // A publication that never reached the wire can still have a proved cut. A composer draft keeps
    // everything from the earliest sample the press can map to through the latest the click can map
    // to plus the allowance: nothing said before the click is lost, at the cost of an overrun up to
    // the clock's width plus the allowance.
    // Every fallback keeps what the turn's own range holds: its assigned start and its
    // discontinuity-aware end (R48 2).
    // A hold the page interrupts, or one still held at its deadline, follows the one draft rule, as
    // a composer draft does: from the earliest sample its press can map to through the latest its
    // hide or deadline can, plus the allowance.
    const wide = composer || row.interruptedUs !== null || !released(row);
    const range = wide ? null : this.#range(row);
    const first = proved?.first ?? Math.max(source.frontier, source.frames[0].first,
      row.lateFirst ?? boundary(source, pressUs, nativePressUs, clock.upper));
    const draftEndUs = releaseUs ?? row.interruptedUs ?? atUs;
    const mappedEnd = range?.end ?? boundary(source, draftEndUs, nativeReleaseUs, clock.lower - PROCESSOR_END_LATENCY_US);
    const candidateEnd = proved?.end ?? Math.min(source.count, Math.max(mappedEnd, this.#stall(row, draftEndUs)?.end ?? -Infinity));
    const assigned = this.#settleOutcome(row, {first,end:candidateEnd}, "unsent", effects);
    if (!assigned) return;
    const end = assigned.end;
    if (lateSource) {
      const report = this.#continuity(row, first, end, atUs);
      continuity = {...(continuity ?? report), continuity: "unconfirmed",
        ...greaterGapReport(continuity, report)};
    }
    this.#rows.delete(row.id);
    // Silence needs both requested edges, unclamped, inside what was captured (R46 1); the
    // allowance past the release is best effort, so it is not asked for (ruling (ii)).
    const endUs = releaseUs ?? atUs;
    const askedEnd = proved?.end ?? (Number.isFinite(endUs) || nativeReleaseUs !== null
      ? boundary(source, endUs, nativeReleaseUs, clock.lower) : Infinity);
    const edges = (proved !== null || this.#startProved(row, source)) && askedEnd <= source.count;
    if (!(row.segmentCount > 0) && this.#covered(source, first, end, row) && !hasSound(source, first, end)) {
      if (!edges || lossy(continuity ?? this.#continuity(row, first, end, atUs)) || this.#gapped(source, first, end)) {
        this.#unproved(row, end, effects);
      } else this.#silent(row, end, effects);
    } else if (this.#covered(source, first, end, row)) {
      if (continuity) effects.push({type: "diagnostic", name: "capture.continuity", ...continuity});
      // A sounded draft keeps what its frames' own pacing places by the end, past any label jump
      // (R48 2), short of a later press. One whose labels jumped past that pacing has no proved
      // mapping, so no bound; otherwise its overrun is the clock's width plus the allowance (R32 iii).
      const paced = this.#pacedEnd(row, source, draftEndUs, end, first);
      const kept = proved && proved === row.proposal ? end : Math.max(end, paced);
      const boundUs = draftEndUs - clock.lower + PROCESSOR_END_LATENCY_US;
      let envelope = -Infinity;
      let pendingRise = false;
      const beyondBound = source.anchors.some(({first: frame, atUs: stamp}, i) => {
        const drift = stamp - frame * SECOND_US / source.rate;
        if (frame >= first && frame < kept && envelope !== -Infinity
          && drift - envelope > PROCESSOR_END_LATENCY_US
          && (source.count - frame) * SECOND_US / source.rate < REBUFFER_BURST_US && !source.ended) pendingRise = true;
        envelope = Math.max(envelope, drift);
        const limit = Math.min(kept, source.anchors[i + 1]?.first ?? source.count);
        return limit > Math.max(first, frame) && stamp + (limit - 1 - frame) * SECOND_US / source.rate > boundUs;
      });
      const overrun = nativeReleaseUs === null && Number.isFinite(draftEndUs) && (paced === -Infinity || row.nativeAssignment?.continuity.discardedFrames > 0) && !beyondBound && !pendingRise
        ? {overrunBoundUs: clock.width + PROCESSOR_END_LATENCY_US} : {};
      effects.push({type: "draft", ...this.#identity(row), first, end: kept, granted: row.granted === true, reason,
        ...(row.segmentCount > 0 ? {segmentCount: row.segmentCount} : {}),
        ...(row.latched ? {latched: true} : {}),
        ...(row.segmentFault ? {segmentFault: row.segmentFault} : {}),
        disposition, continuity: continuity?.continuity, ...overrun, pcm: readRange(source, first, kept)});
      source.frontier = kept;
    } else effects.push({type: "not-recorded", ...this.#identity(row), reason: "unproved_capture"});
  }

  // A render source needs live audio while any turn on it is open, released turns included:
  // their tail runs to R + T. The page may disable a push-to-talk track only on live false,
  // so a release never turns the tail into disabled-track zeros.
  #signalLive(effects) {
    for (const source of this.#sources.values()) {
      if (!source.render) continue;
      const live = [...this.#rows.values()].some(row => row.source === source);
      if (live !== source.live) {
        source.live = live;
        // The input revision it reflects: a page that has recorded a newer input (a press
        // the ledger has not read yet) keeps the track on.
        effects.push({type: "capture-live", source: source.id, live, revision: this.#revision});
      }
    }
  }

  // A cancelled or refused press's audio is zeroed in the ring once no pending turn can
  // still own it; everything a committed turn holds (up to the frontier) stays.
  #erase(source, effects) {
    source.erasures = source.erasures.filter(erasure => {
      const readEnd = source.raw ? nativeErasureReadEnd(erasure, source) : null;
      if (readEnd !== null) erasure.rawEnd = readEnd;
      const {mapping, successor} = erasure;
      const successorFirst = successor ? successor.pressSample ?? renderPressCut(source, successor.pressFrames) : null;
      const high = validMapping(source, mapping) ? mapping.frameHigh : null;
      if (high !== null) source.cancelFloorFrame = Math.max(source.cancelFloorFrame, high);
      const final = erasure.expired || source.ended;
      if (final && high === null) {
        erasure.privacyHigh = frameAt(source, erasure.deadlineEnd ?? source.count);
        source.cancelFloorFrame = Math.max(source.cancelFloorFrame, erasure.privacyHigh);
      }
      const bound = high === null ? null : frameCut(source, high);
      const low = renderPressCut(source, mapping) ?? erasure.first;
      const last = source.blocks.at(-1);
      const deliveredHigh = last ? last.firstFrame + last.length : 0;
      erasure.waiting = !source.ended && (high === null ? !erasure.expired : deliveredHigh < high);
      let end = high !== null ? bound : final ? erasure.deadlineEnd ?? source.count : low;
      if (successor) end = Math.min(end, successorFirst ?? erasure.first);
      const intendedEnd = end;
      // A still-pending earlier hold keeps its PCM until it has copied its outcome.
      for (const row of this.#rows.values()) if (row.source === source) {
        end = Math.min(end, this.#range(row)?.first ?? erasure.first);
      }
      if (erasure.rawFirst && typeof erasure.rawFirst === "object") {
        erasure.rawReadFirst ??= erasure.rawFirst.before;
        const boundary = nativeFrameBoundary(source, erasure.rawFirst.frame, true);
        if (boundary !== null) erasure.rawFirst = Math.max(boundary, erasure.rawFirst.before, source.raw?.retainedThrough ?? 0);
      }
      const from = Math.max(erasure.next, source.frontier);
      if (from < end) {
        const rawFirst = typeof erasure.rawFirst === "object" ? erasure.rawFirst.before : erasure.rawFirst;
        const rawEnd = nativeErasureEnd(erasure, source);
        const eraseFirst = source.raw && rawEnd ? Math.max(from, renderRawCut(source, rawFirst)) : from;
        const eraseEnd = source.raw ? rawEnd ? Math.min(end, renderRawCut(source, rawEnd)) : from : end;
        for (const frame of source.frames) {
          const a = Math.max(eraseFirst, frame.first), b = Math.min(eraseEnd, frame.first + frame.pcm.length);
          if (a < b) frame.pcm.fill(0, a - frame.first, b - frame.first);
        }
        effects.push({type:"erase", source:source.id, first:from, end});
      }
      const rawReadFirst = erasure.rawReadFirst ?? erasure.rawFirst;
      if (readEnd > rawReadFirst) {
        let low = rawReadFirst;
        for (const row of this.#rows.values()) {
          if (row.source !== source || row.releaseSample === null || !nativePrecedesErasure(row, erasure)) continue;
          low = Math.max(low, nativeRawBoundary(row, row.releaseSample) ?? low);
        }
        for (const frame of source.frames) for (const part of frame.recovered ?? []) {
          const a = Math.max(part.first, low), b = Math.min(part.first + part.pcm.length, readEnd);
          if (a < b) part.pcm.fill(0, a - part.first, b - part.first);
        }
      }
      erasure.next = Math.max(erasure.next, end, source.frontier);
      const pendingPredecessor = source.raw && nativeErasureEnd(erasure, source)
        && (source.raw.retainedThrough ?? 0) < (typeof erasure.rawFirst === "object" ? erasure.rawFirst.before : erasure.rawFirst)
        && end <= intendedEnd
        && [...this.#rows.values()].some(row => row.source === source && !(row.priorCancels ?? []).includes(erasure)
          && nativePrecedesErasure(row, erasure) && (this.#range(row)?.first ?? erasure.first) <= intendedEnd);
      const keep = erasure.waiting || erasure.next < intendedEnd || nativeErasurePending(source, erasure) || pendingPredecessor;
      if (!keep && source.raw && nativeErasureEnd(erasure, source)) source.raw.cancelledThrough = Math.max(source.raw.cancelledThrough ?? 0, erasure.rawEnd);
      return keep;
    });
  }

  activeFloorProgress(sourceId) {
    const source = this.#sources.get(sourceId);
    if (!source?.rate) return null;
    for (const row of this.#rows.values()) {
      if (row.source !== source || !row.promoted || released(row) || row.interruptedUs !== null) continue;
      const range = this.#range(row);
      const start = row.segmentStart ?? range?.first ?? row.armedCount ?? 0;
      const current = Math.max(0, source.count - start);
      return {
        id: row.id,
        rate: source.rate,
        latched: row.latched === true,
        sampleOffset: row.totalSegmentSamples + current,
      };
    }
    return null;
  }

  // Seamlessly cut a finished bounded segment from a long latched click-to-talk
  // recording, freeing its earlier PCM from RAM while keeping the open row
  // contiguous at the exact next sample (zero gap, zero overlap).
  // Applies the same continuity/coverage proofs as ordinary publication before
  // committing or pruning any loss evidence, and preserves any recovered cold-start
  // prefix on segment 0.
  rolloverLatched(sourceId, segmentSamples) {
    if (!Number.isSafeInteger(segmentSamples) || segmentSamples <= 0) return null;
    const source = this.#sources.get(sourceId);
    if (!source?.rate) return null;
    const rowsOnSource = [...this.#rows.values()].filter(row => row.source === source);
    const row = rowsOnSource[0];
    if (!row || !row.promoted || !row.latched || !row.granted || row.segmentFault
      || released(row) || row.interruptedUs !== null) {
      return null;
    }
    const range = this.#range(row);
    const start = row.segmentStart ?? range?.first ?? null;
    if (start === null || start < (source.frames[0]?.first ?? 0)) return null;
    if (source.count - start < segmentSamples) return null;
    const cutEnd = start + segmentSamples;
    let coldPrefix = null;
    if (source.render) {
      const stamp = source.stampProof.runs.length ? this.#stampRange(row) : {state: "none"};
      if (stamp.state === "failed") {
        row.segmentFault = "frame_stamp_no_catchup";
        return null;
      }
      if (stamp.state !== "none") return null;
      coldPrefix = row.segmentCount === 0 ? recoveredColdPrefix(row, start, cutEnd, null) : null;
      const problem = this.#renderProofFailure(
        row,
        {first: start, end: cutEnd, endMapping: null, endFrame: frameAt(source, cutEnd)},
        stamp.state,
        false,
        coldPrefix,
      );
      if (problem) {
        row.segmentFault = problem;
        return null;
      }
    } else {
      if (!this.#clock) return null;
      if (row.segmentCount === 0 && range?.startProved === false) {
        row.segmentFault = "late_source";
        return null;
      }
      if (!this.#covered(source, start, cutEnd, row) || this.#gapped(source, start, cutEnd)
        || lossy(this.#continuity(row, start, cutEnd))) {
        row.segmentFault = "producer_drop";
        return null;
      }
    }
    const bodyPcm = readRangeStrict(source, start, cutEnd);
    if (!bodyPcm || bodyPcm.length !== segmentSamples) {
      row.segmentFault = "producer_drop";
      return null;
    }
    const prefixPcm = coldPrefix?.pcm?.length ? coldPrefix.pcm : null;
    const pcm = prefixPcm ? new Int16Array(prefixPcm.length + bodyPcm.length) : bodyPcm;
    if (prefixPcm) {
      pcm.set(prefixPcm, 0);
      pcm.set(bodyPcm, prefixPcm.length);
    }
    const segmentIndex = row.segmentCount;
    row.segmentStart = cutEnd;
    row.segmentCount = segmentIndex + 1;
    row.totalSegmentSamples += pcm.length;
    row.coldStart = null;
    row.coldRenderOpening = null;
    row.checkpoint = null;
    row.writing = null;
    row.checkpointReset = true;
    source.frontier = Math.max(source.frontier, cutEnd);
    this.#pruneBefore(source, cutEnd);
    return {
      type: "segment-ready",
      ...this.#identity(row),
      groupId: row.id,
      segmentIndex,
      first: start,
      end: cutEnd,
      rate: source.rate,
      pcm,
    };
  }

  #pruneBefore(source, oldest) {
    let discard = 0;
    for (const frame of source.frames) {
      if (frame.first + frame.pcm.length > oldest) break;
      this.#bytes -= frame.pcm.byteLength
        + (frame.recovered ?? []).reduce((bytes, part) => bytes + part.pcm.byteLength, 0);
      discard++;
    }
    if (discard) source.frames.splice(0, discard);
    const first = source.frames[0]?.first ?? source.count;
    if (source.render) {
      source.renderLoss = source.renderLoss.filter(({at}) => at >= first);
      source.blocks = source.blocks.filter(block => block.first + block.length >= first);
      const physicalFirst = source.blocks[0]?.firstFrame ?? Infinity;
      source.missingBlocks = source.missingBlocks.filter(block => block.firstFrame + block.length >= physicalFirst);
      source.padding = source.padding.filter(block => block.firstFrame + block.length >= physicalFirst);
      if (source.raw) {
        const firstBlock = source.blocks.find(block => block.relayFirst !== undefined);
        const blockRawFirst = firstBlock ? Math.max(0, firstBlock.relayFirst - (firstBlock.sourceGap ?? 0)) : 0;
        const recoveredRawFirst = source.frames[0]?.recovered?.[0]?.first;
        const relayFirst = Number.isSafeInteger(recoveredRawFirst)
          ? Math.min(blockRawFirst, recoveredRawFirst) : blockRawFirst;
        source.raw.spans = source.raw.spans.filter(span => span.end > relayFirst);
        source.raw.losses = source.raw.losses.filter(loss => loss.end > relayFirst);
      }
    }
    const obsoleteAnchors = source.anchors.findLastIndex(anchor => anchor.first <= first);
    if (obsoleteAnchors > 0) source.anchors.splice(0, obsoleteAnchors);
    source.gaps = source.gaps.filter(at => at >= first);
    source.skips = source.skips.filter(skip => skip.first >= first);
    source.holes = source.holes.filter(hole => hole.first >= first);
  }

  #reclaim(effects) {
    for (const [id, source] of this.#sources) {
      if (source.render) this.#erase(source, effects);
      if ([...this.#rows.values()].some(row => row.source === source)) continue;
      // Once the page has frozen input (a park), the current source is released too when no turn needs it.
      if ((source !== this.#source || this.#frozen) && !source.releaseRequested) {
        source.releaseRequested = true;
        effects.push({type: "release-source", source: id});
      }
      if (source.render) {
        source.renderLoss = source.renderLoss.filter(({at}) => at >= (source.frames[0]?.first ?? source.count));
      }
      const reachUs = source.render ? RENDER_RING_US : IDLE_REACH_US;
      const oldest = Math.max(source.frontier, source.count - Math.ceil(source.rate * reachUs / SECOND_US));
      let discard = 0;
      for (const frame of source.frames) {
        if (!source.ended && frame.first + frame.pcm.length > oldest) break;
        this.#bytes -= frame.pcm.byteLength + (frame.recovered ?? []).reduce((bytes, part) => bytes+part.pcm.byteLength, 0);
        discard++;
      }
      if (discard) source.frames.splice(0, discard);
      const first = source.frames[0]?.first ?? source.count;
      if (source.render) {
        source.blocks = source.blocks.filter(block => block.first + block.length >= first);
        const physicalFirst = source.blocks[0]?.firstFrame ?? Infinity;
        source.missingBlocks = source.missingBlocks.filter(block => block.firstFrame + block.length >= physicalFirst);
        source.padding = source.padding.filter(block => block.firstFrame + block.length >= physicalFirst);
        if (source.raw) {
          const firstBlock = source.blocks.find(block => block.relayFirst !== undefined);
          const blockRawFirst = firstBlock ? Math.max(0, firstBlock.relayFirst - (firstBlock.sourceGap ?? 0)) : 0;
          const recoveredRawFirst = source.frames[0]?.recovered?.[0]?.first;
          const relayFirst = Number.isSafeInteger(recoveredRawFirst)
            ? Math.min(blockRawFirst, recoveredRawFirst) : blockRawFirst;
          source.raw.spans = source.raw.spans.filter(span => span.end >= relayFirst);
          source.raw.losses = source.raw.losses.filter(loss => loss.end >= relayFirst);
        }
      }
      const obsoleteAnchors = source.anchors.findLastIndex(anchor => anchor.first <= first);
      if (obsoleteAnchors > 0) source.anchors.splice(0, obsoleteAnchors);
      source.gaps = source.gaps.filter(at => at >= first);
      source.skips = source.skips.filter(skip => skip.first >= first);
      source.holes = source.holes.filter(hole => hole.first >= first);
      if (this.#clock) {
        const oldestPageUs = source.readEndUs + this.#clock.lower - IDLE_REACH_US;
        source.loss = source.loss.filter(loss => loss.until >= oldestPageUs);
      }
      if (source.ended && source !== this.#source) this.#sources.delete(id);
    }
  }
}
