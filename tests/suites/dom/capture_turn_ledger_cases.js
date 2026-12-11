(TurnLedger, InputJournal, seeds, sweep = true, labels = false) => {
  // All times in the oracle are expressed on a physical grid. Conversion to
  // microseconds happens only when building a stimulus for the ledger.
  const tick = 62.5;
  const id = "session";
  const threshold = 1200;
  // A processor end cut runs 20 ms past the release (turn-ledger.js PROCESSOR_END_LATENCY_US).
  const allowance = 320;
  const widths = [0, 1, 2, 8, 16, 64, 160, 320];
  const coverage = {lateTouch: 0, onTimeMouse: 0, onTimeKeyboard: 0, automatic: 0,
    legal: 0, overlap: 0, cancelled: 0, lifecycle: 0, missingClock: 0};
  if (labels) Object.assign(coverage, {burst: 0, missingFrame: 0, labelConflict: 0});

  // 10 ms frames whose labels are not on the sample count's grid. A WebAudio
  // destination stamps each 160-sample frame with Now() of the 128-sample push
  // that completes it, minus the backlog from earlier pushes
  // (webaudio_media_stream_source.cc DeliverRebufferedAudio), so a render burst
  // of several pushes moves labels off the grid in 8/6/4/2 ms steps. The fake
  // device stamps each buffer with its scheduled start and skips a late one
  // whole (fake_audio_worker.cc DoRead), so the labels after it jump 10 ms.
  // Twenty frames keep every label schedule read past releaseB + width.
  function frameLabels({kind, burst, phase, missing}) {
    const frames = [];
    if (kind === "missing") {
      for (let j = 0; j < 20; j++) if (j !== missing) frames.push({markerFirst: 160 * j, label: 160 * j});
      return frames;
    }
    const now = push => (Math.floor((push + phase) / burst) * burst - phase) * 128;
    let queued = 0;
    for (let push = 0; frames.length < 20; push++) {
      let delay = -queued;
      let available = queued + 128;
      while (available >= 160 && frames.length < 20) {
        frames.push({markerFirst: 160 * frames.length, label: now(push) + delay});
        delay += 160;
        available -= 160;
      }
      queued = available;
    }
    return frames;
  }

  function* schedules() {
    if (labels) {
      for (const seed of seeds) {
        let state = seed >>> 0;
        const random = n => {
          state ^= state << 13;
          state ^= state >>> 17;
          state ^= state << 5;
          return (state >>> 0) % n;
        };
        for (let i = 0; i < 2048; i++) {
          const burst = 2 + random(3);
          const width = widths[random(widths.length)];
          const config = {seed, i, kind: ["burst", "missing"][random(2)], mode: ["mouse", "key"][random(2)],
            width, gap: random(width + allowance + 18), lower: random(19) - 9, order: 1 + random(3), frame: 160,
            burst, phase: random(burst), missing: 3 + random(12)};
          const frames = frameLabels(config);
          const native = new Map(frames.flatMap(frame =>
            Array.from({length: 160}, (_, k) => [frame.markerFirst + k, frame.label + k])));
          yield {...config, frames, nativeOf: index => native.get(index)};
        }
      }
      return;
    }
    // Every native sample cut between release and release + 20 ms + allowance, including both endpoints.
    if (sweep) {
      for (let gap = 0; gap <= 320 + allowance; gap++) yield {mode: "late", width: 320, gap, lower: -3, order: 1, frame: 192};
    }
    for (const seed of seeds) {
      let state = seed >>> 0;
      const random = n => {
        state ^= state << 13;
        state ^= state >>> 17;
        state ^= state << 5;
        return (state >>> 0) % n;
      };
      for (let i = 0; i < 4096; i++) {
        const mode = ["late", "mouse", "key", "auto", "cancel", "lifecycle", "missing"][random(7)];
        const width = widths[random(widths.length)];
        yield {seed, i, mode, width, gap: random(width + allowance + (mode === "late" ? 1 : 18)),
          lower: random(19) - 9, order: random(4), frame: 280 + random(761)};
      }
    }
  }

  function stimulus(config) {
    const {mode, width, gap, lower, order, frame} = config;
    const pressA = 500;
    const releaseA = threshold;
    const pressB = releaseA + gap;
    const releaseB = 1900;
    const source = 1;
    const events = [];
    const add = (type, fields = {}, optional = false) => events.push({type, ...fields, optional});
    const arm = (row, press, delivery, late = false) => add(late ? "late-input" : "arm", {
      id: row, owner: "original", session: id, mode: mode === "auto" ? "auto" : "manual",
      pressUs: press * tick, deliveredUs: delivery * tick,
      input: late ? "touch" : mode === "key" ? "keyboard" : "mouse",
    });
    const grant = row => {
      add("promote", {id: row});
      add("policy", {id: row, granted: true});
    };
    const release = (row, at) => add("release", {id: row, atUs: at * tick});
    const barrier = at => add("input-barrier", {atUs: at * tick});
    const clock = () => add("evidence", {lowerUs: lower * tick, upperUs: (lower + width) * tick});
    add("attach", {source});
    if (order < 2 && mode !== "missing") clock();
    arm("A", pressA, pressA);
    if (order % 2 === 0) grant("A");
    if (mode !== "lifecycle") release("A", releaseA);
    const pair = ["late", "mouse", "key", "cancel"].includes(mode);
    if (pair && mode !== "late") {
      arm("B", pressB, pressB);
      grant("B");
      if (mode === "cancel") add("cancel", {id: "B", atUs: releaseB * tick});
      else release("B", releaseB);
    }
    if (mode === "lifecycle") add("interrupt", {atUs: releaseA * tick});
    const throughRelease = releaseA - lower;
    for (const frame of config.frames ?? []) {
      add("read", {source, rate: 16000, timestampUs: frame.label * tick, markerFirst: frame.markerFirst,
        size: 160, nativeEnd: frame.label + 160});
    }
    for (let first = 0; !config.frames && first < 2500;) {
      const limit = order === 0 && first < throughRelease ? throughRelease : 2500;
      const end = Math.min(limit, first + frame);
      add("read", {source, rate: 16000, timestampUs: first * tick, markerFirst: first, size: end - first});
      if (order === 0 && end === throughRelease) barrier(releaseA + width + 1);
      first = end;
    }
    if (order >= 2 && mode !== "missing") clock();
    if (order % 2 === 1) grant("A");
    barrier(releaseA + width);
    if (mode === "late") {
      barrier(releaseA + width + 1);
      add("commit", {id: "A"});
      arm("B", pressB, Math.max(releaseA + width, pressB) + 3, true);
      grant("B");
      release("B", releaseB);
    }
    barrier(releaseB + width + 1);
    add("commit", {id: "A"}, mode === "late");
    add("commit", {id: "B"});
    add("commit", {id: "A"}, true);
    add("commit", {id: "B"}, true);
    add("eof", {source});
    add("deadline", {id: "A", atUs: 2600 * tick});
    add("deadline", {id: "B", atUs: 2600 * tick});
    return {events, pressA, releaseA, pressB, releaseB};
  }

  function expected(config, bounds) {
    const {mode, width, lower} = config;
    const {pressA, releaseA, pressB, releaseB} = bounds;
    const markers = config.frames
      ? config.frames.flatMap(frame => Array.from({length: 160}, (_, k) => frame.markerFirst + k))
      : Array.from({length: 2500}, (_, index) => index);
    const native = config.nativeOf ?? (index => index);
    if (config.frames) {
      // Labels need not rise with the sample order. Per the design's grid rule a
      // world with offset o cuts at the first sample, in source order, whose own
      // native start plus o is at or after the event: core = [cut(P), cut(R)).
      const peak = [];
      for (const index of markers) peak.push(Math.max(peak.at(-1) ?? -Infinity, native(index)));
      const cutAt = t => {
        let low = 0;
        let high = peak.length;
        while (low < high) {
          const mid = (low + high) >> 1;
          if (peak[mid] >= t) high = mid;
          else low = mid + 1;
        }
        return low;
      };
      const required = (press, release) => {
        const owned = new Set();
        for (let offset = lower; offset <= lower + width; offset++) {
          for (let k = cutAt(press - offset); k < cutAt(release - offset); k++) owned.add(k);
        }
        return [...owned].sort((x, y) => x - y).map(k => markers[k] + 1);
      };
      const a = required(pressA, releaseA + allowance);
      const b = required(pressB, releaseB + allowance);
      return split(a, b, markers.map(index => index + 1));
    }
    const required = (press, release) => {
      const owned = [];
      for (const index of markers) {
        // Intersect the clock's offsets with the offsets that put this marker
        // inside the physical gesture. This oracle never computes a source cut.
        const firstOffset = Math.max(lower, press - native(index));
        const lastOffset = Math.min(lower + width, release - native(index) - 1);
        if (firstOffset <= lastOffset) owned.push(index + 1);
      }
      return owned;
    };
    const a = required(pressA, releaseA + allowance);
    const b = required(pressB, releaseB + allowance);
    if (mode === "late") {
      const first = a.at(-1) + 1;
      return {a, b: Array.from({length: b.at(-1) - first + 1}, (_, i) => first + i)};
    }
    if (mode === "auto") return {a: Array.from({length: a.at(-1)}, (_, i) => i + 1), b: []};
    // A hold the page interrupts: the one draft rule, as a release would be cut (lead, step 2b).
    if (mode === "lifecycle") return {a: [], b: [], draft: a};
    if (mode === "missing") return {a: [], b: [], raw: Array.from({length: 2500}, (_, i) => i + 1)};
    // A cancelled B erases only what is provably B's: A goes whole (lead's ruling on R7 item 4 (b)).
    if (mode === "cancel") return {a, b: []};
    return split(a, b, markers.map(index => index + 1));
  }

  // F-1 ruling: a press inside A's possible end splits A at B's earliest sample, and one inside
  // the stop's 100 ms margin (every gap generated here) starts where A ended; both are sent.
  function split(a, b, order) {
    if (!a.length || !b.length) return {a, b};
    if (b[0] <= a.at(-1)) return {a: a.filter(marker => marker < b[0]), b, split: true};
    return {a, b: order.slice(order.indexOf(a.at(-1)) + 1, order.indexOf(b.at(-1)) + 1)};
  }

  function run(events, config, want) {
    const ledger = new TurnLedger();
    const pendingEffects = [];
    const frameCallbacks = [];
    const journal = new InputJournal({post: event => pendingEffects.push(...ledger.accept(event)),
      requestFrame: callback => frameCallbacks.push(callback), timeOriginMs: 0});
    const proposals = new Map();
    const delivered = new Map();
    const terminal = new Set();
    const attempts = new Set();
    const presses = new Map();
    const releases = new Map();
    let kept = [];
    let draft = [];
    let raw = [];
    let late = 0;
    let lastFrameUs = -Infinity;
    let latestCaptureUs = -Infinity;
    let duplicateAttempt = false;
    const same = (a, b) => a.length === b.length && a.every((x, i) => x === b[i]);
    const native = config.nativeOf ?? (index => index);
    for (const event of events) {
      let input = event;
      if (event.type === "read") {
        input = {...event, pcm: Int16Array.from({length: event.size}, (_, i) => event.markerFirst + i + 1)};
        latestCaptureUs = Math.max(latestCaptureUs,
          ((event.nativeEnd ?? event.markerFirst + event.size) + config.lower) * tick);
      }
      if (event.type === "commit") {
        const pending = proposals.get(event.id);
        if (pending) journal.publish(pending, () => {
          if (attempts.has(event.id)) duplicateAttempt = true;
          attempts.add(event.id);
          return true;
        });
      } else if (event.type === "evidence") {
        journal.evidence(input);
      } else if (event.type === "input-barrier") {
        lastFrameUs = event.atUs;
        for (const frame of frameCallbacks.splice(0)) frame(event.atUs / 1000);
      } else if (["attach", "read", "eof"].includes(event.type)) {
        pendingEffects.push(...ledger.accept(input));
      } else {
        if (event.pressUs !== undefined) presses.set(event.id, event.pressUs);
        if (event.type === "release") releases.set(event.id, event.atUs);
        journal.record(input);
      }
      if (duplicateAttempt) return "duplicate wire attempt";
      for (const effect of pendingEffects.splice(0)) {
        if (effect.type === "publication") {
          if (lastFrameUs <= releases.get(effect.id) + config.width * tick) return "premature frame barrier";
          if (latestCaptureUs < releases.get(effect.id) + config.width * tick) return "premature capture coverage";
          proposals.set(effect.id, effect);
        }
        if (effect.type === "sealed") {
          if (delivered.has(effect.id)) return "duplicate delivery";
          const publication = proposals.get(effect.id);
          if (publication.owner !== "original" || publication.session !== id) return "wrong conversation";
          const earliest = presses.get(effect.id) / tick - (config.mode === "auto" ? 6400 : 1600);
          const latest = releases.get(effect.id) / tick + 1600;
          if (publication.pcm.some(marker => native(marker - 1) + config.lower < earliest
            || native(marker - 1) + config.lower + config.width >= latest)) return "audio outside permitted fringe";
          delivered.set(effect.id, Array.from(publication.pcm));
          terminal.add(effect.id);
        }
        if (effect.type === "diagnostic" && effect.name === "capture.successor_after_publish") {
          late++;
          if (effect.contestedWidthUs < 0 || effect.contestedWidthUs > config.width * tick
            || effect.zoneWidthUs < 0 || effect.zoneWidthUs > (config.width + allowance) * tick) {
            return "late successor exceeds offset width";
          }
        }
        if (effect.type === "overlap") {
          if (kept.length) return "duplicate overlap";
          kept = effect.parts.flatMap(part => Array.from(part.pcm));
          for (const id of effect.ids) {
            terminal.add(id);
            journal.settle(id);
          }
        }
        if (effect.type === "draft" && effect.id === "A") {
          if (effect.pcm) draft.push(...effect.pcm);
          if (effect.raw) {
            if (effect.granted) return "unproved audio can be sent";
            raw.push(...effect.raw.pcm);
          }
        }
        if (["discarded", "draft", "not-recorded"].includes(effect.type)) {
          terminal.add(effect.id);
          journal.settle(effect.id);
        }
      }
    }
    const a = delivered.get("A") ?? [];
    const b = delivered.get("B") ?? [];
    if (a.length && b.length && Math.max(...a) >= Math.min(...b)) return "duplicated source samples";
    if (!config.frames && config.mode !== "cancel" && a.length && b.length && a.at(-1) + 1 !== b[0]) return "successor left a gap";
    if (!same(a, want.a) || !same(b, want.b)) return "wrong sample ownership or incomplete delivery";
    if (!same(kept, want.quarantine ?? [])) return "incomplete or duplicated retained audio";
    if (!terminal.has("A") || (events.some(event => event.id === "B" && event.pressUs !== undefined)
      && !terminal.has("B"))) return "wait failed to terminate";
    if (!same(draft, want.draft ?? []) || !same(raw, want.raw ?? [])) return "incomplete or unsafe draft";
    if (late !== Number(config.mode === "late")) return "late successor diagnostic frequency";
    return null;
  }

  function shrink(events, config, want, failure) {
    // Preserve the physical source and gesture while minimizing independent timing inputs.
    let reduced = events.slice();
    for (let index = reduced.length - 1; index >= 0; index--) {
      const event = reduced[index];
      if (!event.optional) continue;
      const candidate = reduced.filter((_, i) => i !== index);
      if (run(candidate, config, want) === failure) reduced = candidate;
    }
    return reduced;
  }

  // A gesture inside overlapping labels can need a set of samples no single cut
  // delivers; those schedules are counted, not judged here.
  const contiguous = (want, config) => {
    if (!config.frames) return true;
    const position = new Map(config.frames.flatMap((frame, j) =>
      Array.from({length: 160}, (_, k) => [frame.markerFirst + k + 1, 160 * j + k])));
    return [want.a, want.b, want.quarantine ?? []].every(set =>
      set.every((marker, i) => i === 0 || position.get(marker) === position.get(set[i - 1]) + 1));
  };
  let count = 0;
  for (const config of schedules()) {
    const bounds = stimulus(config);
    const want = expected(config, bounds);
    if (!contiguous(want, config)) {
      coverage.labelConflict++;
      continue;
    }
    const failure = run(bounds.events, config, want);
    if (failure) return {failure, config, events: shrink(bounds.events, config, want, failure)};
    const name = {late: "lateTouch", mouse: "onTimeMouse", key: "onTimeKeyboard", auto: "automatic",
      cancel: "cancelled", lifecycle: "lifecycle", missing: "missingClock"}[config.mode];
    coverage[name]++;
    if (config.kind) coverage[config.kind === "burst" ? "burst" : "missingFrame"]++;
    if (want.split) coverage.overlap++;
    else if (want.a.length) coverage.legal++;
    count++;
  }
  return {count, coverage};
}
