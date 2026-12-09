(TurnLedger, {seeds = [], named = true, count = 400, extensions = false, deadlineReceipt, workletCheck} = {}) => {
  // One generator of ledger schedules for both producers, and the eight invariants of the v62 join
  // (army/V62-ledger-join.md, step 2a) checked on every schedule against the physical truth.
  //
  // Physical model, 16 kHz throughout. Sample i is captured at native time i * 62.5 us. A processor
  // frame of 160 samples is labelled with its first sample's capture time plus the stamp lag, the
  // frame-label model's burst offsets and any forward jump; a hole is frames never delivered. The
  // page clock is native + off, and the ledger is told off lies in [lower, lower + width]. A worklet
  // quantum of 128 samples is stamped with its capture time plus the render lag (at most T) and any
  // forward step; a drop is quanta never delivered, reported on the next batch or at the end.
  // Every sample's value names its index ((i % 30000) + 1), or is 0 in a silent schedule.
  const US = 62.5;
  const FRAME = 160;
  const QUANTUM = 128;
  const BURST_US = 4 * QUANTUM * US;
  const TAIL_US = 100_000;
  const MARGIN_US = 100_000;
  const ALLOWANCE_US = 20_000;

  // ---- schedules ---------------------------------------------------------------------------
  function rng(seed) {
    let state = (seed >>> 0) || 1;
    const next = () => {
      state ^= state << 13;
      state ^= state >>> 17;
      state ^= state << 5;
      return (state >>> 0) / 4294967296;
    };
    return {next, pick: list => list[Math.floor(next() * list.length)], int: (a, b) => a + Math.floor(next() * (b - a + 1))};
  }

  // The frame-label model's burst labels (capture_turn_ledger_cases.js frameLabels), as offsets from
  // each frame's own capture time, in us.
  function burstOffsets(burst, phase, frames) {
    const out = [];
    const now = push => (Math.floor((push + phase) / burst) * burst - phase) * 128;
    let queued = 0;
    for (let push = 0; out.length < frames; push++) {
      let delay = -queued;
      let available = queued + 128;
      while (available >= 160 && out.length < frames) {
        out.push((now(push) + delay - 160 * out.length) * US);
        delay += 160;
        available -= 160;
      }
      queued = available;
    }
    return out;
  }

  const HOLE_MS = [10, 20, 31, 32, 33, 40, 53, 80];
  const JUMP_MS = [15, 19, 20, 21, 25, 31, 33, 53, 75];
  const GAP_MS = [-1, 0, 10, 50, 60, 99, 100, 105, 109, 110, 125];
  const WIDTH_MS = [0, 5, 20, 40, 100, 120];

  function generate(seed) {
    const r = rng(seed);
    const render = r.next() < 0.5;
    const s = {seed, render, sound: r.next() < 0.75, widthUs: render ? 0 : r.pick(WIDTH_MS) * 1000};
    s.offUs = render ? 0 : Math.round(s.widthUs * r.pick([0, 0.5, 1]));
    s.lowerUs = 0;
    s.lagUs = render ? r.pick([0, 4000, 10000, 40000]) : r.pick([0, 0, 8000, -8000]);
    s.counter = !render && r.next() < 0.4 ? 0 : null;
    s.burst = !render && r.next() < 0.3 ? {burst: r.int(2, 4), phase: 0} : null;
    if (s.burst) s.burst.phase = r.int(0, s.burst.burst - 1);
    s.attachUs = r.next() < 0.15 ? r.pick([40_000, 80_000, 200_000]) : 0;
    s.pressUs = 800_000;
    s.exit = r.pick(["release", "release", "release", "hide", "deadline", "composer", "cancel"]);
    s.releaseUs = s.pressUs + r.pick([60, 200, 400]) * 1000;
    const zone = r.pick(["start", "mid", "end", "after"]);
    const at = {start: s.pressUs, mid: (s.pressUs + s.releaseUs) / 2, end: s.releaseUs - 5_000, after: s.releaseUs + 60_000}[zone];
    // The processor loses frames (holes, with or without a counter); the worklet loses quanta it
    // reports (drops). Both can be stamped with a forward jump.
    const kind = r.pick(["none", "none", "loss", "jump"]);
    if (kind === "loss" && !render) s.hole = {atUs: at, ms: r.pick(HOLE_MS)};
    if (kind === "loss" && render) s.drop = {atUs: at, quanta: r.int(1, 3), atEnd: r.next() < 0.3};
    if (kind === "jump") s.jump = {atUs: at, ms: r.pick(JUMP_MS)};
    s.end = r.pick(["none", "none", "eof", "eof", render ? "suspend" : "eof"]);
    s.endUs = s.releaseUs + r.pick([-200, -50, -10, 0, 30, 90, 150, 400]) * 1000;
    s.successor = r.next() < 0.35 ? {gapMs: r.pick(GAP_MS), holdMs: r.pick([100, 230])} : null;
    // Sound per hold (Q2): one hold of the pair is digital silence.
    if (s.successor && s.sound && r.next() < 0.3) {
      const pressB = s.releaseUs + s.successor.gapMs * 1000;
      s.quiet = r.next() < 0.5 ? [[0, pressB + 30_000]] : [[Math.max(s.releaseUs, pressB) + 30_000, 1e12]];
    }
    return s;
  }

  // Whether physical sample p carries sound.
  const soundAt = (s, p) => s.sound && !(s.quiet ?? []).some(([a, b]) => p * US >= a && p * US < b);
  const sampleAt = (s, p) => soundAt(s, p) ? (p % 30000) + 1 : 0;
  const terminal = new Set(["sealed", "draft", "overlap", "not-recorded", "discarded"]);
  const isRelease = h => h.exit === "release" || h.exit === "detector";

  // ---- the run -------------------------------------------------------------------------------
  function run(s) {
    const ledger = new TurnLedger();
    const effects = [];
    const outcomeAt = {};
    const observed = new Map();
    const checkpoints = [];
    const pendingChecks = [];
    const receipts = [];
    const frames = [];
    const input = [];
    let now = 0;
    let revision = 0;
    const send = (type, props = {}) => {
      const changed = (s.revisedCounter || s.receiptDelayUs > 0)
        && ["arm", "release", "draft", "cancel", "interrupt"].includes(type);
      const out = ledger.accept({type, ...props, ...(changed ? {revision: ++revision} : {})});
      for (const e of out) {
        effects.push(e);
        observed.set(e, {frames: frames.length, samples: input.length, now, type});
        if (terminal.has(e.type)) {
          for (const id of e.ids ?? [e.id]) outcomeAt[id] ??= frames.length;
        }
      }
      for (const e of out) {
        if (e.type === "publication") {
          const delay = s.receiptDelayUs ?? 0;
          if (delay === 0) send("published", {id: e.id, revision: e.revision});
          else if (Number.isFinite(delay)) receipts.push({due: now + delay, id: e.id, revision: e.revision});
        }
        if (e.type === "checkpoint") send("checkpoint-ack", {id: e.id, checkpointRevision: e.revision, committed: true});
        if (e.type === "check-discard-counter") pendingChecks.push(e);
      }
      return out;
    };
    let src = 0;
    const step = s.render ? QUANTUM : FRAME;
    const specs = s.holds ?? [
      {press: s.pressUs, end: s.releaseUs, exit: s.nativeRelease ? "detector" : s.exit},
      ...(s.successor && s.exit !== "hide" ? [{
        press: s.releaseUs + s.successor.gapMs * 1000,
        end: s.releaseUs + (s.successor.gapMs + s.successor.holdMs) * 1000,
        exit: s.successor.exit ?? (s.nativeRelease ? "detector" : "release"),
        late: s.successor.lateUs,
      }] : []),
    ];
    const ids = specs.map((_, i) => i < 26 ? String.fromCharCode(65 + i) : String(i));
    const hold = Object.fromEntries(ids.map((id, i) => [id, specs[i]]));
    const lastPhysUs = s.feedUntilUs ?? Math.max(...specs.map(h => h.end)) + 700_000;
    const endUs = s.end === "none" ? Infinity : s.endUs;
    const bursts = s.burst ? burstOffsets(s.burst.burst, s.burst.phase, Math.ceil(lastPhysUs / 10_000) + 2) : null;
    let counter = s.counter;
    let droppedPending = 0;
    const events = [];
    const at = (t, fn) => events.push({t, fn, order: events.length});
    const page = nativeUs => s.render ? nativeUs : nativeUs + s.offUs;
    const startFrame = Math.ceil(s.attachUs / (step * US));
    at(s.attachUs, () => {
      send("attach", {source: 1, epoch: "e", atUs: page(s.attachUs), timeKind: s.render ? "render" : "native",
        tailUs: TAIL_US, discardedFrames: s.counter === null ? undefined : 0});
      if (!s.render) send(s.noClock ? "clock-refused" : "evidence", {lowerUs: s.lowerUs, upperUs: s.lowerUs + s.widthUs});
    });
    for (const [i, id] of ids.entries()) {
      const h = hold[id];
      const prior = specs[i - 1];
      const deliveredUs = h.late ?? (prior ? Math.max(h.press, prior.end + 1) : h.press);
      const detector = s.render && h.exit === "detector";
      const sourceSample = timeUs => Math.round((timeUs - startFrame * step * US) / US);
      at(deliveredUs, () => {
        send(h.late ? "late-input" : "arm", {id, pressUs: h.press, deliveredUs, owner: "o", session: "s",
          ...(detector ? {mode: "auto", pressSample: sourceSample(h.press)} : {mode: "hold"})});
        send("promote", {id});
        send("policy", {id, granted: true});
      });
      at(Math.max(h.end, deliveredUs + 1), () => {
        if (h.exit === "detector") {
          const nativeUs = h.end - s.offUs;
          send("release", s.render ? {id, atUs: h.end, releaseSample: sourceSample(nativeUs)}
            : {id, source: 1, nativeUs, atUs: h.end});
        } else if (h.exit === "hide") send("interrupt", {atUs: h.end});
        else send(h.exit === "composer" ? "draft" : h.exit, {id, atUs: h.end});
      });
      if (h.exit === "detector") continue;
      for (let t = h.press + 100_000; t < Math.min(h.end, h.press + 500_000); t += 100_000) at(t + 1, () => {
        const request = {id, frames: frames.length, open: outcomeAt[id] === undefined};
        checkpoints.push(request);
        send("checkpoint", {id, atUs: t});
      });
    }
    if (s.deadlineAUs) at(s.deadlineAUs, () => send("deadline", {id: "A", atUs: s.deadlineAUs}));
    // Delivery.
    const physOf = k => k * step;
    let lastDeliverUs = 0;
    const missing = [];
    // Every counter reading the driver sends: its value and how many frames had been read.
    const readings = [];
    for (let k = startFrame; physOf(k) * US < lastPhysUs; k++) {
      const capUs = physOf(k) * US;
      if (capUs >= endUs) break;
      const inHole = [s.hole, ...(s.holes ?? [])].some(g => g && capUs >= g.atUs && capUs < g.atUs + g.ms * 1000);
      const inDrop = [s.drop, ...(s.drops ?? [])].some(g => g && capUs >= g.atUs && capUs < g.atUs + g.quanta * step * US);
      const jumped = [...(s.labelSteps ?? []), ...(s.jump ? [s.jump] : [])]
        .filter(g => capUs >= g.atUs).reduce((total, g) => total + g.ms * 1000, 0);
      // A processor frame is labelled with its first sample's time; a worklet quantum is stamped
      // when it is rendered, after its last sample.
      // Quanta rendered together share the stamp of the last of them (Date.now() per process call).
      const bunch = s.render && s.bunch ? (s.bunch - 1 - (k % s.bunch)) * step * US : 0;
      const label = s.render ? capUs + step * US + bunch + s.lagUs + jumped : capUs + s.lagUs + jumped + (bursts ? bursts[k] ?? 0 : 0);
      // A step moves a stamp, not the time a quantum arrives.
      const deliverAt = s.render ? capUs + step * US + bunch + s.lagUs : capUs + s.offUs + Math.max(0, s.lagUs) + 1;
      if (s.render ? inDrop : inHole) {
        missing.push(capUs);
        if (s.render) at(deliverAt, () => { droppedPending += 1; });
        else if (counter !== null && !s.counterBlind) at(deliverAt, () => { counter += 1; });
        continue;
      }
      const n = s.longFrame?.atUs === capUs ? s.longFrame.samples : step;
      if (s.longFrame && capUs > s.longFrame.atUs && capUs < s.longFrame.atUs + s.longFrame.samples * US) continue;
      lastDeliverUs = Math.max(lastDeliverUs, deliverAt);
      at(deliverAt, () => {
        const first = src;
        const pcm = Int16Array.from({length: n}, (_, i) => sampleAt(s, physOf(k) + i));
        for (const sample of pcm) input.push(sample);
        frames.push({src: first, phys: physOf(k), n, label, capUs});
        src += n;
        if (s.render) {
          // The batcher counts dropped quanta on its next batch; only the last ones wait for the end.
          const dropped = droppedPending;
          if (dropped) droppedPending = 0;
          send("read", {source: 1, rate: 16000, pcm, renderUs: [label], dropped});
        } else send("read", {source: 1, rate: 16000, pcm, timestampUs: label});
      });
    }
    // The end of the source, after the last frame captured before it was delivered.
    if (s.end !== "none") {
      at(endUs + (s.render ? s.lagUs + step * US : s.offUs + Math.max(0, s.lagUs)) + 2, () => {
        if (s.end === "suspend") {
          send("flush", {source: 1, reason: "suspend", dropped: droppedPending});
          droppedPending = 0;
        }
        send("eof", {source: 1, dropped: droppedPending});
        droppedPending = 0;
      });
    }
    const barrier = t => {
      send("input-barrier", {atUs: t});
      while (pendingChecks.length) {
        const check = pendingChecks.shift();
        const changed = s.revisedCounter && counter !== (readings.at(-1)?.value ?? s.counter);
        readings.push({value: counter, frames: frames.length});
        const receipt = {source: 1, discardedFrames: counter, atUs: t, readThroughUs: check.readThroughUs};
        if (changed) send("discard-counter", {...receipt, revision: ++revision});
        send("discard-counter", {...receipt, id: check.id, revisionAtCut: check.revisionAtCut});
      }
    };
    if (s.barriers) {
      for (const t of s.barriers) at(t, () => barrier(t));
    } else {
      for (let t = 0; t < lastPhysUs + 400_000; t += 16_000) at(t + 2, () => barrier(t));
    }
    for (const id of ids) {
      if (!isRelease(hold[id]) || s.noIdle) continue;
      const t = Math.max(hold[id].end, lastDeliverUs) + 2_000_000;
      at(t, () => send("idle-deadline", {id, source: 1, atUs: t}));
    }
    const finalUs = Math.max(lastPhysUs, s.deadlineAUs ?? 0, ...specs.map(h => h.end)) + 12_000_000;
    for (const id of ids) {
      if (!s.coreDeadline && (id !== "A" || !s.deadlineAUs)) at(finalUs, () => send("deadline", {id, atUs: finalUs}));
    }
    if (!s.barriers) at(finalUs + 1, () => barrier(finalUs + 1));
    events.sort((x, y) => x.t - y.t || x.order - y.order);
    const acknowledgeThrough = t => {
      while (receipts.length && receipts[0].due <= t) {
        const {due, id, revision} = receipts.shift();
        now = due;
        send("published", {id, revision});
      }
    };
    for (const e of events) {
      acknowledgeThrough(e.t);
      now = e.t;
      e.fn();
    }
    acknowledgeThrough(finalUs + 1);
    return {effects, frames, hold, ids, outcomeAt, missing, readings, checkpoints, input, observed};
  }

  // ---- truth and invariants ------------------------------------------------------------------
  function check(s, data) {
    if (s.render) return workletCheck(s, data);
    const {effects, frames, hold, ids, outcomeAt, missing, readings, checkpoints, input, observed} = data;
    const bad = [];
    const limits = [];
    const fail = (invariant, detail) => bad.push({invariant, detail});
    const frameUs = (s.render ? QUANTUM : FRAME) * US;
    const physical = new Int32Array(input.length);
    const frameOf = new Array(input.length);
    const labelOf = new Map();
    for (const f of frames) {
      labelOf.set(f.phys, f);
      for (let i = 0; i < f.n; i++) {
        physical[f.src + i] = f.phys + i;
        frameOf[f.src + i] = f;
      }
    }
    const labelAt = p => {
      const f = labelOf.get(p - (p % (s.render ? QUANTUM : FRAME)))
        ?? (s.longFrame && labelOf.get(s.longFrame.atUs / US));
      return f ? f.label + (p - f.phys) * US : -Infinity;
    };
    const physRange = (first, end) => Array.from(physical.subarray(first, end));
    const comparePcm = (effect, {first, end, pcm}, invariant) => {
      const detail = {id: effect.id, effect: effect.type, range: [first, end]};
      if (!Number.isInteger(first) || !Number.isInteger(end) || first < 0 || (end < first || (end === first && effect.type !== "checkpoint"))
        || end > observed.get(effect).samples || pcm?.length !== end - first) {
        fail(invariant, {...detail, pcmLength: pcm?.length ?? null, delivered: observed.get(effect).samples});
        return;
      }
      for (let i = first; i < end; i++) if (pcm[i - first] !== input[i]) {
        fail(invariant, {...detail, sample: physical[i], expected: input[i], actual: pcm[i - first]});
        return;
      }
    };
    const pressTime = id => {
      const i = ids.indexOf(id);
      const h = hold[id];
      return Math.floor((h.late ?? (i ? Math.max(h.press, hold[ids[i - 1]].end + 1) : h.press)) / 1000);
    };
    const proposals = new Map();
    const outcome = {};
    const kept = []; // {id, kind, phys:[...]}
    for (const e of effects) {
      const own = e.ids ?? (e.id ? [e.id] : []);
      if (["publication", "sealed", "draft", "overlap", "checkpoint"].includes(e.type)
        && (!hold[e.id] || e.createdAt !== pressTime(e.id))) {
        fail(2, {id: e.id, effect: e.type, createdAt: e.createdAt, expected: hold[e.id] && pressTime(e.id)});
      }
      if (e.type === "publication") {
        comparePcm(e, e, 1);
        proposals.set(e.id, e);
      }
      if (e.type === "sealed") {
        const proposal = proposals.get(e.id);
        if (!proposal || proposal.revision !== e.revision || proposal.first !== e.first || proposal.end !== e.end) {
          fail(2, {id: e.id, sealedWithoutMatchingPublication: true});
        }
        kept.push({id: e.id, kind: "sent", phys: physRange(e.first, e.end), effect: e});
      }
      if (e.type === "draft") {
        const raw = e.raw ?? e;
        comparePcm(e, raw, 1);
        kept.push({id: e.id, kind: "draft", phys: physRange(raw.first, raw.end), bound: e.overrunBoundUs,
          first: raw.first, end: raw.end, effect: e});
      }
      if (e.type === "overlap") {
        const bounds = nativeBoundaryKnowledge(data);
        if (own.some((id, n) => n < own.length - 1 && (bounds[id]?.end || bounds[own[n + 1]]?.start)))
          fail(5, {sharedCardForbidden: own});
        if (own.length !== 2 || own[0] !== e.id || ids.indexOf(own[1]) <= ids.indexOf(own[0])) {
          fail(2, {id: e.id, cardIds: own});
        }
        for (const part of e.parts) {
          comparePcm(e, part, 1);
          const phys = physRange(part.first, part.end);
          kept.push({id: own.join("+"), kind: "card", phys, effect: e});
          const candidates = new Set(part.candidates);
          for (const id of candidates) {
            const f = frameOf[part.end - 1];
            const latest = f && (s.render ? f.label : f.label + (part.end - 1 - f.src) * US);
            const earliest = hold[id]?.press - (s.render ? 1000 : s.lowerUs + s.widthUs);
            if (!own.includes(id) || latest < earliest) {
              fail(2, {id, card: own, part: [part.first, part.end], candidates: part.candidates});
            }
          }
          for (const id of own) {
            if (!hold[id]) continue;
            const h = hold[id];
            const exclusive = phys.some(p => {
              const t = s.render ? labelOf.get(p - (p % QUANTUM)).label : labelAt(p);
              return t >= h.press - s.lowerUs && t < h.end - s.lowerUs - s.widthUs
                && own.every(other => other === id
                  || t < hold[other].press - (s.render ? 1000 : s.widthUs + s.lowerUs)
                  || t >= hold[other].end + (s.render ? TAIL_US : ALLOWANCE_US));
            });
            if (exclusive && !candidates.has(id)) fail(2, {id, missingCardCandidate: [part.first, part.end], card: own});
          }
        }
      }
      if (terminal.has(e.type)) {
        for (const id of own) (outcome[id] ??= []).push(e.type === "not-recorded" ? `not-recorded:${e.reason}` : e.type);
      }
    }
    // 7. one outcome per press that became a turn.
    for (const id of ids) {
      const ends = outcome[id] ?? [];
      if (ends.length !== 1) fail(7, {id, outcomes: ends});
    }
    // 2. no sample in two turns, none sent twice.
    const owner = new Map();
    for (const k of kept) for (const p of k.phys) {
      const prior = owner.get(p);
      if (prior !== undefined) { fail(2, {sample: p, in: [prior, k.id]}); break; }
      owner.set(p, k.id);
    }
    const width = s.widthUs;
    const proved = id => {
      // The definite part of the hold, on capture time plus the stamp lag (a constant the ledger
      // cannot see): from the latest the press can map to, to the earliest its end can (on the
      // worklet, the render clock).
      const h = hold[id];
      if (s.render) return [h.press, h.end];
      if (s.noClock) return [Infinity, -Infinity];
      if (h.exit === "detector") return [h.press - s.lowerUs, h.end - s.offUs];
      // A composer draft keeps all said before its click, to the click's latest mapping (ruling iii).
      const endOffset = h.exit === "composer" ? s.lowerUs : s.lowerUs + width;
      return [h.press - s.lowerUs, h.end - endOffset];
    };
    // Was the whole hold captured and continuous: everything from its earliest press mapping
    // through its latest end mapping plus the allowance delivered, with no hole, drop or jump near.
    // The turn's own cut on the ledger's clock: processor from the earliest press mapping to the
    // latest end mapping (the allowance past it is best effort, ruling ii); worklet from the press
    // less 1 ms to the release plus T.
    const cutOf = id => {
      const h = hold[id];
      if (h.exit === "detector") return [h.press - s.lowerUs - width, h.end - s.offUs];
      return s.render ? [h.press - 1_000, h.end + TAIL_US] : [h.press - s.lowerUs - width, h.end - s.lowerUs];
    };
    const overlaps = (start, span, lo, hi) => start < hi && start + span > lo;
    // The label gaps the ledger sees: for each delivered frame after the first, how far its label
    // is past the previous frame's end, and where.
    const gaps = [];
    for (let k = 1; k < frames.length; k++) {
      const prev = frames[k - 1];
      const gap = frames[k].label - (prev.label + prev.n * US);
      if (gap > 0.5) gaps.push({atUs: prev.label + prev.n * US, gapUs: gap, frame: k});
    }
    const gapIn = (lo, hi, over) => gaps.some(g => g.gapUs > over && overlaps(g.atUs, g.gapUs, lo, hi));
    // Rises of the label envelope (each label against its first label plus the samples since): a
    // jump or hole moves it for good; frame-label bursts only swing below it.
    const rises = [];
    const drift = frames.map(f => f.label - frames[0].label - f.src * US);
    let top = 0;
    for (let k = 1; k < frames.length; k++) {
      if (drift[k] > top + 0.5) {
        const riseUs = drift[k] - top;
        let after = k + 1;
        while (after < frames.length && (frames[after].src - frames[k].src) * US <= BURST_US
          && drift[after] >= drift[k] - 0.5) after++;
        const last = frames[after - 1];
        const lasting = after > k + 1 && (last.src + last.n - frames[k].src) * US >= BURST_US;
        rises.push({atUs: frames[k].label - riseUs, gapUs: riseUs, first: frames[k].src, lasting});
      }
      top = Math.max(top, drift[k]);
    }
    const riseIn = (lo, hi, over) => rises.some(g => g.gapUs > over && overlaps(g.atUs, g.gapUs, lo, hi));
    // Loss the product is ruled to treat as loss inside the cut, all on the labels it was given: a
    // processor label gap past one rebuffering burst (Q1; any gap past 1.5 frames for silence,
    // R46 2), or past the allowance in the end zone (ruling iv); a hole the counter reports; a
    // worklet drop or render-clock step (R48 7); the source ending before the cut's end; a late attach.
    const loss = (id, {forSilence = false} = {}) => {
      const h = hold[id];
      const [lo, hi] = cutOf(id);
      const out = [];
      const edge = FRAME * US;
      if (s.render) {
        // Worklet stamps are Date.now() per quantum: only a step past T can be seen (R48 7).
        const step = h.exit === "detector" ? gaps.some(g => g.gapUs > TAIL_US
          && frames[g.frame].capUs >= h.press && frames[g.frame].capUs < h.end) : gapIn(lo, hi, TAIL_US);
        if (step) out.push("step");
      } else {
        if (gapIn(lo - edge, hi + edge, forSilence ? 15_000 : BURST_US)) out.push("gap");
        else if (!forSilence && riseIn(h.end - s.lowerUs - width, hi + ALLOWANCE_US, 20_000)) out.push("end-zone-jump");
      }
      for (const drop of [s.drop, ...(s.drops ?? [])].filter(Boolean)) {
        if (missing.some(t => t >= drop.atUs && t < drop.atUs + drop.quanta * frameUs
          && overlaps(t + s.lagUs, frameUs, lo, hi))) out.push("drop");
      }
      const last = frames.at(-1);
      const stopUs = last ? last.label + last.n * US : -Infinity;
      const stopped = s.end !== "none" || h.exit === "hide";
      // Locate the release quantum on the unchanged delivery clock, then count later
      // rendered samples. A stamp step and a suspend flush cannot advance that count.
      const phaseUs = s.render ? s.lagUs : 0;
      const releaseQuantumEnd = Math.ceil((h.end - phaseUs) / frameUs) * frameUs;
      const postReleaseSamples = frames.reduce((n, f) => n + (f.capUs >= releaseQuantumEnd ? f.n : 0), 0)
        + missing.filter(t => t >= releaseQuantumEnd).length * QUANTUM;
      if (stopped && (s.render && h.exit !== "detector"
        ? postReleaseSamples * US < TAIL_US
        : s.end !== "none" && stopUs < (s.render ? h.end : h.end - s.lowerUs))) out.push("end");
      if (s.attachUs > h.press) out.push("attach");
      if (placedIn(id)) out.push("counted-discard");
      if (s.noClock && !s.render) out.push("no-clock");
      return out;
    };
    // A clean reading at frame k precedes the gap from frame k - 1 to frame k.
    // Catch-up after a rebuffered burst supplies no missing frame by itself.
    const placements = [];
    let value = s.counter;
    let cleanReading = 0;
    for (const r of readings) {
      if (r.value > value) {
        let unmatched = r.value - value;
        for (const {atUs, gapUs, frame} of gaps) {
          if (frame < cleanReading || frame >= r.frames) continue;
          const prior = frames[frame - 1];
          const next = frames[frame];
          const burstCatchup = s.burst && next.phys === prior.phys + prior.n ? gapUs : 0;
          const matched = Math.min(unmatched, Math.floor((gapUs - burstCatchup + 0.5) / frameUs));
          if (matched > 0) placements.push([atUs, atUs + matched * frameUs]);
          unmatched -= matched;
          if (!unmatched) break;
        }
        if (unmatched > 0) {
          const first = frames[cleanReading];
          const prior = frames[cleanReading - 1];
          const last = frames[r.frames - 1];
          const start = prior ? prior.label + prior.n * US : first?.label ?? -Infinity;
          const end = last ? last.label + last.n * US : start;
          // An increase before another read still covers the unread edge.
          placements.push([start, end > start ? end : start + frameUs]);
        }
        value = r.value;
        cleanReading = r.frames;
      } else if (r.value === value) cleanReading = r.frames;
    }
    const placedIn = id => {
      const [lo, hi] = cutOf(id);
      return placements.some(([start, end]) => start < hi && lo < end);
    };
    const clean = (id, opts) => loss(id, opts).length === 0 && width <= MARGIN_US;
    const outside = (id, lost) => {
      const h = hold[id];
      const threshold = s.render ? TAIL_US : ALLOWANCE_US;
      const rise = (s.jump?.ms ?? 0) * 1000;
      const excess = Math.max(0, s.lagUs) + rise - threshold;
      if (!lost.length || excess <= 0 || rise <= 0 || rise > threshold || placedIn(id)) return false;
      const shift = s.render ? 0 : Math.min(0, s.lagUs);
      const boundary = h.end - (s.render ? 0 : h.exit === "composer" ? s.lowerUs : s.lowerUs + width);
      const first = lost[0] * US + shift;
      const end = lost.at(-1) * US + shift + US;
      const applies = (s.render || h.exit !== "detector") && s.jump.atUs <= first
        && first >= boundary - excess - frameUs && end >= boundary - frameUs && end <= boundary
        && lost.length === lost.at(-1) - lost[0] + 1;
      if (applies) limits.push({id, firstLost: lost[0], lost: lost.length, boundaryUs: boundary, excessUs: excess});
      return applies;
    };
    const nativePolicy = nativeAssignedContract(s, data, {loss});
    for (const id of ids) {
      const h = hold[id], policy = nativePolicy[id];
      const ends = outcome[id] ?? [];
      const mine = kept.filter(k => k.id === id || k.id.split("+").includes(id));
      const sent = ends.includes("sealed");
      if (h.exit === "cancel") {
        if (sent || effects.some(e => e.type === "publication" && e.id === id)) {
          fail(4, {id, cancelledPublication: true});
        }
        continue;
      }
      // 1. no delivered sample of the proved hold is lost (sounded schedules).
      const [from, to] = proved(id);
      // Where a sample sits for this turn. A stamp lag the product allows for is judged on capture
      // time: the processor's end allowance (an early label is judged on the label, which the
      // ledger cannot see past), the worklet's tail on a release. A worklet turn ended at a moment
      // (composer, hide, deadline) is cut on the render clock at that moment.
      const shift = s.render ? 0 : Math.min(0, s.lagUs);
      // A worklet turn ended at a moment is cut on its quanta's stamps: each sample sits at its
      // quantum's stamp.
      const onStamp = s.render && !isRelease(h);
      // A detector's endpoint is a sample index of the source: the cut is exact on the labels (R32 i).
      const onLabel = h.exit === "detector" && !s.render;
      const posOf = (f, i) => onStamp ? f.label : onLabel ? f.label + i * US : f.capUs + shift + i * US;
      // A successor pressed inside the stop margin's window (110 ms from A's release) starts where
      // A ends: what it said before that is A's, by the margin ruling (R48 3).
      const prior = ids[ids.indexOf(id) - 1];
      const next = ids[ids.indexOf(id) + 1];
      const nearPrior = prior && h.press < hold[prior].end + MARGIN_US + 10_000;
      const sincePrior = prior ? h.press - hold[prior].end : Infinity;
      const reverseComposer = s.render && prior && hold[prior].exit === "composer" && sent
        && sincePrior >= 0 && sincePrior <= 5000;
      const predecessors = new Set(nearPrior && !reverseComposer
        ? kept.filter(k => k.id === prior).flatMap(k => k.phys) : []);
      const bothSent = sent && (outcome[next] ?? []).includes("sealed");
      if (policy?.expected === 'not-recorded:no_sound') {
        for (const other of ids) if (other !== id && nativePolicy[other]) {
          const span = nativePolicy[other];
          const allowed = new Set(Array.from(physical.slice(span.first, span.end)));
          for (const k of kept.filter(k => k.id === other)) for (const p of k.phys) if (allowed.has(p)) predecessors.add(p);
        }
      }
      if (next && ((isRelease(h) && bothSent) || h.exit === "composer")) {
        const contested = Math.floor((hold[next].press - (s.render ? TAIL_US : s.lowerUs + width + ALLOWANCE_US)) / US);
        const handed = p => isRelease(h) ? p >= contested
          : labelAt(p) >= h.end - s.lowerUs && labelAt(p) < h.end - s.lowerUs + ALLOWANCE_US;
        for (const k of kept.filter(k => k.id === next && k.kind === "sent")) for (const p of k.phys) if (handed(p)) predecessors.add(p);
      }
      // Whether this hold has sound: a delivered sample of its own in its proved window carries it.
      const voiced = frames.some(f => {
        for (let i = 0; i < f.n; i++) {
          const t = posOf(f, i);
          if (t >= from && t < to && soundAt(s, f.phys + i) && !predecessors.has(f.phys + i)) return true;
        }
        return false;
      });
      if (voiced && to > from) {
        const have = new Set([...mine.flatMap(k => k.phys), ...predecessors]);
        const lost = [];
        // Each sample is judged on its own, except one labelled before the press (a frame-label
        // burst): the ledger sees it there.
        for (const f of frames.slice(0, outcomeAt[id] ?? frames.length)) {
          if (!s.render && f.label + f.n * US <= from) continue;
          for (let i = 0; i < f.n; i++) {
            const t = posOf(f, i);
            if (t >= from && t < to && (s.render || f.label + i * US >= from) && !have.has(f.phys + i)) lost.push(f.phys + i);
          }
        }
        if (lost.length && !outside(id, lost)) {
          const grain = (s.render ? QUANTUM : FRAME);
          const atPress = lost.length < grain && lost[lost.length - 1] - lost[0] < grain && Math.abs(lost[0] * US + shift - from) < grain * US;
          fail(1, {id, lost: lost.length, firstLost: lost[0], outcomes: ends, ...(atPress ? {atPress} : {})});
        }
      }
      // A successor pressed where A's cut can still run makes a contested pair: the split needs both
      // proved, and a card is the outcome when one is not (R48 4).
      const neighbor = next ?? prior;
      const other = hold[neighbor];
      const a = next ? h : other;
      const b = next ? other : h;
      const contested = other && a.exit !== "cancel" && b.exit !== "cancel"
        && b.press - a.end < (s.render ? TAIL_US : width + ALLOWANCE_US);
      const lateInside = h.late && prior && h.press < hold[prior].end;
      const awaitingReceipt = s.receiptDelayUs === Infinity
        || (s.deadlineAUs && s.receiptDelayUs > 0 && id === "A");
      const isClean = clean(id) && isRelease(h) && !lateInside && !(next && hold[next].press < h.end)
        && !awaitingReceipt && (!contested || (clean(neighbor) && isRelease(other)));
      if (!policy && isClean && voiced && !sent && !s.contestedSound) fail(3, {id, outcomes: ends});
      const lossy = loss(id);
      if (sent && !isRelease(h)) fail(4, {id, sentAfter: h.exit});
      if (isRelease(h) && lossy.length) {
        if (sent) fail(4, {id, loss: lossy, outcomes: ends});
        else if (!voiced && ends.includes("not-recorded:no_sound")) fail(4, {id, loss: lossy, outcomes: ends});
      }
      if (policy) {
        if (!(policy.expected === 'not-recorded:no_sound' && !s.sound) && !ends.includes(policy.expected)) fail(policy.expected === 'sealed' ? 3 : 5,
          {id, expected: policy.expected, assignedNativeSpan: [policy.first, policy.end], outcomes: ends});

      }
      const physicalSound = ends.includes("not-recorded:no_sound") && s.contestedSound
        && input.some((sample, i) => sample !== 0 && physical[i] * US >= h.press - s.offUs
          && physical[i] * US < h.end - s.offUs);
      if (ends.includes("not-recorded:no_sound") && (voiced || loss(id, {forSilence: true}).length
        )) {
        fail(5, {id, loss: loss(id, {forSilence: true}), sounded: voiced || physicalSound, outcomes: ends});
      }
      // A native end has no allowance: nothing past where the detector put it.
      if (h.exit === "detector") {
        const past = mine.flatMap(k => k.phys).filter(p => (s.render ? p * US : labelAt(p)) >= to);
        if (past.length) fail(6, {id, pastNativeEnd: past.length});
      }
      // 6. a draft holds nothing from before its press, nothing past its stated bound, and states a
      // bound for a composer cut it can prove.
      for (const d of mine.filter(k => k.kind === "draft")) {
        // The worklet keeps the quantum that contains the press: less than one quantum before it is
        // allowed (R48 3 / N1 ruling). The processor allows one frame before its earliest mapping.
        const earliest = s.render ? Math.ceil((h.press - s.lagUs) / US) : Math.floor((h.press - s.lowerUs - width) / US);
        // Before the press on capture time and on its label: a label jump the ledger cannot undo moves both.
        const labelEarliest = s.render ? h.press : h.press - s.lowerUs - width;
        // A quantum is stamped after its audio, from the press less 1 ms: less than a quantum and
        // that millisecond come before the press.
        const grace = s.render ? QUANTUM + 16 : FRAME;
        // A successor inside the stop margin's window starts where its predecessor ends (R48 3).
        const predecessorParts = nearPrior ? kept.filter(k => k.id === prior) : [];
        const after = Math.max(-1, ...predecessorParts.map(k => k.phys.at(-1) ?? -1)) + 1;
        const before = d.phys.filter(p => p < earliest - grace && labelAt(p) < labelEarliest - grace * US && (!nearPrior || p < after));
        if (before.length) fail(6, {id, preSamples: before.length});
        // The bound is a statement on the source's labels (ruling 5): no label past the earliest its
        // end can map to plus the bound (on the worklet, no quantum stamped past the click plus it).
        const stampOf = p => s.render ? labelOf.get(p - (p % QUANTUM))?.label ?? -Infinity : labelAt(p);
        // Worklet labels have up to T of delay and one quantum of rounding (R48 5).
        // Processor labels have the independently supplied clock width and 20 ms.
        const expected = s.render ? TAIL_US + frameUs : width + ALLOWANCE_US;
        const limitUs = h.end - (s.render ? 0 : s.lowerUs + width) + expected;
        const over = d.phys.filter(p => stampOf(p) > limitUs + 0.5).length;
        const lasting = rises.some(r => r.gapUs > ALLOWANCE_US && r.lasting
          && r.first >= d.first && r.first < d.end);
        const mappingKnown = !s.noClock && h.exit !== "detector";
        const mustHaveBound = mappingKnown && !lasting && !over;
        if (Number.isFinite(d.bound) && (d.bound !== expected || over || lasting)) {
          fail(6, {id, boundUs: d.bound, expected, pastBound: over, lasting});
        } else if (mustHaveBound && !Number.isFinite(d.bound)) {
          fail(6, {id, missingBound: expected});
        }
        if (!s.render && mappingKnown && !s.burst && !s.jump && !s.labelSteps && !s.hole && !s.holes) {
          const read = observed.get(d.effect).samples;
          const first = frameOf.findIndex((f, i) => f.label + (i - f.src) * US >= labelEarliest);
          const missingStart = Math.min(read, d.first) - Math.max(first < 0 ? read : first, after);
          if (missingStart > 0) fail(1, {id, draftStart: d.first, missingStart, expectedFirst: Math.max(first, after)});
          // Composer handoffs take their end from the next press (D3).
          const latest = Math.min(h.end + ALLOWANCE_US, next ? hold[next].press - width : Infinity) - s.lowerUs;
          const f = frameOf[d.end];
          if (d.end < read && f && f.label + (d.end - f.src) * US < latest) {
            fail(1, {id, draftEnd: d.end, latestLabelUs: latest});
          }
        }
      }
    }
    for (const c of effects.filter(e => e.type === "checkpoint")) {
      comparePcm(c, c.raw, 8);
      if (!hold[c.id]) continue;
      const h = hold[c.id];
      const phys = physRange(c.raw.first, c.raw.end);
      const i = ids.indexOf(c.id);
      const prior = hold[ids[i - 1]];
      const lower = prior && h.press < prior.end + MARGIN_US + 10_000 ? Math.min(h.press, prior.end) : h.press;
      const earliest = lower - (s.render ? s.lagUs : s.lowerUs);
      const firstForId = effects.find(e => e.type === "checkpoint" && e.id === c.id);
      if (phys.some(p => p * US < earliest - frameUs - (s.render ? 1000 : 0)
        && labelAt(p) < lower - s.lowerUs - frameUs)) fail(8, {id: c.id, prePress: true});
      if (c === firstForId && !c.raw.pcm.some(v => v !== 0)) fail(8, {id: c.id, allZero: true});
      if (c.safe && (s.attachUs > h.press || c.safe.first > c.safe.end
        || c.safe.end > c.raw.end || c.safe.first < firstForId.raw.first)) {
        fail(8, {id: c.id, unprovedSafeRange: c.safe});
      }
    }
    for (const id of ids) {
      const h = hold[id];
      const first = h.press - (s.render ? s.lagUs : s.lowerUs);
      const prior = ids[ids.indexOf(id) - 1];
      const provedSound = checkpoints.some(req => req.id === id && req.open && !s.noClock
        && (!prior || (outcomeAt[prior] ?? Infinity) < req.frames)
        && s.attachUs <= h.press && frames.slice(0, req.frames).some(f =>
          f.capUs >= first && f.label >= first && f.capUs + f.n * US <= h.end - s.offUs
          && input.slice(f.src, f.src + f.n).some(v => v !== 0)));
      if (provedSound && effects.some(e => e.type === "armed" && e.id === id)
        && !effects.some(e => e.type === "checkpoint" && e.id === id)) fail(8, {id, missingCheckpoint: true});
    }
    bad.nativeExpected = nativePolicy;
    bad.limits = limits;
    if (s.expected) s.expected({fail, outcome, kept, effects, frames, observed, input});
    const sends = kept.filter(k => k.kind === "sent");
    if (ids.length === 2 && sends.length === 2 && sends[0].phys.at(-1) + 1 === sends[1].phys[0]
      && hold.B.press - hold.A.end < (s.render ? TAIL_US : s.widthUs + ALLOWANCE_US)) bad.split = true;
    bad.cards = effects.filter(e => e.type === "overlap").length;
    return bad;
  }

  // ---- the reviewers' findings as named seeds ------------------------------------------------
  const base = {render: false, sound: true, widthUs: 0, offUs: 0, lowerUs: 0, lagUs: 0, counter: null, burst: null,
    attachUs: 0, pressUs: 800_000, releaseUs: 1_000_000, exit: "release", end: "none", endUs: 0, successor: null};
  const NAMED = {
    "R46-1 processor deadline after a 100 ms truncation": {...base, sound: false, end: "eof", endUs: 900_000, exit: "deadline"},
    "R46-1 worklet suspend before the release": {...base, sound: false, render: true, end: "suspend", endUs: 896_000},
    "R46-2 processor hole at the first retained sample": {...base, sound: false, hole: {atUs: 800_000, ms: 40}},
    "R46-2 processor 80 ms hole with an unchanged counter": {...base, sound: false, counter: 0, counterBlind: true, hole: {atUs: 870_000, ms: 80}},
    "R46-3 processor pre-press sound in a checkpoint": {...base, widthUs: 40_000, offUs: 40_000, exit: "release"},
    "R46-5 worklet source attached after the press": {...base, render: true, attachUs: 880_000},
    "R32-1 processor detector endpoint with 8 ms late labels": {...base, widthUs: 5_000, offUs: 5_000, lagUs: 8_000, nativeRelease: true},
    "R32-1 processor detector endpoint as the source ends": {...base, widthUs: 5_000, offUs: 5_000, lagUs: 8_000, nativeRelease: true, end: "eof", endUs: 996_000},
    "R32-2 processor end-of-stream 5 ms past an exact release": {...base, end: "eof", endUs: 1_005_000},
    "R32-2 processor end-of-stream at the old cut": {...base, widthUs: 5_000, offUs: 5_000, lagUs: 8_000, end: "eof", endUs: 1_002_000},
    "R32-2 processor hide with end-of-stream at the old cut": {...base, widthUs: 5_000, offUs: 5_000, lagUs: 8_000, exit: "hide", end: "eof", endUs: 1_002_000},
    "R32-3 processor composer with a 90 ms clock and late labels": {...base, widthUs: 90_000, offUs: 90_000, lagUs: 8_000, exit: "composer"},
    "R32-3 processor composer with a 53 ms stamp stall": {...base, widthUs: 5_000, offUs: 5_000, lagUs: 8_000, exit: "composer", jump: {atUs: 990_000, ms: 53}},
    "R32-4 processor late B pressed 1 ms before A's release": {...base, widthUs: 5_000, offUs: 5_000, lagUs: 8_000, successor: {gapMs: -1, holdMs: 100, lateUs: 1_300_000}},
    "R32-4 processor late B sealed short on a stamp stall": {...base, widthUs: 5_000, offUs: 5_000, lagUs: 8_000, successor: {gapMs: 10, holdMs: 90, lateUs: 1_300_000}, jump: {atUs: 1_090_000, ms: 53}},
    "R32-4 processor late B with a 60 ms clock": {...base, widthUs: 60_000, offUs: 60_000, lagUs: 8_000, successor: {gapMs: 5, holdMs: 95, lateUs: 1_300_000}},
    "R39-1 processor without a clock, zeros after the arm": {...base, sound: false, noClock: true},
    "R39-1 processor pre-press sound, no reads after the arm": {...base, widthUs: 5_000, end: "eof", endUs: 800_000, exit: "deadline", releaseUs: 1_200_000},
    "R39-2 worklet reported drop in a zero turn": {...base, render: true, sound: false, drop: {atUs: 900_000, quanta: 1, atEnd: false}},
    "R39-2 processor counted loss in a zero turn": {...base, sound: false, counter: 0, hole: {atUs: 900_000, ms: 10}},
    "Q2 processor overlap, counter rise before the cut, silent": {...base, sound: false, widthUs: 40_000, offUs: 40_000, counter: 0, releaseUs: 900_000, hole: {atUs: 850_000, ms: 10}, successor: {gapMs: 20, holdMs: 100}},
    "Q2 processor overlap, counter rise before the cut, sounded": {...base, widthUs: 40_000, offUs: 40_000, counter: 0, releaseUs: 900_000, hole: {atUs: 850_000, ms: 10}, successor: {gapMs: 20, holdMs: 100}},
    "Q2 worklet overlap, only A sounded": {...base, render: true, releaseUs: 960_000, successor: {gapMs: 8, holdMs: 160}, quiet: [[0, 880_000], [888_000, 1e12]]},
    "Q2 worklet overlap, only B sounded": {...base, render: true, releaseUs: 960_000, successor: {gapMs: 8, holdMs: 160}, quiet: [[0, 1_048_000], [1_056_000, 1e12]], contestedSound: true},
    "Q2 worklet overlap, B's only sound past A's range": {...base, render: true, releaseUs: 960_000, successor: {gapMs: 8, holdMs: 160}, quiet: [[0, 1_112_000], [1_120_000, 1e12]]},
    "N1 worklet press inside a quantum, hide": {...base, render: true, lagUs: 4_000, exit: "hide"},
    "N3 worklet drop on the quantum at release + T": {...base, render: true, lagUs: 40_000, releaseUs: 1_200_000, drop: {atUs: 1_260_000, quanta: 3, atEnd: false}},
    "N2 worklet end-of-stream after rendering reached the release": {...base, render: true, lagUs: 10_000, end: "eof", endUs: 1_090_000},
    "N2 worklet suspend as rendering reaches the release": {...base, render: true, lagUs: 10_000, releaseUs: 860_000, end: "suspend", endUs: 850_000},
    "R48-1 processor complete turn drafts after the source stops": {...base, widthUs: 20_000, offUs: 0, end: "eof", endUs: 1_010_000},
    "R48-2 processor 53 ms jump near the release, stopped reads": {...base, jump: {atUs: 980_000, ms: 53}, end: "eof", endUs: 1_005_000},
    "R48-3 worklet re-press inside the 110 ms margin": {...base, render: true, releaseUs: 1_004_000, successor: {gapMs: 105, holdMs: 230}},
    "R48-4 processor split with a short A and B unproved": {...base, widthUs: 5_000, lagUs: 8_000, successor: {gapMs: 5, holdMs: 100}, jump: {atUs: 1_090_000, ms: 53}},
    "R48-4 processor B held past A's deadline makes a card": {...base, successor: {gapMs: 5, holdMs: 3000}, deadlineAUs: 2_500_000},
    "R48-4 worklet B held past A's deadline makes a card": {...base, render: true, successor: {gapMs: 5, holdMs: 3000}, deadlineAUs: 2_500_000},
    "R48-5 processor composer cut by a ready successor": {...base, widthUs: 20_000, exit: "composer", successor: {gapMs: 5, holdMs: 115}},
    "R48-5 processor composer with an early clock label": {...base, lagUs: -8_000, exit: "composer"},
    "R48-5 processor composer with a 75 ms label jump inside the hold": {...base, widthUs: 5_000, exit: "composer", releaseUs: 1_200_000, jump: {atUs: 1_000_000, ms: 75}},
    "Ruling 10 processor hide after a 21 ms label jump": {...base, lagUs: -8_000, burst: {burst: 4, phase: 2}, exit: "hide", jump: {atUs: 900_000, ms: 21}, end: "none", endUs: 1_090_000},
    "D1 processor hold at its hard deadline, labels 8 ms late": {...base, widthUs: 5_000, offUs: 5_000, lagUs: 8_000, exit: "deadline", end: "eof", endUs: 890_000, releaseUs: 860_000},
    "D2 processor card after a 53 ms jump inside B": {...base, lagUs: -8_000, counter: 0, jump: {atUs: 1_060_000, ms: 53}, successor: {gapMs: 10, holdMs: 230}},
    "N6 processor counted discard just after the release": {...base, lagUs: 8_000, counter: 0, hole: {atUs: 995_000, ms: 31}, end: "eof", endUs: 1_030_000},
    "R48-5 worklet composer draft states no bound": {...base, render: true, exit: "composer"},
    "R48-7 worklet forward render step before the release": {...base, render: true, jump: {atUs: 992_000, ms: 120}},
  };

  const pair = {gapMs: 5, holdMs: 235};
  const processorPair = {...base, widthUs: 24_000, lagUs: 18_000, successor: pair};
  const workletPair = {...base, render: true, lagUs: 40_000, successor: pair};
  const deadlinePair = {deadlineAUs: 12_000_000, noIdle: true, successor: {...pair, holdMs: 11_075}};
  const disposition = (id, want, invariant) => ({fail, outcome}) => {
    if (!(outcome[id] ?? []).includes(want)) fail(invariant, {id, expected: want, outcomes: outcome[id] ?? []});
  };
  function nativeBoundaryKnowledge(data) {
  if (!data.frameInput) throw Error('native ownership oracle requires input-side clock events');
  const known = {}, ids = data.ids;
  let clock = false;
  for (const event of data.frameInput.events) {
    if (event.type === 'evidence') clock = Number.isFinite(event.lowerUs) && Number.isFinite(event.upperUs)
      && event.lowerUs <= event.upperUs;
    else if (event.type === 'clock-refused') clock = false;
    else if (['arm', 'late-input'].includes(event.type)) (known[event.id] ??= {}).start ??= clock;
    else if (['release', 'draft', 'deadline', 'cancel'].includes(event.type))
      (known[event.id] ??= {}).end ??= Number.isFinite(event.nativeUs) || clock;
    else if (event.type === 'interrupt') for (const id of ids) (known[id] ??= {}).end ??= clock;
  }
  return known;
}
  function nativeAssignedContract(s, data, {loss}) {
  const {ids, hold, frames, input} = data, us = 62.5;
  if (!input.some(sample => sample !== 0)) return {};
  const bounds = nativeBoundaryKnowledge(data), ranges = {}, selected = new Set();
  const released = h => ['release', 'detector'].includes(h.exit);
  const indexAt = at => {
    for (let n = 0; n < frames.length; n++) {
      const f = frames[n], index = f.src + Math.ceil((at - f.label) / us);
      if (index < (frames[n + 1]?.src ?? Infinity)) return n ? Math.max(index, f.src) : index;
    }
    return input.length;
  };
  const complete = id => !loss(id).length && s.widthUs <= 100000;
  for (const id of ids) ranges[id] = {lo: hold[id].press - s.lowerUs - s.widthUs,
    hi: hold[id].exit === 'detector' ? hold[id].end - s.offUs : hold[id].end - s.lowerUs + 20000};
  for (let n = 1; n < ids.length; n++) {
    const a = ids[n - 1], b = ids[n];
    if (!released(hold[a]) || !released(hold[b]) || hold[a].late || hold[b].late || s.attachUs > hold[a].press
      || !bounds[a]?.start || !bounds[a]?.end || !bounds[b]?.start || !bounds[b]?.end
      || ranges[a].hi <= ranges[b].lo) continue;
    if (complete(a) && complete(b) && !(a === 'A' && s.deadlineAUs && hold[b].end >= s.deadlineAUs))
      ranges[a].hi = ranges[b].lo;
    else { ranges[b].lo = Math.max(ranges[b].lo, ranges[a].hi); ranges[b].reserved = complete(a) && s.receiptDelayUs !== Infinity; }
    selected.add(a); selected.add(b);
  }
  const result = {};
  for (const id of selected) {
    const h = hold[id], {lo, hi} = ranges[id];
    const first = Math.max(0, Math.min(input.length, indexAt(lo)));
    const end = Math.max(first, Math.min(input.length, indexAt(hi)));
    const voiced = input.slice(first, end).some(v => v !== 0);
    const reasons = loss(id, {forSilence: !voiced});
    if (lo > h.press - s.lowerUs && !ranges[id].reserved) reasons.push('opening-assigned-away');
    if (reasons.length === 1 && reasons[0] === 'opening-assigned-away' && s.widthUs <= 100000) continue;
    const proved = !reasons.length && s.widthUs <= 100000;
    const receiptMissing = s.receiptDelayUs === Infinity;
    result[id] = {first, end, lo, hi, voiced, loss: reasons,
      expected: proved ? voiced ? receiptMissing ? 'draft' : 'sealed' : 'not-recorded:no_sound'
        : voiced ? 'draft' : 'not-recorded:unproved_capture'};
  }
  return result;
}
  const nativeContestedOnlyOutcome = ({fail, outcome}) => {
    for (const [id, expected] of [['A', 'not-recorded:no_sound'], ['B', 'sealed']])
      if (!(outcome[id] ?? []).includes(expected)) fail(id === 'A' ? 5 : 3, {id, expected, outcomes: outcome[id] ?? []});
  };
  const independentSoundedFirst = ({fail, outcome}) => {
    for (const [id, expected] of [['A', 'sealed'], ['B', 'not-recorded:no_sound']])
      if (!(outcome[id] ?? []).includes(expected)) fail(id === 'A' ? 3 : 5, {id, expected, outcomes: outcome[id] ?? []});
  };
  const wholeA = ({fail, kept, outcome}, allowCard = false) => {
    if (allowCard && outcome.A?.includes("overlap")) return;
    const a = kept.find(k => k.id === "A" && k.kind === "sent");
    if (!a || a.phys.at(-1) < 15_999) {
      fail(4, {id: "A", expectedReleaseSample: 16_000, sentEnd: a ? a.phys.at(-1) + 1 : null});
    }
  };
  const draftThrough = (minimum, start) => ({fail, kept}) => {
    const a = kept.find(k => k.id === "A" && k.kind === "draft");
    if (!a || a.end < minimum || (start !== undefined && a.first !== start)) {
      fail(1, {id: "A", expectedFirst: start, minimumEnd: minimum, draft: a ? [a.first, a.end] : null});
    }
  };
  const counterEdge = {...base, counter: 0, revisedCounter: true,
    pressUs: 500_000, releaseUs: 750_000, successor: {gapMs: 50, holdMs: 200},
    hole: {atUs: 900_000, ms: 10}, barriers: [900_000, 1_300_000]};
  const cardSaturation = render => {
    const holds = [];
    const losses = [];
    for (let i = 0; i < 8; i++) {
      const start = 800_000 + i * 800_000;
      holds.push({press: start, end: start + 200_000, exit: "release"},
        {press: start + 205_000, end: start + 440_000, exit: "release"});
      losses.push({atUs: start + 304_000, ms: 40, quanta: 1});
    }
    holds.push({press: 7_200_000, end: 7_600_000, exit: "release"});
    return {...base, render, widthUs: render ? 0 : 24_000, holds,
      ...(render ? {drops: losses} : {holes: losses}),
      expected: ({fail, effects, outcome}) => {
        const cards = effects.filter(e => e.type === "overlap").length;
        if (cards !== 0) fail(4, {expectedCards: 0, cards});
        if (effects.some(e => e.type === "refused" && e.id === "Q") && !outcome.Q) {
          fail(7, {id: "Q", refusedWithoutOutcome: true, cards});
        }
      }};
  };
  const stalledReceipt = model => ({...model, ...deadlinePair, coreDeadline: true,
    successor: {...pair, holdMs: 11_095, exit: "cancel"}, receiptDelayUs: Infinity,
    feedUntilUs: 1_200_000, end: "eof", endUs: 12_110_000, expected: disposition("A", "draft", 7)});
  Object.assign(NAMED, {
    "R52-1 processor successor opens composer": {...processorPair, successor: {...pair, exit: "composer"}, expected: observation => wholeA(observation, true)},
    "R52-1 worklet successor opens composer": {...workletPair, successor: {...pair, exit: "composer"}, expected: observation => wholeA(observation, true)},
    "R52-2 worklet composer hands off to B": {...workletPair, exit: "composer", expected: ({fail, kept, effects}) => {
      const b = kept.find(k => k.id === "B" && k.kind === "sent");
      if (!b || b.phys[0] > 16_080) fail(1, {id: "B", expectedOpening: 16_080, sentFirst: b?.phys[0] ?? null});
      const a = kept.find(k => k.id === "A" && k.kind === "draft");
      const diagnostic = effects.find(e => e.name === "capture.composer_end_set_by_successor" && e.id === "A" && e.successor === "B");
      if (a && !diagnostic) fail(6, {id: "A", successorCutMissing: true, draftEnd: a.end});
    }},
    "R52-3 counter receipt exactly at the hole": {...counterEdge, expected: disposition("B", "draft", 4)},
    "R52-3 control receipt one frame earlier": {...counterEdge, barriers: [890_000, 1_300_000], expected: disposition("B", "draft", 4)},
    "R52-4 processor cancels B after A deadline": {...processorPair, ...deadlinePair,
      successor: {...deadlinePair.successor, exit: "cancel"}, expected: wholeA},
    "R52-4 worklet cancels B after A deadline": {...workletPair, ...deadlinePair,
      successor: {...deadlinePair.successor, exit: "cancel"}, expected: wholeA},
    "R52-5 processor only A tail has sound": {...processorPair, contestedSound: true,
      quiet: [[0, 980_000], [1_000_000, Infinity]], expected: nativeContestedOnlyOutcome},
    "R52-5 worklet only A tail has sound": {...workletPair, contestedSound: true,
      quiet: [[0, 984_000], [1_000_000, Infinity]], expected: independentSoundedFirst},
    "R52-6 processor proposal at deadline never acknowledged": stalledReceipt(processorPair),
    "R52-6 worklet proposal at deadline never acknowledged": stalledReceipt(workletPair),
    "R52-7 late worklet attachment with silent overlap": {...base, render: true, sound: false,
      pressUs: 200_000, attachUs: 320_000, releaseUs: 600_000, successor: pair,
      expected: disposition("A", "not-recorded:unproved_capture", 5)},
    "R52-8 eight processor cards exhaust the ledger": cardSaturation(false),
    "R52-8 eight worklet cards exhaust the ledger": cardSaturation(true),
    "R52-9 coarse composer loses transient jumped frame": {...base, widthUs: 120_000, exit: "composer",
      labelSteps: [{atUs: 980_000, ms: 75}, {atUs: 990_000, ms: -75}], end: "eof", endUs: 1_005_000,
      expected: draftThrough(16_080)},
    "R52-9 long jumped frame exceeds finite composer bound": {...base, exit: "composer",
      longFrame: {atUs: 990_000, samples: 1_600},
      labelSteps: [{atUs: 990_000, ms: 53}, {atUs: 1_090_000, ms: -53}], end: "eof", endUs: 1_090_000,
      expected: draftThrough(17_440)},
    "R52-9 rise that falls from 60 to 22 ms": {...base, exit: "composer",
      labelSteps: [{atUs: 980_000, ms: 60}, {atUs: 990_000, ms: -38}], end: "eof", endUs: 1_120_000},
    "R52-10 worklet EOF with 40 ms stamp step": {...base, render: true,
      jump: {atUs: 1_040_000, ms: 40}, end: "eof", endUs: 1_072_000, expected: disposition("A", "draft", 4)},
    "R52-10 worklet EOF with 75 ms stamp step": {...base, render: true,
      jump: {atUs: 1_040_000, ms: 75}, end: "eof", endUs: 1_072_000, expected: disposition("A", "draft", 4)},
    "R52 S3 suspend flush cannot prove missing tail": {...workletPair, successor: null,
      end: "suspend", endUs: 976_000, expected: disposition("A", "draft", 4)},
    "R52-11 coarse clock release draft": {...base, widthUs: 200_000, end: "eof", endUs: 1_080_000,
      expected: draftThrough(16_320, 9_600)},
    "R52-11 coarse clock composer control": {...base, widthUs: 200_000, exit: "composer", end: "eof", endUs: 1_080_000,
      expected: draftThrough(16_320, 9_600)},
    "R52-11 coarse clock hide control": {...base, widthUs: 200_000, exit: "hide", end: "eof", endUs: 1_080_000,
      expected: draftThrough(16_320, 9_600)},
    "R52 L1 paced labels and counted discard": {...counterEdge, labelSteps: [{atUs: 0, ms: 10}, {atUs: 910_000, ms: -10}],
      expected: disposition("B", "draft", 4)},
  });

  function* additionalSchedules() {
    for (const render of [false, true]) {
      const model = {...base, render};
      const producer = render ? "worklet" : "processor";
      for (const gapMs of [5, 50, 105, 125]) {
        for (const exit of ["release", "composer", "cancel", "hide", "deadline", "detector"]) {
          for (const lagUs of [0, render ? 40_000 : 18_000]) {
            const b = {press: 1_000_000 + gapMs * 1000, end: 1_240_000, exit};
            const a = {press: 800_000, end: 1_000_000, exit: "release"};
            const prefix = `${producer} B ${exit}, gap ${gapMs} ms, lag ${lagUs / 1000} ms`;
            yield {name: prefix, s: {...model, lagUs, holds: [a, b]}};
            if (exit !== "hide") {
              const c = {press: 1_245_000, end: 1_480_000, exit: "release"};
              yield {name: `${prefix}, plus C`, s: {...model, lagUs, holds: [a, b, c]}};
            }
          }
        }
      }
      for (const exit of ["release", "cancel", "composer"]) {
        for (const receiptDelayUs of [0, 200_000]) {
          yield {name: `${producer} B ${exit} after deadline, receipt ${receiptDelayUs}`,
            s: {...model, ...deadlinePair, lagUs: render ? 40_000 : 18_000, widthUs: render ? 0 : 24_000,
              successor: {...deadlinePair.successor, exit}, receiptDelayUs,
              expected: receiptDelayUs === 0 ? wholeA : undefined}};
        }
      }
      for (const receiptDelayUs of [200_000, Infinity]) {
        yield {name: `${producer} ordinary proposal, receipt ${receiptDelayUs}`,
          s: {...model, receiptDelayUs, noIdle: true}};
      }
      for (const sound of [false, true]) {
        for (const attachUs of [820_000, 920_000]) {
          yield {name: `${producer} attach at ${attachUs}, sound ${sound}`,
            s: {...model, sound, attachUs, successor: pair}};
        }
      }
    }
    for (const clean of [890_000, 900_000]) {
      for (const paced of [false, true]) {
        const labelSteps = paced ? [{atUs: 0, ms: 10}, {atUs: 910_000, ms: -10}] : undefined;
        yield {name: `processor counter clean at ${clean}, paced ${paced}`,
          s: {...counterEdge, labelSteps, barriers: [clean, 1_300_000], expected: disposition("B", "draft", 4)}};
      }
    }
  }

  const results = [];
  const schedules = [];
  NAMED["Q2 worklet overlap, only B sounded"].expected = independentSoundedFirst;
  if (named) for (const [name, s] of Object.entries(NAMED)) schedules.push({name, s: {...s, seed: name}});
  for (const seed of seeds) {
    for (let i = 0; i < count; i++) {
      const s = generate(seed * 7919 + i);
      if (seed === 1 && i === 202) Object.assign(s, {contestedSound: true, expected: independentSoundedFirst});
      if (seed === 1 && i === 372 || seed === 2 && [269, 306].includes(i)) {
        s.expected = disposition("A", "draft", 4);
      }
      schedules.push({name: `seed ${seed}:${i}`, s});
    }
  }
  if (extensions) schedules.push(...additionalSchedules());
  const limits = [];
  const outside = [];
  const coverage = {splits: {processor: 0, worklet: 0}, cards: {processor: 0, worklet: 0}};
  for (const {name, s} of schedules) {
    let bad;
    try {
      if (s.coreDeadline && deadlineReceipt) {
        const {proposals, outcomes, faults} = deadlineReceipt(s.render);
        bad = [];
        if (!proposals.length || faults.length || proposals.some(p => !p.exact)) {
          bad.push({invariant: 1, detail: {proposals, faults}});
        }
        if (outcomes.length !== 1 || outcomes[0].type !== "draft") {
          bad.push({invariant: 7, detail: {id: "A", proposals, outcomes}});
        } else if (!outcomes[0].exact || (!s.render && outcomes[0].end < 16_000)) {
          bad.push({invariant: 1, detail: {id: "A", incompleteFallback: outcomes[0]}});
        }
      } else bad = check(s, run(s));
    } catch (error) {
      bad = [{invariant: 0, detail: {error: String(error && error.stack || error).slice(0, 300)}}];
    }
    const producer = s.render ? "worklet" : "processor";
    if (bad.split) coverage.splits[producer]++;
    coverage.cards[producer] += bad.cards ?? 0;
    if (bad.length) results.push({name, schedule: s, violations: bad, ...(s.render ? {physicalInput: bad.physicalInput, observations: bad.observations} : {})});
    if (bad.limits?.length) outside.push(name);
    if (bad.limits?.length) limits.push({name, limits: bad.limits});
  }
  return {schedules: schedules.length, failing: results, limits, outside, coverage, debug: (name) => { const x = schedules.find(q => q.name === name); const r = run(x.s); return r.effects.filter(e => ['publication','sealed','draft','not-recorded','overlap','discarded'].includes(e.type)).map(e => [e.type, e.id, e.first ?? e.raw?.first, e.end ?? e.raw?.end, e.reason]); }};
}
