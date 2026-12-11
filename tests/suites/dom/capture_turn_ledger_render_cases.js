(TurnLedger, InputJournal, seeds, RenderBatcher) => {
  // The worklet producer: each 128-sample quantum is stamped with the Date.now() its
  // process() call read and handed to the shipped RenderBatcher, whose batches the ledger
  // worker reads and gives back. The page's gesture times are on the same wall clock.
  // Nothing in the rules uses the capture-to-render delay D; this model draws it, including
  // D > T, only to build the stamps. A worker stall holds every input the worker would
  // receive (batches, gestures, barriers) until it ends; the worklet keeps rendering.
  const T = 100_000;
  const Q = 128;
  const QUS = 8_000;
  const HOP = 2_000;
  const LOOKBACK = 400_000;
  const QUANTA = 700;
  // The pool bound the design derives: ceil((idle deadline 2000 ms + T 100 ms) / 128 ms) + 1 filling.
  const POOL_BOUND = 18;
  const owner = "original";
  const session = "session";
  const coverage = {single: 0, long: 0, split: 0, clearAfterTail: 0, tap: 0, cancelled: 0, refused: 0, late: 0,
    handsFree: 0, suspend: 0, eof: 0, shortStopped: 0, coveredStopped: 0, dOverT: 0, burst: 0, stall: 0, workerStall: 0, dropped: 0};
  const boundary = {moved: [], loss: null, successor: null};

  // Render stamps: capture time + D, in bursts of `burst` quanta stamped together, with an
  // optional stall that delays everything after it. Whole milliseconds, never decreasing.
  function stamps({d, burst, stallAt, stall}) {
    const out = [];
    for (let q = 0; q < QUANTA; q++) {
      const last = Math.min(QUANTA - 1, (Math.floor(q / burst) + 1) * burst - 1);
      const extra = last >= stallAt ? stall : 0;
      out.push(Math.floor((last * QUS + QUS + d + extra) / 1000) * 1000);
    }
    return out;
  }

  function* schedules() {
    for (const seed of seeds) {
      for (const d of [2_000, 10_000, 25_000]) {
        for (const gap of [8_000, 16_000, 32_000, 64_000]) {
          yield {seed, mode: "repress", fate: "sent", d, gap, burst: 1,
            stallAt: 1000, stall: 0, stopAt: 0, lag: 0, workerStall: 0};
        }
      }
      for (const mode of ["eof", "suspend"]) {
        yield {seed, i: `covered-${mode}`, mode, fate: "sent", d: 2_000, gap: 0, burst: 1,
          stallAt: 1000, stall: 0, stopAt: 300_000, lag: 0, workerStall: 0};
      }
      yield {seed, i: "boundary-successor", mode: "repress", fate: "sent", d: 10_000,
        gap: 104_000, burst: 1, stallAt: 1000, stall: 0, stopAt: 0, lag: 0,
        workerStall: 3_000_000, releaseA: 4_000_000, releaseB: 4_900_000, stallFrom: 600_000};
      yield {seed, i: "boundary-stopped", mode: "eof", fate: "sent", d: 10_000,
        gap: 0, burst: 1, stallAt: 1000, stall: 0, stopAt: 110_000, lag: 0,
        workerStall: 3_000_000, releaseA: 4_000_000, stallFrom: 600_000};
      let state = seed >>> 0;
      const random = n => {
        state ^= state << 13;
        state ^= state >>> 17;
        state ^= state << 5;
        return (state >>> 0) % n;
      };
      for (let i = 0; i < 1500; i++) {
        const mode = ["single", "long", "repress", "repress", "late", "handsFree", "suspend", "eof"][random(8)];
        yield {seed, i, mode,
          d: [2, 10, 25, 45, 90, 130][random(6)] * 1000,
          burst: 1 + random(3),
          stallAt: random(2) ? 1000 : 150 + random(200),
          stall: [0, 30_000, 150_000][random(3)],
          gap: random(260) * 1000,
          fate: ["sent", "tap", "cancelled", "refused"][random(4)],
          stopAt: random(T / 1000 + 21) * 1000,
          lag: random(4) * 1000,
          workerStall: mode === "handsFree" ? 0 : [0, 0, 1_000_000, 2_000_000, 3_000_000, 5_000_000][random(6)]};
      }
    }
  }

  function stimulus(config) {
    const s = stamps(config);
    const pressA = 500_000;
    // A long hold outlasts the pool, so a worker stall inside it can drop quanta it owns.
    const releaseA = config.releaseA ?? (config.mode === "long" ? 4_000_000 : 1_500_000);
    const pressB = releaseA + config.gap;
    const releaseB = config.releaseB ?? 2_900_000;
    const stallFrom = config.stallFrom ?? (config.mode === "long" ? pressA + 100_000 : releaseA - 200_000);
    const stall = config.workerStall ? [stallFrom, stallFrom + config.workerStall] : null;
    const events = [];
    // `ledger`: the worker receives it, so a worker stall holds it.
    const at = (when, type, fields = {}, ledger = true) => events.push({...fields, when, order: events.length, type, ledger});
    at(0, "attach", {source: 1, timeKind: "render", tailUs: T, epoch: "e"});
    const flushRequest = when => at(when, "flush-request", {}, false);
    // The press handler enables the track at once; the worker hears of the press later.
    const arm = (id, pressUs, deliveredUs, type = "arm") => {
      at(deliveredUs, "page-press", {id}, false);
      at(deliveredUs, type, {id, owner, session, mode: "manual", pressUs, deliveredUs, input: "mouse"});
    };
    const journaled = ["arm", "late-input", "promote", "policy", "release", "cancel"];
    const grant = (id, atUs) => { at(atUs, "promote", {id}); at(atUs, "policy", {id, granted: true}); };
    const release = (id, atUs) => {
      at(atUs + config.lag, "release", {id, atUs});
      flushRequest(atUs + config.lag);
      flushRequest(atUs + T);
    };
    let stopUs = Infinity;
    if (config.mode === "handsFree") {
      // Edges are sample indices from the worker's meter: onset and endpoint of each utterance.
      const onsetA = 60 * Q;
      const endA = 190 * Q;
      const onsetB = endA + Math.floor(config.gap / QUS) * Q;
      const endB = onsetB + 120 * Q;
      const edgeAt = index => s[Math.min(QUANTA - 1, Math.ceil(index / Q))] + HOP;
      at(edgeAt(onsetA), "arm", {id: "A", owner, session, mode: "auto", pressSample: onsetA, deliveredUs: edgeAt(onsetA)});
      grant("A", edgeAt(onsetA));
      at(edgeAt(endA), "release", {id: "A", releaseSample: endA});
      at(edgeAt(onsetB), "arm", {id: "B", owner, session, mode: "auto", pressSample: onsetB, deliveredUs: edgeAt(onsetB)});
      grant("B", edgeAt(onsetB));
      at(edgeAt(endB), "release", {id: "B", releaseSample: endB});
    } else {
      arm("A", pressA, pressA + config.lag);
      grant("A", pressA + 200_000);
      release("A", releaseA);
      if (config.mode === "repress") {
        arm("B", pressB, pressB + config.lag);
        flushRequest(pressB + config.lag);
        if (config.fate === "tap") at(pressB + 150_000, "cancel", {id: "B", atUs: pressB + 150_000});
        else if (config.fate === "refused") {
          at(pressB + 200_000, "promote", {id: "B"});
          at(pressB + 200_000, "policy", {id: "B", granted: false, atUs: pressB + 200_000});
        } else {
          grant("B", pressB + 200_000);
          if (config.fate === "cancelled") at(pressB + 700_000, "cancel", {id: "B", atUs: pressB + 700_000});
          else release("B", releaseB);
        }
      }
      if (config.mode === "late") {
        // Pressed inside A's tail, delivered after A has certainly sealed.
        arm("B", pressB, releaseA + T + 400_000, "late-input");
        grant("B", releaseA + T + 400_000);
        release("B", releaseB);
      }
      if (config.mode === "suspend" || config.mode === "eof") stopUs = releaseA + config.stopAt;
      if (stopUs < Infinity) at(stopUs, config.mode === "eof" ? "eof" : "flush", {source: 1, reason: "suspend"});
      // The page's frames: an input barrier every 16 ms, none once the page is suspended.
      for (let t = 0; t < 5_600_000 && t < stopUs; t += 16_000) at(t + 1, "input-barrier", {atUs: t + 1});
    }
    // Each input the page records counts at the moment it records it.
    for (const event of events.filter(e => journaled.includes(e.type))) at(event.when, "page-input", {}, false);
    // The worklet renders until the page stops.
    for (let q = 0; q < QUANTA && s[q] < stopUs; q++) at(s[q], "quantum", {q}, false);
    return {events, s, stall, bounds: {pressA, releaseA, pressB, releaseB, stopUs}};
  }

  // Sample i of the stream carries marker(i); the stream is longer than Int16 can count.
  const marker = i => (i % 32000) + 1;

  function simulate(config, {events, s, stall}) {
    const due = event => (event.ledger && stall && event.when >= stall[0] && event.when < stall[1]) ? stall[1] : event.when;
    const key = event => [due(event), event.when, event.order];
    const before = (a, b) => { const x = key(a); const y = key(b); return x[0] - y[0] || x[1] - y[1] || x[2] - y[2]; };
    const queue = events.slice().sort(before);
    let order = events.length;
    const insert = event => {
      let low = 0;
      let high = queue.length;
      while (low < high) {
        const mid = (low + high) >> 1;
        if (before(queue[mid], event) <= 0) low = mid + 1;
        else high = mid;
      }
      queue.splice(low, 0, event);
    };
    const ledger = new TurnLedger();
    const pending = [];
    const journal = new InputJournal({post: event => pending.push(...ledger.accept(event)),
      requestFrame: () => {}, timeOriginMs: 0});
    const obs = {sealed: new Map(), drafts: new Map(), cards: [], late: [], erased: [], deliveredQ: [], dropAt: [],
      enabledAt: new Map(), inputLive: [], error: null, stoppedAtBoundary: null};
    const proposals = new Map();
    const releases = new Map();
    let stopped = false;
    let barrierUs = -Infinity;
    // The track: push-to-talk enables it in the press handler and disables it only on the
    // ledger's capture-live false; hands-free keeps it live. A disabled track delivers zeros.
    const handsFree = config.mode === "handsFree";
    const track = [[-Infinity, handsFree]];
    const liveAt = t => track.findLast(([at]) => at <= t)[1];
    // The page counts the inputs it records, at the moment it records them. A capture-live
    // false the ledger computed before reading all of them is stale: a newer press may be
    // among the unread, so the page keeps the track on.
    let pageRevision = 0;
    let posting = null;
    let outstanding = 0;
    let flushPending = false;
    const batcher = new RenderBatcher({post: (batch) => {
      outstanding++;
      insert({type: "deliver", batch, quanta: posting.splice(0), when: posting.at ?? 0, order: order++, ledger: true});
    }});
    const fail = message => { obs.error = message; return obs; };
    posting = [];
    while (queue.length) {
      const event = queue.shift();
      const {when: _when, order: _order, ledger: _ledger, ...input} = event;
      if (event.type === "quantum") {
        const {q} = event;
        const live = liveAt((q + 1) * QUS);
        obs.inputLive[q] = live;
        const channel = new Float32Array(Q);
        if (live) for (let i = 0; i < Q; i++) channel[i] = (marker(q * Q + i) + 0.5) / 0x7fff;
        const before = batcher.stats();
        posting.push(q);
        posting.at = s[q] + HOP;
        batcher.push(channel, s[q] / 1000);
        const after = batcher.stats();
        if (after.pendingDropped > before.pendingDropped) {
          posting.pop();
          if (before.free !== 0 || before.allocated !== batcher.poolMax || before.filling !== null) {
            return fail("a quantum dropped while a buffer was available");
          }
          obs.dropped = (obs.dropped ?? 0) + 1;
        } else if (flushPending) {
          // A release, a press or the tail ends the batch at the next quantum (F4).
          if (after.filling !== null) return fail("a flush request did not send the batch");
          flushPending = false;
        }
        if (after.allocated > POOL_BOUND) return fail("the pool grew past its derived bound");
        continue;
      }
      if (event.type === "flush-request") { batcher.requestFlush(); flushPending = true; continue; }
      if (event.type === "page-input") { pageRevision++; continue; }
      if (event.type === "page-press") {
        obs.enabledAt.set(event.id, event.when);
        if (!liveAt(event.when)) track.push([event.when, true]);
        continue;
      }
      if (event.type === "deliver") {
        const {batch, quanta} = event;
        if (!stopped) {
          if (batch.dropped) obs.dropAt.push(obs.deliveredQ.length * Q);
          obs.deliveredQ.push(...quanta);
        }
        pending.push(...ledger.accept({type: "read", source: 1, rate: 16000,
          pcm: batch.pcm.slice(0, batch.filled * Q), renderUs: Array.from(batch.stamps.subarray(0, batch.filled)).map(ms => ms * 1000),
          dropped: batch.dropped}));
        batcher.giveBack(batch);
        outstanding--;
        if (batch.pcm.some(x => x !== 0) || batch.stamps.some(x => x !== 0)) return fail("a returned buffer was not zeroed");
      } else if (["attach", "eof", "flush", "input-barrier"].includes(event.type)) {
        if (event.type === "eof" || event.type === "flush") stopped = true;
        if (event.type === "input-barrier") barrierUs = Math.max(barrierUs, event.atUs);
        pending.push(...ledger.accept(input));
      } else {
        if (event.type === "release") releases.set(event.id, event);
        journal.record(input);
      }
      if (["eof", "suspend"].includes(config.mode) && obs.stoppedAtBoundary === null && releases.has("A")) {
        const releaseUs = releases.get("A").atUs;
        let prior = null, priorQ = null, releaseQ = null;
        for (const q of obs.deliveredQ) {
          const runUs = prior === null ? s[q] : Math.min(s[q], prior + (q - priorQ) * QUS);
          if (releaseQ === null && runUs >= releaseUs) releaseQ = q;
          prior = runUs;
          priorQ = q;
        }
        const covered = releaseQ !== null && (obs.deliveredQ.at(-1) - releaseQ) * QUS >= T;
        if (stopped || (covered && barrierUs > releaseUs + T)) obs.stoppedAtBoundary = stopped;
      }
      const now = due(event);
      for (let effect; (effect = pending.shift());) {
        if (effect.type === "publication") {
          const release = releases.get(effect.id);
          if (!stopped && release?.atUs !== undefined && !(barrierUs > release.atUs + T)) {
            return fail("published before the input barrier passed the tail");
          }
          proposals.set(effect.id, effect);
          journal.publish(effect, () => true);
        }
        if (effect.type === "sealed") {
          if (obs.sealed.has(effect.id)) return fail("sealed twice");
          const {first, end, pcm} = proposals.get(effect.id);
          obs.sealed.set(effect.id, {first, end, pcm: Array.from(pcm)});
        }
        if (effect.type === "draft" && effect.pcm) obs.drafts.set(effect.id,
          {first: effect.first, end: effect.end, pcm: effect.pcm, continuity: effect.continuity});
        if (effect.type === "overlap") {
          obs.cards.push(effect);
          for (const id of effect.ids) journal.settle(id);
        }
        if (effect.type === "diagnostic" && effect.name === "capture.successor_after_publish") obs.late.push(effect);
        if (effect.type === "erase") obs.erased.push([effect.first, effect.end]);
        if (effect.type === "capture-live" && !handsFree && !effect.live && !(effect.revision < pageRevision)
          && liveAt(now)) track.push([now, false]);
        if (["discarded", "draft", "not-recorded"].includes(effect.type)) journal.settle(effect.id);
      }
    }
    obs.trackLiveAtEnd = liveAt(Infinity);
    return obs;
  }

  // The rules as written (design R9 and the closure's F1-F5, F8), on the quanta the ledger read.
  function expected(config, {s, bounds}, obs) {
    const delivered = obs.deliveredQ;
    const cut = t => {
      for (let k = 0; k < delivered.length; k++) if (s[delivered[k]] >= t) return k * Q;
      return null;
    };
    // A stamp step past T is a discontinuity, like a drop (R48 7): a gap before sample `at` as long as
    // the step, from where its quantum's run is.
    const steps = [];
    for (let k = 1; k < delivered.length; k++) {
      const step = s[delivered[k]] - s[delivered[k - 1]] - (delivered[k] - delivered[k - 1]) * QUS;
      if (step > T) steps.push({at: k * Q, k, step});
    }
    const stepAt = steps.map(({at}) => at);
    // The quanta's own run: each at most one quantum, and the quanta dropped, after the one before.
    const run = [];
    for (let k = 0; k < delivered.length; k++) {
      run.push(k ? Math.min(s[delivered[k]], run[k - 1] + (delivered[k] - delivered[k - 1]) * QUS) : s[delivered[0]]);
    }
    const runCut = t => {
      for (let k = 0; k < run.length; k++) if (run[k] >= t) return k * Q;
      return null;
    };
    // Whether a step falls in [first, end): between two of its samples, or at an edge with its span
    // reaching inside the turn's cut [startUs, endUs) (turn-ledger.js renderLossIn).
    const stepIn = (first, end, startUs = -Infinity, endUs = Infinity) => steps.some(({at, k, step}) =>
      (first < at && at < end) || (at === first && run[k] + step > startUs) || (at === end && run[k] < endUs));
    const timesOf = id => id === "A" ? [bounds.pressA, bounds.releaseA + T]
      : bounds.pressB !== undefined ? [bounds.pressB, bounds.releaseB + T] : [-Infinity, Infinity];
    // A turn spanning a counted drop or a step is not confirmed: it is kept as a draft, not sent.
    // Past a step its end is where its run reaches R + T, short of a later press (R48 7).
    // A hands-free turn is cut by the detector's sample indices: a step inside its span is loss
    // evidence and drafts exactly that span; one outside it changes nothing (lead ruling 6).
    const verdict = (want, samples = false) => {
      const sealed = {};
      const drafts = {};
      for (const [id, [first, end]] of Object.entries(want.sealed)) {
        const stepped = samples ? stepAt.some(at => first < at && at < end) : stepIn(first, end, ...timesOf(id));
        if (stepped && samples) {
          drafts[id] = [first, end];
        } else if (stepped) {
          // The later of the stamp cut and the run cut, never past what was delivered (lead, step 2b).
          const releaseUs = id === "A" ? bounds.releaseA : bounds.releaseB;
          drafts[id] = [first, Math.max(end, runCut(releaseUs + T) ?? delivered.length * Q)];
        } else if (obs.dropAt.some(at => first <= at && at <= end)) {
          drafts[id] = [first, end];
        } else sealed[id] = [first, end];
      }
      if (!samples) {
        for (const [id, [first, originalEnd]] of Object.entries(drafts)) {
          let end = originalEnd;
          let moved = null;
          while (true) {
            const k = end / Q;
            if (!Number.isInteger(k) || k >= delivered.length) break;
            const releaseUs = id === "A" ? bounds.releaseA : bounds.releaseB;
            const sourceStopped = obs.stoppedAtBoundary === true;
            const releaseQuantum = run.findIndex(stamp => stamp >= releaseUs);
            const label = s[delivered[k]];
            const loss = obs.dropAt.includes(end) || obs.dropAt.includes(end + Q)
              || (k > 0 && delivered[k] !== delivered[k - 1] + 1);
            const contiguous = !loss && (k === 0 || label - s[delivered[k - 1]] <= 4 * QUS);
            const inBound = releaseQuantum >= 0
              && delivered[k] - delivered[releaseQuantum] <= Math.ceil(T / QUS);
            const nextFirst = id === "A" ? want.sealed.B?.[0] ?? want.erase?.[0] ?? Infinity : Infinity;
            const witness = {config, id, end, label, nextFirst, quantum: delivered[k]};
            if (loss) boundary.loss ??= witness;
            if (contiguous && inBound && end + Q > nextFirst) boundary.successor ??= witness;
            if (!(sourceStopped && contiguous && inBound && end + Q <= nextFirst)) break;
            end += Q;
            drafts[id] = [first, end];
            moved = {seed: config.seed, i: config.i, id, first, from: originalEnd, to: end,
              sourceStopped, capEnd: (releaseQuantum + 1 + Math.ceil(T / QUS)) * Q};
          }
          if (moved) boundary.moved.push(moved);
        }
      }

      return {...want, sealed, drafts};
    };
    if (config.mode === "handsFree") {
      const {onsetA, endA, onsetB, endB} = bounds.hands;
      const firstA = Math.max(0, onsetA - LOOKBACK / 1_000_000 * 16000);
      const firstB = Math.max(endA, onsetB - LOOKBACK / 1_000_000 * 16000);
      return verdict({sealed: {A: [firstA, endA], B: [firstB, endB]}}, true);
    }
    const {pressA, releaseA, pressB, releaseB} = bounds;
    const startA = cut(pressA - 1000);
    const tailA = cut(releaseA + T);
    // Where A's audio ends: past a step, at the later of the two cuts (ruling 4); B starts there.
    const steppedA = tailA !== null && stepIn(startA, tailA, pressA, releaseA + T);
    const endA = steppedA ? Math.max(tailA, runCut(releaseA + T) ?? delivered.length * Q) : tailA;
    if (config.mode === "suspend" || config.mode === "eof") {
      const releaseQuantum = run.findIndex(stamp => stamp >= releaseA);
      const afterRelease = releaseQuantum < 0 ? 0 : delivered.at(-1) - delivered[releaseQuantum];
      coverage[afterRelease * QUS < T ? "shortStopped" : "coveredStopped"]++;
      if (afterRelease * QUS < T) {
        return {sealed: {}, drafts: {A: [startA, delivered.length * Q]}, draftContinuity: {A: "unverified"},
          stopped: true};
      }
      return verdict({sealed: {A: [startA, tailA ?? delivered.length * Q]}, stopped: tailA === null});
    }
    if (config.mode === "late") {
      // As native (turn-ledger.js:276-282): a press at R + T itself still counts as late, and so
      // does one inside the 110 ms stop margin (R48 3).
      const inTail = pressB <= releaseA + T;
      const inMargin = inTail || pressB < releaseA + 110_000;
      return verdict({sealed: {A: [startA, tailA], B: [inMargin ? endA : Math.max(endA, cut(pressB - 1000)), cut(releaseB + T)]},
        late: inTail && !steppedA});
    }
    if (config.mode === "single" || config.mode === "long") return verdict({sealed: {A: [startA, tailA]}});
    const startB = cut(pressB - 1000);
    if (pressB >= releaseA + T) {
      const sealed = {A: [startA, tailA]};
      // Inside the 110 ms stop margin B starts where A ends (R48 3).
      const firstB = pressB < releaseA + 110_000 ? endA : Math.max(endA, startB);
      if (config.fate === "sent") sealed.B = [firstB, cut(releaseB + T)];
      return verdict({sealed, clear: true});
    }
    // Both sent: A ends where B's press cut starts (F-1), B takes the rest, once both are proved;
    // a drop or a step past T in either leaves the pair a card (R48 4).
    if (config.fate === "sent") {
      const tailB = cut(releaseB + T);
      const endB = tailB !== null && stepIn(startB, tailB, pressB, releaseB + T)
        ? Math.max(tailB, runCut(releaseB + T) ?? delivered.length * Q) : tailB;
      const lossy = stepIn(startA, endB, pressA, releaseB + T) || obs.dropAt.some(at => startA <= at && at <= endB);
      if (lossy) return {sealed: {}, drafts: {}, card: {first: startA, end: Math.max(endA, endB)}};
      return verdict({sealed: {A: [startA, startB], B: [startB, tailB]}, split: true});
    }
    // B is not sent: A keeps its whole tail (F1); what B alone holds is erased (F8).
    const fateUs = config.fate === "tap" ? pressB + 150_000 : config.fate === "refused" ? pressB + 200_000 : pressB + 700_000;
    return verdict({sealed: {A: [startA, tailA]}, erase: [Math.max(endA, startB), cut(fateUs) ?? delivered.length * Q]});
  }

  function check(config, obs, want) {
    if (obs.error) return obs.error;
    const delivered = obs.deliveredQ;
    const valueAt = k => {
      const q = delivered[Math.floor(k / Q)];
      return obs.inputLive[q] ? marker(q * Q + (k % Q)) : 0;
    };
    const capturedEnd = k => (delivered[Math.floor(k / Q)] + 1) * QUS;
    const handsFree = config.mode === "handsFree";
    for (let k = 1; k < delivered.length; k++) if (delivered[k] <= delivered[k - 1]) return "quanta out of order";
    const content = (id, got, sent) => {
      if (got.pcm.length !== got.end - got.first) return `${id} PCM length differs from its range`;
      for (let k = got.first; k < got.end; k++) {
        const value = got.pcm[k - got.first];
        if (value !== valueAt(k)) return `${id} samples are not the stream's`;
        if (sent && value === 0 && (handsFree || capturedEnd(k) > (obs.enabledAt.get(id) ?? Infinity))) {
          return `${id} holds disabled-track zeros after its press`;
        }
      }
      return null;
    };
    for (const id of new Set([...obs.sealed.keys(), ...Object.keys(want.sealed)])) {
      if (!obs.sealed.has(id)) return obs.drafts.has(id) ? `${id} drafted, not sealed` : `${id} not sealed`;
      if (!want.sealed[id]) return `${id} sealed but should not be`;
      const got = obs.sealed.get(id);
      if (got.first !== want.sealed[id][0] || got.end !== want.sealed[id][1]) {
        return `${id} wrong range: got [${got.first}, ${got.end}), want [${want.sealed[id]}]`;
      }
      const bad = content(id, got, true);
      if (bad) return bad;
    }
    for (const [id, [first, end]] of Object.entries(want.drafts ?? {})) {
      const got = obs.drafts.get(id);
      if (!got) return `${id} spans a drop but was not drafted`;
      const continuity = want.draftContinuity?.[id] ?? "unconfirmed";
      if (got.first !== first || got.end !== end || got.continuity !== continuity) {
        return `${id} draft is not the ${continuity} turn: got [${got.first}, ${got.end}) ${got.continuity}`;
      }
      const bad = content(id, got);
      if (bad) return bad;
    }
    const ranges = [...obs.sealed.values()].sort((x, y) => x.first - y.first);
    for (let k = 1; k < ranges.length; k++) if (ranges[k].first < ranges[k - 1].end) return "a sample in two turns";
    if (want.card) {
      if (obs.cards.length !== 1) return "expected one overlap card";
      const parts = obs.cards[0].parts;
      const flat = parts.flatMap(part => Array.from(part.pcm));
      if (parts[0].first !== want.card.first || parts.at(-1).end !== want.card.end) return "card does not span A's start to B's end";
      if (flat.length !== want.card.end - want.card.first) return "card parts are not the contiguous stream";
      for (let k = want.card.first; k < want.card.end; k++) {
        const value = flat[k - want.card.first];
        if (value !== valueAt(k) || (value === 0 && capturedEnd(k) > obs.enabledAt.get("A"))) {
          return "card parts are not the contiguous stream";
        }
      }
      if (obs.cards[0].merge !== true) return "send-as-one not offered for a contiguous card";
    } else if (obs.cards.length) return "unexpected overlap card";
    if (Boolean(want.late) !== (obs.late.length === 1)) return "late successor diagnostic";
    // Push-to-talk: once every turn is sealed, carded or gone, the track is off again.
    if (!handsFree && obs.trackLiveAtEnd) return "the track stays live after the last turn";
    if (want.erase && want.erase[1] > want.erase[0]) {
      const covered = new Set(obs.erased.flatMap(([a, b]) => Array.from({length: b - a}, (_, i) => a + i)));
      for (let k = want.erase[0]; k < want.erase[1]; k++) if (!covered.has(k)) return "B's audio not erased";
      const a = obs.sealed.get("A") ?? obs.drafts.get("A");
      for (let k = a?.first ?? 0; k < (a?.end ?? 0); k++) if (covered.has(k)) return "A's audio erased with B";
    }
    return null;
  }

  let count = 0;
  let cards = 0;
  let firstFailure = null;
  const failures = {};
  for (const config of schedules()) {
    const stim = stimulus(config);
    if (config.mode === "handsFree") {
      stim.bounds.hands = {onsetA: 60 * Q, endA: 190 * Q, onsetB: 190 * Q + Math.floor(config.gap / QUS) * Q};
      stim.bounds.hands.endB = stim.bounds.hands.onsetB + 120 * Q;
    }
    const obs = simulate(config, stim);
    const want = expected(config, stim, obs);
    const empty = Object.values({...want.sealed, ...want.drafts}).some(([a, b]) => !(b > a));
    if (!obs.error && config.mode !== "handsFree" && empty && !want.stopped) continue;
    const failure = check(config, obs, want);
    count++;
    if (failure) {
      failures[config.mode] = (failures[config.mode] ?? 0) + 1;
      firstFailure ??= {failure, config, want};
      continue;
    }
    if (config.mode === "repress") {
      if (want.split && obs.sealed.has("A") && obs.sealed.has("B")) coverage.split++;
      else if (want.card) cards++;
      else if (want.clear) coverage.clearAfterTail++;
      else coverage[config.fate === "tap" ? "tap" : config.fate]++;
    } else coverage[config.mode]++;
    if (config.d + config.stall > T) coverage.dOverT++;
    if (config.burst > 1) coverage.burst++;
    if (config.stall) coverage.stall++;
    if (config.workerStall) coverage.workerStall++;
    if (Object.keys(want.drafts ?? {}).length) coverage.dropped++;
  }
  if (coverage.split < 10) firstFailure ??= {failure: "fewer than ten true two-send splits"};
  return {...firstFailure, count, coverage, cards, failures, boundary};
}
