(s, data) => {
  const {effects, frames, ids, checkpoints, input, observed, frameInput} = data;
  if (!frameInput) throw Error('worklet oracle requires independently audited frame input');
  const {rate, blocks, moments, events, holds: hold, missingBlocks, microphoneDelayFrames} = frameInput;
  const us = 1e6 / rate, delay = Math.ceil(rate * .100);
  const bad = [], fail = (invariant, detail) => bad.push({invariant, detail});
  const terminal = new Set(['sealed', 'draft', 'overlap', 'discarded', 'not-recorded']);
  const outcome = {}, proposals = new Map(), kept = [];
  const position = [], capture = [], present = [];
  for (const b of blocks) for (let i = 0; i < b.length; i++) {
    position.push(b.firstFrame + i); capture.push(b.captureFirst + i); present.push(b.present !== false);
  }
  const press = id => moments.find(m => m.id === id && ['arm', 'late-input'].includes(m.type))?.mapping;
  const endMapping = id => moments.find(m => (m.id === id || m.type === 'interrupt')
    && ['release', 'draft', 'interrupt', 'cancel'].includes(m.type))?.mapping;
  const valid = m => m?.mappingValid && m.epoch === frameInput.epoch
    && Number.isSafeInteger(m.frameLow) && Number.isSafeInteger(m.frameHigh) && m.frameLow <= m.frameHigh;
  const wide = m => valid(m) && m.frameHigh - m.frameLow > rate * .400;
  const geometry = [...blocks, ...events.filter(e => e.type === 'frame-gap'), ...missingBlocks];
  const targets = new Map();
  const computeTarget = id => {
    const h = hold[id], m = endMapping(id);
    if (h.exit === 'detector') return h.end / us + microphoneDelayFrames;
    if (!valid(m)) return null;
    const b = geometry.find(b => b.firstFrame <= m.frameHigh && m.frameHigh < b.firstFrame + b.length);
    if (!b) return null;
    const minimum = b.firstFrame + b.length + delay;
    const ends = geometry.map(b => b.firstFrame + b.length).filter(e => e >= minimum);
    // A stopped source has no later processed block at which to round the bound.
    return ends.length ? Math.min(...ends) : minimum;
  };
  const target = id => {
    if (!targets.has(id)) targets.set(id, computeTarget(id));
    return targets.get(id);
  };
  const original = id => {
    const prior = ids.slice(0, ids.indexOf(id)).reverse().map(press).find(valid);
    const low = valid(press(id)) ? press(id).frameLow : prior?.frameLow ?? blocks[0]?.firstFrame ?? 0;
    const laterEnd = ids.slice(ids.indexOf(id) + 1).map(target).find(end => end !== null);
    return [hold[id].exit === 'detector'
      ? Math.max(blocks[0]?.firstFrame ?? 0, hold[id].press / us + microphoneDelayFrames - rate * .400)
      : low, target(id) ?? laterEnd ?? Infinity];
  };
  const atOutcome = id => effects.find(e => terminal.has(e.type) && (e.ids ?? [e.id]).includes(id));
  const delivered = effect => observed.get(effect)?.samples ?? input.length;
  const endOfDelivery = count => count ? position[count - 1] + 1 : -Infinity;
  const complete = (id, count = input.length, end = target(id), requireEnd = true) => {
    const p = press(id), h = hold[id];
    if (!valid(p) || wide(p) || requireEnd && h.exit !== 'detector' && (!valid(endMapping(id)) || wide(endMapping(id)))
      || end === null || s.attachUs > h.press) return false;
    const lo = original(id)[0];
    let frontier = lo;
    for (let i = 0; i < count && frontier < end; i++) {
      if (position[i] < lo) continue;
      if (!present[i] || position[i] !== frontier) return false;
      frontier++;
    }
    return frontier >= end;
  };
  const physRange = (first, end) => capture.slice(first, end);
  const compare = (effect, part, invariant) => {
    const {first, end, pcm} = part;
    if (!Number.isInteger(first) || !Number.isInteger(end) || first < 0 || end < first
      || end > delivered(effect) || pcm?.length !== end - first || end === first && effect.type !== 'checkpoint') {
      fail(invariant, {id: effect.id, effect: effect.type, range: [first, end], pcmLength: pcm?.length ?? null, delivered: delivered(effect)});
      return;
    }
    for (let i = first; i < end; i++) if (pcm[i - first] !== input[i]) {
      fail(invariant, {id: effect.id, effect: effect.type, sample: capture[i], expected: input[i], actual: pcm[i - first]}); break;
    }
  };
  for (const e of effects) {
    const own = e.ids ?? [e.id];
    if (['publication', 'sealed', 'draft', 'overlap', 'checkpoint'].includes(e.type)) {
      const n = ids.indexOf(e.id), h = hold[e.id];
      const arrival = h && (h.late ?? (n ? Math.max(h.press, hold[ids[n - 1]].end + 1) : h.press));
      if (!h || e.createdAt !== Math.floor(arrival / 1000) || e.owner !== 'o' || e.session !== 's' || e.source !== 1)
        fail(2, {id: e.id, identity: true, createdAt: e.createdAt, expected: Math.floor(arrival / 1000)});
    }
    if (e.type === 'publication') {compare(e, e, 1); proposals.set(e.id, e);}
    if (e.type === 'sealed') {
      const p = proposals.get(e.id);
      if (!p || p.revision !== e.revision || p.first !== e.first || p.end !== e.end)
        fail(2, {id: e.id, sealedWithoutMatchingPublication: true});
      kept.push({id: e.id, kind: 'sent', first: e.first, end: e.end, effect: e, phys: physRange(e.first, e.end)});
    }
    if (e.type === 'draft') {
      const part = e.raw ?? e; compare(e, part, 1);
      kept.push({id: e.id, kind: 'draft', first: part.first, end: part.end, effect: e, bound: e.overrunBoundUs, phys: physRange(part.first, part.end)});
    }
    if (e.type === 'overlap') {
      if (own.some((id, n) => n < own.length - 1 && (valid(endMapping(id)) || valid(press(own[n + 1])))))
        fail(5, {sharedCardForbidden: own});
      if (own.length !== 2 || own[0] !== e.id || ids.indexOf(own[1]) <= ids.indexOf(own[0])) fail(2, {cardIds: own});
      for (const part of e.parts) {
        compare(e, part, 1);
        kept.push({id: own.join('+'), kind: 'card', ...part, effect: e, phys: physRange(part.first, part.end)});
        const candidates = new Set(part.candidates);
        for (let i = part.first; i < part.end; i++) {
          const possible = own.filter(id => hold[id]?.exit !== 'cancel' && position[i] >= original(id)[0] && position[i] < original(id)[1]);
          if (possible.length !== candidates.size || possible.some(id => !candidates.has(id))) {
            fail(2, {card: own, candidates: part.candidates, expectedCandidates: possible, frame: position[i]}); break;
          }
        }
      }
    }
    if (terminal.has(e.type)) for (const id of own) (outcome[id] ??= []).push(e.type === 'not-recorded' ? `not-recorded:${e.reason}` : e.type);
  }
  const owner = new Map();
  for (const k of kept) for (const p of k.phys) {
    if (owner.has(p)) {fail(2, {sample: p, in: [owner.get(p), k.id]}); break;}
    owner.set(p, k.id);
  }
  const sent = id => outcome[id]?.includes('sealed');
  const voiced = (lo, hi, count = input.length) => input.some((v, i) => i < count && present[i] && v !== 0 && position[i] >= lo && position[i] < hi);
  const cardPairs = [];
  for (let n = 1; n < ids.length; n++) {
    const a = ids[n - 1], b = ids[n], endA = target(a), endB = target(b), lowB = press(b)?.frameLow;
    if (hold[a].exit === 'cancel' || hold[b].exit === 'cancel') continue;
    if (!valid(endMapping(a)) && !valid(press(b))) cardPairs.push([a, b]);
  }
  const needsCard = new Set(cardPairs.flat());
  const expected = {}, ownStart = {};
  for (const [n, id] of ids.entries()) {
    const prior = ids[n - 1], h = hold[id];
    let lo = original(id)[0];
    if (prior && (expected[prior] === 'sealed' || !valid(press(id)) && hold[prior].exit !== 'cancel')
      && target(prior) !== null) lo = Math.max(lo, Math.min(target(prior), endOfDelivery(input.length)));
    ownStart[id] = lo;
    const covered = complete(id), sounded = voiced(lo, target(id));
    const awaiting = s.receiptDelayUs === Infinity;
    if (['release', 'detector'].includes(h.exit) && covered && !awaiting && !needsCard.has(id)) {
      if (sounded) expected[id] = 'sealed';
      else if (prior && expected[prior] === 'sealed') expected[id] = 'not-recorded:no_sound';
    }
  }
  for (const [n, id] of ids.entries()) {
    const h = hold[id], ends = outcome[id] ?? [], effect = atOutcome(id), count = delivered(effect);
    if (ends.length !== 1) fail(7, {id, outcomes: ends});
    if (h.exit === 'cancel') {
      if (effects.some(e => ['sealed', 'publication'].includes(e.type) && e.id === id)) fail(4, {id, cancelledPublication: true});
      continue;
    }
    const prior = ids[n - 1], next = ids[n + 1], mine = kept.filter(k => k.id.split('+').includes(id));
    let [lo, hi] = original(id);
    const priorSent = prior && expected[prior] === 'sealed' && hold[prior].exit !== 'cancel';
    const priorEnd = priorSent ? target(prior) : null;
    if (priorEnd !== null) lo = Math.max(lo, priorEnd);
    else if (prior && !valid(press(id)) && hold[prior].exit !== 'cancel' && target(prior) !== null)
      lo = Math.max(lo, Math.min(target(prior), endOfDelivery(input.length)));
    // The successor cuts an unsent predecessor even when its press predates the end event.
    if (!sent(id) && next && !ends.includes('overlap') && valid(press(next))) hi = Math.min(hi, press(next).frameLow);
    hi = Math.min(hi, endOfDelivery(count));
    const have = new Set(mine.flatMap(k => Array.from({length: k.end - k.first}, (_, i) => k.first + i)));
    if (voiced(lo, hi, count)) {
      const lost = [];
      for (let i = 0; i < count; i++) if (present[i] && position[i] >= lo && position[i] < hi && !have.has(i)) lost.push(position[i]);
      if (lost.length) fail(1, {id, lost: lost.length, firstLostFrame: lost[0], required: [lo, hi], outcomes: ends});
    }
    const originalLo = original(id)[0], originalEnd = target(id);
    const covered = complete(id, count), sounded = voiced(originalLo, originalEnd ?? hi, count);
    const awaiting = s.receiptDelayUs === Infinity || s.deadlineAUs && s.receiptDelayUs > 0 && id === 'A';
    if (expected[id] === 'sealed' && !sent(id)) fail(3, {id, expected: 'sealed', outcomes: ends});
    if (expected[id] === 'not-recorded:no_sound' && !ends.includes(expected[id]))
      fail(5, {id, expected: expected[id], outcomes: ends});
    if (sent(id) && (!['release', 'detector'].includes(h.exit) || !covered)) fail(4, {id, incompleteOriginalSpan: [originalLo, originalEnd], outcomes: ends});
    if (ends.includes('not-recorded:no_sound') && (voiced(lo, hi, count) || !covered)) fail(5, {id, sounded, covered, outcomes: ends});
    for (const k of mine) {
      if (k.kind === 'card') continue;
      const actual = position.slice(k.first, k.end);
      if (actual.some(f => f < lo)) fail(6, {id, prePressFrames: actual.filter(f => f < lo).length, earliest: lo});
      const limit = !sent(id) && next && valid(press(next)) ? Math.min(originalEnd ?? Infinity, press(next).frameLow) : originalEnd;
      if (limit !== null && actual.some(f => f >= limit)) fail(6, {id, pastOwnershipEnd: actual.filter(f => f >= limit).length, latest: limit, actualEnd: actual.at(-1) + 1});
      if (k.kind !== 'draft') continue;
      const m = endMapping(id), expected = valid(m) && originalEnd !== null && h.exit !== 'detector' ? (originalEnd - m.frameLow) * us : null;
      if (expected !== null && (!Number.isFinite(k.bound) || Math.abs(k.bound - expected) > .01))
        fail(6, {id, boundUs: k.bound ?? null, expected});
      else if (expected === null && Number.isFinite(k.bound)) fail(6, {id, boundUs: k.bound, expected: 'unknown'});
      if (valid(m) && Number.isFinite(k.bound) && actual.some(f => f >= m.frameLow + k.bound / us)) fail(6, {id, pastBound: true});
    }
    for (const c of effects.filter(e => e.type === 'checkpoint' && e.id === id)) {
      compare(c, c.raw, 8);
      const first = effects.find(e => e.type === 'checkpoint' && e.id === id);
      if (c === first && !c.raw.pcm.some(v => v !== 0)) fail(8, {id, allZero: true});
      if (position.slice(c.raw.first, c.raw.end).some(f => f < originalLo)) fail(8, {id, prePress: true});
      if (c.safe && (c.safe.first > c.safe.end || c.safe.end > c.raw.end || c.safe.first < first.raw.first
        || !complete(id, delivered(c), endOfDelivery(c.safe.end), false))) fail(8, {id, unprovedSafeRange: c.safe});
    }
    const provedRequest = checkpoints.some(req => req.id === id && req.open
      && (!prior || atOutcome(prior) && delivered(atOutcome(prior)) < frames.slice(0, req.frames).reduce((n, f) => n + f.n, 0))
      && s.attachUs <= h.press && frames.slice(0, req.frames).some(f => {
        const start = Math.round(f.capUs / us + microphoneDelayFrames);
        return start >= originalLo && start + f.n <= h.end / us && input.slice(f.src, f.src + f.n).some(v => v !== 0);
      }));
    if (provedRequest && effects.some(e => e.type === 'armed' && e.id === id)
      && !effects.some(e => e.type === 'checkpoint' && e.id === id)) fail(8, {id, missingCheckpoint: true});
  }
  for (const [a, b] of cardPairs) {
    if (!effects.some(e => e.type === 'overlap' && e.ids.includes(a) && e.ids.includes(b)))
      fail(5, {id: b, expectedCard: [a, b], unmappedOwnershipBoundary: [a, b]});
  }
  if (s.expected) s.expected({fail, outcome, kept, effects, frames, observed, input});
  const sends = kept.filter(k => k.kind === 'sent');
  if (!bad.length && ids.length === 2 && sends.length === 2 && sends[0].end === sends[1].first
    && hold.B.press - hold.A.end < 110000) bad.split = true;
  bad.cards = effects.filter(e => e.type === 'overlap').length;
  bad.observations = effects.filter(e => ['publication', 'sealed', 'draft', 'overlap', 'not-recorded', 'discarded'].includes(e.type)).map(e => ({
    type: e.type, id: e.id, ids: e.ids, reason: e.reason,
    spans: (e.parts ?? (e.raw ? [e.raw] : Number.isInteger(e.first) ? [e] : [])).map(k => ({
      firstFrame: position[k.first], endFrame: position[k.end - 1] + 1, candidates: k.candidates})),
  }));
  bad.expectedOutcomes = expected;
  bad.physicalInput = {rate, firstFrame: position[0], deliveredEndFrame: endOfDelivery(input.length),
    missingFrames: missingBlocks.map(b => b.firstFrame),
    holds: Object.fromEntries(ids.map(id => [id, {press: press(id), end: endMapping(id), inclusiveTarget: target(id)}]))};
  return bad;
}
