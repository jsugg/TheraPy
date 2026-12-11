(TurnLedger, name, kind) => {
  const render = kind === "worklet";
  const counterCase = name.startsWith("counter-");
  const lateAttach = name.startsWith("late-");
  const stoppedCase = name.startsWith("stopped-");
  const cardsCase = name === "independent-losses-cap";
  const lag = counterCase || lateAttach || stoppedCase || cardsCase ? 0 : name === "backdated-composer" ? 10 : render ? 40 : 18;
  const ledger = new TurnLedger();
  const effects = [];
  const physicalInput = [];
  const physicalHolds = new Map();
  const frameCases = new Set(["composer", "deadline-cancel", "deadline-release", "stopped-eof",
    "stopped-suspend", "stopped-covered", "stopped-covered-plus-one-quantum", "contested-only",
    "reverse-composer", "independent-losses-cap", "successor-deadline"]);
  let at = 0;
  let revision = 0;

  function check(condition, message) {
    if (!condition) throw new Error(message);
  }

  function sample(index) {
    if (name.endsWith("-quiet")) return 0;
    if (name === "contested-only" && (index < (render ? 15744 : 15680) || index >= 16000)) return 0;
    return (index % 29999) + 1;
  }

  function accept(type, data = {}) {
    const out = ledger.accept({type, ...data});
    effects.push(...out);
    for (const e of out) {
      if (e.type === "publication") accept("published", {id: e.id, revision: e.revision});
    }
    return out;
  }

  function arm(id, press) {
    physicalHolds.set(id, {press: press * 16, release: null});
    accept("arm", {id, pressUs: press * 1000, deliveredUs: press * 1000, owner: "O", session: "S",
      mode: "hold", revision: ++revision});
    accept("promote", {id});
    accept("policy", {id, granted: true});
  }

  function end(id, time, type = "release") {
    physicalHolds.get(id).release = time * 16;
    accept(type, {id, atUs: time * 1000, revision: ++revision});
  }

  function feed(until, {shift = 0, missingMs = 0, dropped = 0} = {}) {
    const block = render ? 128 : 160;
    while (at < until) {
      const first = (at + missingMs) * 16;
      const pcm = Int16Array.from({length: block}, (_, i) => sample(first + i));
      for (let i = 0; i < block; i++) physicalInput.push({sample: first + i, value: pcm[i]});
      accept("read", {source: 1, rate: 16000, dropped, pcm,
        renderUs: render ? [(at + 8 + lag + shift) * 1000] : undefined, timestampUs: (at + lag + shift) * 1000});
      at += block / 16;
    }
  }

  function checkPcm(effect, from, to, valueAt = sample) {
    const pcm = effect.pcm;
    check(pcm.length === to - from && pcm.every((value, i) => value === valueAt(from + i)),
      `${effect.id} ${effect.type} expected indexed PCM [${from}, ${to}), got ${pcm.length} samples from ${pcm[0]} to ${pcm.at(-1)}`);
  }

  // frameHostLedger, capture_frame_clock_legacy.js:211-220, maps the declared moments exactly.
  function inclusiveInputEnd(releaseFrame) {
    const blocks = [];
    for (let k = 0; k < physicalInput.length; k += 128)
      blocks.push({first: physicalInput[k].sample + lag * 16, end: physicalInput[k].sample + lag * 16 + 128});
    const containing = blocks.find(b => b.first <= releaseFrame && releaseFrame < b.end);
    check(containing, `No input block contains release ${releaseFrame}`);
    const minimum = containing.end + 1600;
    const end = blocks.find(b => b.end >= minimum)?.end;
    check(end !== undefined, `Input never reaches the inclusive target ${minimum}`);
    return end;
  }

  function checkFramePcm(effect, firstFrame, endFrame) {
    const first = physicalInput.findIndex(p => p.sample + lag * 16 === firstFrame);
    const last = physicalInput.findIndex(p => p.sample + lag * 16 === endFrame - 1);
    check(first >= 0 && last >= first, `Input does not cover [${firstFrame},${endFrame})`);
    check(effect && effect.first === first && effect.end === last + 1
      && effect.pcm.length === last + 1 - first
      && effect.pcm.every((v, i) => v === physicalInput[first + i].value),
      `Own input needs context [${firstFrame},${endFrame}), got source [${effect?.first},${effect?.end})`);
  }

  function checkPhysicalSends() {
    if (!render || !frameCases.has(name)) return;
    const sent = effects.filter(e => e.type === "publication");
    const first = sent[0];
    if (first) {
      const hold = physicalHolds.get(first.id);
      check(hold && hold.release !== null, "A sent hold needs its physical release");
      for (let i = 0; i < physicalInput.length; i++) {
        const input = physicalInput[i];
        if (input.sample >= hold.press && input.sample < hold.release + lag * 16) {
          check(i >= first.first && i < first.end,
            `${first.id} misses physical sample ${input.sample} in its recipient message`);
        }
      }
    }
    const owned = new Set();
    for (const turn of sent) {
      check(turn.pcm.length === turn.end - turn.first, "A sent range has the wrong PCM count");
      for (let i = turn.first; i < turn.end; i++) {
        const input = physicalInput[i];
        check(input && turn.pcm[i - turn.first] === input.value, "Sent PCM differs from physical input");
        check(!owned.has(input.sample), `Physical sample ${input.sample} was sent twice`);
        owned.add(input.sample);
      }
    }
  }

  function counterBarrier(time, discardedFrames) {
    const due = accept("input-barrier", {atUs: time * 1000}).filter(e => e.type === "check-discard-counter");
    check(due.length, `No counter request at ${time} ms`);
    for (const {id, readThroughUs, revisionAtCut} of due) {
      accept("discard-counter", {id, source: 1, discardedFrames, atUs: time * 1000, readThroughUs, revisionAtCut});
    }
  }

  function counterReplay() {
    const outcomes = id => effects.filter(e => e.id === id && ["draft", "publication"].includes(e.type));
    function outcome(id, type) {
      const found = outcomes(id);
      check(found.length === 1 && found[0].type === type,
        `Expected ${id} ${type}, got ${found.map(e => e.type)}`);
      return found[0];
    }

    if (name === "counter-edge" || name === "counter-paced") {
      feed(500);
      arm("A", 500);
      feed(750);
      end("A", 750);
      feed(800);
      arm("B", 800);
      feed(900);
      counterBarrier(900, 0);
      const shift = name === "counter-edge" ? 10 : 0;
      feed(990, {shift, missingMs: 10});
      end("B", 1000);
      feed(1220, {shift, missingMs: 10});
      counterBarrier(1300, 1);

      checkPcm(outcome("A", "publication"), 8000, 12320);
      checkPcm(outcome("B", "draft"), 12320, name === "counter-edge" ? 16160 : 16320,
        index => sample(index < 14400 ? index : index + 160));
    } else {
      feed(800);
      arm("A", 800);
      feed(1000);
      end("A", 1000);
      feed(1090);
      feed(1260, {shift: 10, missingMs: 10});
      const missing = name === "counter-partial";
      counterBarrier(1300, missing ? 2 : 1);
      checkPcm(outcome("A", missing ? "draft" : "publication"), 12800, 16320);
    }
  }

  function lateAttachReplay() {
    const short = name.startsWith("late-20-");
    const sounded = name.endsWith("-sound");
    const press = short ? 800 : 200;
    const release = short ? 1000 : 600;
    const attach = short ? 820 : 320;
    arm("A", press);
    accept("attach", {source: 1, atUs: attach * 1000, epoch: "E", timeKind: render ? "render" : "native", tailUs: 100000});
    if (!render) accept("evidence", {lowerUs: 0, upperUs: 0});
    at = attach;
    feed(release - 40);
    accept("checkpoint", {id: "A", atUs: at * 1000});
    const checkpoint = effects.find(e => e.type === "checkpoint" && e.id === "A");
    if (sounded) checkPcm(checkpoint.raw, attach * 16, at * 16);
    feed(release);
    end("A", release);
    arm("B", release + 5);
    feed(release + 240);
    end("B", release + 240);
    feed(release + 600);
    accept("input-barrier", {atUs: (release + 700) * 1000});
    accept("eof", {source: 1});
    const outcomes = effects.filter(e => e.id === "A" && ["publication", "draft", "not-recorded", "overlap"].includes(e.type));
    const expected = sounded ? "draft:late_source" : "not-recorded:unproved_capture";
    check(outcomes.map(e => e.type + ":" + e.reason).join(",") === expected,
      `Expected A ${expected}, got ${outcomes.map(e => e.type + ":" + e.reason)}`);
    if (sounded) {
      check(outcomes[0].continuity === "unconfirmed", "A missing opening needs unconfirmed continuity");
      if (render) {
        const startB = (release + 5) * 16;
        checkFramePcm(outcomes[0], attach * 16, Math.min(inclusiveInputEnd(release * 16), startB));
        const sentB = effects.filter(e => e.type === "publication" && e.id === "B");
        check(sentB.length === 1, "The independently complete successor sends once");
        checkFramePcm(sentB[0], startB, inclusiveInputEnd((release + 240) * 16));
      } else checkPcm(outcomes[0], attach * 16, 16320);
      check(!checkpoint.safe, "A's checkpoint cannot be safe to retry with a missing opening");
    }
  }

  function stoppedReplay() {
    const hide = name === "stopped-hide-quiet";
    const covered = name === "stopped-covered" || name === "stopped-covered-plus-one-quantum";
    const complete = name === "stopped-covered-plus-one-quantum";
    const stop = name === "stopped-eof" || covered ? "eof" : "flush";
    feed(800);
    arm("A", 800);
    feed(1000);
    if (hide) accept("interrupt", {atUs: 1000000, revision: ++revision});
    else end("A", 1000);
    feed(1040);
    feed(complete ? 1112 : covered ? 1104 : 1072, {shift: covered ? 0 : 40});
    accept(stop, {source: 1, reason: "suspend"});
    accept("input-barrier", {atUs: 1500000});
    const outcomes = effects.filter(e => e.id === "A" && ["publication", "draft", "not-recorded"].includes(e.type));
    const expected = hide ? "not-recorded:unproved_capture" : complete ? "publication" : "draft";
    check(outcomes.length === 1 && (hide ? outcomes[0].type + ":" + outcomes[0].reason : outcomes[0].type) === expected,
      `Expected ${expected}, got ${outcomes.map(e => e.type + ":" + e.reason)}`);
    if (!hide) checkPcm(outcomes[0], 12800, complete ? 17792 : covered ? 17664 : 17152);
  }

  function cardsReplay() {
    for (let i = 0; i < 8; i++) {
      const start = (i + 1) * 800;
      const a = `A${i}`;
      const b = `B${i}`;
      feed(start);
      arm(a, start);
      feed(start + 200);
      end(a, start + 200);
      arm(b, start + 205);
      if (render) {
        feed(start + 304);
        feed(start + 312, {dropped: 1});
      } else feed(start + 300);
      const shift = render ? 0 : 40;
      feed(start + 440, {shift});
      end(b, start + 440);
      feed(start + 640, {shift});
      accept("input-barrier", {atUs: (start + 700) * 1000});
      check(!effects.some(e => e.type === "overlap"), "Mapped loss-bearing holds have separate outcomes");
      const outcome = id => effects.filter(e => e.id === id && ["draft", "publication"].includes(e.type));
      const left = outcome(a), right = outcome(b);
      check(left.length === 1 && left[0].type === (render ? "draft" : "publication")
        && right.length === 1 && right[0].type === "draft", "Each hold is judged on its own loss evidence");
      if (render) {
        checkFramePcm(left[0], start * 16, (start + 205) * 16);
        checkFramePcm(right[0], (start + 205) * 16, inclusiveInputEnd((start + 440) * 16));
        check(left[0].continuity === "unconfirmed" && right[0].continuity === "unconfirmed",
          "Unlocalized counted loss cannot prove either hold complete");
      } else {
        checkPcm(left[0], (start - 24) * 16, (start + 220) * 16);
        // Each iteration returns to steady labels before the next press; each +40 ms rise is a fresh lasting rise (D2).
        const ownEnd = (start + 460) * 16;
        checkPcm(right[0], (start + 220) * 16, ownEnd);
        check(right[0].continuity === "unconfirmed", "The native successor retains its discontinuity");
      }
    }
    feed(7200);
    arm("Q", 7200);
    feed(7600);
    end("Q", 7600);
    feed(7856);
    accept("input-barrier", {atUs: 7900000});
    const sent = effects.filter(e => e.id === "Q" && e.type === "publication");
    check(sent.length === 1, `Expected Q to send, got ${effects.filter(e => e.id === "Q").map(e => e.type)}`);
    checkPcm(sent[0], render ? 115200 : 114816, render ? 123392 : 121920);
  }

  try {
  if (lateAttach) return lateAttachReplay();
  accept("attach", {source: 1, atUs: 0, epoch: "E", timeKind: render ? "render" : "native", tailUs: 100000,
    discardedFrames: counterCase ? 0 : undefined});
  if (!render) accept("evidence", {lowerUs: 0, upperUs: counterCase ? 0 : 24000});
  if (counterCase) return counterReplay();
  if (stoppedCase) return stoppedReplay();
  if (cardsCase) return cardsReplay();
  feed(800);
  arm("A", 800);
  if (name === "backdated-composer") {
    feed(860);
    end("A", 860, "draft");
    arm("B", 859);
  } else {
    feed(1000);
    end("A", 1000, name === "reverse-composer" ? "draft" : "release");
    arm("B", 1005);
  }

  if (name === "composer") {
    feed(1240);
    end("B", 1240, "draft");
    feed(1504);
    accept("input-barrier", {atUs: 9000000});
  } else if (name === "successor-deadline") {
    feed(1240);
    accept("deadline", {id: "B", atUs: 1240000});
    feed(1504);
    accept("input-barrier", {atUs: 9000000});
    accept("deadline", {id: "A", atUs: 12000000});
  } else if (name === "contested-only" || name === "reverse-composer") {
    feed(1240);
    end("B", 1240);
    feed(1504);
    accept("input-barrier", {atUs: 9000000});
    accept("eof", {source: 1});
  } else if (name === "backdated-composer") {
    feed(959);
    end("B", 959);
    feed(1200);
    accept("input-barrier", {atUs: 1500000});
  } else if (name === "deadline-cancel" || name === "deadline-release") {
    feed(12000);
    accept("input-barrier", {atUs: 12000000});
    accept("deadline", {id: "A", atUs: 12000000});
    feed(12080);
    end("B", 12080, name === "deadline-cancel" ? "cancel" : "release");
    feed(12240);
    accept("input-barrier", {atUs: 12500000});
    accept("eof", {source: 1});
  } else throw new Error(`Unknown replay ${name}`);

  const sent = effects.filter(e => e.type === "publication");
  const drafts = effects.filter(e => e.type === "draft");
  const first = render ? 12160 : 12128;
  const cut = render ? 17152 : 16032;
  const limit = render ? 20992 : 19872;
  if (name === "backdated-composer") {
    check(drafts.length === 1 && drafts[0].id === "A" && sent.length === 1 && sent[0].id === "B",
      "A should draft and B should send after the backdated press");
    if (render) {
      const firstA = physicalHolds.get("A"), holdB = physicalHolds.get("B");
      const cut = Math.min(inclusiveInputEnd(firstA.release), holdB.press);
      checkFramePcm(drafts[0], firstA.press, cut);
      checkFramePcm(sent[0], holdB.press, inclusiveInputEnd(holdB.release));
    } else {
      checkPcm(drafts[0], 12544, 13568);
      checkPcm(sent[0], 13568, 16768);
    }
    return;
  }

  if (name === "reverse-composer") {
    check(sent.length === 1 && sent[0].id === "B" && drafts.length === 1 && drafts[0].id === "A",
      "A should draft and B should send");
    const split = render ? 15440 : 15792;
    checkPcm(drafts[0], first, split);
    checkPcm(sent[0], split, limit);
    const diagnostic = effects.find(e => e.name === "capture.composer_end_set_by_successor");
    check(diagnostic?.id === "A" && diagnostic.successor === "B" && diagnostic.end === split
      && diagnostic.widestEnd === cut, "The composer diagnostic should name the successor and the cut");
    return;
  }
  if (name === "contested-only") {
    const audible = render ? "A" : "B", silent = render ? "B" : "A";
    check(!effects.some(e => e.type === "overlap" || e.type === "draft"), "Valid mapped holds have independent outcomes");
    check(sent.length === 1 && sent[0].id === audible, "Only the hold whose own span contains sound sends");
    const sealed = effects.filter(e => e.type === "sealed" && e.id === audible);
    check(sealed.length === 1 && [sealed[0].id,sealed[0].revision,sealed[0].first,sealed[0].end].join(",")
      === [sent[0].id,sent[0].revision,sent[0].first,sent[0].end].join(","), "The sealed receipt matches its publication");
    const failures = effects.filter(e => e.type === "not-recorded");
    check(failures.length === 1 && failures[0].id === silent && failures[0].reason === "no_sound",
      "The silent own span ends captured-nothing");
    if (render) checkFramePcm(sent[0], physicalHolds.get("A").press, inclusiveInputEnd(physicalHolds.get("A").release));
    else checkPcm(sent[0], 15408, 19872);
    return;
  }

  if (name === "deadline-release") {
    check(sent.map(e => e.id).join(",") === "A,B", `Expected A then B on the wire, got ${sent.map(e => e.id)}`);
    checkPcm(sent[0], first, cut);
    checkPcm(sent[1], cut, render ? 194432 : 193312);
    return;
  }

  check(sent.length === 1 && sent[0].id === "A", "Only A should have been sent");
  checkPcm(sent[0], first, cut);
  if (name === "composer" || name === "successor-deadline") {
    check(drafts.length === 1 && drafts[0].id === "B", "Only B should have been drafted");
    checkPcm(drafts[0], cut, limit);
  } else {
    const discarded = effects.filter(e => e.type === "discarded");
    check(drafts.length === 0 && discarded.length === 1 && discarded[0].id === "B",
      "The cancelled B should carry no audio");
  }
  } finally {
    checkPhysicalSends();
  }
}
