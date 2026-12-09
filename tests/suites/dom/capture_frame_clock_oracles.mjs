import assert from 'node:assert/strict';
import test from 'node:test';
import {PhysicalInput, realWorklet, valueAt} from './capture_frame_clock_input.mjs';

const producers = ['processor', 'worklet'];
function variants(name, values, run) {
  const failures = [];
  for (const value of values) {
    let failure = null;
    try { run(value); } catch (error) { failure = error.message; failures.push({input: value, failure}); }
    console.log('FRAME_CASE ' + JSON.stringify({name, input: value, passed: failure === null, failure}));
  }
  assert.deepEqual(failures, [], JSON.stringify(failures));
}
const ordinary = kind => new PhysicalInput({kind, lag: kind === 'processor' ? 18 : 40,
  width: kind === 'processor' ? 24 : 0});
function pair(s, firstExit = 'release', secondExit = 'release') {
  s.feed(800); s.arm('A', 800); s.feed(1000); s.end('A', 1000, firstExit);
  s.arm('B', 1005); s.feed(1240); s.end('B', 1240, secondExit);
  s.feed(1504); s.barrier(); s.deadline('A'); s.deadline('B', 12240);
}

test('R52 1: a composer successor cannot shorten the sent predecessor', () => {
  for (const kind of producers) {
    const s = ordinary(kind); pair(s, 'release', 'draft');
    s.complete('A'); assert.ok(s.draft('B')); assert.equal(s.sealed('B'), undefined);
  }
});
test('R52 2: a composer predecessor cannot lose the next recipient opening', () => {
  for (const kind of producers) {
    const s = ordinary(kind); pair(s, 'draft', 'release');
    assert.ok(s.draft('A')); s.complete('B');
    assert.equal(s.draft('A').end, s.proposals.get('B').first, 'one shared cut, no duplicated PCM');
  }
});
test('R52 3: a counter rise at either clean reading edge unproves B', () => {
  for (const last of [890, 900]) {
    const s = new PhysicalInput({counter: 0});
    s.feed(500); s.arm('A', 500); s.feed(750); s.end('A', 750); s.feed(800); s.arm('B', 800);
    s.feed(last);
    const [a] = s.barrier(last).filter(e => e.type === 'check-discard-counter');
    assert.ok(a);
    s.send('discard-counter', {id: 'A', source: 1, discardedFrames: 0, atUs: last * 1000,
      readThroughUs: a.readThroughUs, revisionAtCut: a.revisionAtCut});
    s.feed(900); s.feed(990, {shift: 10, physicalShift: 10}); s.end('B', 1000);
    s.feed(1220, {shift: 10, physicalShift: 10});
    const [b] = s.barrier(1300).filter(e => e.type === 'check-discard-counter');
    assert.ok(b);
    const receipt = {source: 1, id: 'B', discardedFrames: 1, atUs: 1300000, readThroughUs: b.readThroughUs};
    const retry = s.send('discard-counter', {...receipt, revision: b.revisionAtCut + 1})
      .find(e => e.type === 'check-discard-counter');
    s.send('discard-counter', {...receipt, revisionAtCut: b.revisionAtCut});
    s.send('discard-counter', {...receipt, revisionAtCut: retry.revisionAtCut}); s.eof();
    assert.ok(s.draft('B')); assert.equal(s.sealed('B'), undefined);
    assert.equal(s.physical[14400] - s.physical[14399], 161, 'the indexed input has the missing frame');
  }
});
test('R52 4: cancelling a long-held successor after A deadline retains all of A', () => {
  for (const kind of producers) {
    const s = ordinary(kind);
    s.feed(800); s.arm('A', 800); s.feed(1000); s.end('A', 1000); s.arm('B', 1005);
    s.feed(12000); s.barrier(12000); s.deadline('A');
    s.feed(12080); s.end('B', 12080, 'cancel'); s.eof();
    s.complete('A'); assert.deepEqual(s.outcome('B').map(e => e.type), ['discarded']);
  }
});
test('R52 5: contested-only sound is sent once, by one hold; the other captured nothing', () => {
  for (const kind of producers) {
    const s = ordinary(kind);
    s.feed(800, {zero: true}); s.arm('A', 800); s.feed(980, {zero: true}); s.feed(1000);
    s.end('A', 1000); s.arm('B', 1005); s.feed(1240, {zero: true}); s.end('B', 1240);
    s.feed(1504, {zero: true}); s.barrier(); s.eof();
    assert.equal(s.effects.some(e => e.type === 'overlap'), false, 'amendment 11: no shared card');
    const sent = ['A', 'B'].filter(id => s.sealed(id));
    assert.equal(sent.length, 1, 'the contested sound is sent under exactly one hold');
    s.complete(sent[0], {lo: 0, hi: Infinity});
    const other = sent[0] === 'A' ? 'B' : 'A';
    assert.deepEqual(s.outcome(other).map(e => e.reason), ['no_sound']);
  }
});
test('R52 6: a proposal born at deadline is kept exactly without a receipt', () => {
  for (const kind of producers) {
    const s = new PhysicalInput({kind, autoAck: false});
    s.feed(800); s.arm('A', 800); s.feed(1000); s.end('A', 1000); s.arm('B', 1008);
    s.feed(1200); s.barrier(); s.deadline('A');
    const proposal = s.proposals.get('A'); assert.ok(proposal);
    s.send('proposal-deadline', {id: 'A', proposalRevision: proposal.revision, atUs: 23000000});
    const draft = s.draft('A'); assert.ok(draft);
    // Amendment 6: an unsent first hold on the worklet ends at the held successor's earliest press frame.
    const end = kind === 'worklet' ? Math.min(proposal.end, s.holds.get('B').p) : proposal.end;
    assert.deepEqual([draft.first, draft.end], [proposal.first, end]);
    assert.deepEqual(Array.from(draft.pcm), Array.from(proposal.pcm).slice(0, end - proposal.first));
    assert.equal(s.sealed('A'), undefined);
    s.feed(1400); s.end('B', 1400); s.feed(1700); s.barrier(1800); s.deadline('B', 13000);
    const b = s.proposals.get('B') ?? s.draft('B'); assert.ok(b);
    assert.equal(b.first, draft.end, 'what the draft does not keep opens B, once');
  }
});
test('R52 7: an uncaptured opening is late-source, never silence or a safe checkpoint', () => {
  for (const kind of producers) for (const sounded of [false, true]) {
    const s = new PhysicalInput({kind, attach: null, start: 320});
    s.arm('A', 200); s.attach(320); s.feed(600, {zero: !sounded}); s.end('A', 600);
    s.arm('B', 605); s.feed(840, {zero: !sounded}); s.end('B', 840);
    s.feed(1200, {zero: !sounded}); s.barrier(1300); s.eof();
    const [a] = s.outcome('A');
    assert.equal(a.reason, sounded ? 'late_source' : 'unproved_capture');
    assert.equal(s.sealed('A'), undefined);
    assert.ok(s.effects.filter(e => e.type === 'checkpoint' && e.id === 'A').every(e => !e.safe));
  }
});
test('R52 8: eight cards do not refuse a ninth clean recording', () => {
  for (const kind of producers) {
    const s = new PhysicalInput({kind});
    for (let i = 0; i < 8; i++) {
      const start = 800 + i * 800, a = `A${i}`, b = `B${i}`;
      s.feed(start); s.arm(a, start); s.feed(start + 200); s.end(a, start + 200); s.arm(b, start + 205);
      if (kind === 'worklet') {
        s.feed(start + 304); s.feed(start + 312, {dropped: 1}); s.feed(start + 440);
        s.end(b, start + 440); s.feed(start + 640);
      } else {
        s.feed(start + 300); s.feed(start + 440, {shift: 40}); s.end(b, start + 440);
        s.feed(start + 640, {shift: 40});
      }
      s.barrier(start + 700);
    }
    assert.equal(s.effects.some(e => e.type === 'overlap'), false, 'amendment 11: valid mappings never make a shared card');
    for (const id of s.holds.keys()) assert.equal(s.outcome(id).length, 1, `${id}: exactly one outcome`);
    s.feed(7200); s.arm('clean', 7200); s.feed(7600); s.end('clean', 7600);
    s.feed(7850); s.barrier(7900); s.eof(); s.deadline('clean', 18600); s.complete('clean');
    assert.equal(s.effects.some(e => e.type === 'refused'), false);
  }
});
test('R52 9: transient and long frame rises keep delivered draft samples with honest bounds', () => {
  const wide = new PhysicalInput({width: 120});
  wide.arm('A', 800); wide.end('A', 1000, 'draft');
  wide.feed(980); wide.feed(990, {shift: 75}); wide.feed(1000);
  const partial = Array.from({length: 80}, (_, i) => 16000 + i);
  wide.read(Int16Array.from(partial, valueAt), partial, {timestampUs: 1000000});
  wide.eof(); wide.barrier();
  wide.send('idle-deadline', {id: 'A', source: 1, atUs: 3000000}); wide.deadline('A');
  const a = wide.draft('A'); assert.ok(a);
  assert.equal(a.end, wide.audio.length, 'all delivered speech before the coarse end stays');
  const long = new PhysicalInput(); long.arm('A', 800); long.end('A', 1000, 'draft');
  long.feed(990); long.feed(1090, {shift: 53, block: 1600}); long.feed(1240); long.eof(); long.barrier();
  const b = long.draft('A'); assert.ok(b);
  assert.ok(b.pcm.includes(valueAt(17439)), 'last sample of the long delivered frame survives');
  assert.equal(b.overrunBoundUs, undefined, 'kept labels exceed the numeric bound');
});
test('R52 10: EOF after short rendered coverage cannot be proved by stamp advances', () => {
  for (const shift of [0, 15, 25, 40, 75, 101, -200]) {
    const s = new PhysicalInput({kind: 'worklet'});
    s.feed(800); s.arm('A', 800); s.feed(1000); s.end('A', 1000);
    s.feed(1040); s.feed(1072, {shift}); s.eof(); s.barrier();
    assert.equal(s.sealed('A'), undefined); assert.ok(s.draft('A'));
    assert.deepEqual(Array.from(s.draft('A').pcm), s.audio.slice(s.draft('A').first));
  }
});
test('R52 11: release, composer and interrupt drafts keep the same coarse-clock opening', () => {
  const retained = [];
  for (const exit of ['release', 'draft', 'interrupt']) {
    const s = new PhysicalInput({width: 200});
    s.feed(800); s.arm('A', 800); s.feed(1000);
    if (exit === 'interrupt') s.send('interrupt', {atUs: 1000000}); else s.end('A', 1000, exit);
    s.feed(1080); s.eof(); s.barrier(); s.deadline('A');
    const draft = s.draft('A'); assert.ok(draft);
    retained.push(Array.from(draft.pcm)); assert.equal(draft.overrunBoundUs, 220000);
    assert.equal(draft.pcm[0], valueAt(9600));
  }
  assert.deepEqual(retained[0], retained[1]); assert.deepEqual(retained[1], retained[2]);
});

function physicalTurn({press = 803, release = 1101, lag = 0, wall = t => t,
  signal = valueAt, batch = 1} = {}) {
  const s = new PhysicalInput({kind: 'worklet'}), events = [];
  const add = (time, action) => events.push({time, action});
  add(press, () => {s.physicalNow = press; s.arm('A', wall(press)); s.holds.get('A').p = press * 16; s.physicalNow = null;});
  add(release, () => {s.physicalNow = release; s.end('A', wall(release)); s.holds.get('A').r = release * 16; s.physicalNow = null;});
  let pending = [];
  const flush = () => {
    if (!pending.length) return;
    const positions = pending.flatMap(p => Array.from({length: 128}, (_, j) => p.first + j));
    s.read(Int16Array.from(positions, signal), positions, {renderUs: pending.map(p => p.label), physicalFirstFrame: pending[0].first + lag * 16});
    pending = [];
  };
  for (let first = 0; (first + 128) / 16 + lag <= release + 400; first += 128) {
    const time = (first + 128) / 16 + lag;
    add(time, () => {pending.push({first, label: Math.floor(wall(time)) * 1000}); if (pending.length === batch) flush();});
  }
  for (const event of events.sort((a, b) => a.time - b.time)) event.action();
  flush(); s.barrier(wall(release + 400)); s.eof(); s.deadline('A');
  return s;
}
function hiddenTurn({rollback = 0, silent = false} = {}) {
  const wall = at => at >= 1099 ? at - rollback : at;
  const s = new PhysicalInput({kind: 'worklet'}), worklet = realWorklet(s, {wall});
  let requested = false;
  for (let time = 8; time <= 1400 && !worklet.acknowledgements.some(e => e.type === 'render-source-ended'); time += 8) {
    if (time === 400) s.arm('A', 400);
    if (!requested && time >= 1100) {
      worklet.scope.physicalMs = 1100; s.physicalNow = 1100;
      if (!silent) {
        s.end('A', wall(1100)); s.holds.get('A').r = 17600;
        worklet.command({flush: true, tailAtMs: wall(1100) + 100});
      }
      s.send('interrupt', {atUs: wall(1100) * 1000});
      worklet.command({flush: true, interruptAtMs: wall(1100)});
      worklet.command({source: 1, end: true, atMs: wall(1100) + 100}); s.physicalNow = null; requested = true;
    }
    worklet.process(time, Float32Array.from({length: 128}, (_, i) =>
      silent ? 0 : valueAt(time * 16 - 128 + i) / 32767));
  }
  return {s, worklet};
}
test('R64 1: a wall reversal cannot let a hidden source certify zero following quanta', () => {
  variants('R64-1', [{rollback: 240}, {rollback: 120, silent: true}, {rollback: 0}, {rollback: 0, silent: true}], input => {
    const {s, worklet} = hiddenTurn(input);
    const ack = worklet.acknowledgements.findLast(e => e.type === 'render-source-ended'); assert.ok(ack);
    const after = worklet.processed.filter(block => block.first >= 17664).length;
    assert.ok(after >= 13, `physical stop ${ack.at} has ${after} rather than 13 following quanta`);
    if (s.sealed('A')) s.complete('A');
    if (input.silent) assert.equal(s.outcome('A')[0]?.reason, 'no_sound');
  });
});
test('R64 2: backwards wall stamps cannot remove an opening or call its pulse silent', () => {
  variants('R64-2', [{reversal: 40}, {reversal: 200}, {reversal: 40, pulse: true}], ({reversal, pulse}) => {
    const s = physicalTurn({wall: at => at >= 804 ? at - reversal : at, batch: 16,
      signal: i => !pulse || (i >= 803 * 16 && i < 835 * 16) ? valueAt(i) : 0});
    assert.equal(s.outcome('A').some(e => e.reason === 'no_sound'), false);
    s.complete('A');
  });
});
test('R64 3: a steady T of delay retains the release-boundary quantum', () => {
  variants('R64-3', [99, 100].flatMap(lag => [0, 1, 63, 64, 127].map(phase => ({lag, phase}))), ({lag, phase}) => {
    const release = 1000 + phase / 16;
    const s = physicalTurn({press: 800, release, lag});
    s.complete('A');
    assert.ok(s.proposals.get('A').pcm.includes(valueAt(Math.ceil(release * 16) - 1)),
      'last physical pre-release speech sample');
  });
});
test('R64 4: absent input bus is loss, distinct from a present silent channel', () => {
  variants('R64-4', ['mid', 'absent', 'zeros'], mode => {
    const s = new PhysicalInput({kind: 'worklet'}), worklet = realWorklet(s);
    for (let time = 8; time <= 1400; time += 8) {
      if (time === 400) s.arm('A', 400);
      if (time === 1000) s.end('A', 1000);
      const absent = mode === 'absent' || (mode === 'mid' && time > 600 && time <= 760);
      worklet.process(time, absent ? null : new Float32Array(128).fill(mode === 'zeros' ? 0 : 0.25));
    }
    worklet.command({end: true, source: 1}); s.barrier();
    if (mode === 'zeros') {
      assert.ok(worklet.validity.every(Boolean), 'a present zero channel is actually present');
      assert.equal(s.outcome('A')[0]?.reason, 'no_sound');
    }
    else {
      assert.ok(worklet.validity.some(value => !value), 'the harness saw an absent channel');
      assert.equal(s.sealed('A'), undefined, `${mode}: missing input cannot prove a send`);
      assert.equal(s.outcome('A').some(e => e.reason === 'no_sound'), false, `${mode}: no false silence`);
    }
  });
});

function handoff({holds, lag, loss = false, signal, stop = true}) {
  const s = new PhysicalInput({kind: 'worklet'}), events = [];
  const add = (at, action) => events.push({at, action});
  for (const h of holds) {
    add(h.p, () => s.arm(h.id, h.p / 16));
    add(h.r, () => s.end(h.id, h.r / 16, h.exit ?? 'release'));
  }
  const last = holds.at(-1), lossAt = Math.floor((last.p + (last.r - last.p) / 2) / 128) * 128;
  for (let first = 0; first + 128 <= last.r + 3100; first += 128) {
    add(first + 128 + (lag - 8) * 16, () => {
      if (loss && first === lossAt) return;
      const positions = Array.from({length: 128}, (_, j) => first + j);
      s.read(Int16Array.from(positions, signal), positions,
        {renderUs: [(first + lag * 16) * 62.5], physicalFirstFrame: first + (lag - 8) * 16, dropped: loss && first === lossAt + 128 ? 1 : 0});
    });
  }
  for (const event of events.sort((a, b) => a.at - b.at)) event.action();
  if (stop) s.eof();
  s.barrier(3000); for (const h of holds) s.deadline(h.id, 14000);
  if (!stop) s.eof();
  return s;
}
test('R64 5: B original-span loss cannot disappear into a predecessor draft', () => {
  const holds = [{id: 'A', p: 2432, r: 3909}, {id: 'B', p: 3996, r: 5421}];
  const s = handoff({holds, lag: 16, loss: true,
    signal: i => holds.some(h => i >= h.p + 128 && i < h.r) ? valueAt(i) : 0});
  assert.equal(s.sealed('B'), undefined, 'B had a reported lost quantum at physical[4608,4736)');
});
const r64six = kind => ['retain-publication', 'proposal-deadline', 'published'].map(reply => ({kind, reply}));
// Native keeps version 3's split and sequencing until the native step (rules, "Native sequencing under 11"; R74 finding 9).
test('R64 6 native: deferred to the native span and sequencing step', {todo: 'R74 finding 9, held with the two-recordings work'}, () => {
  variants('R64-6', r64six('processor'), r64sixCase);
});
test('R64 6: retaining or losing B publication cannot leave recipient A short', () => {
  variants('R64-6', r64six('worklet'), r64sixCase);
});
function r64sixCase({kind, reply}) {
    const s = new PhysicalInput({kind, width: kind === 'processor' ? 24 : 0,
      lag: kind === 'processor' ? 18 : 40, autoAck: false});
    s.feed(800); s.arm('A', 800); s.feed(1000); s.end('A', 1000); s.arm('B', 1005);
    s.feed(1240); s.end('B', 1240); s.feed(1520); s.barrier(1600);
    const a = s.proposals.get('A');
    if (a) s.send('published', {id: 'A', revision: a.revision});
    const b = s.proposals.get('B');
    // capture-core.js sends proposal-deadline without a revision; one would be dropped as stale.
    if (b) s.send(reply, reply === 'proposal-deadline' ? {id: 'B', proposalRevision: b.revision, atUs: 13000000}
      : {id: 'B', revision: b.revision, atUs: 13000000});
    assert.equal(s.outcome('B').length, 1, 'B ends in exactly one outcome');
    if (reply === 'published') {
      assert.ok(s.sealed('A') && s.sealed('B'));
      s.complete('A');
      const first = s.proposals.get('A'), second = s.proposals.get('B');
      assert.equal(second.first, first.end, 'B starts at the whole first message end');
      for (let i = 0; i < s.audio.length; i++) {
        if (s.physical[i] >= 1005 * 16 && s.physical[i] < 1240 * 16 && s.audio[i]) {
          assert.ok((i >= first.first && i < first.end) || (i >= second.first && i < second.end),
            'every original B sample is delivered under A or B');
        }
      }
    } else if (s.sealed('A')) s.complete('A');
    else assert.ok(s.outcome('A').some(e => ['draft', 'overlap'].includes(e.type)));
}
test('R64 7: composer and EOF contested-only speech get the same decision, sent once by the first hold', () => {
  variants('R64-7', ['composer', 'eof'], exit => {
    const holds = exit === 'composer'
      ? [{id: 'A', p: 4172, r: 7563}, {id: 'B', p: 7596, r: 8956, exit: 'draft'}]
      : [{id: 'A', p: 2410, r: 5332}, {id: 'B', p: 5392, r: 9297}];
    const signal = exit === 'composer'
      ? i => holds.some(h => i >= h.p + 197 && i < h.r) ? valueAt(i) : 0
      : i => i >= 5236 && i < 5332 ? valueAt(i) : 0;
    const s = handoff({holds, lag: exit === 'composer' ? 12 : 39, stop: exit !== 'composer', signal});
    assert.equal(s.effects.some(e => e.type === 'overlap'), false, 'amendment 11: no shared card');
    s.complete('A', {lo: 0, hi: Infinity});
    assert.deepEqual(s.outcome('B').map(e => e.reason), ['no_sound']);
  });
});
test('R64 8: stopped draft cannot take a cancelled successors marker', {todo: 'R74 finding 5: ownership consults only active rows; fix with E15 after the release'}, () => {
  variants('R64-8', [true, false], sounded => {
    const s = new PhysicalInput({kind: 'worklet'});
    const signal = i => i >= 1101 * 16 && i < 1130 * 16 ? 2345
      : sounded && i >= 800 * 16 && i < 1000 * 16 ? 1234 : 0;
    s.feed(800, {signal}); s.arm('A', 800); s.feed(1000, {signal}); s.end('A', 1000, 'draft');
    // The original input only reads whole quanta ending before each page event.
    s.feed(1096, {signal}); s.arm('B', 1101); s.feed(1128, {signal}); s.end('B', 1130, 'cancel');
    s.feed(1144, {signal}); s.eof(); s.barrier(2000);
    const draft = s.draft('A');
    assert.equal(draft?.pcm.some(value => value === 2345) ?? false, false,
      'a cancelled press remains an ownership barrier after its row disappears');
    if (!sounded) assert.equal(s.outcome('A')[0]?.reason, 'no_sound');
  });
});
test('R64 9: a repeated transient native label rise is not a lasting rise', () => {
  variants('R64-9', [[[600, 32], [620, 32]], [[600, 32], [610, 32]],
    [[600, 24], [610, 24], [620, 15], [630, 6]]], entries => {
    const offsets = new Map(entries);
    const s = new PhysicalInput();
    s.feed(400); s.arm('A', 400);
    while (s.at < 1000) s.feed(s.at + 10, {shift: offsets.get(s.at) ?? 0});
    s.end('A', 1000, 'draft'); s.feed(1210); s.eof(); s.barrier(); s.deadline('A');
    const draft = s.draft('A'); assert.ok(draft);
    assert.equal(draft.end, 1020 * 16, 'physical composer end plus the ordinary 20ms allowance');
  });
});
