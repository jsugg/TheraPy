import assert from 'node:assert/strict';
import {test} from 'node:test';
import {TurnLedger} from '../../../src/therapy/server/static/capture-v62/turn-ledger.js';

for (const timeKind of ['native', 'render']) {
  test(`${timeKind}: a hold on an ended empty source settles only at release`, () => {
    const ledger = new TurnLedger();
    ledger.accept({type:'attach',source:1,timeKind,atUs:0});
    ledger.accept({type:'eof',source:1});
    const armed = ledger.accept({type:'arm',id:'A',mode:'hold',pressUs:1000,deliveredUs:1000});
    assert.ok(armed.some(e => e.type === 'armed'));
    assert.ok(!armed.some(e => e.type === 'not-recorded'));
    const released = ledger.accept({type:'release',id:'A',atUs:2000});
    assert.deepEqual(released.filter(e => e.type === 'not-recorded').map(e => [e.id,e.reason]),
      [['A','unproved_capture']]);
    assert.ok(!ledger.accept({type:'deadline',id:'A',atUs:12000000}).some(e => e.type === 'not-recorded'));
  });
  test(`${timeKind}: replacing the ended empty source lets its hold await audio`, () => {
    const ledger = new TurnLedger();
    ledger.accept({type:'attach',source:1,timeKind,atUs:0});
    ledger.accept({type:'eof',source:1});
    ledger.accept({type:'arm',id:'A',mode:'hold',pressUs:1000,deliveredUs:1000});
    ledger.accept({type:'attach',source:2,timeKind,atUs:1500});
    assert.ok(!ledger.accept({type:'release',id:'A',atUs:2000}).some(e => e.type === 'not-recorded'));
  });
}

for (const eofBeforeRelease of [true, false]) {
  test(`native: bound empty EOF ${eofBeforeRelease ? 'before' : 'after'} release settles without deadline`, () => {
    const ledger = new TurnLedger();
    const terminal = [];
    const step = (type, fields = {}) => {
      for (const effect of ledger.accept({type, ...fields})) {
        if (['not-recorded', 'draft', 'publication', 'no-sound'].includes(effect.type)) {
          terminal.push([type, effect.type, effect.reason]);
        }
      }
    };
    step('attach', {source: 1, timeKind: 'native', atUs: 0});
    step('evidence', {lowerUs: 0, upperUs: 0});
    step('arm', {id: 'A', mode: 'hold', pressUs: 10000, deliveredUs: 10000});
    step('promote', {id: 'A'});
    step('policy', {id: 'A', granted: true});
    const eof = () => step('eof', {source: 1});
    if (eofBeforeRelease) eof();
    assert.deepEqual(terminal, []);
    step('release', {id: 'A', atUs: 300000});
    if (!eofBeforeRelease) {
      assert.deepEqual(terminal, []);
      eof();
    }
    step('input-barrier', {atUs: 400000});
    step('deadline', {id: 'A', atUs: 11300000});
    assert.deepEqual(terminal, [[eofBeforeRelease ? 'release' : 'eof', 'not-recorded', 'unproved_capture']]);
  });
}

function nativeTurn({press = 400, end = 1000, exit = 'draft', offset = () => 0, loss = [], step = 10} = {}) {
  const ledger = new TurnLedger();
  const actions = [], effects = [], input = [];
  let revision = 0;
  function event(type, values = {}) {
    for (const effect of ledger.accept({type,...values})) {
      effects.push(effect);
      if (effect.type === 'publication') event('published',{id:effect.id,revision:effect.revision});
    }
  }
  const at = (ms, action) => actions.push([ms,action]);
  event('evidence',{lowerUs:0,upperUs:0});
  at(0,() => event('attach',{source:1,atUs:0,epoch:'e',timeKind:'native',discardedFrames:null}));
  at(press,() => {
    event('arm',{id:'A',pressUs:press*1000,deliveredUs:press*1000,mode:'hold',owner:'o',session:'s',revision:++revision});
    event('promote',{id:'A'});
    event('policy',{id:'A',granted:true});
  });
  at(end,() => event(exit,{id:'A',atUs:end*1000,revision:++revision}));
  for (let t = 0; t + step <= 1210; t += step) at(t+step,() => {
    if (loss.includes(t)) return;
    const pcm = Int16Array.from({length:step*16},(_,i) => (t*16+i)%29000+1);
    input.push(...pcm);
    event('read',{source:1,rate:16000,timestampUs:(t+offset(t))*1000,pcm});
  });
  for (const [,action] of actions.sort((a,b) => a[0]-b[0])) action();
  event('eof',{source:1});
  event('input-barrier',{atUs:4000000});
  event('deadline',{id:'A',atUs:13000000});
  return {effects,input};
}

for (const press of [-3,3]) {
  test(`native: a delivery hole counts with press ${press} ms from attach`, () => {
    const {effects,input} = nativeTurn({press,end:400,exit:'release',loss:[10,20,30,40,50,60,70,80,90,100]});
    const draft = effects.find(e => e.type === 'draft');
    assert.ok(draft);
    assert.equal(draft.first,press < 0 ? 0 : 48);
    assert.equal(draft.end,6720);
    assert.deepEqual([...draft.pcm],input.slice(draft.first,draft.end));
    assert.equal(draft.reason,press < 0 ? 'late_source' : null);
    assert.ok(!effects.some(e => e.type === 'publication'));
    const continuity = effects.find(e => e.name === 'capture.continuity');
    assert.equal(continuity?.continuity,'unconfirmed');
    assert.equal(continuity?.gaps,1);
  });
}

for (const step of [10, 40]) {
  for (const press of [-3, 3]) {
    test(`native: ${step} ms frame hole reports its label duration with press at ${press} ms`, () => {
      const loss = step === 10 ? [10,20,30,40,50,60,70,80,90,100] : [80];
      const {effects, input} = nativeTurn({step, press, end: 400, exit: 'release', loss});
      assert.ok(!effects.some(e => e.type === 'publication' || e.type === 'sealed'));
      const draft = effects.find(e => e.type === 'draft');
      assert.ok(draft);
      assert.equal(draft.reason, press < 0 ? 'late_source' : null);
      assert.equal(draft.first, press < 0 ? 0 : 48);
      assert.deepEqual([...draft.pcm], input.slice(draft.first, draft.end));
      const report = effects.find(e => e.name === 'capture.continuity');
      assert.equal(report?.continuity, 'unconfirmed');
      assert.equal(report?.gaps, 1);
      assert.equal(report?.labelGapUs, loss.length * step * 1000);
      assert.equal(report?.discardedFrames, null);
    });
  }
  for (const gap of [32, 33]) {
    test(`native: ${gap} ms between ${step} ms frames ${gap === 33 ? 'is' : 'is not'} a hole`, () => {
      const {effects} = nativeTurn({step, press: 3, end: 400, exit: 'release', offset: t => t >= 80 ? gap : 0});
      const terminal = effects.filter(e => e.type === 'sealed' || e.type === 'draft');
      assert.deepEqual(terminal.map(e => e.type), [gap === 33 ? 'draft' : 'sealed']);
      const report = effects.find(e => e.name === 'capture.continuity');
      assert.equal(report?.gaps, gap === 33 ? 1 : 0);
      assert.equal(report?.labelGapUs, gap === 33 ? 33000 : undefined);
    });
  }
  for (const jitter of [0, 19.651]) {
    test(`native: ${step} ms frames seal with ${jitter} ms label jitter`, () => {
      const {effects} = nativeTurn({step, press: 3, end: 400, exit: 'release', offset: t => t === 80 ? jitter : 0});
      assert.ok(effects.some(e => e.type === 'sealed'));
      const report = effects.find(e => e.name === 'capture.continuity');
      assert.equal(report?.gaps, 0);
      assert.equal(report?.labelGapUs, undefined);
    });
  }
}

test('native: a lasting 25 ms label shift at press still seals intact input (seed 2:255)', () => {
  const {effects} = nativeTurn({press: 800, end: 1000, exit: 'release', offset: t => t >= 800 ? 25 : 0});
  assert.ok(effects.some(e => e.type === 'sealed'));
  assert.equal(effects.find(e => e.name === 'capture.continuity')?.gaps, 0);
});

for (const [name, offset, bound] of [
  ['two transient echoes', t => [600,620].includes(t) ? 32 : 0, 20000],
  ['two adjacent transients', t => [600,610].includes(t) ? 32 : 0, 20000],
  ['monotonic recovery within a burst', t => ({600:24,610:24,620:15,630:6})[t] ?? 0, 20000],
  ['single transient control', t => t === 600 ? 32 : 0, 20000],
  ['lasting rise control', t => t >= 600 ? 32 : 0, undefined],
]) {
  test(`native: ${name} respects the draft bound`, () => {
    const {effects,input} = nativeTurn({offset});
    const drafts = effects.filter(e => e.type === 'draft');
    assert.equal(drafts.length,1);
    const [draft] = drafts;
    assert.equal(draft.first,6400);
    assert.equal(draft.end,16320);
    assert.deepEqual([...draft.pcm],input.slice(6400,16320));
    assert.equal(draft.overrunBoundUs,bound);
    assert.ok(!effects.some(e => e.type === 'publication'));
  });
}

function burstOffsets(burst, phase) {
  const offsets = [];
  let queued = 0;
  for (let push = 0; offsets.length < 121; push++) {
    let delay = -queued;
    let available = queued + 128;
    const stamp = (Math.floor((push + phase) / burst) * burst - phase) * 128;
    while (available >= 160 && offsets.length < 121) {
      offsets.push((stamp + delay - 160 * offsets.length) / 16);
      delay += 160;
      available -= 160;
    }
    queued = available;
  }
  return offsets;
}

for (const [burst,phase,rise] of [[4,2,21],[3,1,33],[4,3,75]]) {
  test(`native: a lasting ${rise} ms rise survives ${burst}-push rebuffering`, () => {
    const offsets = burstOffsets(burst,phase);
    const {effects,input} = nativeTurn({offset:t => offsets[t/10] + (t >= 900 ? rise : 0)});
    const draft = effects.find(e => e.type === 'draft');
    assert.ok(draft);
    assert.ok(draft.end >= 16000, `pre-click speech lost at ${draft.end}`);
    assert.deepEqual([...draft.pcm],input.slice(draft.first,draft.end));
    assert.equal(draft.overrunBoundUs,undefined);
  });
}

const earlierExcursion = t => ({100:-8,110:-16,120:-24,130:-32,140:-24,150:-16,160:-8})[t] ?? 0;
const earlierRebuffer = burstOffsets(4,2);
const earlierBurst = t => t < 200 ? earlierRebuffer[t/10] : 0;
const echoes = t => [600,620].includes(t) ? 32 : 0;
const monotonicRecovery = t => ({600:24,610:24,620:15,630:6})[t] ?? 0;

for (const [name, offset] of [
  ['earlier excursion alone', earlierExcursion],
  ['earlier rebuffer alone', earlierBurst],
  ['earlier excursion and echoes', t => earlierExcursion(t) + echoes(t)],
  ['earlier excursion and monotonic recovery', t => earlierExcursion(t) + monotonicRecovery(t)],
  ['earlier rebuffer and monotonic recovery', t => earlierBurst(t) + monotonicRecovery(t)],
]) {
  test(`native: ${name} leaves the 20 ms draft bound`, () => {
    const {effects, input} = nativeTurn({offset});
    const drafts = effects.filter(e => e.type === 'draft');
    assert.equal(drafts.length, 1);
    const [draft] = drafts;
    assert.equal(draft.first, 6400);
    assert.equal(draft.end, 16320);
    assert.deepEqual([...draft.pcm], input.slice(6400,16320));
    assert.equal(draft.overrunBoundUs, 20000);
  });
}

for (const pastAt of [190, 490]) {
  for (const pastMs of [0, 8]) {
    for (const riseMs of [0, 25]) {
      test(`native: ${pastMs} ms drift at ${pastAt} ms leaves a later ${riseMs} ms rise independent`, () => {
        const offset = t => (t === pastAt ? pastMs : 0) + (t >= 600 ? riseMs : 0);
        const {effects, input} = nativeTurn({offset});
        const drafts = effects.filter(e => e.type === 'draft');
        assert.equal(drafts.length, 1);
        const [draft] = drafts;
        assert.equal(draft.first, 6400);
        assert.equal(draft.end, 16320);
        assert.deepEqual([...draft.pcm], input.slice(6400, 16320));
        assert.equal(draft.overrunBoundUs, riseMs ? undefined : 20000);
      });
    }
  }
}

const nearDip = t => ({490:-8,500:-16,510:-24,520:-32,530:-24,540:-16,550:-8})[t] ?? 0;
for (const press of [400, 580]) {
  for (const earlier of [false, true]) {
    for (const later of [false, true]) {
      test(`native: nearby dip ${earlier} and transient ${later} after press ${press} preserve the label bound`, () => {
        const offset = t => (earlier ? nearDip(t) : 0) + (later ? monotonicRecovery(t) : 0);
        const {effects, input} = nativeTurn({press, offset});
        const drafts = effects.filter(e => e.type === 'draft');
        assert.equal(drafts.length, 1);
        const [draft] = drafts;
        assert.equal(draft.first, press * 16);
        assert.equal(draft.end, 16320);
        assert.deepEqual([...draft.pcm], input.slice(draft.first, 16320));
        assert.equal(draft.overrunBoundUs, 20000);
      });
    }
  }
}

function roundedNativeTurn(offsetUs) {
  const rate = 48000, block = 479;
  const pressUs = Math.round(58 * block * 1e6 / rate);
  const endUs = Math.round(100 * block * 1e6 / rate);
  const ledger = new TurnLedger();
  const actions = [], effects = [], input = [];
  const event = (type, fields = {}) => effects.push(...ledger.accept({type, ...fields}));
  event('evidence', {lowerUs: 0, upperUs: 0});
  event('attach', {source: 1, atUs: 0, epoch: 'e', timeKind: 'native', discardedFrames: null});
  actions.push([pressUs, () => {
    event('arm', {id: 'A', pressUs, deliveredUs: pressUs, mode: 'hold', owner: 'o', session: 's', revision: 1});
    event('promote', {id: 'A'});
    event('policy', {id: 'A', granted: true});
  }]);
  actions.push([endUs, () => event('draft', {id: 'A', atUs: endUs, revision: 2})]);
  for (let n = 0; n < 121; n++) actions.push([(n + 1) * block * 1e6 / rate, () => {
    const pcm = Int16Array.from({length: block}, (_, i) => (n * block + i) % 29000 + 1);
    input.push(...pcm);
    event('read', {source: 1, rate, pcm, timestampUs: Math.round(n * block * 1e6 / rate) + offsetUs(n)});
  }]);
  for (const [, action] of actions.sort((a, b) => a[0] - b[0])) action();
  event('eof', {source: 1});
  event('input-barrier', {atUs: 4000000});
  event('deadline', {id: 'A', atUs: 13000000});
  return {effects, input};
}

for (const rounded of [false, true]) {
  for (const direction of ['dip', 'peak']) {
    for (const earlier of [false, true]) {
      for (const later of [false, true]) {
        test(`native: ${rounded ? 'rounded 479-frame 48 kHz labels' : '1 us steady-label variation'} keeps ${direction} ${earlier} independent of rise ${later}`, () => {
          const offsetUs = n => {
            const past = direction === 'dip'
              ? ({49:-8000,50:-16000,51:-24000,52:-32000,53:-24000,54:-16000,55:-8000})[n] ?? 0
              : n === 55 ? 8000 : 0;
            const rise = direction === 'dip'
              ? ({60:rounded ? 23000 : 24000,61:rounded ? 23001 : 24000,62:15000,63:6000})[n] ?? 0
              : n >= 60 ? 25000 : 0;
            return (earlier ? past : 0) + (later ? rise : 0) + (!rounded && n === 59 ? 1 : 0);
          };
          const {effects, input} = rounded
            ? roundedNativeTurn(offsetUs)
            : nativeTurn({press: 580, offset: t => offsetUs(t / 10) / 1000});
          const drafts = effects.filter(e => e.type === 'draft');
          assert.equal(drafts.length, 1);
          const [draft] = drafts;
          const first = rounded ? 27782 : 9280;
          const end = rounded ? 48861 : 16320;
          assert.equal(draft.first, first);
          assert.equal(draft.end, end);
          assert.deepEqual([...draft.pcm], input.slice(first, end));
          assert.equal(draft.overrunBoundUs, direction === 'peak' && later ? undefined : 20000);
          assert.ok(!effects.some(e => e.type === 'publication'));
        });
      }
    }
  }
}

test('native: a lasting 21 ms rise survives two-push rebuffering', () => {
  const offsets = burstOffsets(2, 1);
  const {effects, input} = nativeTurn({offset: t => offsets[t / 10] + (t >= 900 ? 21 : 0)});
  const draft = effects.find(e => e.type === 'draft');
  assert.ok(draft);
  assert.ok(draft.end >= 16000, `pre-click speech lost at ${draft.end}`);
  assert.deepEqual([...draft.pcm], input.slice(draft.first, draft.end));
  assert.equal(draft.overrunBoundUs, undefined);
});
