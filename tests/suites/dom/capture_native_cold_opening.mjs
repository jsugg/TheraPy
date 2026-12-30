import assert from 'node:assert/strict';
import {test} from 'node:test';
import {TurnLedger} from '../../../src/therapy/server/static/capture-v62/turn-ledger.js';
import {CaptureGraph} from '../../../src/therapy/server/static/capture-v62/capture-graph.js';

const rate = 16000;
const duration = sample => sample * 1_000_000 / rate;
const mapping = (name, frame) => ({epoch:'f', sourceEpoch:'s', markId:name,
  frameLow:frame, frameHigh:frame, lowerKnown:true, mappingPending:false, mappingValid:true});

function capture({grant = 10000, press = 0, rawRealm = 'page', clock = null,
  cold = {}, frontier = false, padding = false, loss = false, lateClock = false} = {}) {
  const ledger = new TurnLedger(), effects = [];
  const send = event => effects.push(...ledger.accept({source:1, id:'A', ...event}));
  send({type:'attach', epoch:'e', timeKind:'render', nativeFrames:true, frameEpoch:'f', sourceEpoch:'s',
    rate, tailUs:100000, atUs:20000, microphoneDeliveredUs:grant, relayTimeOriginUs:0});
  const clockEvent = () => send({type:'native-relay-clock', lowerUs:clock.lowerUs, upperUs:clock.upperUs});
  send({type:'native-raw-span', first:0, end:8192, timestampUs:0, clockEndUs:duration(8192),
    rate, labelGapUs:0, losses:[], timestampRealm:rawRealm, observedUs:duration(8192)});
  if (clock && !lateClock) clockEvent();
  if (padding) send({type:'frame-padding', frameEpoch:'f', sourceEpoch:'s',
    blocks:[{firstFrame:1024, length:128, present:true}]});
  const pcm = Int16Array.from({length:4096}, (_, i) => -i - 1);
  const feed = (first, end) => send({type:'read', rate, frameEpoch:'f', sourceEpoch:'s',
    pcm:pcm.slice(first,end), frameBlocks:Array.from({length:(end-first)/128}, (_, i) => {
      const at = first + i * 128;
      return {firstFrame:1024 + at, rawFirstFrame:1024 + at, length:128, present:true,
        relayFirst:at + (loss && at >= 2048 ? 160 : 0),
        ...(loss && at === 2048 ? {sourceGap:160} : {})};
    })});
  feed(padding ? 128 : 0, 1536);
  if (frontier) {
    send({type:'arm', id:'prior', mode:'hold', owner:'o', session:'session', pressUs:100000,
      deliveredUs:100000, frameMapping:mapping('prior-arm',1152)});
    send({type:'promote', id:'prior'}); send({type:'policy', id:'prior', granted:true});
    send({type:'cancel', id:'prior', atUs:110000, frameMapping:mapping('prior-cancel',1536)});
  }
  send({type:'arm', mode:'manual', owner:'o', session:'session', pressUs:120000, deliveredUs:120000,
    frameMapping:mapping('arm',2048),
    coldStart:{source:1, frameEpoch:'f', sourceEpoch:'s', pressUs:press, ...cold}});
  send({type:'promote', mode:'hold'}); send({type:'policy', granted:true});
  if (clock && lateClock) clockEvent();
  send({type:'release', atUs:duration(2400), frameMapping:mapping('release',3328)});
  send({type:'input-barrier', atUs:500000});
  feed(1536,4096);
  send({type:'eof', frameEpoch:'f'});
  send({type:'deadline', atUs:12000000});
  return {effects, pcm, terminal:effects.find(e => ['publication','draft','not-recorded'].includes(e.type))};
}

test('a cold native hold keeps the ramp buffered before its first PCM notification', () => {
  const {terminal, pcm} = capture();
  assert.equal(terminal?.type, 'publication');
  assert.equal(terminal.first, 160, 'the grant floor owns the first safe source sample');
  assert.deepEqual(terminal.pcm, pcm.slice(160,terminal.end));
});

test('a later grant excludes earlier source audio', () => {
  const {terminal, pcm} = capture({grant:20000, press:10000});
  assert.equal(terminal?.type, 'publication');
  assert.equal(terminal.first,320);
  assert.deepEqual(terminal.pcm,pcm.slice(320,terminal.end));
});

for (const [name, options] of [
  ['stale source', {cold:{source:2}}],
  ['stale source epoch', {cold:{sourceEpoch:'old'}}],
  ['stale graph epoch', {cold:{frameEpoch:'old'}}],
  ['reused track without grant', {grant:null}],
  ['grant before this press', {grant:10000, press:30000}],
]) test(`a cold opening cannot widen across ${name}`, () => {
  const {terminal} = capture(options);
  assert.ok(terminal);
  assert.ok(terminal.first >= 1024, terminal);
});

test('an unproved raw clock cannot admit earlier source audio', () => {
  const {terminal} = capture({rawRealm:'ticks'});
  assert.ok(terminal);
  assert.ok(terminal.first >= 1024, terminal);
});

test('a late raw-clock proof uses its conservative lower bound', () => {
  const {terminal,pcm} = capture({rawRealm:'ticks',clock:{lowerUs:5000,upperUs:10000},lateClock:true});
  assert.equal(terminal?.type,'publication');
  assert.equal(terminal.first,80);
  assert.deepEqual(terminal.pcm,pcm.slice(80,terminal.end));
});

test('native padding contributes no sample to the retained opening', () => {
  const {terminal,pcm} = capture({grant:0,padding:true});
  assert.equal(terminal?.type,'publication');
  assert.equal(terminal.first,0);
  assert.deepEqual(terminal.pcm,pcm.slice(128,128+terminal.end));
});

test('an earlier cancellation fences the retained cold opening', () => {
  const {terminal} = capture({frontier:true});
  assert.ok(terminal);
  assert.ok(terminal.first >= 512, terminal);
});

test('a source omission after the retained opening still drafts the turn', () => {
  const {terminal} = capture({loss:true});
  assert.equal(terminal?.type,'draft');
  assert.equal(terminal.reason,'producer_drop');
  assert.deepEqual(terminal.missingPcm,[{first:1888,end:1888,undeliveredSamples:160}]);
});

for (const recovered of [true, false]) {
  test(`a cold native hold ${recovered ? 'recovers' : 'reports'} a leading 200 ms sourceGap that arrived before native-first-pcm`, () => {
    const ledger = new TurnLedger(), effects = [];
    const send = event => effects.push(...ledger.accept({source:1, id:'A', ...event}));
    send({type:'attach', epoch:'e', timeKind:'render', nativeFrames:true, frameEpoch:'f', sourceEpoch:'s',
      rate, tailUs:100000, atUs:20000, microphoneGrantedUs:10000, microphoneDeliveredUs:10000, relayTimeOriginUs:0});
    const full = Int16Array.from({length:16000}, (_, i) => -i - 1);
    const gap = 3200; // 200 ms at 16 kHz
    for (let p = 0; p < 20; p++) {
      const first = p * 160, end = first + 160, ts = 10000 + duration(first);
      send({type:'native-raw-span', first, end, timestampUs:ts, clockEndUs:ts + duration(160),
        rate, labelGapUs:0, losses:[], timestampRealm:'page', observedUs:10000 + duration(end),
        readAtUs:10000 + duration(end), ordinal:p + 1, clockEpoch:0});
    }
    const firstBlockEnd = gap + 1536;
    send({type:'native-raw-span', first:gap, end:firstBlockEnd,
      timestampUs:10000 + duration(gap), clockEndUs:10000 + duration(firstBlockEnd),
      rate, labelGapUs:0, losses:[], timestampRealm:'page', observedUs:10000 + duration(firstBlockEnd),
      readAtUs:10000 + duration(firstBlockEnd), ordinal:21, clockEpoch:0});
    send({type:'read', rate, frameEpoch:'f', sourceEpoch:'s', pcm:full.slice(gap, firstBlockEnd),
      frameBlocks:Array.from({length:12}, (_, i) => ({
        firstFrame:1024 + i * 128, rawFirstFrame:1024 + i * 128, length:128, present:true,
        relayFirst:gap + i * 128, ...(i === 0 ? {sourceGap:gap} : {}),
      })),
      ...(recovered ? {recoveredPcm:[{at:0, first:0, pcm:full.slice(0, gap)}]} : {}),
    });
    const liveUs = 10000 + duration(firstBlockEnd) + 5000;
    send({type:'arm', mode:'manual', owner:'o', session:'session', pressUs:liveUs, deliveredUs:liveUs,
      frameMapping:mapping('arm', 1024 + 1536),
      coldStart:{source:1, frameEpoch:'f', sourceEpoch:'s', pressUs:5000}});
    send({type:'promote', mode:'hold'}); send({type:'policy', granted:true});
    const restEnd = firstBlockEnd + 8192;
    send({type:'native-raw-span', first:firstBlockEnd, end:restEnd,
      timestampUs:10000 + duration(firstBlockEnd), clockEndUs:10000 + duration(restEnd),
      rate, labelGapUs:0, losses:[], timestampRealm:'page', observedUs:10000 + duration(restEnd),
      readAtUs:10000 + duration(restEnd), ordinal:22, clockEpoch:0});
    send({type:'read', rate, frameEpoch:'f', sourceEpoch:'s', pcm:full.slice(firstBlockEnd, restEnd),
      frameBlocks:Array.from({length:64}, (_, i) => ({
        firstFrame:1024 + 1536 + i * 128, rawFirstFrame:1024 + 1536 + i * 128, length:128, present:true,
        relayFirst:firstBlockEnd + i * 128,
      }))});
    send({type:'release', atUs:10000 + duration(10000), frameMapping:mapping('release', 1024 + 6800)});
    send({type:'input-barrier', atUs:10000 + duration(13000)});
    const terminal = effects.find(e => ['publication', 'draft', 'not-recorded'].includes(e.type));
    if (recovered) {
      assert.equal(terminal?.type, 'publication', 'a fully-recovered cold startup sourceGap with clean raw proof must publish intact');
      assert.equal(terminal.pcm[0], full[0], 'the recovered leading 200 ms must stay at the start of the turn');
      assert.deepEqual(terminal.pcm.slice(0, gap + 1536), full.slice(0, firstBlockEnd));
    } else {
      assert.equal(terminal?.type, 'draft', 'an unrecovered leading sourceGap cannot silently publish clipped audio');
      assert.equal(terminal.reason, 'producer_drop');
      assert.deepEqual(terminal.missingPcm, [{first:0, end:0, undeliveredSamples:gap}]);
    }
  });
}

test('a cold native hold preserves 3200 leading digital zeros recovered from a startup sourceGap verbatim', () => {
  const ledger = new TurnLedger(), effects = [];
  const send = event => effects.push(...ledger.accept({source:1, id:'A', ...event}));
  send({type:'attach', epoch:'e', timeKind:'render', nativeFrames:true, frameEpoch:'f', sourceEpoch:'s',
    rate, tailUs:100000, atUs:20000, microphoneGrantedUs:10000, microphoneDeliveredUs:10000, relayTimeOriginUs:0});
  const gap = 3200;
  const full = Int16Array.from({length:16000}, (_, i) => (i < gap ? 0 : -(i - gap) - 1));
  for (let p = 0; p < 20; p++) {
    const first = p * 160, end = first + 160, ts = 10000 + duration(first);
    send({type:'native-raw-span', first, end, timestampUs:ts, clockEndUs:ts + duration(160),
      rate, labelGapUs:0, losses:[], timestampRealm:'page', observedUs:10000 + duration(end),
      readAtUs:10000 + duration(end), ordinal:p + 1, clockEpoch:0});
  }
  const firstBlockEnd = gap + 1536;
  send({type:'native-raw-span', first:gap, end:firstBlockEnd,
    timestampUs:10000 + duration(gap), clockEndUs:10000 + duration(firstBlockEnd),
    rate, labelGapUs:0, losses:[], timestampRealm:'page', observedUs:10000 + duration(firstBlockEnd),
    readAtUs:10000 + duration(firstBlockEnd), ordinal:21, clockEpoch:0});
  send({type:'read', rate, frameEpoch:'f', sourceEpoch:'s', pcm:full.slice(gap, firstBlockEnd),
    frameBlocks:Array.from({length:12}, (_, i) => ({
      firstFrame:1024 + i * 128, rawFirstFrame:1024 + i * 128, length:128, present:true,
      relayFirst:gap + i * 128, ...(i === 0 ? {sourceGap:gap} : {}),
    })),
    recoveredPcm:[{at:0, first:0, pcm:full.slice(0, gap)}],
  });
  const liveUs = 10000 + duration(firstBlockEnd) + 5000;
  send({type:'arm', mode:'manual', owner:'o', session:'session', pressUs:liveUs, deliveredUs:liveUs,
    frameMapping:mapping('arm', 1024 + 1536),
    coldStart:{source:1, frameEpoch:'f', sourceEpoch:'s', pressUs:5000}});
  send({type:'promote', mode:'hold'}); send({type:'policy', granted:true});
  const restEnd = firstBlockEnd + 8192;
  send({type:'native-raw-span', first:firstBlockEnd, end:restEnd,
    timestampUs:10000 + duration(firstBlockEnd), clockEndUs:10000 + duration(restEnd),
    rate, labelGapUs:0, losses:[], timestampRealm:'page', observedUs:10000 + duration(restEnd),
    readAtUs:10000 + duration(restEnd), ordinal:22, clockEpoch:0});
  send({type:'read', rate, frameEpoch:'f', sourceEpoch:'s', pcm:full.slice(firstBlockEnd, restEnd),
    frameBlocks:Array.from({length:64}, (_, i) => ({
      firstFrame:1024 + 1536 + i * 128, rawFirstFrame:1024 + 1536 + i * 128, length:128, present:true,
      relayFirst:firstBlockEnd + i * 128,
    }))});
  send({type:'release', atUs:10000 + duration(10000), frameMapping:mapping('release', 1024 + 6800)});
  send({type:'input-barrier', atUs:10000 + duration(13000)});
  const terminal = effects.find(e => ['publication', 'draft', 'not-recorded'].includes(e.type));
  assert.equal(terminal?.type, 'publication');
  assert.equal(terminal.coldPrefixSamples, gap);
  assert.deepEqual(terminal.pcm.slice(0, gap + 1536), full.slice(0, firstBlockEnd));
});

test('a short word entirely inside the recovered cold prefix with a silent remainder publishes intact', () => {
  const ledger = new TurnLedger(), effects = [];
  const send = event => effects.push(...ledger.accept({source:1, id:'A', ...event}));
  send({type:'attach', epoch:'e', timeKind:'render', nativeFrames:true, frameEpoch:'f', sourceEpoch:'s',
    rate, tailUs:100000, atUs:20000, microphoneGrantedUs:10000, microphoneDeliveredUs:10000, relayTimeOriginUs:0});
  const gap = 3200;
  // Non-zero word only inside the leading dropped 200 ms; everything rendered afterward is digital silence.
  const full = Int16Array.from({length:16000}, (_, i) => (i < gap ? -i - 1 : 0));
  for (let p = 0; p < 20; p++) {
    const first = p * 160, end = first + 160, ts = 10000 + duration(first);
    send({type:'native-raw-span', first, end, timestampUs:ts, clockEndUs:ts + duration(160),
      rate, labelGapUs:0, losses:[], timestampRealm:'page', observedUs:10000 + duration(end),
      readAtUs:10000 + duration(end), ordinal:p + 1, clockEpoch:0});
  }
  const firstBlockEnd = gap + 1536;
  send({type:'native-raw-span', first:gap, end:firstBlockEnd,
    timestampUs:10000 + duration(gap), clockEndUs:10000 + duration(firstBlockEnd),
    rate, labelGapUs:0, losses:[], timestampRealm:'page', observedUs:10000 + duration(firstBlockEnd),
    readAtUs:10000 + duration(firstBlockEnd), ordinal:21, clockEpoch:0});
  send({type:'read', rate, frameEpoch:'f', sourceEpoch:'s', pcm:full.slice(gap, firstBlockEnd),
    frameBlocks:Array.from({length:12}, (_, i) => ({
      firstFrame:1024 + i * 128, rawFirstFrame:1024 + i * 128, length:128, present:true,
      relayFirst:gap + i * 128, ...(i === 0 ? {sourceGap:gap} : {}),
    })),
    recoveredPcm:[{at:0, first:0, pcm:full.slice(0, gap)}],
  });
  const liveUs = 10000 + duration(firstBlockEnd) + 5000;
  send({type:'arm', mode:'manual', owner:'o', session:'session', pressUs:liveUs, deliveredUs:liveUs,
    frameMapping:mapping('arm', 1024 + 1536),
    coldStart:{source:1, frameEpoch:'f', sourceEpoch:'s', pressUs:5000}});
  send({type:'promote', mode:'hold'}); send({type:'policy', granted:true});
  const restEnd = firstBlockEnd + 8192;
  send({type:'native-raw-span', first:firstBlockEnd, end:restEnd,
    timestampUs:10000 + duration(firstBlockEnd), clockEndUs:10000 + duration(restEnd),
    rate, labelGapUs:0, losses:[], timestampRealm:'page', observedUs:10000 + duration(restEnd),
    readAtUs:10000 + duration(restEnd), ordinal:22, clockEpoch:0});
  send({type:'read', rate, frameEpoch:'f', sourceEpoch:'s', pcm:full.slice(firstBlockEnd, restEnd),
    frameBlocks:Array.from({length:64}, (_, i) => ({
      firstFrame:1024 + 1536 + i * 128, rawFirstFrame:1024 + 1536 + i * 128, length:128, present:true,
      relayFirst:firstBlockEnd + i * 128,
    }))});
  send({type:'release', atUs:10000 + duration(10000), frameMapping:mapping('release', 1024 + 6800)});
  send({type:'input-barrier', atUs:10000 + duration(13000)});
  const terminal = effects.find(e => ['publication', 'draft', 'not-recorded'].includes(e.type));
  assert.equal(terminal?.type, 'publication', 'voiced cold prefix with silent remainder must publish, not drop as no_sound');
  assert.equal(terminal.coldPrefixSamples, gap);
  assert.deepEqual(terminal.pcm.slice(0, gap + 1536), full.slice(0, firstBlockEnd));
});

test('a cold native hold with a later grant trims recovered leading sourceGap to the grant floor', () => {
  const ledger = new TurnLedger(), effects = [];
  const send = event => effects.push(...ledger.accept({source:1, id:'A', ...event}));
  // Grant at 60_000 us while span 0 starts at 10_000 us => first 50 ms (800 samples) pre-grant must stay excluded!
  send({type:'attach', epoch:'e', timeKind:'render', nativeFrames:true, frameEpoch:'f', sourceEpoch:'s',
    rate, tailUs:100000, atUs:70000, microphoneGrantedUs:60000, microphoneDeliveredUs:60000, relayTimeOriginUs:0});
  const full = Int16Array.from({length:16000}, (_, i) => -i - 1);
  const gap = 3200;
  for (let p = 0; p < 20; p++) {
    const first = p * 160, end = first + 160, ts = 10000 + duration(first);
    send({type:'native-raw-span', first, end, timestampUs:ts, clockEndUs:ts + duration(160),
      rate, labelGapUs:0, losses:[], timestampRealm:'page', observedUs:10000 + duration(end),
      readAtUs:10000 + duration(end), ordinal:p + 1, clockEpoch:0});
  }
  const firstBlockEnd = gap + 1536;
  send({type:'native-raw-span', first:gap, end:firstBlockEnd,
    timestampUs:10000 + duration(gap), clockEndUs:10000 + duration(firstBlockEnd),
    rate, labelGapUs:0, losses:[], timestampRealm:'page', observedUs:10000 + duration(firstBlockEnd),
    readAtUs:10000 + duration(firstBlockEnd), ordinal:21, clockEpoch:0});
  send({type:'read', rate, frameEpoch:'f', sourceEpoch:'s', pcm:full.slice(gap, firstBlockEnd),
    frameBlocks:Array.from({length:12}, (_, i) => ({
      firstFrame:1024 + i * 128, rawFirstFrame:1024 + i * 128, length:128, present:true,
      relayFirst:gap + i * 128, ...(i === 0 ? {sourceGap:gap} : {}),
    })),
    recoveredPcm:[{at:0, first:0, pcm:full.slice(0, gap)}],
  });
  const liveUs = 10000 + duration(firstBlockEnd) + 5000;
  send({type:'arm', mode:'manual', owner:'o', session:'session', pressUs:liveUs, deliveredUs:liveUs,
    frameMapping:mapping('arm', 1024 + 1536),
    coldStart:{source:1, frameEpoch:'f', sourceEpoch:'s', pressUs:50000}});
  send({type:'promote', mode:'hold'}); send({type:'policy', granted:true});
  const restEnd = firstBlockEnd + 8192;
  send({type:'native-raw-span', first:firstBlockEnd, end:restEnd,
    timestampUs:10000 + duration(firstBlockEnd), clockEndUs:10000 + duration(restEnd),
    rate, labelGapUs:0, losses:[], timestampRealm:'page', observedUs:10000 + duration(restEnd),
    readAtUs:10000 + duration(restEnd), ordinal:22, clockEpoch:0});
  send({type:'read', rate, frameEpoch:'f', sourceEpoch:'s', pcm:full.slice(firstBlockEnd, restEnd),
    frameBlocks:Array.from({length:64}, (_, i) => ({
      firstFrame:1024 + 1536 + i * 128, rawFirstFrame:1024 + 1536 + i * 128, length:128, present:true,
      relayFirst:firstBlockEnd + i * 128,
    }))});
  send({type:'release', atUs:10000 + duration(10000), frameMapping:mapping('release', 1024 + 6800)});
  send({type:'input-barrier', atUs:10000 + duration(13000)});
  const terminal = effects.find(e => ['publication', 'draft', 'not-recorded'].includes(e.type));
  assert.equal(terminal?.type, 'publication');
  assert.equal(terminal.pcm[0], full[800], 'pre-grant samples must be trimmed while post-grant recovered samples are kept');
  assert.deepEqual(terminal.pcm.slice(0, gap - 800 + 1536), full.slice(800, firstBlockEnd));
});

test('a cold native hold in ticks realm with a late relay clock recovers a leading 200 ms sourceGap', () => {
  const ledger = new TurnLedger(), effects = [];
  const send = event => effects.push(...ledger.accept({source:1, id:'A', ...event}));
  send({type:'attach', epoch:'e', timeKind:'render', nativeFrames:true, frameEpoch:'f', sourceEpoch:'s',
    rate, tailUs:100000, atUs:20000, microphoneGrantedUs:10000, microphoneDeliveredUs:10000, relayTimeOriginUs:0});
  const full = Int16Array.from({length:16000}, (_, i) => -i - 1);
  const gap = 3200;
  // Timestamps in ticks realm (shifted by -5000 us relative to page clock)
  for (let p = 0; p < 20; p++) {
    const first = p * 160, end = first + 160, ts = 15000 + duration(first);
    send({type:'native-raw-span', first, end, timestampUs:ts, clockEndUs:ts + duration(160),
      rate, labelGapUs:0, losses:[], timestampRealm:'ticks', observedUs:20000 + duration(end),
      readAtUs:20000 + duration(end), ordinal:p + 1, clockEpoch:0});
  }
  const firstBlockEnd = gap + 1536;
  send({type:'native-raw-span', first:gap, end:firstBlockEnd,
    timestampUs:15000 + duration(gap), clockEndUs:15000 + duration(firstBlockEnd),
    rate, labelGapUs:0, losses:[], timestampRealm:'ticks', observedUs:20000 + duration(firstBlockEnd),
    readAtUs:20000 + duration(firstBlockEnd), ordinal:21, clockEpoch:0});
  // Before first render block arrives, nativeRelayTailState keeps the existing 528 ms render-ring budget (8448 samples).
  assert.equal(ledger.nativeRelayTailState(1).idleSamples, Math.ceil(16000 * 528_000 / 1_000_000));
  send({type:'read', rate, frameEpoch:'f', sourceEpoch:'s', pcm:full.slice(gap, firstBlockEnd),
    frameBlocks:Array.from({length:12}, (_, i) => ({
      firstFrame:1024 + i * 128, rawFirstFrame:1024 + i * 128, length:128, present:true,
      relayFirst:gap + i * 128, ...(i === 0 ? {sourceGap:gap} : {}),
    })),
    recoveredPcm:[{at:0, first:0, pcm:full.slice(0, gap)}],
  });
  const liveUs = 20000 + duration(firstBlockEnd) + 5000;
  send({type:'arm', mode:'manual', owner:'o', session:'session', pressUs:liveUs, deliveredUs:liveUs,
    frameMapping:mapping('arm', 1024 + 1536),
    coldStart:{source:1, frameEpoch:'f', sourceEpoch:'s', pressUs:5000}});
  send({type:'promote', mode:'hold'}); send({type:'policy', granted:true});
  // Relay clock arrives AFTER arm
  send({type:'native-relay-clock', lowerUs:-5000, upperUs:-4000});
  const restEnd = firstBlockEnd + 8192;
  send({type:'native-raw-span', first:firstBlockEnd, end:restEnd,
    timestampUs:15000 + duration(firstBlockEnd), clockEndUs:15000 + duration(restEnd),
    rate, labelGapUs:0, losses:[], timestampRealm:'ticks', observedUs:20000 + duration(restEnd),
    readAtUs:20000 + duration(restEnd), ordinal:22, clockEpoch:0});
  send({type:'read', rate, frameEpoch:'f', sourceEpoch:'s', pcm:full.slice(firstBlockEnd, restEnd),
    frameBlocks:Array.from({length:64}, (_, i) => ({
      firstFrame:1024 + 1536 + i * 128, rawFirstFrame:1024 + 1536 + i * 128, length:128, present:true,
      relayFirst:firstBlockEnd + i * 128,
    }))});
  send({type:'release', atUs:20000 + duration(10000), frameMapping:mapping('release', 1024 + 6800)});
  send({type:'input-barrier', atUs:20000 + duration(13000)});
  const terminal = effects.find(e => ['publication', 'draft', 'not-recorded'].includes(e.type));
  assert.equal(terminal?.type, 'publication');
  assert.equal(terminal.pcm[0], full[0], 'late ticks-realm clock must still recover leading 200 ms');
  assert.deepEqual(terminal.pcm.slice(0, gap + 1536), full.slice(0, firstBlockEnd));
});

test('cancelling a cold native hold with a recovered leading sourceGap erases the recovered opening', () => {
  const ledger = new TurnLedger(), effects = [];
  const send = event => effects.push(...ledger.accept({source:1, id:'A', ...event}));
  send({type:'attach', epoch:'e', timeKind:'render', nativeFrames:true, frameEpoch:'f', sourceEpoch:'s',
    rate, tailUs:100000, atUs:20000, microphoneGrantedUs:10000, microphoneDeliveredUs:10000, relayTimeOriginUs:0});
  const full = Int16Array.from({length:16000}, (_, i) => -i - 1);
  const gap = 3200;
  const recovered = full.slice(0, gap);
  for (let p = 0; p < 20; p++) {
    const first = p * 160, end = first + 160, ts = 10000 + duration(first);
    send({type:'native-raw-span', first, end, timestampUs:ts, clockEndUs:ts + duration(160),
      rate, labelGapUs:0, losses:[], timestampRealm:'page', observedUs:10000 + duration(end),
      readAtUs:10000 + duration(end), ordinal:p + 1, clockEpoch:0});
  }
  const firstBlockEnd = gap + 1536;
  send({type:'native-raw-span', first:gap, end:firstBlockEnd,
    timestampUs:10000 + duration(gap), clockEndUs:10000 + duration(firstBlockEnd),
    rate, labelGapUs:0, losses:[], timestampRealm:'page', observedUs:10000 + duration(firstBlockEnd),
    readAtUs:10000 + duration(firstBlockEnd), ordinal:21, clockEpoch:0});
  send({type:'read', rate, frameEpoch:'f', sourceEpoch:'s', pcm:full.slice(gap, firstBlockEnd),
    frameBlocks:Array.from({length:12}, (_, i) => ({
      firstFrame:1024 + i * 128, rawFirstFrame:1024 + i * 128, length:128, present:true,
      relayFirst:gap + i * 128, ...(i === 0 ? {sourceGap:gap} : {}),
    })),
    recoveredPcm:[{at:0, first:0, pcm:recovered}],
  });
  const liveUs = 10000 + duration(firstBlockEnd) + 5000;
  send({type:'arm', mode:'manual', owner:'o', session:'session', pressUs:liveUs, deliveredUs:liveUs,
    frameMapping:mapping('arm', 1024 + 1536),
    coldStart:{source:1, frameEpoch:'f', sourceEpoch:'s', pressUs:5000}});
  send({type:'promote', mode:'hold'}); send({type:'policy', granted:true});
  // Trigger range calculation so coldRawFirst is resolved, then cancel
  ledger.provisionalPcm('A');
  send({type:'cancel', atUs:liveUs + 10000, frameMapping:mapping('cancel', 1024 + 1536)});
  assert.ok(recovered.every(sample => sample === 0), 'cancelled cold hold must zero its recovered leading gap');
});

test('a cold native hold partially recovers a leading sourceGap that exceeded the idle ring and reports the unrecovered prefix at index 0', () => {
  const ledger = new TurnLedger(), effects = [];
  const send = event => effects.push(...ledger.accept({source:1, id:'A', ...event}));
  send({type:'attach', epoch:'e', timeKind:'render', nativeFrames:true, frameEpoch:'f', sourceEpoch:'s',
    rate, tailUs:100000, atUs:20000, microphoneGrantedUs:10000, microphoneDeliveredUs:10000, relayTimeOriginUs:0});
  const full = Int16Array.from({length:20000}, (_, i) => -i - 1);
  const gap = 9600; // 600 ms total gap, idle ring trimmed first 1152 samples -> tail starts at 1152
  const trimmedPrefix = 1152;
  for (let p = 0; p < 60; p++) {
    const first = p * 160, end = first + 160, ts = 10000 + duration(first);
    send({type:'native-raw-span', first, end, timestampUs:ts, clockEndUs:ts + duration(160),
      rate, labelGapUs:0, losses:[], timestampRealm:'page', observedUs:10000 + duration(end),
      readAtUs:10000 + duration(end), ordinal:p + 1, clockEpoch:0});
  }
  const firstBlockEnd = gap + 1536;
  send({type:'native-raw-span', first:gap, end:firstBlockEnd,
    timestampUs:10000 + duration(gap), clockEndUs:10000 + duration(firstBlockEnd),
    rate, labelGapUs:0, losses:[], timestampRealm:'page', observedUs:10000 + duration(firstBlockEnd),
    readAtUs:10000 + duration(firstBlockEnd), ordinal:61, clockEpoch:0});
  send({type:'read', rate, frameEpoch:'f', sourceEpoch:'s', pcm:full.slice(gap, firstBlockEnd),
    frameBlocks:Array.from({length:12}, (_, i) => ({
      firstFrame:1024 + i * 128, rawFirstFrame:1024 + i * 128, length:128, present:true,
      relayFirst:gap + i * 128, ...(i === 0 ? {sourceGap:gap} : {}),
    })),
    recoveredPcm:[{at:0, first:trimmedPrefix, pcm:full.slice(trimmedPrefix, gap)}],
  });
  const liveUs = 10000 + duration(firstBlockEnd) + 5000;
  send({type:'arm', mode:'manual', owner:'o', session:'session', pressUs:liveUs, deliveredUs:liveUs,
    frameMapping:mapping('arm', 1024 + 1536),
    coldStart:{source:1, frameEpoch:'f', sourceEpoch:'s', pressUs:5000}});
  send({type:'promote', mode:'hold'}); send({type:'policy', granted:true});
  const restEnd = firstBlockEnd + 4096;
  send({type:'native-raw-span', first:firstBlockEnd, end:restEnd,
    timestampUs:10000 + duration(firstBlockEnd), clockEndUs:10000 + duration(restEnd),
    rate, labelGapUs:0, losses:[], timestampRealm:'page', observedUs:10000 + duration(restEnd),
    readAtUs:10000 + duration(restEnd), ordinal:62, clockEpoch:0});
  send({type:'read', rate, frameEpoch:'f', sourceEpoch:'s', pcm:full.slice(firstBlockEnd, restEnd),
    frameBlocks:Array.from({length:32}, (_, i) => ({
      firstFrame:1024 + 1536 + i * 128, rawFirstFrame:1024 + 1536 + i * 128, length:128, present:true,
      relayFirst:firstBlockEnd + i * 128,
    }))});
  send({type:'release', atUs:10000 + duration(13000), frameMapping:mapping('release', 1024 + 3400)});
  send({type:'input-barrier', atUs:10000 + duration(16000)});
  const terminal = effects.find(e => ['publication', 'draft', 'not-recorded'].includes(e.type));
  assert.equal(terminal?.type, 'draft');
  assert.equal(terminal.reason, 'producer_drop');
  assert.equal(terminal.pcm[0], full[trimmedPrefix]);
  assert.deepEqual(terminal.pcm.slice(0, gap - trimmedPrefix + 1536), full.slice(trimmedPrefix, firstBlockEnd));
  assert.deepEqual(terminal.missingPcm, [{first:0, end:0, undeliveredSamples:trimmedPrefix}]);
});

class Port extends EventTarget {
  messages = [];
  postMessage(data) { data.port?.unref(); this.messages.push(data); }
  start() {}
  close() {}
  terminate() {}
  emit(data) { this.dispatchEvent(new MessageEvent('message',{data})); }
}
class Track extends EventTarget {
  readyState = 'live';
  enabled = true;
  clone() { return new Track(); }
  stop() { this.readyState = 'ended'; }
  getSettings() { return {latency:0.01}; }
}

async function graphFixture(t) {
  const originals = Object.fromEntries(['document','window','AudioWorkletNode','MediaStream',
    'MediaStreamAudioDestinationNode'].map(name => [name,globalThis[name]]));
  Object.assign(globalThis,{document:new EventTarget(),window:new EventTarget()});
  globalThis.MediaStream = class {
    constructor(tracks) { this.tracks = tracks; }
    getAudioTracks() { return this.tracks; }
  };
  globalThis.AudioWorkletNode = class extends EventTarget {
    port = new Port();
    connect() {}
    disconnect() {}
  };
  globalThis.MediaStreamAudioDestinationNode = class { stream = new MediaStream([new Track()]); };
  let elapsed = 100;
  t.mock.method(performance,'now',() => elapsed);
  const worker = new Port(), effects = [];
  let live = false;
  const context = Object.assign(new EventTarget(),{state:'running',sampleRate:rate,currentTime:1,
    baseLatency:0.01,audioWorklet:{addModule:async()=>{}},destination:{},
    createMediaStreamSource:() => ({connect(){},disconnect(){}}),close:async()=>{}});
  const graph = new CaptureGraph({producer:'native-marked',tailMs:100,worker,createContext:()=>context,
    createProcessor:()=>({readable:{}}),workletSource:async()=>'',requestFrame:()=>{},
    route:()=>({owner:'o',session:'session'}),admit:()=>true,publish:()=>true,onEffect:e=>{ effects.push(e); if (e.type === 'native-first-pcm') live = true; },
    coldMicrophone:{shouldWait:()=>!live,start:()=>new Promise(()=>{}),end(){}},
    timers:{start:()=>0,clear:()=>{}}});
  t.after(() => { graph.close(); Object.assign(globalThis, originals); });
  await graph.renderReady;
  const now = () => (performance.timeOrigin + elapsed) * 1000;
  const pressUs = now();
  graph.input({type:'arm',id:'A',mode:'manual',pressUs,deliveredUs:pressUs});
  graph.input({type:'promote',id:'A',mode:'hold'});
  elapsed = 110;
  graph.attach(new MediaStream([new Track()]),{microphoneDeliveredUs:now()});
  const attached = worker.messages.find(e=>e.type==='attach');
  const block = (first, sourceEpoch = attached.sourceEpoch) => {
    elapsed += 10;
    graph.renderNode.port.emit({type:'render-frame',epoch:attached.frameEpoch,sourceEpoch,
      firstFrame:first,rawFirstFrame:first,endFrame:first+128,length:128,present:true});
  };
  block(16000);
  return {graph,worker,attached,block,pressUs};
}

test('the graph forwards the held contact only after the current worker confirms PCM',async t=>{
  const f = await graphFixture(t);
  assert.equal(f.worker.messages.filter(e=>e.type==='arm').length,0);
  f.worker.emit({type:'effect',effect:{type:'native-first-pcm',source:f.attached.source,
    sourceEpoch:f.attached.sourceEpoch,frameEpoch:f.attached.frameEpoch}});
  f.block(16128);
  const armed = f.worker.messages.find(e=>e.type==='arm');
  assert.ok(armed);
  assert.deepEqual(armed.coldStart,{source:f.attached.source,frameEpoch:f.attached.frameEpoch,
    sourceEpoch:f.attached.sourceEpoch,pressUs:f.pressUs});
});

for (const end of ['cancel','release','interrupt']) test(`a ${end} before confirmation cannot revive a cold contact`,async t=>{
  const f = await graphFixture(t);
  f.graph.input({type:end,id:'A',atUs:f.pressUs+30000});
  f.worker.emit({type:'effect',effect:{type:'native-first-pcm',source:f.attached.source,
    sourceEpoch:f.attached.sourceEpoch,frameEpoch:f.attached.frameEpoch}});
  f.block(16128);
  assert.equal(f.worker.messages.filter(e=>e.type==='arm').length,0);
});

test('a stale first-PCM notification cannot promote the held contact',async t=>{
  const f = await graphFixture(t);
  f.worker.emit({type:'effect',effect:{type:'native-first-pcm',source:f.attached.source,
    sourceEpoch:'old',frameEpoch:f.attached.frameEpoch}});
  f.block(16128);
  assert.equal(f.worker.messages.filter(e=>e.type==='arm').length,0);
});

test('a deferred attachment carries the grant without inventing a delivery mark',async t=>{
  const f = await graphFixture(t);
  const grantedUs = f.pressUs + 10000;
  f.graph.attach(new MediaStream([new Track()]),{microphoneGrantedUs:grantedUs});
  const attached = f.worker.messages.filter(event=>event.type==='attach').at(-1);
  assert.equal(attached.microphoneDeliveredUs,undefined);
  assert.equal(attached.microphoneGrantedUs,grantedUs);
});

test('a proved grant can floor a source attached in a later task',()=>{
  const ledger = new TurnLedger(), effects = [];
  const send = event => effects.push(...ledger.accept({source:1,id:'A',...event}));
  send({type:'attach',epoch:'e',timeKind:'render',nativeFrames:true,frameEpoch:'f',sourceEpoch:'s',
    rate,tailUs:100000,atUs:20000,microphoneGrantedUs:10000,relayTimeOriginUs:0});
  send({type:'native-raw-span',first:0,end:8192,timestampUs:0,clockEndUs:duration(8192),rate,
    losses:[],labelGapUs:0,timestampRealm:'page',observedUs:duration(8192)});
  const pcm = Int16Array.from({length:4096},(_,i)=>-i-1);
  send({type:'read',rate,frameEpoch:'f',sourceEpoch:'s',pcm,
    frameBlocks:Array.from({length:32},(_,i)=>({firstFrame:1024+i*128,rawFirstFrame:1024+i*128,
      length:128,present:true,relayFirst:i*128}))});
  send({type:'arm',mode:'manual',owner:'o',session:'session',pressUs:120000,deliveredUs:120000,
    frameMapping:mapping('arm',2048),coldStart:{source:1,frameEpoch:'f',sourceEpoch:'s',pressUs:0}});
  send({type:'promote',mode:'hold'});send({type:'policy',granted:true});
  send({type:'release',atUs:duration(2400),frameMapping:mapping('release',3328)});
  send({type:'input-barrier',atUs:500000});
  const terminal = effects.find(effect=>effect.type==='publication');
  assert.ok(terminal);
  assert.equal(terminal.first,160);
  assert.deepEqual(terminal.pcm,pcm.slice(160,terminal.end));
});
