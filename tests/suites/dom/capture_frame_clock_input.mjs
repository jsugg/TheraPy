import assert from 'node:assert/strict';
import fs from 'node:fs';
import vm from 'node:vm';
import {TurnLedger} from '../../../src/therapy/server/static/capture-v62/turn-ledger.js';

export const RATE = 16000;
export const valueAt = i => 1 + (i % 29999);

export class PhysicalInput {
  constructor({kind = 'processor', width = 0, lag = 0, counter = null,
    attach = 0, start = 0, autoAck = true} = {}) {
    Object.assign(this, {kind, width, lag, autoAck});
    this.ledger = new TurnLedger();
    this.audio = [];
    this.physical = [];
    this.effects = [];
    this.holds = new Map();
    this.proposals = new Map();
    this.at = start;
    this.revision = 0;
    this.markSequence = 0;
    if (attach !== null) this.attach(attach, counter);
    if (kind === 'processor') this.send('evidence', {lowerUs: 0, upperUs: width * 1000});
  }
  attach(at, counter = null) {
    this.send('attach', {source: 1, atUs: at * 1000, epoch: 'physical-input',
      timeKind: this.kind === 'worklet' ? 'render' : 'native', tailUs: 100000,
      discardedFrames: counter, ...(this.kind === 'worklet' ? {frameEpoch: 'physical-input', sourceEpoch: 'source-1'} : {})});
  }
  mapping(at) {
    const frame = at * 16;
    return {mappingValid: true, epoch: 'physical-input', rate: RATE, frameLow: Math.floor(frame),
      frameHigh: Math.ceil(frame), widthFrames: Math.ceil(frame) - Math.floor(frame), blockFrames: 128};
  }
  send(type, data = {}) {
    if (this.kind === 'worklet' && ['arm', 'late-input', 'release', 'draft', 'interrupt', 'cancel', 'deadline'].includes(type)) {
      data = {...data, frameMapping: data.frameMapping ?? this.mapping(this.physicalNow ?? (data.pressUs ?? data.atUs) / 1000)};
    }
    let completed = null;
    if (this.kind === 'worklet' && ['arm','late-input','release','draft','interrupt','cancel','deadline'].includes(type)
      && data.frameMapping?.mappingPending !== true) {
      const inputMapping = data.frameMapping;
      const markId = inputMapping.markId ?? `physical-mark:${++this.markSequence}`;
      completed = {...inputMapping, markId, sourceEpoch: 'source-1', mappingPending: false};
      data = {...data, frameMapping: {...completed, mappingValid: false, mappingPending: true,
        lowerKnown: Number.isSafeInteger(completed.frameLow), frameHigh: undefined, widthFrames: undefined}};
    }
    const effects = this.ledger.accept({type, ...data});
    for (const effect of effects) {
      this.effects.push(effect);
      if (['publication', 'checkpoint', 'draft', 'overlap', 'sealed'].includes(effect.type)) {
        assert.ok(this.holds.has(effect.id), `${effect.type}: effect belongs to a real press`);
        assert.equal(effect.source, 1);
        assert.equal(effect.owner, 'physical-owner');
        assert.equal(effect.session, 'physical-session');
      }
      if (effect.type === 'publication') this.proposals.set(effect.id, effect);
      for (const part of effect.parts ?? (effect.raw ? [effect.raw] : effect.pcm ? [effect] : [])) {
        assert.equal(part.pcm.length, part.end - part.first, `${type}: payload length`);
        assert.deepEqual(Array.from(part.pcm), this.audio.slice(part.first, part.end),
          `${type}/${effect.type}: PCM must equal delivered input, not reported bounds alone`);
      }
    }
    if (this.autoAck) for (const effect of effects) {
      if (effect.type === 'publication') this.send('published', {id: effect.id, revision: effect.revision});
    }
    return [...effects, ...(completed ? this.send('frame-mapping', {markId: completed.markId, frameMapping: completed}) : [])];
  }
  arm(id, at, extra = {}) {
    this.holds.set(id, {p: at * 16, r: null});
    this.send('arm', {id, pressUs: at * 1000, deliveredUs: at * 1000,
      owner: 'physical-owner', session: 'physical-session', mode: 'hold',
      revision: ++this.revision, ...extra});
    this.send('promote', {id});
    this.send('policy', {id, granted: true});
  }
  end(id, at, type = 'release') {
    this.holds.get(id).r = at * 16;
    this.send(type, {id, atUs: at * 1000, revision: ++this.revision});
  }
  feed(until, {zero = false, shift = 0, physicalShift = 0, block, signal = valueAt,
    dropped = 0, stamp} = {}) {
    const size = block ?? (this.kind === 'worklet' ? 128 : 160);
    while (this.at < until) {
      const first = Math.round(this.at * 16 + physicalShift * 16);
      const pcm = Int16Array.from({length: size}, (_, j) => zero ? 0 : signal(first + j));
      this.read(pcm, Array.from({length: size}, (_, j) => first + j), {
        timestampUs: (this.at + this.lag + shift) * 1000,
        renderUs: Array.from({length: size / 128}, (_, k) =>
          stamp?.(this.at, k) ?? this.at * 1000 + (k + 1) * 8000 + (this.lag + shift) * 1000),
        dropped, physicalFirstFrame: Math.round(this.at * 16 + this.lag * 16),
      });
      this.at += size / 16;
    }
  }
  read(pcm, positions, labels) {
    this.audio.push(...pcm);
    this.physical.push(...positions);
    const {renderUs, physicalFirstFrame, frameBlocks, ...native} = labels;
    const firstFrame = physicalFirstFrame ?? positions[0] + this.lag * 16;
    const blocks = frameBlocks ?? Array.from({length: pcm.length / 128}, (_, i) =>
      ({firstFrame: firstFrame + i * 128, length: 128, present: true}));
    this.send('read', {source: 1, rate: RATE, pcm,
      ...(this.kind === 'worklet' ? {...native, frameBlocks: blocks, frameEpoch: 'physical-input', sourceEpoch: 'source-1'} : native)});
  }
  barrier(at = 9000) { return this.send('input-barrier', {atUs: at * 1000}); }
  eof() { this.send('eof', {source: 1}); }
  deadline(id, at = 12000) { this.send('deadline', {id, atUs: at * 1000}); }
  outcome(id) {
    return this.effects.filter(e => ['sealed', 'draft', 'overlap', 'discarded', 'not-recorded'].includes(e.type)
      && (e.ids ?? [e.id]).includes(id));
  }
  sealed(id) { return this.outcome(id).find(e => e.type === 'sealed'); }
  draft(id) { return this.outcome(id).find(e => e.type === 'draft'); }
  complete(id, {lo, hi} = {}) {
    const seal = this.sealed(id);
    assert.ok(seal, `${id}: expected a complete recipient message`);
    assert.equal(this.outcome(id).length, 1, `${id}: exactly one final outcome`);
    const hold = this.holds.get(id);
    const first = lo ?? hold.p, end = hi ?? hold.r;
    const proposal = this.proposals.get(id);
    for (let i = 0; i < this.audio.length; i++) {
      if (this.audio[i] && this.physical[i] >= first && this.physical[i] < end) {
        assert.ok(i >= proposal.first && i < proposal.end,
          `${id}: recipient misses physical sample ${this.physical[i]} at delivered index ${i}`);
      }
    }
  }
  card(ids) {
    const cards = this.effects.filter(e => e.type === 'overlap');
    assert.equal(cards.length, 1, 'one card must own the contested sound');
    assert.deepEqual(cards[0].ids, ids);
    assert.equal(this.effects.filter(e => e.type === 'sealed').length, 0, 'contested sound is not sent alone');
    for (const id of ids) assert.deepEqual(this.outcome(id).map(e => e.type), ['overlap']);
    return cards[0];
  }
}

export function realWorklet(input, {wall = t => t} = {}) {
  const folder = new URL('../../../src/therapy/server/static/capture-v62/', import.meta.url);
  const code = fs.readFileSync(new URL('render-batcher.js', folder), 'utf8').replace(/^export /gm, '')
    + '\n' + fs.readFileSync(new URL('render-worklet.js', folder), 'utf8').replace(/^import .*$/m, '');
  let Processor;
  const acknowledgements = [], physicalPcm = [], validity = [], processed = [];
  const scope = {Date: {now: () => wall(scope.physicalMs)}, sampleRate: RATE,
    currentFrame: 0, currentTime: 0, physicalMs: 0,
    AudioWorkletProcessor: class {constructor() {this.port = {postMessage: e => acknowledgements.push({...e, at: scope.physicalMs})};}},
    registerProcessor: (_, type) => { Processor = type; }};
  vm.runInNewContext(code, scope);
  const processor = new Processor();
  // vm typed arrays have a different realm; the real worker also receives cloned buffers.
  const out = {postMessage(batch) {
    if (batch.type === 'render-end') { input.send('eof', {source: 1, dropped: batch.dropped}); return; }
    if (batch.type !== 'render-batch') return;
    const pcm = Int16Array.from(batch.pcm.slice(0, batch.samples));
    const first = input.audio.length;
    for (let i = 0; i < pcm.length; i++) {
      if (validity[first + i]) assert.equal(pcm[i], physicalPcm[first + i],
        `producer PCM differs from original channel at physical frame ${first + i}`);
    }
    input.read(pcm, Array.from({length: pcm.length}, (_, i) => first + i), {
      frameBlocks: Array.from(batch.frames.slice(0, batch.filled), (firstFrame, i) =>
        ({firstFrame, length: batch.lengths[i], present: batch.present[i] === 1})), dropped: batch.dropped,
    });
    processor.batcher?.giveBack(batch);
  }};
  processor.port.onmessage({data: {port: out, source: 1, sourceEpoch: 'source-1', frameEpoch: 'physical-input', tailMs: 100}});
  return {processor, scope, acknowledgements, physicalPcm, validity, processed, command: data => {
      const converted = {...data};
      if (data.tailAtMs !== undefined) converted.releaseFrames = input.mapping(input.physicalNow ?? data.tailAtMs - 100);
      if (data.interruptAtMs !== undefined) converted.interruptFrames = input.mapping(input.physicalNow ?? data.interruptAtMs);
      if (data.atMs !== undefined && data.end) converted.endFrames = input.mapping(input.physicalNow ?? data.atMs - 100);
      delete converted.tailAtMs; delete converted.interruptAtMs; delete converted.atMs;
      processor.port.onmessage({data: converted});
    },
    process(at, channel) {
      scope.physicalMs = at;
      scope.currentFrame = Math.round(at * 16) - 128;
      scope.currentTime = scope.currentFrame / RATE;
      processed.push({first: scope.currentFrame, end: scope.currentFrame + 128, present: channel !== null});
      for (let i = 0; i < 128; i++) {
        const sample = channel?.[i] ?? 0;
        physicalPcm[scope.currentFrame + i] = Math.trunc(Math.max(-1, Math.min(1, sample))
          * (sample < 0 ? 32768 : 32767));
        validity[scope.currentFrame + i] = channel !== null;
      }
      processor.process(channel === null ? [[]] : [[channel]]);
    }};
}
