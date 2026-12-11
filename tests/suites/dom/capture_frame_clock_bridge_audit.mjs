import assert from 'node:assert/strict';
import test from 'node:test';
import {readFileSync} from 'node:fs';
import {physicalLedgerBridge, frameRenderSource} from './capture_frame_clock_legacy.js';
class Sink {accept() {return [];}}
function fixture() {
  const Type = physicalLedgerBridge();
  const bridge = new Type(Sink, {render: true}, 'audit-control');
  bridge.physicalBlock({phys: 256, contextFrame: 256, n: 128});
  bridge.accept({type: 'read', pcm: new Int16Array(128)});
  return bridge;
}
test('the bridge audit rejects even one shifted physical sample', () => {
  const bridge = fixture();
  assert.throws(() => bridge.audit([{phys: 257, contextFrame: 256, n: 128}], {}), /physical position 0/);
});
test('the bridge audit rejects a frame added or missing', () => {
  const bridge = fixture();
  assert.throws(() => bridge.audit([{phys: 256, contextFrame: 256, n: 127}], {}), /coverage count/);
});
test('the bridge audit rejects a key mapped to another quantum', () => {
  const bridge = fixture();
  bridge.accept({type: 'arm', id: 'A', pressUs: 16000});
  assert.throws(() => bridge.audit([{phys: 256, contextFrame: 256, n: 128}], {A: {press: 24000}}), /physical key/);
});

test('a label-only change cannot move a physical render position', () => {
  const results = [];
  class Recorder {accept(event) {if (event.type === 'read') results.push(event.frameBlocks); return [];}}
  const Bridge = physicalLedgerBridge();
  for (const label of [-1e12, 1e12]) {
    const bridge = new Bridge(Recorder, {render: true}, 'real-delay');
    bridge.physicalBlock({phys: 256, contextFrame: 416, n: 128});
    bridge.accept({type:'read',pcm:new Int16Array(128),renderUs:[label]});
    bridge.audit([{phys:256,contextFrame:416,n:128}],{});
  }
  assert.deepEqual(results[0], results[1]);
  assert.equal(results[0][0].firstFrame, 416);
});
test('the bridge audit separately checks the context frame position', () => {
  const bridge = fixture();
  assert.throws(() => bridge.audit([{phys:256,contextFrame:257,n:128}],{}), /context position 0/);
});

test('a physical gap forwards every effect before the next read', () => {
  class Recorder {accept(e) {return e.type==='frame-gap'?[{type:'diagnostic',name:'missing-frame'}]:[];}}
  const Bridge=physicalLedgerBridge();
  const bridge=new Bridge(Recorder,{render:true},'gap-effect');
  bridge.physicalBlock({phys:0,contextFrame:0,n:128});
  bridge.accept({type:'read',pcm:new Int16Array(128)});
  bridge.physicalBlock({phys:256,contextFrame:256,n:128});
  const effects=bridge.accept({type:'read',pcm:new Int16Array(128)});
  assert.deepEqual(effects,[{type:'diagnostic',name:'missing-frame'}]);
});


test('the input bridge preserves the protected zeroing and output predicates byte for byte', () => {
  const source = readFileSync(new URL('./capture_turn_ledger_render_cases.js', import.meta.url), 'utf8');
  const translated = frameRenderSource(source);
  const zeroing = 'if (batch.pcm.some(x => x !== 0) || batch.stamps.some(x => x !== 0)) return fail("a returned buffer was not zeroed");';
  assert.ok(source.includes(zeroing));
  assert.ok(translated.includes(zeroing));
  assert.ok(translated.includes(source.slice(source.indexOf('  function check('))));
  assert.ok(translated.includes('batch.stamps = batch.frames;'));
});
