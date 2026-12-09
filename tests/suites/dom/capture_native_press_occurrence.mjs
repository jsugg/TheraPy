import assert from 'node:assert/strict';
import {readFile} from 'node:fs/promises';
import vm from 'node:vm';
import {test} from 'node:test';

const code = await readFile(new URL('../../../src/therapy/server/static/capture-v62/app.js', import.meta.url), 'utf8');
const origin = 1_000_000, deliveredMs = 1000;
function fixture() {
  const context = {
    performance:{timeOrigin:origin,now:() => deliveredMs},
    captureClockUs:() => (origin + deliveredMs) * 1000,
    externalNativeId:null, nativeRows:new Map(), pendingLedgerPress:null,
    captureGraph:{ledger:{input() {}}}, resumeAudioCaptureGraph() {}, startVoiceInput() {},
  };
  context.armExternalNativeGesture = pressUs => {
    context.pressUs = pressUs;
    context.externalNativeId = 'A';
    context.nativeRows.set('A',{promoted:false});
    return true;
  };
  const names = ['voiceEventPressUs','startExternalNativeGesture','holdLedgerPress'];
  const functions = names.map(name => code.match(new RegExp('function '+name+'\\([^]*?\\n\\}', 'm'))?.[0] ?? '').join('\n');
  vm.createContext(context);
  vm.runInContext(functions, context);
  return context;
}

test('a delayed native start keeps the browser occurrence time', () => {
  const page = fixture(), event = {timeStamp:100,detail:{mode:'hold'},preventDefault() {}};
  page.startExternalNativeGesture(event);
  assert.equal(page.pressUs,(origin + 100) * 1000);
  page.holdLedgerPress(event);
  assert.equal(page.pendingLedgerPress.pressUs,(origin + 100) * 1000);
});

test('an explicit gesture timestamp wins; absent or invalid occurrence falls back to delivery', () => {
  for (const [event,expected] of [
    [{timeStamp:100,detail:{mode:'hold',pressAt:origin+50}},(origin+50)*1000],
    [{detail:{mode:'hold'}},(origin+deliveredMs)*1000],
    [{timeStamp:NaN,detail:{mode:'hold'}},(origin+deliveredMs)*1000],
    [{timeStamp:deliveredMs+1,detail:{mode:'hold'}},(origin+deliveredMs)*1000],
  ]) {
    const page = fixture(); page.startExternalNativeGesture({...event,preventDefault() {}});
    assert.equal(page.pressUs,expected);
  }
});
