import assert from 'node:assert/strict';
import test from 'node:test';
import {mountVoiceDock} from '../../../src/therapy/server/static/capture-v62/voice-dock.js';

class Element extends EventTarget {
  value = '';
  style = {setProperty() {}};
  classList = {toggle() {}, add() {}, remove() {}};
  attributes = new Map();
  setAttribute(name, value) { this.attributes.set(name, value); }
}

function fixture({handsFree = false} = {}) {
  const elements = new Map(['composer', 'mic', 'hands-free', 'text', 'text-toggle', 'send']
    .map(id => [id, new Element()]));
  const doc = new EventTarget();
  doc.getElementById = id => elements.get(id);
  const inputs = [];
  const timers = [];
  let quickTaps = 0;
  const dock = mountVoiceDock({doc, input: event => inputs.push(event), handsFree,
    onQuickTap: () => { quickTaps += 1; },
    holdTimer: callback => (timers.push(callback), timers.length), clearHoldTimer() {}});
  const mic = elements.get('mic');
  const dispatch = (type, detail = {}) => mic.dispatchEvent(Object.assign(
    new Event(type, {cancelable: true}), detail));
  return {dock, inputs, timers, mic, dispatch, quickTaps: () => quickTaps};
}

for (const promoted of [false, true]) {
  test(`native keyboard ${promoted ? 'hold is sent' : 'pre-roll is cancelled'} when focus leaves`, () => {
    const {dock, inputs, timers, mic, dispatch} = fixture();
    dispatch('keydown', {key: 'Enter', repeat: false});
    if (promoted) timers[0]();
    const id = inputs[0].id;
    dispatch('blur');
    dispatch('keyup', {key: 'Enter'});
    assert.deepEqual(inputs.map(event => event.type),
      promoted ? ['arm', 'promote', 'release'] : ['arm', 'cancel']);
    assert.equal(inputs.at(-1).id, id);
    assert.equal(mic.attributes.get('aria-pressed'), 'false');
    assert.equal(dock.openContact(), null);
  });
}

test('native quick tap cancels pre-roll and calls onQuickTap without latching', () => {
  const {dock, inputs, mic, dispatch, quickTaps} = fixture();
  dispatch('pointerdown', {isPrimary: true, button: 0, pointerId: 1, clientY: 0});
  dispatch('pointerup', {pointerId: 1});
  dispatch('keydown', {key: 'Enter', repeat: false});
  dispatch('keyup', {key: 'Enter'});
  assert.deepEqual(inputs.map(event => event.type), ['arm', 'cancel', 'arm', 'cancel']);
  assert.equal(mic.attributes.get('aria-pressed'), 'false');
  assert.equal(dock.openContact(), null);
  assert.equal(quickTaps(), 2);
});

test('native quick tap while hands-free is on does not call onQuickTap or drop hands-free', () => {
  const {dock, inputs, mic, dispatch, quickTaps} = fixture({handsFree: true});
  dispatch('pointerdown', {isPrimary: true, button: 0, pointerId: 1, clientY: 0});
  dispatch('pointerup', {pointerId: 1});
  assert.deepEqual(inputs.filter(event => event.type !== 'meter-policy').map(event => event.type), ['arm', 'cancel']);
  assert.equal(mic.attributes.get('aria-pressed'), 'true');
  assert.equal(dock.openContact(), null);
  assert.equal(quickTaps(), 0);
});
