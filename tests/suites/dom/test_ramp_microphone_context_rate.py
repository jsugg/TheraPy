from types import SimpleNamespace
from typing import cast

import pytest
from playwright.sync_api import Page

from tests.suites.dom.harness import AppHarness
from tests.suites.dom.ramp_microphone import RAMP_MICROPHONE
from tests.suites.dom.scheduled_render_ramp import observe_scheduled_render

pytestmark = pytest.mark.dom

_PROBE = """async rate => {
  const mic = window.__rampMic;
  const context = new AudioContext({sampleRate: rate});
  await context.suspend();
  const markerUrl = URL.createObjectURL(new Blob([
    `registerProcessor('capture-render', class extends AudioWorkletProcessor {
      process() { return true; }
    });`
  ], {type:'text/javascript'}));
  try {
    await context.audioWorklet.addModule(markerUrl);
  } finally { URL.revokeObjectURL(markerUrl); }
  const capture = new AudioWorkletNode(context, 'capture-render');
  const stream = await navigator.mediaDevices.getUserMedia({audio:true});
  const track = stream.getAudioTracks()[0].clone();
  const node = context.createMediaStreamSource(new MediaStream([track]));
  const input = mic.input;
  if (!input || input.context !== context) {
    const evidence = {requested:rate, actual:context.sampleRate, attached:false};
    await context.close();
    await mic.context.close();
    return evidence;
  }
  const code = `registerProcessor('fixture-gate-probe', class extends AudioWorkletProcessor {
    process(inputs) {
      this.port.postMessage({first:currentFrame,
        after:Array.from(inputs[0]?.[0] ?? []), before:Array.from(inputs[1]?.[0] ?? [])});
      return true;
    }
  });`;
  const url = URL.createObjectURL(new Blob([code], {type:'text/javascript'}));
  try {
    await context.audioWorklet.addModule(url);
  } finally { URL.revokeObjectURL(url); }
  const tap = new AudioWorkletNode(context, 'fixture-gate-probe', {numberOfInputs:2});
  const records = [];
  tap.port.onmessage = ({data}) => records.push(data);
  node.connect(tap, 0, 0);
  const muted = context.createGain();
  muted.gain.value = 0;
  tap.connect(muted).connect(context.destination);
  const create = context.createBufferSource.bind(context);
  context.createBufferSource = () => {
    const source = create();
    source.connect(tap, 0, 1);
    return source;
  };
  const wait = async count => {
    const deadline = performance.now() + 3000;
    while (records.length < count) {
      if (performance.now() > deadline) throw new Error('audio probe did not advance');
      await new Promise(resolve => setTimeout(resolve, 5));
    }
    return records.slice(-3);
  };
  try {
    void mic.play(32000, 0);
    await context.resume();
    const enabled = await wait(12);
    track.enabled = false;
    const disabled = await wait(records.length + 12);
    track.enabled = true;
    const reenabled = await wait(records.length + 12);
    track.stop();
    const stopped = await wait(records.length + 12);
    return {requested:rate, actual:context.sampleRate, attached:true,
      bufferRate:input.rampSource.buffer.sampleRate, audibility:input.audibility,
      sameTrack:input.track === track, enabled, disabled, reenabled, stopped};
  } finally {
    await context.close();
    await mic.context.close();
  }
}"""


@pytest.mark.parametrize('rate', [16000, 44100, 48000])
def test_companion_source_uses_the_context_rate_and_keeps_the_track_gate(
    static_page: Page, rate: int,
) -> None:
    static_page.add_init_script(RAMP_MICROPHONE)
    observe_scheduled_render(cast(AppHarness, SimpleNamespace(page=static_page)),
                             rate, direct_mic=True, tap_input=True)
    static_page.reload()
    result = static_page.evaluate(_PROBE, rate)
    assert result['attached'], result
    assert result['actual'] == rate, result
    assert result['bufferRate'] == rate, result
    assert result['sameTrack'], result
    assert any(value != 0 for block in result['enabled'] for value in block['before']), (
        'first enabled window has no source samples', result)
    assert [bool(edge[1]) for edge in result['audibility']['edges']] == [True, False, True, False], result
    assert result['audibility']['gaps'] == [], result
    for phase in ['enabled', 'reenabled', 'disabled', 'stopped']:
        blocks = result[phase]
        assert len(blocks) == 3, (phase, result)
        for previous, current in zip(blocks[:-1], blocks[1:], strict=True):
            assert previous['first'] + len(previous['before']) == current['first'], (phase, blocks)
        for block in blocks:
            assert len(block['before']) == len(block['after']) == 128, (phase, block)
            assert all(value < 0 for value in block['before']), (phase, block)
            if phase in ['enabled', 'reenabled']:
                assert block['after'] == block['before'], (phase, block)
            else:
                assert block['after'] == [0] * 128, (phase, block)
