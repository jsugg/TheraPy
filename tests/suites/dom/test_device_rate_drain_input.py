import math
from typing import Any

import numpy as np
import pytest

from tests.suites.dom.capture_input_observer import observe_capture_input
from tests.suites.dom.harness import AppHarness
from tests.suites.dom.ramp_microphone import wait_for_phase, wire_turns
from tests.suites.dom.render_relay import RENDER_RELAY
from tests.suites.dom.scheduled_render_ramp import (
    DEVICE_RAMP_PERIOD,
    DEVICE_RAMP_STEP,
    expected_wire_pcm,
)
from tests.suites.dom.worklet_capture import connect_worklet_ramp, open_worklet_ramp

pytestmark = pytest.mark.dom


@pytest.mark.parametrize('rate', [44100, 48000])
@pytest.mark.parametrize('cutoff', [False, True], ids=['release-tail', 'cutoff-draft'])
def test_device_rate_drain_keeps_the_independently_observed_input(app: AppHarness, rate: int, cutoff: bool):
    observe_capture_input(app)
    app.page.add_init_script(RENDER_RELAY)
    open_worklet_ramp(app, device_rate=rate)
    connect_worklet_ramp(app)
    app.page.evaluate("""() => document.dispatchEvent(new CustomEvent(
      'therapy:voice-start', {detail:{mode:'hold'}}))""")
    app.page.wait_for_function("() => nativeRows.get(nativeGesture ?? externalNativeId)?.promoted === true")
    schedule: dict[str, Any] = app.page.evaluate("""({rate,period,step}) => {
      const context=captureGraph.ledger.renderContext;
      if(context.sampleRate!==rate) throw Error('wrong capture rate');
      const input=context.createBufferSource(),buffer=context.createBuffer(1,rate*2,rate);
      const values=buffer.getChannelData(0);
      // The 64-sample ramp alone makes adjacent 128-frame blocks identical.
      for(let i=0;i<values.length;i++){
        const tag=(Math.floor(i/128)*17)%1021;
        values[i]=-(((i%period)+1)*step+tag)/32768;
      }
      input.buffer=buffer;
      input.connect(captureGraph.ledger.renderNode);
      const first=Math.round(context.currentTime*rate)+512;
      input.start(first/rate);
      return {first,end:first+values.length,rate};
    }""", {'rate':rate, 'period':DEVICE_RAMP_PERIOD, 'step':DEVICE_RAMP_STEP})
    app.page.wait_for_function("schedule => captureGraph.ledger.renderContext.currentTime*schedule.rate >= schedule.first+schedule.rate*0.6",arg=schedule)
    app.page.evaluate("""cutoff => {
      document.dispatchEvent(new CustomEvent('therapy:voice-end',{detail:{cancelled:false}}));
      if(cutoff) {
        Object.defineProperty(document,'hidden',{configurable:true,value:true});
        Object.defineProperty(document,'visibilityState',{configurable:true,value:'hidden'});
        document.dispatchEvent(new Event('visibilitychange'));
        window.dispatchEvent(new Event('pagehide'));
      }
    }""", cutoff)
    if cutoff:
        app.page.wait_for_function("() => captureRecoveryStore.items().some(({record})=>record.effect.type==='draft')")
        app.page.wait_for_function("() => __renderRelay.streams.some(stream=>stream.end)")
    else:
        wait_for_phase(app,'end')
    observed: dict[str, Any] = app.page.evaluate("""() => ({...__captureInputObservation,
      sources:__renderRelay.streams.map(({sourceEpoch,end,poolDrops})=>({sourceEpoch,end,poolDrops})),
      drafts:captureRecoveryStore.items().filter(({record})=>record.effect.type==='draft').map(({record})=>({
        ...record.effect,pcm:Array.from(record.effect.pcm ?? [])}))})""")
    press = next(command for command in observed['commands'] if command['type']=='arm')
    release = next(command for command in observed['commands'] if command['type']=='release' and command['id']==press['id'])
    epoch = press['frameMapping']['sourceEpoch']
    first = press['frameMapping']['frameLow']
    assert press['frameMapping']['lowerKnown']
    blocks = [block for block in observed['raw'] if block['sourceEpoch']==epoch]
    positions: list[int] = []
    actual: list[int] = []
    for index, block in enumerate(blocks):
        assert block['channel'] is not None
        assert not positions or positions[-1]+1==block['stamp'], (
            'input stamp discontinuity', positions[-1]+1, block['stamp'], schedule, first,
            release['frameMapping']['frameLow'],
            [(b['stamp'], b['length'], (b['channel'] or [])[:1]) for b in blocks[index-1:index+4]],
        )
        positions.extend(range(block['stamp'],block['stamp']+block['length']))
        actual.extend(int(max(-1,min(1,value))*(32768 if value<0 else 32767)) for value in block['channel'])
    if cutoff:
        [source] = [source for source in observed['sources'] if source['sourceEpoch']==epoch]
        assert source['poolDrops']==[]
        assert source['end']['dropped']==0
        end = source['end']['processedThrough']
        assert end==positions[-1]+1
        assert release['frameMapping']['frameLow']<=end<=release['frameMapping']['frameLow']+math.ceil(rate/10)+128
        [draft] = observed['drafts']
        assert draft['disposition']=='unsent-incomplete'
        assert not draft['missingPcm']
        assert not wire_turns(app)
        pcm = draft['pcm']
    else:
        reply = next(reply for reply in observed['replies'] if reply['markId']==release['frameMapping']['markId'])
        high = reply['frame']
        containing = next(block for block in blocks if block['stamp']<=high<block['stamp']+block['length'])
        required = containing['stamp']+containing['length']+math.ceil(rate/10)
        assert any(block['stamp']+block['length']>=required for block in blocks), ('release tail not observed',required,positions[-1]+1)
        end = next(block['stamp']+block['length'] for block in blocks if block['stamp']+block['length']>=required)
        turns=wire_turns(app)
        assert len(turns)==1
        assert press['id'] in turns
        pcm=turns[press['id']]
        assert not observed['drafts']
    assert first<=schedule['first']<end<schedule['end']
    low, high = positions.index(first), positions.index(end-1)+1
    assert positions[low:high]==list(range(first,end))
    expected_raw = [
        -((i % DEVICE_RAMP_PERIOD + 1) * DEVICE_RAMP_STEP + (i // 128 * 17) % 1021) if i >= 0 else 0
        for i in range(first - schedule['first'], end - schedule['first'])
    ]
    assert actual[low:high]==expected_raw, 'fixture input differs from its independent schedule'
    tags = actual[low + schedule['first'] - first:high:128]
    assert len(set(tags)) == len(tags), 'the fixture must distinguish every 128-frame block'
    expected=expected_wire_pcm(expected_raw,rate)
    assert len(pcm)==len(expected), ('independent input end',first,end,len(pcm),len(expected))
    error=np.abs(np.asarray(pcm,dtype=np.int32)-expected)
    assert int(error.max())<=1, ('wire/draft PCM differs from independent input',int(error.max()),int(error.argmax()))
    print('DEVICE_RATE_DRAIN',rate,cutoff,first,end,len(pcm),int(error.max()),flush=True)
