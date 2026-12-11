import pytest

from tests.suites.dom.device_repress_input import (
    assert_device_audio,
    expected_device_span,
    open_device_repress,
)
from tests.suites.dom.harness import AppHarness
from tests.suites.dom.ramp_microphone import wire_turns

pytestmark = pytest.mark.dom


@pytest.mark.parametrize('rate', [44100, 48000])
@pytest.mark.parametrize('fate', ['released-hide-46', 'cancelled', 'interrupted'])
def test_device_rate_release_then_hide_keeps_the_first_turn_whole(
    app: AppHarness, rate: int, fate: str,
) -> None:
    open_device_repress(app, rate)
    app.page.evaluate("""() => document.dispatchEvent(new CustomEvent('therapy:voice-start',
      {detail:{mode:'hold'}}))""")
    app.page.wait_for_function('() => nativeRows.get(nativeGesture ?? externalNativeId)?.promoted === true',
                               timeout=8000)
    turn = app.page.evaluate('() => nativeGesture ?? externalNativeId')
    app.page.evaluate('() => { void __rampMic.play(16000,0); }')
    app.page.wait_for_function('() => __rampMic.indexNow() >= 9600', timeout=8000)
    gestures = app.page.evaluate("""async fate => {
      const releaseAt=performance.now();
      document.dispatchEvent(new CustomEvent('therapy:voice-end',{detail:{cancelled:false}}));
      const delay=fate==='released-hide-46'?46:5;
      await new Promise(resolve=>setTimeout(resolve,delay));
      if (fate!=='released-hide-46') {
        document.dispatchEvent(new CustomEvent('therapy:voice-start',{detail:{mode:'hold'}}));
        if (fate==='cancelled')
          document.dispatchEvent(new CustomEvent('therapy:voice-end',{detail:{cancelled:true}}));
      }
      const hideAt=performance.now();
      Object.defineProperty(document,'hidden',{configurable:true,value:true});
      Object.defineProperty(document,'visibilityState',{configurable:true,value:'hidden'});
      document.dispatchEvent(new Event('visibilitychange'));
      return {releaseAt,hideAt,delay};
    }""", fate)
    app.page.wait_for_function("""() => document.querySelector('[data-voice-unsent],[data-capture-overlap]')
      || __rtc.peers.some(p=>(p.channels||[]).some(c=>(c.sent||[]).some(raw=>{
        const m=JSON.parse(raw);return m.type==='audio_turn'&&m.phase==='end'&&m.seq>1;
      })))""", timeout=8000)
    sent = wire_turns(app)
    kept = app.page.evaluate("""() => captureRecoveryStore.items().map(({record}) => ({
      ids:record.ids,type:record.effect.type,
      pcm:record.effect.type==='overlap'
        ? record.effect.parts.flatMap(part=>Array.from(part.pcm)) : Array.from(record.effect.pcm??[])
    })).filter(record=>['draft','overlap'].includes(record.type))""")
    if fate == 'released-hide-46':
        assert list(sent) == [turn], (fate, gestures, sent.keys(), kept)
        assert not kept, (fate, gestures, sent.keys(), kept)
    assert len(sent) + len(kept) == 1, (fate, gestures, sent.keys(), kept)
    if sent:
        assert list(sent) == [turn], (turn, sent.keys())
        pcm = sent[turn]
    else:
        [record] = kept
        assert turn in record['ids'], (turn, record)
        assert app.page.locator('[data-voice-unsent], [data-capture-overlap]').count() == 1
        pcm = record['pcm']
    first, end, epoch = expected_device_span(app, turn, incomplete=not bool(sent))
    assert_device_audio(app, pcm, first, end, epoch)
