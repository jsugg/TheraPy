"""The durable take retains upstream PCM read before the physical release."""

from pathlib import Path

import pytest

from tests.suites.dom.harness import AppHarness
from tests.suites.dom.ramp_microphone import (
    RAMP_MICROPHONE,
    route_stallable_worker,
    wire_turns,
)
from tests.suites.dom.test_capture_v62_a_released_turn_drains_only_on_proof import (
    _HIDE,  # pyright: ignore[reportPrivateUsage]
    _OBSERVE,  # pyright: ignore[reportPrivateUsage]
    _RELEASE,  # pyright: ignore[reportPrivateUsage]
)

pytestmark = [pytest.mark.dom, pytest.mark.mstp, pytest.mark.realtime_audio]

_OBSERVE_RAW = """(() => {
  window.__rawRetention = [];
  const Worker = window.Worker;
  window.Worker = new Proxy(Worker, {construct(target, args) {
    const worker = Reflect.construct(target, args);
    worker.addEventListener('message', ({data}) => {
      if (data?.type === '__raw_retention') window.__rawRetention.push(data);
    });
    return worker;
  }});
})();"""


@pytest.mark.parametrize("rate", [16000, 48000])
@pytest.mark.parametrize("ending", ["cutoff", "publication"])
def test_native_release_retains_upstream_pcm(app: AppHarness, rate: int, ending: str) -> None:
    core = Path(__file__).resolve().parents[3] / 'src/therapy/server/static/capture-v62/capture-core.js'
    source = core.read_text()
    anchor = '          packet = {pcm, rate, timestamp, durationUs:numberOfFrames * SECOND_US / rate};'
    assert source.count(anchor) == 1
    source = source.replace(anchor, '''          post({type:'__raw_retention', source, rate, atUs:nowUs(), pcm:Array.from(floatToPcm16(pcm))});
''' + anchor)
    app.page.route('**/capture-v62/capture-core.js', lambda route: route.fulfill(
        status=200, content_type='text/javascript', body=source))
    app.page.add_init_script(_OBSERVE_RAW)
    app.page.add_init_script(RAMP_MICROPHONE.replace('const RATE = 16000;', f'const RATE = {rate};'))
    app.page.add_init_script(_OBSERVE)
    if ending == 'cutoff':
        route_stallable_worker(app)
    app.reopen()
    app.start_conversation()
    app.open_channel()
    app.drive('connected')
    app.page.wait_for_function('() => captureGraph?.ledger && captureSource !== null', timeout=8000)
    assert app.page.evaluate('() => captureGraph.kind') == 'mstp'
    app.page.evaluate("() => document.dispatchEvent(new CustomEvent('therapy:voice-start', {detail:{mode:'hold'}}))")
    app.page.wait_for_function('() => nativeRows.get(nativeGesture ?? externalNativeId)?.promoted === true', timeout=8000)
    app.page.evaluate('(rate) => { void __rampMic.play(rate, 0); }', rate)
    app.page.wait_for_function('(rate) => __rampMic.indexNow() >= rate * 0.6', arg=rate, timeout=8000)
    app.page.evaluate('''(cutoff) => {
      window.__retentionReleaseUs = (performance.timeOrigin + performance.now()) * 1000;
      if (cutoff) captureGraph.worker.postMessage({cmd:'__stall', ms:1500});
      RELEASE
      if (cutoff) { HIDE window.dispatchEvent(new Event('pagehide')); }
    }'''.replace('RELEASE', _RELEASE).replace('HIDE', _HIDE), ending == 'cutoff')
    if ending == 'cutoff':
        app.page.wait_for_function("() => captureRecoveryStore.items().some(({record}) => record.effect.type === 'draft')", timeout=10000)
    else:
        app.page.wait_for_function("() => (__rtc?.channel()?.sent ?? []).map(JSON.parse).some(m => m.type === 'audio_turn' && m.phase === 'end')", timeout=8000)
    report = app.page.evaluate('''async (ending) => {
      const {PcmResampler} = await import('/capture-v61/mic-capture-pcm.js');
      const reads = __rawRetention.filter(r => r.atUs <= __retentionReleaseUs);
      const rate = reads[0]?.rate;
      const raw = Int16Array.from(reads.flatMap(r => r.pcm));
      const converter = new PcmResampler(rate, 16000);
      // Stable sinc output only; the Node witness also binds the flushed right edge.
      const expected = Array.from(converter.push(raw));
      const start = expected.findIndex(v => v !== 0);
      const signature = expected.slice(start, start + 64);
      const draft = captureRecoveryStore.items().find(({record}) => record.effect.type === 'draft')?.record.effect;
      return {rate, reads:reads.length, rawSamples:raw.length, expected:expected.slice(start), signature,
        draft: draft && {reason:draft.reason, pcm:Array.from(draft.pcm ?? []), missingPcm:draft.missingPcm}};
    }''', ending)
    assert report['rate'] == rate, report
    assert report['reads'] > 0, report
    if ending == 'cutoff':
        assert not wire_turns(app)
        actual = report['draft']['pcm']
    else:
        turns = wire_turns(app)
        assert len(turns) == 1, app.page.evaluate("""() => JSON.stringify({
          effects: __drain.effects,
          inputHoles: __rampMic.heard?.holes,
          retained: __rampMic.kept.map(({id, disposition, reason, pcm}) =>
            ({id, disposition, reason, samples: pcm.length})),
          wire: (__rtc.channel()?.sent ?? []).map(JSON.parse).filter(m => m.type === 'audio_turn')
            .map(({turn_id, phase, seq}) => ({turn_id, phase, seq})),
        })""")
        actual = next(iter(turns.values()))
    signature = report.pop('signature')
    expected = report.pop('expected')
    position = next((i for i in range(len(actual)) if actual[i:i + len(signature)] == signature), None)
    assert position is not None, ('upstream PCM opening not found', report)
    got = actual[position:position + len(expected)]
    mismatch = next((i for i, (a, b) in enumerate(zip(got, expected, strict=False)) if a != b), None)
    print('RAW_RETENTION', {'rate':rate, 'ending':ending, 'upstream':len(expected), 'retained':len(got), 'mismatch':mismatch}, flush=True)
    assert mismatch is None, ('pre-release upstream PCM was lost or changed', len(expected), len(got), mismatch)
    assert got == expected, ('pre-release upstream PCM was lost or changed', len(expected), len(got), mismatch)
