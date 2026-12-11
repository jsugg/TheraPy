import base64
import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from playwright.sync_api import Page

from tests.suites.dom.test_capture_v62_render_producer import (
    _RATE_AND_TAIL,  # pyright: ignore[reportPrivateUsage]
)

pytestmark = [pytest.mark.dom, pytest.mark.mstp]
STATIC = Path(__file__).resolve().parents[3] / 'src/therapy/server/static/capture-v62'

OPEN_TRACK_WITNESS = "async () => {\n  const witnessTrack = track.clone();\n  witnessTrack.enabled = true;\n  const readable = new MediaStreamTrackProcessor({track:witnessTrack,maxBufferSize:128}).readable;\n  const source = `\n    let samples, written = 0, rate, previousEnd = null, timestampGaps = [];\n    onmessage = async ({data}) => {\n      if (data === 'stop') {\n        const pcm = samples.slice(0, written).buffer;\n        postMessage({pcm, rate, written, timestampGaps}, [pcm]);\n        return;\n      }\n      const reader = data.getReader();\n      while (true) {\n        const {done,value:frame} = await reader.read();\n        if (done) break;\n        try {\n          if (!samples) {\n            rate = frame.sampleRate;\n            samples = new Int16Array(rate * 48);\n          }\n          const length = frame.numberOfFrames;\n          if (frame.sampleRate !== rate || written + length > samples.length) throw Error('witness frame bound');\n          const input = new Float32Array(length);\n          frame.copyTo(input, {format:'f32-planar',planeIndex:0});\n          for (let i=0;i<length;i++) {\n            const sample = Math.max(-1,Math.min(1,input[i]));\n            samples[written+i] = sample * (sample < 0 ? 32768 : 32767);\n          }\n          const delta = previousEnd === null ? 0 : frame.timestamp - previousEnd;\n          if (Math.abs(delta) > 2500) timestampGaps.push([written, delta]);\n          previousEnd = frame.timestamp + length * 1e6/rate;\n          if (!written) postMessage('ready');\n          written += length;\n        } finally { frame.close(); }\n      }\n    };\n  `;\n  const url = URL.createObjectURL(new Blob([source], {type:'text/javascript'}));\n  const worker = new Worker(url);\n  URL.revokeObjectURL(url);\n  const receive = () => new Promise((resolve,reject) => {\n    const watchdog = setTimeout(() => reject(Error('track witness did not answer')), 6000);\n    worker.onmessage = ({data}) => { clearTimeout(watchdog); resolve(data); };\n    worker.onerror = error => { clearTimeout(watchdog); reject(Error(error.message)); };\n  });\n  const ready = receive();\n  worker.postMessage(readable,[readable]);\n  if (await ready !== 'ready') throw Error('track witness did not read audio');\n  window.__captureTrackWitness = {async stop() {\n    const pending = receive();\n    worker.postMessage('stop');\n    const {pcm,rate,written,timestampGaps} = await pending;\n    worker.terminate();\n    witnessTrack.stop();\n    const bytes = new Uint8Array(pcm);\n    let text = '';\n    for (let i=0;i<bytes.length;i+=8192) text += String.fromCharCode(...bytes.subarray(i,i+8192));\n    return {id:crypto.randomUUID(),pcm:btoa(text),rate,samples:written,timestampGaps};\n  }};\n}"

PROBE = (_RATE_AND_TAIL.replace('  const graph = new CaptureGraph({',
    """  const captureWorker = pageHost ? new PageCaptureWorker()
    : new Worker('/capture-v62/mic-capture-worker.js', {type:'module'});
  const graph = new CaptureGraph({""").replace(
    '    ...(pageHost ? {worker: new PageCaptureWorker()} : {}),', '    worker:captureWorker,')
.replace('    ramp.start();',
    f'    await ({OPEN_TRACK_WITNESS})();\n    ramp.start();').replace(
    '    const locator = effects.find',
    """    const witness = await window.__captureTrackWitness.stop();
    const raw = rawPublications.findLast(effect => effect.id === turn?.id && effect.revision === turn?.revision);
    await wait(() => effects.some(effect => effect.type === 'sealed' && effect.id === turn?.id));
    const sealed = effects.find(effect => effect.type === 'sealed' && effect.id === turn?.id);
    const locator = effects.find"""
).replace('  const effects = [];\n  let turn;',
    '  const effects = [], rawPublications = [];\n  let turn;').replace(
    '  const pause = ms =>',
    """  captureWorker.addEventListener('message', ({data}) => {
    if(data.type === 'fixture-render-publication') rawPublications.push({...data,pcm:Array.from(data.pcm)});
  });
  const pause = ms =>"""
).replace('return {...config, host: locator?.host',
    "return {...config, witness, raw, outputPcm:Array.from(pcm), dropoutCount:turn?.dropoutCount ?? 0, sealedCount:sealed?.dropoutCount ?? 0, host: locator?.host"))


def zero_runs(pcm: list[int]) -> list[tuple[int, int]]:
    runs: list[tuple[int, int]] = []
    index = 0
    while index < len(pcm):
        if pcm[index] != 0:
            index += 1
            continue
        first = index
        while index < len(pcm) and pcm[index] == 0:
            index += 1
        runs.append((first, index))
    return runs


@pytest.mark.parametrize('rate', [44_100, 48_000])
@pytest.mark.parametrize('page_host', [False, True], ids=['worker-host','page-host'])
@pytest.mark.parametrize('planted', [False, True], ids=['natural','planted-fill'])
def test_real_track_render_fills_are_sent_and_counted(
    static_page: Page, tmp_path: Path, rate: int, page_host: bool, planted: bool
) -> None:
    ledger = (STATIC / 'turn-ledger.js').read_text()
    first = ledger.index('function countRenderDropouts(')
    end = ledger.index('\nfunction ownership(', first)
    function = ledger[first:end]
    assert function.count('  let count = 0;') == 1
    function = function.replace('  let count = 0;', '  const decisions = [];\n  let count = 0;')
    before = '&& sounded(first - shoulder) && sounded(end)) count++;'
    assert function.count(before) == 1
    function = function.replace(before,
        '&& sounded(first - shoulder) && sounded(end)) { count++; decisions.push({first,end}); }')
    function = function.replace('  return count;',
        '  globalThis.__renderDropoutDecision = {rate,count,spans:decisions};\n  return count;')
    ledger = ledger[:first] + function + ledger[end:]
    static_page.context.route('**/capture-v62/turn-ledger.js', lambda route: route.fulfill(
        content_type='application/javascript', body=ledger))
    core = (STATIC / 'capture-core.js').read_text()
    anchor = '  function postEffect(effect) {'
    assert core.count(anchor) == 1
    core = core.replace(anchor, anchor + """
    if(effect.type === 'publication') post({type:'fixture-render-publication',id:effect.id,
      revision:effect.revision,first:effect.first,end:effect.end,rate:effect.rate,
      dropoutCount:effect.dropoutCount ?? 0, decision:globalThis.__renderDropoutDecision,pcm:effect.pcm.slice()});
""")
    if planted:
        anchor = '    let sequence = 0;'
        assert core.count(anchor) == 1
        core = core.replace(anchor, anchor + '\n    let fillRemaining=0, fillDone=false;')
        anchor = '        const pcm = data.pcm.slice(0, data.samples);'
        assert core.count(anchor) == 1
        core = core.replace(anchor, anchor + """
        for(let i=0; i<pcm.length; i++) {
          if(!fillDone && pcm[i] <= -8847 && pcm[i] >= -9000) {
            fillDone=true; fillRemaining=Math.round(rate / 100);
          }
          if(fillRemaining > 0) {pcm[i]=0; fillRemaining--;}
        }
""")
    static_page.context.route('**/capture-v62/capture-core.js', lambda route: route.fulfill(
        content_type='application/javascript', body=core))
    result: dict[str, Any] = static_page.evaluate(PROBE, dict(trackRate=rate,pageHost=page_host,captureRate=None,stallMs=920))
    raw: dict[str, Any] = result.pop('raw')
    witness: dict[str, Any] = result.pop('witness')
    delivered = np.frombuffer(base64.b64decode(witness.pop('pcm')), dtype='<i2')
    output: list[int] = result.pop('outputPcm')
    (tmp_path / 'render-fill.json').write_text(json.dumps({**result,'raw':raw,'witness':witness,'output':output}))
    first = int(np.flatnonzero(delivered < -1500)[0])
    times = np.arange(len(delivered) - first, dtype=np.int64) / rate
    expected = np.asarray(-0.15 - 0.20 * times, dtype=np.float32)
    expected[(times >= 0.8) & (times < 0.86)] = 0
    expected = np.trunc(expected.astype(np.float64) * 32768).astype(np.int16)
    assert np.array_equal(delivered[first:], expected), 'the delivered track differs from the scheduled input'
    candidates = [(a,b) for a,b in zero_runs(raw['pcm']) if 8 <= (b-a)*1000/rate <= 12]
    assert raw['decision']['spans'] == [{'first':a,'end':b} for a,b in candidates], result
    assert result['dropoutCount'] == result['sealedCount'] == raw['dropoutCount'] == raw['decision']['count'] == len(candidates), result
    if planted:
        assert candidates, 'the capture-side fill was not planted'
    cores = [(a,b) for a,b in zero_runs(output) if 5 <= (b-a)/16 <= 14]
    assert len(cores) == len(candidates), (candidates, cores)
    for a,b in candidates:
        assert any(abs((u+v)/2 - (a+b)*8000/rate) <= 2 for u,v in cores), (a,b,cores)
    assert result['sent'], result
    assert result['storedEnd'] == result['releaseEnd'], result
    print('REAL_TRACK_RENDER_COUNTS',json.dumps({**result,'candidateSpans':candidates,'wireCores':cores}),flush=True)
