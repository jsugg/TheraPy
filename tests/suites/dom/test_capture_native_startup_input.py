"""A native press before source attachment owns only its later microphone input."""
from __future__ import annotations

import pytest
from playwright.sync_api import Page

pytestmark = [pytest.mark.dom, pytest.mark.mstp]


@pytest.mark.parametrize("release_before_attach", [False, True], ids=["held", "released-null-epoch"])
def test_native_pre_attach_press_keeps_only_its_source_input(
    static_page: Page, release_before_attach: bool,
) -> None:
    result = static_page.evaluate(_CAPTURE, release_before_attach)
    assert result["nativeReaders"] == 1, result
    assert result["raw"], result
    assert any(result["raw"]), result
    assert result["publications"] == 0, result
    assert len(result["terminals"]) == 1, result
    terminal = result["terminals"][0]
    if release_before_attach:
        assert terminal["type"] == "not-recorded", result
        assert result["kept"] == [], result
    else:
        assert terminal["type"] == "draft", result
        assert terminal["reason"] == "late_source", result
        first = terminal["first"]
        kept = result["kept"]
        first_speech = next(i for i, sample in enumerate(result["raw"]) if sample)
        assert 0 <= first <= first_speech < first + len(kept), result
        assert kept == result["raw"][first:first + len(kept)], result


_CAPTURE = r"""async releaseBeforeAttach => {
  const {CaptureGraph} = await import('/capture-v62/capture-graph.js');
  const context = new AudioContext({sampleRate:16000});
  const destination = context.createMediaStreamDestination();
  const effects = [], raw = [];
  let nativeReaders = 0, publications = 0, source;
  const now = () => (performance.timeOrigin + performance.now()) * 1000;
  const sleep = ms => new Promise(resolve => setTimeout(resolve, ms));
  const wait = async predicate => {
    const until = performance.now() + 13000;
    while (!predicate() && performance.now() < until) await sleep(10);
    if (!predicate()) throw Error('native startup timed out: ' + effects.map(e=>e.type));
  };
  const terminal = e => e.id === 'A' && ['draft','not-recorded','sealed','discarded'].includes(e.type);
  const graph = new CaptureGraph({producer:'native-marked',tailMs:100,createContext:()=>context,
    route:()=>({owner:'O',session:'S'}),admit:()=>true,onEffect:e=>effects.push(e),
    publish:()=>{publications++;return true;},
    createProcessor(track) {
      nativeReaders++;
      const processor = new MediaStreamTrackProcessor({track,maxBufferSize:1000});
      const reader = processor.readable.getReader();
      return {readable:new ReadableStream({
        async pull(controller) {
          const {done,value:frame} = await reader.read();
          if (done) {controller.close();return;}
          if (frame.numberOfChannels !== 2) throw Error('native marker channel missing');
          const channel = new Float32Array(frame.numberOfFrames);
          frame.copyTo(channel,{planeIndex:0,format:'f32-planar'});
          for (const value of channel) raw.push(Math.trunc(value*(value<0?32768:32767)));
          controller.enqueue(frame);
        },
        async cancel(reason) {await reader.cancel(reason);reader.releaseLock();},
      },{highWaterMark:0})};
    },
  });
  try {
    await graph.renderReady;await context.resume();
    await wait(()=>effects.some(e=>e.type==='ready'));
    graph.input({type:'arm',id:'A',mode:'hold',pressUs:now(),deliveredUs:now()});
    graph.input({type:'promote',id:'A',mode:'hold'});
    await wait(()=>effects.some(e=>e.id==='A'&&e.type==='admitted'));
    if (releaseBeforeAttach) graph.input({type:'release',id:'A',atUs:now()});
    await sleep(40);
    graph.attach(destination.stream,{microphoneDeliveredUs:now()});
    source = context.createBufferSource();
    source.buffer = context.createBuffer(1,32000,16000);
    const pcm = source.buffer.getChannelData(0);
    for (let i=0;i<pcm.length;i++) pcm[i] = -(i%251+1)/32768;
    source.connect(destination);source.start();
    await wait(()=>raw.some(v=>v!==0));
    if (!releaseBeforeAttach) graph.input({type:'release',id:'A',atUs:now()});
    await wait(()=>effects.some(terminal));
    const terminals = effects.filter(terminal);
    return {nativeReaders,publications,raw,kept:Array.from(terminals[0]?.pcm??[]),
      terminals:terminals.map(e=>({type:e.type,reason:e.reason,first:e.first,end:e.end}))};
  } finally {
    graph.close();
    try {source?.stop();} catch {}
    for (const track of destination.stream.getTracks()) track.stop();
    await context.close();
  }
}"""
