"""Overflow the native processor queue while the deployed worker owns a turn."""

from __future__ import annotations

from pathlib import Path

import pytest
from playwright.sync_api import Route, sync_playwright

pytestmark = pytest.mark.dom
_STATIC = Path(__file__).parents[3] / "src/therapy/server/static"

_CAPTURE = """
async () => {
  const {CaptureGraph} = await import('/capture-v62/capture-graph.js');
  const context = new AudioContext({sampleRate:16000});
  const output = context.createMediaStreamDestination();
  const ramp = context.createBufferSource();
  ramp.buffer = context.createBuffer(1, 30000, 16000);
  const samples = ramp.buffer.getChannelData(0);
  for (let i = 0; i < samples.length; i++) samples[i] = -(i+1)/32768;
  ramp.connect(output);
  const origin = performance.timeOrigin * 1000;
  const nowUs = () => origin + performance.now() * 1000;
  let clock, processor, nativeTrack, firstFrame, releaseQueue, nextFrame;
  let paused = true, lastTag = 0, queueGap = null, encoded = 0, wake = () => {};
  const effects = [], wire = [];
  const wait = async predicate => {
    while (!predicate()) {
      const signal = new Promise(resolve => {wake = resolve;});
      await signal;
    }
  };
  const frameStart = frame => {
    const pcm = new Float32Array(frame.numberOfFrames);
    frame.copyTo(pcm, {planeIndex:0,format:'f32-planar'});
    return Math.round(-pcm[0]*32768);
  };
  const graph = new CaptureGraph({
    route: () => ({owner:'owner',session:'session'}), admit: () => true,
    acquireClock: () => ({promise:new Promise(resolve=>{clock=resolve;}), release(){}}),
    onEffect: effect => {effects.push(effect);wake();},
    publish: effect => {wire.push(effect.pcm);return true;},
    createProcessor: track => {
      nativeTrack = track;
      processor = new MediaStreamTrackProcessor({track,maxBufferSize:1});
      const reader = processor.readable.getReader();
      return {
        get discardedFrames() {return processor.discardedFrames;},
        readable: new ReadableStream({
          async pull(controller) {
            if (firstFrame && paused) await new Promise(resolve=>{releaseQueue=resolve;wake();});
            const {value,done} = await reader.read();
            if (done) {controller.close();return;}
            const tag = frameStart(value);
            if (!firstFrame && tag > 0) {
              const duration = value.numberOfFrames * 1e6 / value.sampleRate;
              firstFrame = {stamp:value.timestamp, atUs:nowUs(), duration};
              const offset = firstFrame.atUs - duration - value.timestamp;
              clock({lowerUs:offset, upperUs:offset});
            }
            if (lastTag && tag && !paused && queueGap === null) queueGap = tag-lastTag;
            lastTag = tag ? tag + value.numberOfFrames : 0;
            if (!paused) encoded += value.numberOfFrames;
            if (tag) nextFrame = value.timestamp + value.numberOfFrames * 1e6 / value.sampleRate;
            controller.enqueue(value);
            wake();
          },
          cancel() {return reader.cancel();},
        }, {highWaterMark:0}),
      };
    },
  });
  let timeout;
  try {
    return await Promise.race([(async () => {
      await wait(() => effects.some(e=>e.type==='ready'));
      graph.attach(output.stream);
      await context.resume();
      ramp.start();
      await wait(() => firstFrame && releaseQueue);
      const initialDiscards = processor.discardedFrames ?? null;
      const beginDelivered = nativeTrack.stats.deliveredFrames;
      const offset = firstFrame.atUs - firstFrame.duration - firstFrame.stamp;
      graph.input({type:'arm',id:'a',mode:'manual',pressUs:firstFrame.atUs-3000,deliveredUs:nowUs()});
      graph.input({type:'promote',id:'a',mode:'hold'});
      while (nativeTrack.stats.deliveredFrames < beginDelivered+1600) {
        await new Promise(resolve => requestAnimationFrame(resolve));
      }
      const discards = processor.discardedFrames ?? null;
      paused = false;
      releaseQueue();
      await wait(() => encoded >= 4000);
      graph.input({type:'release',id:'a',atUs:nextFrame+offset-5000});
      await wait(() => effects.some(e=>['sealed','draft','fault','not-recorded'].includes(e.type)));
      const result = effects.findLast(e=>['sealed','draft','fault','not-recorded'].includes(e.type));
      return {gap:queueGap, initialDiscards, discards, result:result.type, reason:result.reason,
        saved:result.pcm?.length??0, published:wire.length,
        continuity:effects.findLast(e=>e.name==='capture.continuity')};
    })(), new Promise((_,reject) => {
      timeout = setTimeout(() => reject(Error('native overflow observation expired')),8000);
    })]);
  } finally {
    clearTimeout(timeout);
    paused = false;
    releaseQueue?.();
    graph.close();
    await context.close();
  }
}
"""


def _serve(route: Route) -> None:
    parts = route.request.url.split("localhost", 1)
    path = parts[-1].lstrip("/")
    target = _STATIC / path
    if path and target.is_file() and _STATIC in target.resolve().parents:
        route.fulfill(status=200, content_type="text/javascript", body=target.read_bytes())
    else:
        route.fulfill(status=200, content_type="text/html", body="<!doctype html><title>Capture continuity</title>")


@pytest.mark.parametrize("channel", ["chrome", None], ids=["google-chrome", "lane-chromium"])
def test_native_processor_overflow_uses_the_available_loss_authority(channel: str | None) -> None:
    with sync_playwright() as play:
        browser = play.chromium.launch(channel=channel, args=["--autoplay-policy=no-user-gesture-required"])
        page = browser.new_page()
        page.route("http://localhost/**", _serve)
        page.goto("http://localhost/")
        result = page.evaluate(_CAPTURE)
        browser.close()
    assert result["gap"] >= 1440, result
    if channel == "chrome":
        assert result["discards"] > result["initialDiscards"], result
        assert result["result"] == "draft", result
        assert result["saved"] > 0, result
        assert result["published"] == 0, result
        assert result["continuity"]["continuity"] == "unconfirmed", result
    else:
        # No counter: a hole longer than a rebuffering burst still makes it incomplete (lead
        # ruling Q5 on the v62 join).
        assert result["discards"] is None, result
        assert result["result"] == "draft", result
        assert result["published"] == 0, result
        assert result["continuity"]["continuity"] == "unconfirmed", result
        assert result["continuity"]["gaps"] > 0, result
