"""Compare Chrome AudioData timestamps with independently tagged PCM.

Run with `uv run --locked python -m pytest -s tests/suites/dom/capture_native_grid_probe.py`.
The source is a browser-generated 16 kHz ramp, rather than a physical microphone.
The timing arm compares successive frames with a control that omits one frame
after reading it. A separate arm forces native queue overflow after transfer
to a worker and checks the resulting sample gap independently of timestamps.
"""

from __future__ import annotations

import json
from typing import cast

import pytest
from playwright.sync_api import sync_playwright

pytestmark = pytest.mark.dom

_PROBE = """
async loadMs => {
  const rate = 16000;
  const context = new AudioContext({sampleRate: rate});
  const destination = context.createMediaStreamDestination();
  const worklet = new Blob([`
    class TaggedSource extends AudioWorkletProcessor {
      index = 1;
      calls = 0;
      process(_, outputs) {
        // Delay a render callback without omitting any sample from its output.
        if (++this.calls % 23 === 0 && ${loadMs}) {
          const until = Date.now() + ${loadMs};
          while (Date.now() < until) {}
        }
        for (const channel of outputs[0]) {
          for (let i = 0; i < channel.length; ++i) channel[i] = -(this.index+i)/32768;
        }
        this.index += outputs[0][0].length;
        return this.index < 30000;
      }
    }
    registerProcessor('tagged-source', TaggedSource);
  `], {type:'text/javascript'});
  const url = URL.createObjectURL(worklet);
  try { await context.audioWorklet.addModule(url); }
  finally { URL.revokeObjectURL(url); }
  const generator = new AudioWorkletNode(context, 'tagged-source', {outputChannelCount: [1]});
  const track = destination.stream.getAudioTracks()[0];
  const processor = new MediaStreamTrackProcessor({track, maxBufferSize:1000});
  const counters = () => {
    const stats = track.stats;
    return {
      processorTotal: processor.totalFrames ?? null,
      processorDiscarded: processor.discardedFrames ?? null,
      trackDelivered: stats?.deliveredFrames ?? null,
      trackTotal: stats?.totalFrames ?? null,
      trackProperties: stats ? Object.getOwnPropertyNames(Object.getPrototypeOf(stats)) : [],
    };
  };
  const reader = processor.readable.getReader();
  generator.connect(destination);
  await context.resume();
  const frames = [];
  let counterValues;
  const deadline = setTimeout(() => void reader.cancel(), 4000);
  try {
    while (frames.length < 120) {
      const {value: frame, done} = await reader.read();
      if (done) throw Error('ramp ended before the observation window closed');
      const pcm = new Float32Array(frame.numberOfFrames);
      frame.copyTo(pcm, {planeIndex:0, format:'f32-planar'});
      const at = frame.timestamp;
      const duration = frame.numberOfFrames / frame.sampleRate * 1000000;
      frame.close();
      const samples = Array.from(pcm, sample => Math.round(-sample * 32768));
      const first = samples[0];
      if (first <= 0 || samples.some((sample, i) => sample !== first + i)) continue;
      frames.push({at, duration, first, end: first + samples.length});
    }
    counterValues = counters();
  } finally {
    clearTimeout(deadline);
    track.stop();
    await reader.cancel();
    await context.close();
  }
  const continuous = [];
  const dropped = [];
  for (let i = 1; i < frames.length; ++i) {
    const before = frames[i-1], after = frames[i], next = frames[i+1];
    if (after.first !== before.end) continue;
    continuous.push(after.at - before.at - before.duration);
    if (next && next.first === after.end && after.duration === 10000) {
      dropped.push(next.at - before.at - before.duration);
    }
  }
  const intersection = [...new Set(continuous.filter(error => dropped.includes(error)))];
  return {
    browser: navigator.userAgent,
    processorProperties: Object.getOwnPropertyNames(Object.getPrototypeOf(processor)),
    counters: counterValues,
    frames: frames.length,
    contiguousPairs: continuous.length,
    omittedFramePairs: dropped.length,
    continuousRangeUs: [Math.min(...continuous), Math.max(...continuous)],
    omittedFrameRangeUs: [Math.min(...dropped), Math.max(...dropped)],
    largestContinuousErrorUs: Math.max(...continuous.map(Math.abs)),
    smallestOmissionErrorUs: Math.min(...dropped.map(Math.abs)),
    identicalErrorsUs: intersection,
  };
}
"""

_DROPS = """
async () => {
  const context = new AudioContext({sampleRate: 16000});
  const destination = context.createMediaStreamDestination();
  const source = context.createBufferSource();
  source.buffer = context.createBuffer(1, 30000, 16000);
  const samples = source.buffer.getChannelData(0);
  for (let i = 0; i < samples.length; i++) samples[i] = -(i+1)/32768;
  source.connect(destination);
  const track = destination.stream.getAudioTracks()[0];
  const processor = new MediaStreamTrackProcessor({track, maxBufferSize:1});
  const url = URL.createObjectURL(new Blob([`
    let reader;
    onmessage = async ({data}) => {
      if (data) reader = data.getReader();
      while (true) {
        const {value:frame,done} = await reader.read();
        if (done) return;
        const pcm = new Float32Array(frame.numberOfFrames);
        frame.copyTo(pcm, {planeIndex:0,format:'f32-planar'});
        frame.close();
        if (pcm[0] === 0) continue;
        postMessage({first:Math.round(pcm[0] * -32768), count:pcm.length});
        return;
      }
    };
  `], {type:'text/javascript'}));
  const worker = new Worker(url);
  URL.revokeObjectURL(url);
  const read = stream => new Promise((resolve, reject) => {
    const timeout = setTimeout(() => reject(Error('audio read timed out')), 2000);
    worker.onmessage = event => {clearTimeout(timeout);resolve(event.data);};
    worker.postMessage(stream, stream ? [stream] : []);
  });
  const snapshot = () => ({
    trackTotal: track.stats.totalFrames,
    trackDelivered: track.stats.deliveredFrames,
    processorDiscarded: processor.discardedFrames ?? null,
  });
  try {
    await context.resume();
    source.start();
    const first = await read(processor.readable);
    const before = snapshot();
    const until = performance.now() + 2000;
    while (track.stats.deliveredFrames < before.trackDelivered + 1600) {
      if (performance.now() > until) throw Error('audio source stalled');
      await new Promise(resolve => requestAnimationFrame(resolve));
    }
    const next = await read(null);
    return {gapSamples:next.first-first.first-first.count, before, after:snapshot()};
  } finally {
    worker.terminate();
    track.stop();
    await context.close();
  }
}
"""


@pytest.mark.parametrize("channel", [None, "chrome"], ids=["lane-chromium", "google-chrome"])
@pytest.mark.parametrize("load_ms", [0, 12, 20])
def test_native_grid_observation(channel: str | None, load_ms: int) -> None:
    result = _measure(channel, _PROBE, load_ms)
    assert result["frames"] == 120, result
    assert result["contiguousPairs"], result
    assert result["omittedFramePairs"], result
    print("NATIVE_GRID " + json.dumps({"load_ms": load_ms, **result}, sort_keys=True), flush=True)


@pytest.mark.parametrize("channel", [None, "chrome"], ids=["lane-chromium", "google-chrome"])
def test_native_drop_counters_after_readable_transfer(channel: str | None) -> None:
    result = _measure(channel, _DROPS, None)
    gap = result["gapSamples"]
    assert isinstance(gap, int), result
    assert gap > 0, result
    print("NATIVE_DROP " + json.dumps({"channel": channel, **result}, sort_keys=True), flush=True)


def _measure(channel: str | None, javascript: str, argument: int | None) -> dict[str, object]:
    with sync_playwright() as play:
        browser = play.chromium.launch(channel=channel, args=["--autoplay-policy=no-user-gesture-required"])
        page = browser.new_page()
        page.route("http://localhost/", lambda route: route.fulfill(
            status=200, content_type="text/html", body="<!doctype html><title>Native audio grid</title>",
        ))
        page.goto("http://localhost/")
        return cast("dict[str, object]", page.evaluate(javascript, argument))
