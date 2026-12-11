"""The worklet producer end to end in a blank page: CaptureGraph, its AudioWorklet, the worker.

A page AudioContext plays an index ramp into a MediaStreamDestination; the graph captures a clone
of that track with `producer: "render"`. Only the publication's content and the clone's state are
observed: the ledger's rules themselves are pinned by the generated cases.
"""

from __future__ import annotations

import json
import math
import time
from typing import cast

import numpy as np
import pytest
from playwright.sync_api import Page

from tests.suites.dom.scheduled_render_ramp import (
    DEVICE_RAMP_PERIOD,
    DEVICE_RAMP_STEP,
    expected_wire_pcm,
)
from tests.utils.gate_void import declare_void
from tests.utils.ramp_clips import locate_with_whole_buffer_inserts
from tests.utils.type_contracts import CdpCommands

pytestmark = pytest.mark.dom

_RENDER = """async ({pushToTalk, pageHost, inRenderContext = false}) => {
  const {CaptureGraph} = await import('/capture-v62/capture-graph.js');
  const {PageCaptureWorker} = await import('/capture-v62/capture-page-host.js');
  const source = new AudioContext({sampleRate: 16000});
  const destination = source.createMediaStreamDestination();
  const buffer = source.createBuffer(1, 16000 * 4, 16000);
  const data = buffer.getChannelData(0);
  for (let i = 0; i < data.length; i++) data[i] = -((i % 32000) + 1) / 32768;
  const ramp = source.createBufferSource();
  ramp.buffer = buffer;
  ramp.connect(destination);
  const effects = [];
  const published = [];
  let wake = () => {};
  const wait = async (predicate, ms) => {
    const until = performance.now() + ms;
    while (!predicate()) {
      if (performance.now() > until) throw Error('timed out waiting');
      await new Promise(resolve => { wake = resolve; setTimeout(resolve, 50); });
    }
  };
  const graph = new CaptureGraph({route: () => ({owner: 'owner', session: 'S'}), admit: () => true,
    producer: 'render', tailMs: 100, pushToTalk: () => pushToTalk,
    createContext: () => new AudioContext({sampleRate: 16000}),
    ...(pageHost ? {worker: new PageCaptureWorker()} : {}),
    onEffect: effect => { effects.push(effect); wake(); },
    publish: effect => { published.push(effect); return true; }});
  const stream = destination.stream;
  // The graph's own clone of the track, as the page sees it.
  const clones = [];
  const nativeClone = MediaStreamTrack.prototype.clone;
  MediaStreamTrack.prototype.clone = function () { const c = nativeClone.call(this); clones.push(c); return c; };
  await wait(() => effects.some(e => e.type === 'ready'), 5000);
  // The ramp plays in the graph's own context, into the node it gets in place of the clone's
  // source; that input follows the clone's `enabled` and its end.
  let restoreEnabled = () => {};
  const fed = {};
  if (inRenderContext) {
    await wait(() => graph.renderContext, 5000);
    const context = graph.renderContext;
    context.createMediaStreamSource = (input) => {
      const track = input.getAudioTracks()[0];
      const node = context.createGain();
      const gate = () => node.gain.setValueAtTime(track.enabled && track.readyState === 'live' ? 1 : 0, context.currentTime);
      const enabled = Object.getOwnPropertyDescriptor(MediaStreamTrack.prototype, 'enabled');
      Object.defineProperty(MediaStreamTrack.prototype, 'enabled', {...enabled,
        set(value) { Reflect.apply(enabled.set, this, [value]); if (this === track) gate(); }});
      restoreEnabled = () => Object.defineProperty(MediaStreamTrack.prototype, 'enabled', enabled);
      track.addEventListener('ended', gate);
      gate();
      const inner = context.createBufferSource();
      inner.buffer = context.createBuffer(1, buffer.length, 16000);
      inner.buffer.copyToChannel(data, 0);
      inner.connect(node);
      ramp.start = () => { inner.start(); fed.startedAt = context.currentTime; fed.state = context.state; };
      fed.attachedAt = context.currentTime;
      return node;
    };
  }
  graph.attach(stream);
  await source.resume();
  // The graph attaches its render input once its worklet has loaded: the ramp starts after that.
  if (inRenderContext) await wait(() => fed.attachedAt !== undefined, 5000).catch(() => {});
  ramp.start();
  const nowUs = () => (performance.timeOrigin + performance.now()) * 1000;
  await new Promise(r => setTimeout(r, 600));
  graph.input({type: 'arm', id: 'A', mode: 'manual', pressUs: nowUs(), deliveredUs: nowUs()});
  graph.input({type: 'promote', id: 'A', mode: 'hold'});
  await new Promise(r => setTimeout(r, 1000));
  graph.input({type: 'release', id: 'A', atUs: nowUs()});
  await wait(() => effects.some(e => e.type === 'sealed' && e.id === 'A'), 6000);
  await wait(() => effects.some(e => e.type === 'capture-live' && !e.live), 3000).catch(() => {});
  const turn = published.find(e => e.id === 'A');
  const pcm = Array.from(turn?.pcm ?? []);
  const indexes = pcm.filter(x => x < 0).map(x => -x);
  const contiguous = indexes.every((x, i) => i === 0 || x === indexes[i - 1] + 1);
  // Where the ramp breaks and by how much: [last index before, first index after].
  const breaks = indexes.flatMap((x, i) => i && x !== indexes[i - 1] + 1 ? [[indexes[i - 1], x]] : []).slice(0, 8);
  const claim = effects.find(e => e.name === 'capture.tail_claim');
  const liveAfter = clones.at(-1)?.enabled ?? null;
  MediaStreamTrack.prototype.clone = nativeClone;
  restoreEnabled();
  graph.close();
  await source.close();
  const host = effects.find(e => e.name === 'capture.ledger_host')?.host ?? null;
  fed.endedAt = graph.renderContext?.currentTime ?? null;
  return {length: pcm.length, nonZero: indexes.length, contiguous, breaks, continuity: turn?.continuity ?? turn?.report?.continuity ?? null,
    claim: claim ? claim.engine : null, liveAfter, host, fed, effects: effects.map(e => e.type)};
}"""


@pytest.mark.parametrize(
    "push_to_talk", [True, False], ids=["push-to-talk", "hands-free-mode"]
)
def test_a_render_turn_carries_the_rendered_stream_and_quiets_the_track_after_it(
    static_page: Page,
    push_to_talk: bool,
) -> None:
    """Observation window: from the press, 600 ms into the ramp, to the seal and the live signal.

    Reds if the turn is empty or holds a break in the ramp, if no tail claim is reported, or if a
    push-to-talk clone stays enabled once the turn is sealed (a hands-free clone stays on).
    """
    # Contiguity is the property: the ramp plays in the render context, past the cross-context FIFO.
    result = cast(
        "dict[str, object]",
        static_page.evaluate(
            _RENDER,
            {"pushToTalk": push_to_talk, "pageHost": False, "inRenderContext": True},
        ),
    )
    print(f"RENDER_TURN {json.dumps(result)}", flush=True)
    fed = cast("dict[str, object]", result["fed"])
    assert "startedAt" in fed, (
        "precondition: the ramp never started in the render context",
        result,
    )
    assert cast("int", result["nonZero"]) > 16000 * 0.8, result
    assert result["contiguous"] is True, result
    assert result["claim"] == "chromium", result
    assert result["liveAfter"] is (not push_to_talk), result


@pytest.mark.parametrize("page_host", [False, True], ids=["worker-host", "page-host"])
def test_the_capture_core_runs_the_same_turn_in_a_worker_or_on_the_page(
    static_page: Page, page_host: bool
) -> None:
    """When no worker can run, the same capture core runs on the page (lead's ruling 2026-11-25).

    Reds if the page-hosted core does not seal the same contiguous turn, or if the content-free
    `capture.ledger_host` diagnostic does not name the host that ran it.
    """
    result = cast(
        "dict[str, object]",
        static_page.evaluate(_RENDER, {"pushToTalk": True, "pageHost": page_host}),
    )
    assert cast("int", result["nonZero"]) > 16000 * 0.8, result
    assert result["contiguous"] is True, result
    assert result["host"] == ("page" if page_host else "worker"), result


_PARK_LIVE = """async () => {
  // The producer's port, relayed so the test sees each batch and the end marker as emitted.
  const post = MessagePort.prototype.postMessage;
  const stream = [];
  let ended = false;
  let afterEnd = 0;
  let onBatch = () => {};
  MessagePort.prototype.postMessage = function (message, transfer) {
    if (!(message?.port instanceof MessagePort) || !transfer?.includes?.(message.port)) {
      return post.call(this, message, transfer);
    }
    const toWorker = message.port;
    const channel = new MessageChannel();
    channel.port2.onmessage = ({data}) => {
      if (data?.type === 'render-batch') {
        if (ended) afterEnd += 1;
        stream.push(...data.pcm.subarray(0, data.filled * 128));
        post.call(toWorker, data, [data.pcm.buffer, data.stamps.buffer]);
        onBatch();
      } else {
        if (data?.type === 'render-end') ended = true;
        post.call(toWorker, data);
      }
    };
    toWorker.onmessage = ({data}) => post.call(channel.port2, data,
      data?.pcm ? [data.pcm.buffer, data.stamps.buffer] : []);
    return post.call(this, {...message, port: channel.port1}, [channel.port1]);
  };
  const {CaptureGraph} = await import('/capture-v62/capture-graph.js');
  const source = new AudioContext({sampleRate: 16000});
  const destination = source.createMediaStreamDestination();
  const buffer = source.createBuffer(1, 16000 * 4, 16000);
  const data = buffer.getChannelData(0);
  for (let i = 0; i < data.length; i++) data[i] = -((i % 32000) + 1) / 32768;
  const ramp = source.createBufferSource();
  ramp.buffer = buffer;
  ramp.connect(destination);
  const effects = [];
  let wake = () => {};
  const wait = async (predicate, ms) => {
    const until = performance.now() + ms;
    while (!predicate()) {
      if (performance.now() > until) throw Error('timed out waiting');
      await new Promise(resolve => { wake = resolve; setTimeout(resolve, 50); });
    }
  };
  const graph = new CaptureGraph({route: () => ({owner: 'owner', session: 'S'}), admit: () => true,
    producer: 'render', tailMs: 100, pushToTalk: () => true,
    createContext: () => new AudioContext({sampleRate: 16000}),
    onEffect: effect => { effects.push(effect); wake(); }, publish: () => true});
  await wait(() => effects.some(e => e.type === 'ready') && graph.renderNode, 5000);
  graph.attach(destination.stream);
  await source.resume();
  ramp.start();
  const nowUs = () => (performance.timeOrigin + performance.now()) * 1000;
  graph.input({type: 'arm', id: 'A', mode: 'manual', pressUs: nowUs(), deliveredUs: nowUs()});
  graph.input({type: 'promote', id: 'A', mode: 'hold'});
  await wait(() => stream.length > 16000 * 0.7, 5000);
  // Park a few quanta past a batch boundary, so the worklet holds a partial batch.
  await new Promise(resolve => { onBatch = resolve; });
  // Three more quanta rendered on the worklet's own clock: they sit in its partial batch.
  const boundaryAt = graph.renderContext.currentTime;
  await wait(() => graph.renderContext.currentTime >= boundaryAt + 3 * 128 / 16000, 2000);
  const contextRunning = graph.renderContext.state === 'running';
  const atPark = stream.length;
  graph.park(nowUs());
  await wait(() => effects.some(e => e.type === 'draft' && e.id === 'A'), 6000);
  const draft = effects.find(e => e.type === 'draft' && e.id === 'A');
  // Whatever the worklet emits after the draft is recorded too: a lost partial batch shows up
  // in the stream past the draft's end.
  // Whatever the worklet emits after the draft is recorded too: 300 ms of the microphone's clock
  // (the parked graph closes its own context once the draft is out).
  const draftAt = source.currentTime;
  await wait(() => source.currentTime >= draftAt + 0.3, 3000);
  await source.close();
  return {contextRunning, ended, afterEnd, streamLength: stream.length, atPark,
    draft: Array.from(draft.pcm), tail: stream.slice(stream.length - draft.pcm.length)};
}"""


def test_a_live_render_hold_parked_keeps_every_quantum_it_rendered(
    static_page: Page,
) -> None:
    """A graph parked while its worklet still renders (a hang-up, a page lifecycle end): the
    worklet sends its partial batch, then the end marker, and the hold's draft ends with the last
    quantum the producer emitted, nothing after it."""
    result = cast("dict[str, object]", static_page.evaluate(_PARK_LIVE))
    evidence = {k: v for k, v in result.items() if k not in ("draft", "tail")}
    assert result["contextRunning"] is True, evidence
    draft = cast("list[int]", result["draft"])
    tail = cast("list[int]", result["tail"])
    assert draft, evidence
    # The quanta rendered between the last full batch and the park reach the stream only in
    # the partial batch the end of the source sends; the draft must hold them.
    assert cast("int", result["streamLength"]) > cast("int", result["atPark"]), (
        "the quanta rendered before the park never left the worklet",
        evidence,
    )
    lost = next(
        (
            i
            for i, (d, t) in enumerate(zip(draft[::-1], tail[::-1], strict=False))
            if d != t
        ),
        None,
    )
    assert draft == tail, {
        **evidence,
        "first_mismatch_from_end": lost,
        "draft_last": draft[-3:],
        "producer_last": tail[-3:],
    }
    assert result["ended"] is True, evidence
    assert result["afterEnd"] == 0, evidence


_MICROPHONE_ENDS = """async (order) => {
  const {CaptureGraph} = await import('/capture-v62/capture-graph.js');
  const pinned = ['release-pagehide-then-park', 'release-then-pagehide'].includes(order);
  let harnessProof = null;
  const pinnedWorklet = async () => {
    const [batcher, original] = await Promise.all(['render-batcher.js', 'render-worklet.js']
      .map(async name => (await fetch('/capture-v62/' + name)).text()));
    let worklet = original.replace('this.tails = [];', `this.tails = [];
      this.harnessQuanta = []; this.harnessRelease = null; this.harnessStop = false;`);
    worklet = worklet.replace('this.port.onmessage = ({data}) => {', `this.port.onmessage = ({data}) => {
      if (Number.isFinite(data.harnessEpoch)) this.harnessEpoch = data.harnessEpoch;`)
      .replace('this.endAtMs = Math.max(data.atMs, ...this.tails);',
        '{ this.harnessStop = true; this.endAtMs = null; }')
      .replace('if (Number.isFinite(data.tailAtMs)) this.tails.push(data.tailAtMs);',
        `if (Number.isFinite(data.tailAtMs)) {
          this.harnessRelease = data.tailAtMs - 100; this.tails.push(data.tailAtMs);
        }`)
      .replace('const now = Date.now();',
        'const now = this.harnessEpoch + (currentFrame + 128) * 1000 / sampleRate;')
      .replace('this.batcher.push(inputs[0]?.[0] ?? null, now);',
        `this.batcher.push(inputs[0]?.[0] ?? null, now);
        this.harnessQuanta.push(now);
        const release = this.harnessRelease === null ? -1
          : this.harnessQuanta.findIndex(stamp => stamp >= this.harnessRelease);
        const after = this.harnessQuanta.length - release - 1;
        if (this.harnessStop && release >= 0 && after >= 12) {
          this.port.postMessage({type: 'harness-stop', afterQuanta: after, samples: after * 128});
          this.endSource();
        }`);
    return URL.createObjectURL(new Blob([batcher.replace(/^export /gm, ''),
      worklet.replace(/^import .*$/m, '')], {type: 'text/javascript'}));
  };
  const source = new AudioContext({sampleRate: 16000});
  const destination = source.createMediaStreamDestination();
  const buffer = source.createBuffer(1, 16000 * 4, 16000);
  const data = buffer.getChannelData(0);
  for (let i = 0; i < data.length; i++) data[i] = -((i % 32000) + 1) / 32768;
  const directFeed = order === 'release-pagehide-then-park';
  const ramp = directFeed ? null : source.createBufferSource();
  if (ramp) {
    ramp.buffer = buffer;
    ramp.connect(destination);
  }
  const effects = [];
  const published = [];
  let wake = () => {};
  const wait = async (predicate, ms) => {
    const until = performance.now() + ms;
    while (!predicate()) {
      if (performance.now() > until) throw Error('timed out waiting');
      await new Promise(resolve => { wake = resolve; setTimeout(resolve, 50); });
    }
  };
  const clones = [];
  const nativeClone = MediaStreamTrack.prototype.clone;
  MediaStreamTrack.prototype.clone = function () { const c = nativeClone.call(this); clones.push(c); return c; };
  const nativeCreateMediaStreamSource = AudioContext.prototype.createMediaStreamSource;
  let directInput = null;
  if (directFeed) {
    AudioContext.prototype.createMediaStreamSource = function (...args) {
      if (this === graph?.renderContext) {
        directInput = this.createGain();
        return directInput;
      }
      return nativeCreateMediaStreamSource.apply(this, args);
    };
  }
  const graph = new CaptureGraph({route: () => ({owner: 'owner', session: 'S'}), admit: () => true,
    producer: 'render', tailMs: 100, pushToTalk: () => true,
    createContext: () => new AudioContext({sampleRate: 16000}),
    ...(pinned ? {workletSource: pinnedWorklet} : {}),
    onEffect: effect => { effects.push(effect); wake(); },
    publish: effect => { published.push(effect); return true; }});
  await wait(() => effects.some(e => e.type === 'ready') && graph.renderNode, 5000);
  const originalNow = Date.now;
  if (pinned) {
    const context = graph.renderContext;
    const epoch = Date.now() - context.currentTime * 1000;
    Date.now = () => epoch + context.currentTime * 1000;
    graph.renderNode.port.addEventListener('message', ({data}) => {
      if (data.type === 'harness-stop') { harnessProof = data; wake(); }
    });
    graph.renderNode.port.start();
    graph.renderNode.port.postMessage({harnessEpoch: epoch});
  }
  graph.attach(destination.stream);
  const pressFloor = (performance.timeOrigin + performance.now()) * 1000 + 16000;
  let clockContext = source;
  let startedAt = 0;
  if (directFeed) {
    await graph.renderContext.resume();
    const renderBuffer = graph.renderContext.createBuffer(1, 16000 * 4, 16000);
    renderBuffer.getChannelData(0).set(data);
    const directRamp = graph.renderContext.createBufferSource();
    directRamp.buffer = renderBuffer;
    directRamp.connect(directInput);
    clockContext = graph.renderContext;
    startedAt = clockContext.currentTime;
    directRamp.start();
  } else {
    await source.resume();
    startedAt = source.currentTime;
    ramp.start();
  }
  // Where the ramp is now, in samples: the microphone's own clock, the waits' observed state.
  const rampIndex = () => Math.round((clockContext.currentTime - startedAt) * 16000);
  const nowUs = () => (performance.timeOrigin + performance.now()) * 1000;
  if (pinned) await wait(() => Date.now() * 1000 > pressFloor, 5000);
  graph.input({type: 'arm', id: 'A', mode: 'manual', pressUs: nowUs(), deliveredUs: nowUs()});
  graph.input({type: 'promote', id: 'A', mode: 'hold'});
  await wait(() => rampIndex() >= 9600, 5000);
  const clone = clones.at(-1);
  const marks = {};
  const ended = () => { marks.endedAtRamp = rampIndex(); clone.stop(); clone.dispatchEvent(new Event('ended')); };
  const pagehide = () => {
    Object.defineProperty(document, 'visibilityState', {configurable: true, value: 'hidden'});
    window.dispatchEvent(new Event('pagehide'));
  };
  const release = () => { marks.releasedAtRamp = rampIndex(); graph.input({type: 'release', id: 'A', atUs: nowUs()}); };
  const later = () => wait(() => rampIndex() >= marks.endedAtRamp + 4800, 5000);
  if (order === 'stalled-main-thread') {
    // The device ends, the main thread is busy for 300 ms and the owner lets go inside that
    // stall: the ended event and the release then run back to back.
    marks.endedAtRamp = rampIndex();
    clone.stop();
    const until = performance.now() + 300;
    while (performance.now() < until);
    clone.dispatchEvent(new Event('ended'));
    release();
  } else if (order === 'suspended-context-then-ended') {
    await graph.renderContext.suspend();
    ended();
    await later();
    release();
  } else if (order === 'suspended-context-only') {
    await graph.renderContext.suspend();
    marks.endedAtRamp = rampIndex();
    await later();
    release();
  } else if (order === 'ended-then-release') {
    ended();
    release();
  } else if (order === 'ended-then-release-after-wait') {
    ended();
    await later();
    release();
  } else if (order === 'ended-then-pagehide-same-task') {
    ended();
    pagehide();
    await later();
    release();
  } else if (order === 'stalled-release-before-ended') {
    // The device ends and the main thread is busy for 300 ms; the release is handled before the
    // ended event, in the same task: the worklet must not render the dead track past the release.
    marks.endedAtRamp = rampIndex();
    clone.stop();
    const until = performance.now() + 300;
    while (performance.now() < until);
    release();
    clone.dispatchEvent(new Event('ended'));
  } else if (order === 'release-pagehide-then-device-dies') {
    // Released, the page hides (a timed end), and the device dies in the next task, inside T.
    release();
    pagehide();
    await new Promise(resolve => setTimeout(resolve, 0));
    ended();
  } else if (order === 'release-park-then-device-dies') {
    release();
    graph.park();
    ended();
  } else if (order === 'release-pagehide-suspended-device-dies-resume') {
    // The device ends while the platform has the context suspended; rendering resumes later.
    release();
    pagehide();
    await graph.renderContext.suspend();
    ended();
    await new Promise(resolve => setTimeout(resolve, 400));
    await graph.renderContext.resume();
  } else if (order === 'release-pagehide-then-park') {
    // A park after the hide's timed end still lets the tail render with the microphone live.
    marks.endedAtRamp = rampIndex();
    const stop = clone.stop.bind(clone);
    clone.stop = () => {
      marks.cloneStoppedAtRamp ??= rampIndex();
      return stop();
    };
    release();
    pagehide();
    graph.park();
    marks.cloneLiveAfterPark = clone.readyState === 'live';
    marks.cloneEnabledAfterPark = clone.enabled;
  } else if (order === 'ended-release-then-pagehide-same-task') {
    // The page saw the end, then the release, then it hid, all in one task: the suspend flush
    // reaches the worker before the worklet's end of stream.
    ended();
    release();
    pagehide();
  } else if (order === 'ended-processed-then-pagehide') {
    ended();
    await wait(() => effects.some(e => e.type === 'source-ended'), 5000);
    pagehide();
    await later();
    release();
  } else if (order === 'ended-worklet-late') {
    // The worklet is told of the end only after the release and after rendering past it: its
    // stamps cover the release with zeros, and only the page's order shows the microphone ended.
    const port = graph.renderNode.port;
    const post = port.postMessage.bind(port);
    let held = null;
    port.postMessage = (message, ...rest) => {
      if (message?.end) { held = () => post(message, ...rest); return; }
      return post(message, ...rest);
    };
    ended();
    release();
    await wait(() => rampIndex() >= marks.releasedAtRamp + 3200, 5000);
    port.postMessage = post;
    held?.();
  } else if (order === 'release-then-pagehide') {
    // The owner lets go, then the page hides inside the turn's tail.
    marks.endedAtRamp = rampIndex();
    release();
    pagehide();
  } else if (order === 'pagehide-then-ended') {
    pagehide();
    ended();
    await later();
    release();
  }
  const terminal = e => ['sealed', 'draft', 'not-recorded'].includes(e.type) && e.id === 'A';
  await wait(() => effects.some(terminal), 8000);
  if (pinned) {
    await wait(() => harnessProof !== null, 5000);
    marks.harnessAfterQuanta = harnessProof.afterQuanta;
    marks.harnessAfterSamples = harnessProof.samples;
    marks.publications = published.length;
  }
  const done = effects.find(terminal);
  const pcm = Array.from((done.pcm ?? published.find(e => e.id === 'A')?.pcm) ?? []);
  AudioContext.prototype.createMediaStreamSource = nativeCreateMediaStreamSource;
  MediaStreamTrack.prototype.clone = nativeClone;
  Date.now = originalNow;
  graph.close();
  await source.close();
  return {outcome: [done.type, done.disposition ?? null], reason: done.reason ?? null, ...marks, pcm};
}"""


@pytest.mark.parametrize(
    ("order", "outcome"),
    [
        ("ended-then-release", "draft"),
        ("ended-worklet-late", "draft"),
        ("ended-then-release-after-wait", "draft"),
        ("stalled-main-thread", "draft"),
        ("suspended-context-then-ended", "draft"),
        ("suspended-context-only", "draft"),
        ("ended-processed-then-pagehide", "draft"),
        ("ended-then-pagehide-same-task", "draft"),
        ("ended-release-then-pagehide-same-task", "draft"),
        ("stalled-release-before-ended", "draft"),
        ("release-pagehide-then-device-dies", "draft"),
        ("release-park-then-device-dies", "draft"),
        ("release-pagehide-then-park", "draft"),
        ("release-pagehide-suspended-device-dies-resume", "draft"),
        ("pagehide-then-ended", "draft"),
        ("release-then-pagehide", "draft"),
    ],
)
def test_a_microphone_that_ends_mid_hold_is_never_sent_as_complete(
    static_page: Page,
    order: str,
    outcome: str,
) -> None:
    """Coverage decides: a turn whose microphone ended, or whose page hid, before its release is a
    draft of what was delivered, and no zero rendered after the microphone ended is ever inside a
    turn sent as complete. A hidden source needs T rendered after its release quantum to prove
    the turn; the controlled shorter prefix is an incomplete draft."""
    result = cast("dict[str, object]", static_page.evaluate(_MICROPHONE_ENDS, order))
    pcm = cast("list[int]", result.pop("pcm"))
    first = next((at for at, sample in enumerate(pcm) if sample < 0), None)
    last = max((at for at, sample in enumerate(pcm) if sample < 0), default=None)
    ramp = [-sample for sample in pcm if sample < 0]
    evidence = {
        **result,
        "samples": len(pcm),
        "first_ramp": ramp[:1],
        "last_ramp": ramp[-1:],
        # Zeros after the last ramp sample were rendered after the microphone ended.
        "trailing_zeros": len(pcm) - 1 - last if last is not None else None,
        # The ramp index the turn's last sample stands for, counting from its first ramp sample.
        "reaches_ramp": ramp[0] + (len(pcm) - 1 - first) if first is not None else None,
    }
    print(f"MICROPHONE_ENDS {order} {evidence}", flush=True)
    assert ramp, evidence
    assert ramp == list(range(ramp[0], ramp[0] + len(ramp))), evidence
    if cast("list[str]", result["outcome"])[0] == "sealed":
        assert evidence["trailing_zeros"] == 0, (
            "zeros rendered after the microphone ended are in a turn sent as complete",
            evidence,
        )
        assert cast("int", evidence["reaches_ramp"]) >= cast(
            "int", result["releasedAtRamp"]
        ), ("a turn sent as complete does not reach its release", evidence)
    elif "suspended" not in order:
        # A draft keeps what was captured: the ramp up to the microphone's end, within the
        # ruled start-up window (800 samples) of render latency.
        assert ramp[-1] >= cast("int", result["endedAtRamp"]) - 800, (
            "the draft lost audio delivered before the microphone ended",
            evidence,
        )
    assert result["outcome"] == [
        outcome,
        "unsent-incomplete" if outcome == "draft" else None,
    ], evidence
    if order in {"release-pagehide-then-park", "release-then-pagehide"}:
        assert result["harnessAfterQuanta"] == 12, evidence
        assert result["harnessAfterSamples"] == 1536, evidence
        assert result["publications"] == 0, evidence
    if order == "release-pagehide-then-park":
        assert result["cloneLiveAfterPark"] is True, evidence
        assert result["cloneEnabledAfterPark"] is True, evidence
        assert "cloneStoppedAtRamp" in result, (
            "park never stopped the clone",
            evidence,
        )
        assert cast("int", result["cloneStoppedAtRamp"]) >= cast(
            "int", evidence["reaches_ramp"]
        ), evidence


_FROZEN_SETUP = """async () => {
  const {CaptureGraph} = await import('/capture-v62/capture-graph.js');
  const source = new AudioContext({sampleRate: 16000});
  const destination = source.createMediaStreamDestination();
  const buffer = source.createBuffer(1, 16000 * 6, 16000);
  const data = buffer.getChannelData(0);
  for (let i = 0; i < data.length; i++) data[i] = -((i % 32000) + 1) / 32768;
  const ramp = source.createBufferSource();
  ramp.buffer = buffer;
  ramp.connect(destination);
  const effects = [];
  const published = [];
  const graph = new CaptureGraph({route: () => ({owner: 'owner', session: 'S'}), admit: () => true,
    producer: 'render', tailMs: 100, pushToTalk: () => true,
    createContext: () => new AudioContext({sampleRate: 16000}),
    onEffect: effect => effects.push(effect), publish: effect => { published.push(effect); return true; }});
  const nowUs = () => (performance.timeOrigin + performance.now()) * 1000;
  const startedAt = {};
  const t = window.__frozen = {graph, effects, published, source,
    rampIndex: () => Math.round((source.currentTime - startedAt.at) * 16000),
    press: () => {
      graph.input({type: 'arm', id: 'A', mode: 'manual', pressUs: nowUs(), deliveredUs: nowUs()});
      graph.input({type: 'promote', id: 'A', mode: 'hold'});
    },
    release: () => { t.releasedAtRamp = t.rampIndex(); graph.input({type: 'release', id: 'A', atUs: nowUs()}); },
    hide: () => {
      t.hiddenAtRamp = t.rampIndex();
      Object.defineProperty(document, 'visibilityState', {configurable: true, value: 'hidden'});
      window.dispatchEvent(new Event('pagehide'));
    },
    done: () => effects.find(e => ['sealed', 'draft', 'not-recorded'].includes(e.type) && e.id === 'A'),
  };
  // The page's own clock: a frozen page runs none of these.
  t.ticks = [];
  setInterval(() => t.ticks.push(performance.now()), 20);
  await new Promise(resolve => {
    const ready = () => effects.some(e => e.type === 'ready') && graph.renderNode ? resolve() : setTimeout(ready, 20);
    ready();
  });
  graph.attach(destination.stream);
  await source.resume();
  startedAt.at = source.currentTime;
  ramp.start();
}"""


#: The stimulus, not a wait: how long the page stays frozen.
_FROZEN_FOR_S = 1.0


@pytest.mark.real_device
@pytest.mark.skip(reason="needs a real phone because Chromium automation does not freeze the page")
@pytest.mark.parametrize(
    ("order", "outcome"),
    [("release-then-hide-frozen", "sealed"), ("hide-frozen-then-release", "draft")],
)
def test_a_page_frozen_as_it_hides_never_sends_a_turn_missing_its_audio(
    static_page: Page,
    order: str,
    outcome: str,
) -> None:
    """A bfcache-style freeze right after the hide (CDP `Page.setWebLifecycleState`, frozen for
    a second, then active): whatever arrives after the page returns decides. A turn released
    before the hide is complete with its tail; a hold still open at the hide is a draft of what was
    delivered. Never complete with audio missing."""
    static_page.evaluate(_FROZEN_SETUP)
    static_page.evaluate("() => window.__frozen.press()")
    static_page.wait_for_function(
        "() => window.__frozen.rampIndex() >= 9600", timeout=5000
    )
    cdp = cast("CdpCommands", static_page.context.new_cdp_session(static_page))
    if order == "release-then-hide-frozen":
        static_page.evaluate(
            "() => { window.__frozen.release(); window.__frozen.hide(); }"
        )
    else:
        static_page.evaluate("() => window.__frozen.hide()")
    cdp.send("Page.setWebLifecycleState", {"state": "frozen"})
    time.sleep(_FROZEN_FOR_S)
    cdp.send("Page.setWebLifecycleState", {"state": "active"})
    longest_pause_ms = static_page.evaluate(
        "() => Math.max(...window.__frozen.ticks.slice(1).map((t, i) => t - window.__frozen.ticks[i]))"
    )
    if longest_pause_ms < _FROZEN_FOR_S * 1000 * 0.8:
        # Headless Chromium 149 and Chrome 158 freeze no page here; the property is on the
        # owner's real-device checklist (Android Chrome freezes background tabs).
        declare_void(
            "precondition",
            "the page never froze, so the freeze was not exercised",
            {"longest_timer_pause_ms": longest_pause_ms, "frozen_for_s": _FROZEN_FOR_S},
            pending={},
            explains={},
        )
    if order == "hide-frozen-then-release":
        static_page.evaluate("() => window.__frozen.release()")
    static_page.wait_for_function("() => Boolean(window.__frozen.done())", timeout=8000)
    result = cast(
        "dict[str, object]",
        static_page.evaluate("""() => {
      const t = window.__frozen;
      const done = t.done();
      const pcm = Array.from((done.pcm ?? t.published.find(e => e.id === 'A')?.pcm) ?? []);
      return {outcome: done.type, reason: done.reason ?? null, released: t.releasedAtRamp,
        hidden: t.hiddenAtRamp, pcm};
    }"""),
    )
    pcm = cast("list[int]", result.pop("pcm"))
    ramp = [-sample for sample in pcm if sample < 0]
    first = next(at for at, sample in enumerate(pcm) if sample < 0)
    last = max(at for at, sample in enumerate(pcm) if sample < 0)
    evidence = {
        **result,
        "first_ramp": ramp[:1],
        "last_ramp": ramp[-1:],
        "trailing_zeros": len(pcm) - 1 - last,
        "reaches_ramp": ramp[0] + len(pcm) - 1 - first,
    }
    print(f"FROZEN {order} {evidence}", flush=True)
    assert ramp == list(range(ramp[0], ramp[0] + len(ramp))), evidence
    if result["outcome"] == "sealed":
        assert evidence["trailing_zeros"] == 0, evidence
        assert cast("int", evidence["reaches_ramp"]) >= cast(
            "int", result["released"]
        ), evidence
    else:
        # The draft holds everything said up to the hide, read by the ruled matcher.
        spoken = [-index for index in range(ramp[0], cast("int", result["hidden"]) + 1)]
        located = locate_with_whole_buffer_inserts(pcm, spoken)
        assert located["mismatch"] is None, (evidence, located)
    assert result["outcome"] == outcome, evidence


_INPUT_BOUNDARY_WITNESS = """
function watchInputBoundary(port) {
  const frames = [];
  const releaseMarks = new Set();
  let releaseFrame;
  let lastBeforeEnd;
  const post = port.postMessage.bind(port);
  port.postMessage = (message, ...options) => {
    if (message.releaseFrames?.markId) releaseMarks.add(message.releaseFrames.markId);
    post(message, ...options);
  };
  port.addEventListener('message', ({data}) => {
    if (data.type === 'render-frame' && data.sourceEpoch !== null) frames.push(data);
    if (data.type === 'frame-mark' && releaseMarks.has(data.markId)) releaseFrame = data.frame;
    if (data.type === 'render-source-ended') lastBeforeEnd = frames.at(-1)?.endFrame;
  });
  return {
    releasedThrough(rate) {
      const release = frames.find(b => b.firstFrame <= releaseFrame && releaseFrame < b.endFrame);
      if (!release) return undefined;
      const required = release.endFrame + Math.ceil(rate / 10);
      return frames.find(b => b.endFrame >= required)?.endFrame;
    },
    get lastBeforeEnd() { return lastBeforeEnd; },
  };
}
"""


_RATE_AND_TAIL = """async ({trackRate, pageHost, captureRate, stallMs}) => {
  INPUT_BOUNDARY_WITNESS
  const {CaptureGraph} = await import('/capture-v62/capture-graph.js');
  const {PageCaptureWorker} = await import('/capture-v62/capture-page-host.js');
  const NativeContext = AudioContext;
  const source = new NativeContext({sampleRate: trackRate});
  if (captureRate === null) {
    window.AudioContext = class extends NativeContext {
      constructor(options) { super({sampleRate: trackRate, ...options}); }
    };
  }

  const dest = source.createMediaStreamDestination();
  const [track] = dest.stream.getAudioTracks();
  const trackSettings = track.getSettings();
  const signal = source.createBuffer(1, trackRate * 4, trackRate);
  const samples = signal.getChannelData(0);
  // The slope identifies sample order after resampling. The only silence is 60 ms.
  for (let i = 0; i < samples.length; i++) {
    const t = i / trackRate;
    samples[i] = t >= 0.8 && t < 0.86 ? 0 : -0.15 - 0.20 * t;
  }
  const ramp = source.createBufferSource();
  ramp.buffer = signal;
  ramp.connect(dest);
  const effects = [];
  let turn;
  const graph = new CaptureGraph({
    route: () => ({owner: 'owner', session: 'S'}), admit: () => true,
    producer: 'render', tailMs: 100,
    ...(captureRate !== null ? {
      createContext: () => new AudioContext(captureRate === 'default' ? {} : {sampleRate: captureRate}),
    } : {}),
    ...(pageHost ? {worker: new PageCaptureWorker()} : {}),
    onEffect: effect => effects.push(effect),
    publish: effect => { turn = effect; return true; },
  });
  const pause = ms => new Promise(resolve => setTimeout(resolve, ms));
  const wait = async predicate => {
    const deadline = performance.now() + 6000;
    while (!predicate() && performance.now() < deadline) await pause(10);
  };
  const nowUs = () => (performance.timeOrigin + performance.now()) * 1000;
  try {
    await graph.renderReady;
    const boundary = watchInputBoundary(graph.renderNode.port);
    await source.resume();
    graph.resumeRender();
    const context = graph.renderContext;
    const config = {actualRate: context.sampleRate, trackRate: source.sampleRate,
      trackSettingsRate: trackSettings.sampleRate ?? null, baseLatency: context.baseLatency ?? null};
    try {
      graph.attach(dest.stream);
    } catch (error) {
      return {...config, attachError: error.name};
    }
    ramp.start();
    await pause(370);
    graph.input({type: 'arm', id: 'A', mode: 'manual', pressUs: nowUs(), deliveredUs: nowUs()});
    graph.input({type: 'promote', id: 'A', mode: 'hold'});
    await pause(200);
    const unblock = performance.now() + stallMs;
    while (performance.now() < unblock) {}
    await pause(200);
    graph.input({type: 'release', id: 'A', atUs: nowUs()});
    await wait(() => turn || effects.some(e => e.type === 'draft' || e.type === 'fault'));
    await wait(() => boundary.releasedThrough(context.sampleRate) !== undefined);
    const releaseEnd = boundary.releasedThrough(context.sampleRate);
    const first = turn?.frameClock?.blocks.find(b=>b.delivered)?.firstFrame;
    const storedEnd = first + (turn?.end - turn?.first);
    const draft = effects.find(e => e.type === 'draft');
    const pcm = turn?.pcm ?? draft?.pcm ?? [];
    const zeroRuns = [];
    for (let i = 0; i < pcm.length; i++) {
      if (pcm[i] !== 0) continue;
      const start = i;
      while (pcm[i + 1] === 0) i++;
      if (i - start >= 47) zeroRuns.push([start, i + 1]);
    }
    const intentional = zeroRuns.find(([a, b]) => b - a > 700 && b - a < 1100);
    // Allow the filter transient on each edge of the deliberate silence.
    const splices = [];
    for (let i = 64; i < pcm.length - 64; i++) {
      if (intentional && i >= intentional[0] - 60 && i <= intentional[1] + 60) continue;
      if (Math.abs(pcm[i] - pcm[i - 1]) > 32 && splices.length < 12)
        splices.push([i, pcm[i] - pcm[i - 1]]);
    }
    const locator = effects.find(e => e.type === 'diagnostic' && e.name === 'capture.ledger_host');
    return {...config, host: locator?.host, faults: effects.filter(e => e.type === 'fault').map(e => e.reason),
      draft: draft?.reason ?? null, sent: Boolean(turn), tail: turn?.tail,
      outputRate: turn?.rate, nativeRate: turn?.nativeRate,
      releaseEnd, storedEnd, sourceFrames: turn ? turn.end - turn.first : null, length: pcm.length, zeroRuns, splices};
  } finally {
    graph.close();
    track.stop();
    await source.close();
    window.AudioContext = NativeContext;
  }
}""".replace("INPUT_BOUNDARY_WITNESS", _INPUT_BOUNDARY_WITNESS)



_DIRECT_RATE_AND_TAIL = _RATE_AND_TAIL.replace(
    "  const effects = [];\n  let turn;",
    "  const effects = [];\n  let turn, directSchedule, directPress, directGestureFrames = {};",
).replace(
    "    onEffect: effect => effects.push(effect),",
    """    onEffect: effect => effects.push(effect),
    onInput: event => { if(event.type === 'arm') directPress = {...event.frameMapping}; },""",
).replace(
    "    await graph.renderReady;",
    """    await graph.renderReady;
    const capture = graph.renderContext;
    graph.renderNode.port.addEventListener('message', ({data}) => {
      if(data.type === 'frame-mark' && data.markId === directPress?.markId)
        directGestureFrames.pressReceipt = data.frame;
    });
    capture.createMediaStreamSource = () => {
      const input = capture.createGain();
      const inner = capture.createBufferSource();
      const buffer = capture.createBuffer(1, capture.sampleRate * 4, capture.sampleRate);
      const values = buffer.getChannelData(0);
      for(let i=0; i<values.length; i++) {
        const t = i / capture.sampleRate;
        values[i] = t >= 0.8 && t < 0.86 ? 0
          : -((i % DEVICE_PERIOD) + 1) * DEVICE_STEP / 32768;
      }
      inner.buffer = buffer;
      inner.connect(input);
      ramp.start = () => {
        const first = Math.round(capture.currentTime * capture.sampleRate) + 512;
        directSchedule = {first, end:first + values.length};
        inner.start(first / capture.sampleRate);
      };
      return input;
    };""".replace('DEVICE_PERIOD', str(DEVICE_RAMP_PERIOD)).replace('DEVICE_STEP', str(DEVICE_RAMP_STEP)),
).replace(
    "    graph.input({type: 'arm'",
    "    directGestureFrames.press = Math.round(context.currentTime * context.sampleRate);\n    graph.input({type: 'arm'",
).replace(
    "    graph.input({type: 'release'",
    "    directGestureFrames.release = Math.round(context.currentTime * context.sampleRate);\n    graph.input({type: 'release'",
).replace(
    "    return {...config, host: locator?.host",
    "    return {...config, directSchedule, gestureFrames:directGestureFrames, pressFrame:directPress?.frameLow, sourceFirst:first, outputPcm:Array.from(pcm), host: locator?.host",
)


@pytest.mark.parametrize("track_rate", [44_100, 48_000])
@pytest.mark.parametrize("page_host", [False, True], ids=["worker-host", "page-host"])
def test_native_rate_render_preserves_frames_and_flushes_tail(
    static_page: Page, track_rate: int, page_host: bool
) -> None:
    result = static_page.evaluate(
        _DIRECT_RATE_AND_TAIL,
        {"trackRate": track_rate, "pageHost": page_host, "captureRate": None, "stallMs": 920},
    )
    print("RENDER_RATE " + json.dumps(result, sort_keys=True), flush=True)
    marks = result["gestureFrames"]
    assert "pressReceipt" in marks, result
    assert marks["release"] - marks["press"] >= round(1.320 * track_rate) - 2048, result
    assert result["pressFrame"] <= marks["press"] <= marks["pressReceipt"] < marks["release"], result
    assert result["releaseEnd"] >= marks["release"] + math.ceil(track_rate / 10), result
    assert result["sourceFrames"] >= marks["release"] - marks["press"] + math.ceil(track_rate / 10), result
    assert result["actualRate"] == track_rate, result
    assert result["host"] == ("page" if page_host else "worker"), result
    assert result["sent"], result
    assert result["tail"] == "rendered", result
    assert result["releaseEnd"] is not None, result
    assert result["storedEnd"] == result["releaseEnd"], result
    assert result["nativeRate"] == track_rate, result
    assert result["outputRate"] == 16_000, result
    assert result["length"] == round(result["sourceFrames"] * 16_000 / track_rate), result
    assert result["sourceFirst"] == result["pressFrame"], result
    schedule = result["directSchedule"]
    raw = [
        -((frame - schedule["first"]) % DEVICE_RAMP_PERIOD + 1) * DEVICE_RAMP_STEP
        if schedule["first"] <= frame < schedule["end"]
        and not 0.8 <= (frame - schedule["first"]) / track_rate < 0.86 else 0
        for frame in range(result["pressFrame"], result["releaseEnd"])
    ]
    expected = expected_wire_pcm(raw, track_rate)
    assert len(result["outputPcm"]) == len(expected), result
    error = np.abs(np.asarray(result["outputPcm"], dtype=np.int32) - expected)
    assert int(error.max()) <= 1, (int(error.max()), int(error.argmax()), result)
    (silence,) = result["zeroRuns"]
    assert 880 <= silence[1] - silence[0] <= 1000, result


_DEFAULT_RATE_BOUNDARIES = """async ({rate, action}) => {
  INPUT_BOUNDARY_WITNESS
  const {CaptureGraph} = await import('/capture-v62/capture-graph.js');
  const {normalizePcm} = await import('/capture-v62/capture-pcm.js');
  const PlatformContext = AudioContext;
  const source = new PlatformContext({sampleRate:rate});
  window.AudioContext = class extends PlatformContext {
    constructor(options) { super({sampleRate:rate,...options}); }
  };
  const mic = source.createMediaStreamDestination();
  let driver;
  if (action.startsWith('worker-')) {
    const ramp = source.createBuffer(1, rate * 4, rate);
    const samples = ramp.getChannelData(0);
    for (let i = 0; i < samples.length; i++) samples[i] = -0.22 - 0.4 * i / samples.length;
    driver = source.createBufferSource();
    driver.buffer = ramp;
    driver.loop = true;
  } else {
    driver = source.createConstantSource();
    driver.offset.value = -0.27;
  }
  driver.connect(mic);
  const [track] = mic.stream.getAudioTracks();
  const nativeClone = track.clone.bind(track);
  let clone;
  track.clone = () => (clone = nativeClone());
  const effects = [];
  const published = [];
  const frames = [];
  let stopped = false;
  let afterStop = 0;
  let worker, control, workerStalled = false, workerResumed = false;
  if (action === 'worker-start' || action === 'worker-stall') {
    const loader = new URL('/capture-v62/mic-capture-worker.js', location.href).href;
    const body = `
      const queued = [];
      self.onmessage = ({data}) => {
        if (data.type !== 'test-control') { queued.push(data); return; }
        const {port:control} = data;
        control.onmessage = ({data}) => {
          if (data === 'load') {
            void import(${JSON.stringify(loader)}).then(() => {
              for (const input of queued.splice(0)) self.onmessage({data:input});
            });
          } else if (data === 'stall') {
            control.postMessage('stalled');
            const until = performance.now()+920;
            while (performance.now()<until) {}
            control.postMessage('resumed');
          }
        };
      };
    `;
    const url = URL.createObjectURL(new Blob([body],{type:'text/javascript'}));
    worker = new Worker(url,{type:'module'});
    URL.revokeObjectURL(url);
    const channel = new MessageChannel();
    control = channel.port1;
    worker.postMessage({type:'test-control',port:channel.port2}, [channel.port2]);
    control.onmessage = ({data}) => {
      if (data === 'stalled') workerStalled = true;
      if (data === 'resumed') workerResumed = true;
    };
    if (action === 'worker-stall') control.postMessage('load');
  }
  const graph = new CaptureGraph({producer:'render',tailMs:100,
    route:()=>({owner:'owner',session:'session'}), admit:()=>true,
    pushToTalk:()=>action !== 'hands-free',
    ...(worker ? {worker} : {}),
    publish:effect=>{published.push(effect);return true;},
    onEffect:effect=>effects.push(effect),
    workletSource:async () => {
      const parts = await Promise.all(['render-batcher.js', 'render-worklet.js'].map(async name =>
        (await fetch('/capture-v62/' + name)).text()));
      const batcher = parts[0].replace(/^export /gm,'');
      const worklet = parts[1].replace(/^import .*$/m,'').replace(
        '    this.blocks.push({first, end: first + length});',
        `
          if (this.batcher) this.port.postMessage({type:'test-input',first,
            channel:Array.from(inputs[0]?.[0] ?? new Float32Array(length))});
          this.blocks.push({first, end: first + length});
        `);
      return URL.createObjectURL(new Blob([batcher,worklet],{type:'text/javascript'}));
    },
  });
  const pause = ms => new Promise(r => setTimeout(r,ms));
  const until = async predicate => {
    const expires = performance.now()+6000;
    while (!predicate() && performance.now()<expires) await pause(10);
  };
  const nowUs = () => (performance.timeOrigin+performance.now())*1000;
  const sounded = () => frames.filter(b=>b.channel.some(v=>v < -0.2));
  try {
    await graph.renderReady;
    const boundary = watchInputBoundary(graph.renderNode.port);
    graph.renderNode.port.addEventListener('message', ({data}) => {
      if (data.type === 'test-input') {
        if (stopped) afterStop++;
        frames.push(data);
      } else if (data.type === 'render-source-ended') stopped = true;
    });
    graph.attach(mic.stream);
    await source.resume();
    graph.resumeRender();
    driver.start();
    await until(() => frames.length > 30);
    if (action === 'worker-stall') await until(() => effects.some(e=>e.type==='ready'));
    graph.input({type:'arm',id:'hold',mode:'manual',pressUs:nowUs(),deliveredUs:nowUs()});
    graph.input({type:'promote',id:'hold',mode:'hold'});
    if (action === 'disable-shared-track') {
      await until(() => sounded().length >= 30);
      track.enabled = false;
    }
    await until(() => sounded().length >= 90 || action === 'disable-shared-track' && frames.length >= 200);
    const atBoundary = frames.at(-1)?.first;
    const soundedAtBoundary = sounded().length;
    const releasedBeforeReady = !effects.some(e=>e.type==='ready');
    let releasedDuringStall = false;
    const release = () => graph.input({type:'release',id:'hold',atUs:nowUs()});
    if (action === 'worker-start') {
      release();
      control.postMessage('load');
    } else if (action === 'worker-stall') {
      control.postMessage('stall');
      await until(() => workerStalled);
      releasedDuringStall = workerStalled && !workerResumed;
      release();
    } else if (action === 'park') graph.park(nowUs());
    else if (action === 'device-end') {
      clone.stop();
      clone.dispatchEvent(new Event('ended'));
      release();
    } else if (action.startsWith('hide')) {
      if (action === 'hide-released') release();
      window.dispatchEvent(new Event('pagehide'));
      const resumeAt = performance.now()+350;
      while (performance.now()<resumeAt) {}
      if (action === 'hide-held') release();
    } else release();
    await until(() => effects.some(e=>e.id==='hold' && ['sealed','draft','not-recorded'].includes(e.type)));
    if (action === 'ptt') await until(() => !clone.enabled);
    const finish = effects.find(e => e.id === 'hold' && ['sealed','draft','not-recorded'].includes(e.type));
    const result = published[0] ?? finish;
    const first = result?.frameClock?.blocks.find(b=>b.delivered)?.firstFrame;
    const end = first + (result?.end - result?.first);
    const ended = action === 'device-end' || action === 'park';
    if (ended) await until(() => boundary.lastBeforeEnd !== undefined);
    else if (published.length) await until(() => boundary.releasedThrough(rate) !== undefined);
    const expectedEnd = ended ? boundary.lastBeforeEnd : published.length ? boundary.releasedThrough(rate) : end;
    const original = frames.filter(b=>b.first>=first && b.first<expectedEnd).flatMap(b=>b.channel)
      .map(v=>Math.trunc(Math.max(-1,Math.min(v,1))*(v<0 ? 32768 : 32767)));
    const expected = normalizePcm(Int16Array.from(original), rate);
    const pcm = result?.pcm ?? [];
    const exact = end === expectedEnd && expected.length > 0 && pcm.length === expected.length
      && pcm.every((sample,i) => sample === expected[i]);
    return {contextRate:graph.renderContext.sampleRate,nativeRate:result?.nativeRate,
      rate:result?.rate,kind:finish?.type,reason:finish?.reason,
      published:published.length, exact, length:pcm.length, atBoundary,
      lastInput:frames.at(-1)?.first,end,expectedEnd, stopped, afterStop, cloneEnabled:clone?.enabled,
      releasedBeforeReady,releasedDuringStall,soundedAtBoundary,trackEnabled:track.enabled,
      faults:effects.filter(e=>e.type==='fault').map(e=>e.reason),
      effects:effects.slice(-12).map(e=>[e.type,e.reason])};
  } finally {
    graph.close();
    control?.close();
    track.stop();
    await source.close();
    window.AudioContext = PlatformContext;
  }
}""".replace("INPUT_BOUNDARY_WITNESS", _INPUT_BOUNDARY_WITNESS)


@pytest.mark.parametrize("rate", [44_100, 48_000])
@pytest.mark.parametrize(
    "action", ["ptt", "hands-free", "park", "device-end", "hide-released", "hide-held",
               "worker-start", "worker-stall", "disable-shared-track"]
)
def test_render_default_rate_preserves_ownership_and_stop_proof(
    static_page: Page, rate: int, action: str
) -> None:
    result = static_page.evaluate(_DEFAULT_RATE_BOUNDARIES, {"rate": rate, "action": action})
    assert result["contextRate"] == rate, result
    assert result["nativeRate"] == rate, result
    assert result["rate"] == 16_000, result
    assert result["exact"], result
    if action in {"ptt", "hands-free", "hide-released", "worker-start", "worker-stall", "disable-shared-track"}:
        assert result["published"] == 1, result
        assert result["kind"] == "sealed", result
        if action in {"ptt", "hands-free"}:
            assert result["cloneEnabled"] == (action == "hands-free"), result
    else:
        assert result["published"] == 0, result
        assert result["kind"] == "draft", result
    if action == "park":
        assert result["stopped"], result
        assert result["afterStop"] == 0, result
        assert result["lastInput"] > result["atBoundary"], result
        assert result["end"] == result["lastInput"] + 128, result
    if action == "worker-start":
        assert result["releasedBeforeReady"], result
    if action == "worker-stall":
        assert result["releasedDuringStall"], result
        assert result["faults"] == [], result
    if action == "disable-shared-track":
        assert not result["trackEnabled"], result
        assert result["soundedAtBoundary"] >= 90, result


@pytest.mark.parametrize("rate", [44_100, 48_000])
def test_render_pool_covers_page_host_backpressure_at_the_context_rate(
    static_page: Page, rate: int
) -> None:
    result = static_page.evaluate("""async rate => {
      const {RenderBatcher} = await import('/capture-v62/render-batcher.js');
      const pool = [];
      const batcher = new RenderBatcher({rate, post: batch => pool.push(batch)});
      const blocks = Math.ceil(rate * 0.92 / 128);
      const channel = new Float32Array(128).fill(-0.25);
      for (let i = 0; i < blocks; i++) batcher.push(channel, i*128);
      const droppedAtEnd = batcher.end();
      const total = pool.reduce((n,b) => n+b.samples, 0);
      const positions = pool.flatMap(b => [...b.frames.subarray(0,b.filled)]);
      return {total, expected:blocks*128, droppedAtEnd, allocated:batcher.stats().allocated,
        contiguous:positions.every((frame,i) => frame === i*128),
        allOriginal:pool.every(b => b.pcm.subarray(0,b.samples).every(sample => sample === -8192))};
    }""", rate)
    assert result["total"] == result["expected"], result
    assert result["droppedAtEnd"] == 0, result
    assert result["allocated"] <= 18, result
    assert result["contiguous"], result
    assert result["allOriginal"], result
