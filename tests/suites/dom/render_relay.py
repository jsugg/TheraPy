"""The render producer's port, relayed through the page.

The graph hands its worklet one `{port}` whose batches go to the capture worker and whose
give-backs come back. The relay puts the page between them, so a test can read the producer's
stream exactly as the worklet emitted it, stall delivery, or starve the worklet's pool.
"""

from __future__ import annotations

import math
from bisect import bisect_left
from pathlib import Path
from typing import Final, cast

from tests.suites.dom.harness import AppHarness

RESOLVED_MAPPING_JS: Final = Path(__file__).with_name("resolved_frame_mapping.js").read_text().replace("export ", "")

RENDER_RELAY: Final = """(() => {
  const post = MessagePort.prototype.postMessage;
  const relay = window.__renderRelay = {
    forward: true, giveBack: true, withheld: [], streams: [], inputs: [],
  };
  // The gestures the page posts to a v62 capture worker, on the render clock.
  const NativeWorker = window.Worker;
  window.Worker = new Proxy(NativeWorker, {
    construct(target, args) {
      const worker = Reflect.construct(target, args, target);
      if (!String(args[0]).includes("/capture-v62/")) return worker;
      const postWorker = worker.postMessage.bind(worker);
      worker.postMessage = (message, ...rest) => {
        if (["arm", "late-input", "promote", "release", "draft", "cancel", "frame-mapping"].includes(message?.type)) {
          const {type, id, pressUs, atUs, mode, markId, source, frameMapping, pressSample, releaseSample} = message;
          relay.inputs.push({type, id, pressUs, atUs, mode, markId, source, frameMapping, pressSample, releaseSample});
        }
        return postWorker(message, ...rest);
      };
      return worker;
    },
  });
  const buffers = (data) => data?.pcm
    ? [...new Set([data.pcm, data.frames, data.rawFrames, data.lengths, data.present, data.stamps]
      .filter(Boolean).map(value => value.buffer))] : [];
  relay.release = () => {
    relay.giveBack = true;
    for (const [port, data] of relay.withheld.splice(0)) post.call(port, data, buffers(data));
  };
  MessagePort.prototype.postMessage = function (message, transfer) {
    if (!(message?.port instanceof MessagePort) || !transfer?.includes?.(message.port)) {
      return post.call(this, message, transfer);
    }
    const toWorker = message.port;
    const channel = new MessageChannel();
    const stream = {pcm: [], stampsMs: [], frames: [], rawFrames: [], lengths: [], present: [], poolDrops: [],
      source: message.source, frameEpoch: message.frameEpoch, sourceEpoch: message.sourceEpoch};
    relay.streams.push(stream);
    channel.port2.onmessage = ({data}) => {
      if (data?.type === "render-batch") {
        stream.pcm.push(data.pcm.slice(0, data.samples ?? data.filled * 128));
        if (data.stamps) stream.stampsMs.push(...data.stamps.subarray(0, data.filled));
        if (data.frames) {
          stream.frames.push(...data.frames.subarray(0, data.filled));
          stream.rawFrames.push(...(data.rawFrames?.subarray(0, data.filled) ?? Array(data.filled).fill(null)));
          stream.lengths.push(...data.lengths.subarray(0, data.filled));
          stream.present.push(...data.present.subarray(0, data.filled));
        }
      }
      if (data?.type === "render-gap" && data.reason === "pool-drop") {
        stream.poolDrops.push([data.firstFrame, data.length]);
      }
      if (data?.type === "render-end") stream.end = {...data};
      if (relay.forward) post.call(toWorker, data, buffers(data));
    };
    toWorker.onmessage = ({data}) => {
      if (relay.giveBack) post.call(channel.port2, data, buffers(data));
      else relay.withheld.push([channel.port2, data]);
    };
    return post.call(this, {...message, port: channel.port1}, [channel.port1]);
  };
})();"""


RENDER_TAIL_US: Final = 100_000


def render_streams(app: AppHarness) -> list[list[int]]:
    """Each render source's samples as the worklet emitted them, one list per port."""
    return [cast("list[int]", stream["pcm"]) for stream in render_sources(app)]


def render_sources(app: AppHarness, *, include_pcm: bool = True) -> list[dict[str, object]]:
    """Each source's physical blocks, clock identity and optional PCM, one per port."""
    return cast(
        "list[dict[str, object]]",
        app.page.evaluate(
            """includePcm => window.__renderRelay.streams.map(s => ({
              pcm: includePcm ? s.pcm.flatMap(pcm => Array.from(pcm)) : [], stampsMs: s.stampsMs,
              frames: s.frames, rawFrames: s.rawFrames, lengths: s.lengths, present: s.present,
              source: s.source, frameEpoch: s.frameEpoch, sourceEpoch: s.sourceEpoch, end: s.end,
              poolDrops: s.poolDrops}))""",
            include_pcm,
        ),
    )


def render_inputs(app: AppHarness) -> list[dict[str, object]]:
    """The gesture inputs the page posted to v62 capture workers, in order."""
    return cast("list[dict[str, object]]", app.page.evaluate("() => window.__renderRelay.inputs"))


def resolved_mapping(
    app: AppHarness, initial: object, updates: list[dict[str, object]],
) -> object:
    return app.page.evaluate("({initial, updates}) => {" + RESOLVED_MAPPING_JS
        + "return resolved_mapping(initial, updates);}", {"initial": initial, "updates": updates})


def frame_turn_input(
    app: AppHarness, turn_id: str | None, *, allow_pool_drops: bool = False,
) -> dict[str, object] | None:
    inputs = [event for event in render_inputs(app) if event.get("id") == turn_id]
    press = next((event.get("frameMapping") for event in inputs if event["type"] in ("arm", "late-input")), None)
    release = next((event.get("frameMapping") for event in inputs if event["type"] == "release"), None)
    press = resolved_mapping(app, press, inputs)
    release = resolved_mapping(app, release, inputs)
    if not isinstance(press, dict) or not isinstance(release, dict):
        return None
    press = cast("dict[str, object]", press)
    release = cast("dict[str, object]", release)
    if not press.get("mappingValid") or not release.get("mappingValid") or press["epoch"] != release["epoch"]:
        return None
    low = cast("int", press["frameLow"])
    high = cast("int", release["frameHigh"])
    rate = cast("int", release["rate"])
    for source in render_sources(app):
        if source.get("frameEpoch") != release["epoch"]:
            continue
        frames = cast("list[int]", source["frames"])
        lengths = cast("list[int]", source["lengths"])
        present = cast("list[int]", source["present"])
        positions = [first + i for first, length in zip(frames, lengths, strict=True) for i in range(length)]
        pool_drops = cast("list[tuple[int, int]]", source["poolDrops"]) if allow_pool_drops else []
        quanta = [*zip(frames, lengths, strict=True), *pool_drops]
        release_end = next((first + length for first, length in quanta if first <= high < first + length), None)
        if release_end is None:
            continue
        minimum = release_end + math.ceil(rate * RENDER_TAIL_US / 1_000_000)
        context_end = min((first + length for first, length in quanta if first + length >= minimum), default=None)
        if context_end is None:
            continue
        first, end = bisect_left(positions, low), bisect_left(positions, context_end)
        missing = {frame for start, length in pool_drops for frame in range(start, start + length)
                   if low <= frame < context_end}
        delivered = [frame for frame in range(low, context_end) if frame not in missing]
        valid = [bool(value) for value, length in zip(present, lengths, strict=True) for _ in range(length)]
        if first == end or not all(valid[first:end]) or positions[first:end] != delivered:
            continue
        pcm = cast("list[int]", source["pcm"])
        return {"source": source["source"], "epoch": release["epoch"], "positions": positions,
                "input": pcm, "first": first, "end": end, "frameEnd": context_end,
                "pcm": pcm[first:end], "frameFirst": low, "width": high - cast("int", release["frameLow"]),
                "poolDroppedFrames": sorted(missing)}
    return None


def render_end_evidence(app: AppHarness, turn_id: str | None, pcm: list[int]) -> dict[str, object]:
    case = frame_turn_input(app, turn_id)
    if case is None:
        return {"proved": False, "actual": None, "expected": None, "id": turn_id}
    signal = cast("list[int]", case["input"])
    positions = cast("list[int]", case["positions"])
    sounded = next((i for i, sample in enumerate(pcm) if sample < 0), None)
    anchor = signal.index(pcm[sounded]) if sounded is not None and pcm[sounded] in signal else -1
    first = anchor - sounded if sounded is not None else -1
    end = first + len(pcm)
    located = first >= 0 and end <= len(signal) and pcm == signal[first:end]
    return {"proved": located, "actual": positions[end - 1] + 1 if located else None,
            "actualFirst": positions[first] if located else None, "pressFirst": case["frameFirst"],
            "expected": case["frameEnd"], "source": case["source"], "epoch": case["epoch"],
            "width": case["width"], "id": turn_id}


def ruled_render_turn(app: AppHarness, turn_id: str) -> list[int] | None:
    case = frame_turn_input(app, turn_id)
    return cast("list[int]", case["pcm"]) if case is not None else None


def is_slice_of(turn: list[int], stream: list[int]) -> bool:
    """Whether `turn` occurs in `stream` as one contiguous run of samples."""
    if not turn:
        return False
    first = turn[0]
    return any(
        stream[at : at + len(turn)] == turn
        for at, sample in enumerate(stream)
        if sample == first
    )
