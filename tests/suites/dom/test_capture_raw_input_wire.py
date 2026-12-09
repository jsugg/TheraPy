"""Wire PCM is checked against the worklet input before batching (R74 23)."""
from pathlib import Path
from typing import Any

import pytest

from tests.suites.dom import (
    test_a_re_press_while_a_turn_is_stopping_keeps_both_whole as pair,
)
from tests.suites.dom.harness import WORKLET_ONLY, AppHarness
from tests.suites.dom.ramp_microphone import wire_turns

pytestmark = pytest.mark.dom


@WORKLET_ONLY
def test_two_hold_wire_pcm_matches_raw_input_before_the_batcher(app: AppHarness):
    app.page.add_init_script(_OBSERVE)
    path = Path(__file__).parents[3] / "src/therapy/server/static/capture-v62/render-worklet.js"
    source = path.read_text()
    anchor = "this.positionEnd = first + length;"
    assert source.count(anchor) == 1
    source = source.replace(anchor, """if(this.batcher)this.port.postMessage({type:'fixture-raw-input',
      sourceEpoch:this.sourceEpoch,stamp:globalThis.currentFrame,length,
      channel:inputs[0]?.[0]?Array.from(inputs[0][0]):null});
    """ + anchor)
    app.page.context.route("**/capture-v62/render-worklet.js", lambda route: route.fulfill(
        content_type="application/javascript", body=source,
    ))
    pair._open_worklet_overlap(app)  # pyright: ignore[reportPrivateUsage]
    marks = pair._run_timeline(app, gap_ms=32)  # pyright: ignore[reportPrivateUsage]
    pair._two_turns(app, marks)  # pyright: ignore[reportPrivateUsage]
    data: dict[str, Any] = app.page.evaluate("() => ({...__rawInputWire,origin:performance.timeOrigin})")
    turns = wire_turns(app)
    assert len(turns) == 2, turns
    previous_end = 0
    for hold_id, wire in turns.items():
        def bound(kind: str, hold_id: str = hold_id) -> tuple[int, int, str]:
            key = next(row for row in data["keys"] if row["id"] == hold_id and row["type"] == kind)
            # Only the mark's identity is read from the command, never its mapped bounds.
            mark = key["frameMapping"]
            event_ms = (key["pressUs"] if kind == "arm" else key["atUs"]) / 1000 - data["origin"]
            blocks = [row for row in data["blocks"] if row["sourceEpoch"] == mark["sourceEpoch"]]
            prior = [row for row in blocks if row["arrivedMs"] < event_ms]
            assert prior, (hold_id, kind)
            reply = next(row for row in data["replies"] if row["markId"] == mark["markId"])
            return prior[-1]["endFrame"] - prior[-1]["length"], reply["frame"], mark["sourceEpoch"]

        lower, _, epoch = bound("arm")
        _, upper, _ = bound("release")
        pcm: dict[int, int] = {}
        spans: list[tuple[int, int]] = []
        previous: Any = None
        for block in data["raw"]:
            if block["sourceEpoch"] != epoch:
                continue
            first = block["stamp"] if previous is None else max(previous, block["stamp"])
            previous = first + block["length"]
            spans.append((first, previous))
            assert block["channel"] is not None, block
            pcm.update((first + i, int(max(-1, min(1, value)) * (32768 if value < 0 else 32767)))
                       for i, value in enumerate(block["channel"]))
        containing_end = next(end for first, end in spans if first <= upper < end)
        target = containing_end + 1600
        end = next(end for _, end in spans if end >= target)
        first = max(previous_end, lower)
        expected = [pcm[index] for index in range(first, end)]
        difference = next((i for i, (actual, raw) in enumerate(zip(wire, expected, strict=False)) if actual != raw), None)
        evidence = {"id": hold_id, "first": first, "end": end, "wireSamples": len(wire),
                    "rawSamples": len(expected), "firstDifference": difference}
        print("RAW_INPUT_WIRE", evidence, flush=True)
        assert wire == expected, ("wire PCM differs from raw input recorded before the batcher", evidence)
        previous_end = end


_OBSERVE = r"""(() => {
  const evidence=window.__rawInputWire={raw:[],blocks:[],replies:[],keys:[]};
  const Node=window.AudioWorkletNode;
  window.AudioWorkletNode=new Proxy(Node,{construct(target,args){
    const node=Reflect.construct(target,args);
    if(args[1]==='capture-render')node.port.addEventListener('message',({data})=>{
      if(data.type==='fixture-raw-input')evidence.raw.push(data);
      if(data.type==='render-frame')evidence.blocks.push({...data,arrivedMs:performance.now()});
      if(data.type==='frame-mark')evidence.replies.push(data);
    });
    return node;
  }});
  const Worker=window.Worker;
  window.Worker=new Proxy(Worker,{construct(target,args){
    const worker=Reflect.construct(target,args);
    if(String(args[0]).includes('/capture-v62/')){
      const post=worker.postMessage.bind(worker);
      worker.postMessage=(message,...rest)=>{
        if(['arm','release'].includes(message?.type))evidence.keys.push(structuredClone(message));
        return post(message,...rest);
      };
    }
    return worker;
  }});
})();"""
