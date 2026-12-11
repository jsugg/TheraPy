"""One terminal snapshot, with no normal done or newly authorized clock."""

from __future__ import annotations

import json
from pathlib import Path
from typing import cast

import pytest
from playwright.sync_api import Page, Route

pytestmark = pytest.mark.dom
_STATIC = Path(__file__).parents[3] / "src/therapy/server/static"
_PROBE = """
import {PcmResampler as ObservedResampler} from '/capture-v61/mic-capture-pcm.js';
const oldFlush=ObservedResampler.prototype.flush;
ObservedResampler.prototype.flush=function(...args){
  self.postMessage({unexpectedRecoveryFlush:true});return Reflect.apply(oldFlush,this,args);
};
const oldCopy=AudioData.prototype.copyTo,oldClose=AudioData.prototype.close;
let copied=0,closed=0;
AudioData.prototype.copyTo=function(...args){
  const result=Reflect.apply(oldCopy,this,args);
  if(++copied===1)self.postMessage({firstInputPeak:Math.max(...args[0])});
  return result;
};
AudioData.prototype.close=function(...args){
  const result=Reflect.apply(oldClose,this,args);
  self.postMessage({framesClosed:++closed});return result;
};
const oldPost=self.postMessage;
self.postMessage=function(...args){
  const result=Reflect.apply(oldPost,self,args);
  if(args[0]?.recovery&&Array.isArray(args[0].runs))oldPost.call(self,{
    transferLengths:args[0].runs.map(row=>row.pcm.buffer.byteLength)});
  return result;
};
self.addEventListener('message',({data})=>{
  if(data.cmd==='recover'||data.cmd==='detach')queueMicrotask(()=>self.postMessage({
    commandFinished:data.cmd,request:data.recovery??null}));
});
"""


def _run(page: Page, scenario: str) -> list[dict[str, object]]:
    def route_worker(route: Route) -> None:
        route.fulfill(
            status=200,
            content_type="text/javascript",
            body=_PROBE + (_STATIC / "capture-v61/mic-capture-worker.js").read_text(),
        )

    page.route("**/capture-v61/mic-capture-worker.js", route_worker)
    try:
        page.evaluate(
            """scenario=>{
          const messages=[];
          const worker=new Worker('/capture-v61/mic-capture-worker.js',{type:'module'});
          const h={messages,worker,cancelled:false};window.__recoveryWorker=h;
          worker.onmessage=({data})=>messages.push(data);
          worker.onerror=event=>messages.push({workerError:String(event.message)});
          const gap=scenario==='gap',count=gap?9:120,rate=gap?48000:16000,n=rate/100;
          h.count=count;
          const readable=new ReadableStream({start(controller){
            for(let k=0;k<count;k++){
              const data=gap?new Float32Array(n).fill(k===0?20000/32768:0)
                :Float32Array.from({length:n},(_,j)=>-(k*n+j+1)/32768);
              controller.enqueue(new AudioData({format:'f32-planar',sampleRate:rate,
                numberOfFrames:n,numberOfChannels:1,timestamp:gap?(k===0?0:1000000+k*10000):k*10000,data}));
            }
          },cancel(){h.cancelled=true;}});
          if(scenario==='prefix')worker.postMessage({cmd:'evidence',lowerUs:0,upperUs:1000});
          worker.postMessage({cmd:'attach',source:1,readable},[readable]);
          worker.postMessage({cmd:'start',run:1,at:gap?1000:0});
          if(scenario==='plain'||scenario==='invalid'){
            worker.postMessage({cmd:'stop',run:1,at:400});
            worker.postMessage({cmd:'start',run:2,at:500,after:1});
            worker.postMessage({cmd:'start',run:3,at:0});
          }
        }""",
            scenario,
        )
        page.wait_for_function(
            """()=>__recoveryWorker.messages.some(m=>m.framesClosed===__recoveryWorker.count)
          || __recoveryWorker.messages.some(m=>m.workerError)""",
            timeout=8000,
        )
        page.evaluate(
            """scenario=>{
          const h=__recoveryWorker;
          h.worker.postMessage({cmd:'recover',recovery:7,lowerUs:scenario==='invalid'?NaN:scenario==='plain'?-80000:0,
            upperUs:scenario==='plain'?80000:160000,atMs:scenario==='gap'?1250:1200,
            runs:scenario==='plain'||scenario==='invalid'?[2,1,999]:[1]});
          h.worker.postMessage({cmd:'stop',run:1,at:2000});
          h.worker.postMessage({cmd:'recover',recovery:7,lowerUs:0,upperUs:160000,atMs:1200,runs:[1]});
          h.worker.postMessage({cmd:'detach'});
        }""",
            scenario,
        )
        page.wait_for_function(
            """()=>__recoveryWorker.messages.some(m=>m.commandFinished==='detach')
          || __recoveryWorker.messages.some(m=>m.workerError)""",
            timeout=8000,
        )
        page.wait_for_function("()=>__recoveryWorker.cancelled", timeout=8000)
        messages = cast(
            "list[dict[str,object]]",
            page.evaluate("""()=>__recoveryWorker.messages.map(m=>({
          ...m,...(m.pcm?{pcm:Array.from(m.pcm)}:{}),...(m.runs?{runs:m.runs.map(row=>({
            ...row,typed:row.pcm instanceof Int16Array,pcm:Array.from(row.pcm)}))}:{})}))"""),
        )
        print(
            "TERMINAL_WORKER_RECOVERY "
            + json.dumps({"scenario": scenario, "messages": messages}, sort_keys=True),
            flush=True,
        )
        assert any(
            m.get("framesClosed") == (9 if scenario == "gap" else 120) for m in messages
        ), messages
        assert not any(m.get("workerError") for m in messages), messages
        return messages
    finally:
        page.evaluate("()=>window.__recoveryWorker?.worker.terminate()")


def _response(messages: list[dict[str, object]]) -> dict[str, object]:
    responses = [m for m in messages if m.get("recovery") == 7]
    assert len(responses) == 1, messages
    return responses[0]


def test_worker_recovers_requested_runs_once_in_start_order_and_releases_sources(
    static_page: Page,
) -> None:
    messages = _run(static_page, "plain")
    response = _response(messages)
    rows = cast("list[dict[str,object]]", response["runs"])
    assert [row["run"] for row in rows] == [1, 2], response
    assert rows[0]["pcm"] == list(range(-1281, -5121, -1)), response
    assert rows[1]["pcm"] == list(range(-9281, -17921, -1)), response
    assert all(row["source"] == 1 and row["typed"] is True for row in rows), response
    assert any(m.get("transferLengths") == [0, 0] for m in messages), messages
    assert any(m.get("release") and m.get("source") == 1 for m in messages), messages
    assert not any(m.get("pcm") is not None or m.get("done") for m in messages), (
        messages
    )
    assert not any(m.get("unexpectedRecoveryFlush") for m in messages), messages


def test_worker_recovers_only_the_filled_batch_after_normal_prefix_emission(
    static_page: Page,
) -> None:
    messages = _run(static_page, "prefix")
    rows = cast("list[dict[str,object]]", _response(messages)["runs"])
    prefix = [
        sample for m in messages for sample in cast("list[int]", m.get("pcm", []))
    ]
    assert prefix, messages
    assert len(rows) == 1, rows
    recovered = cast("list[int]", rows[0]["pcm"])
    assert recovered, rows
    assert prefix + recovered == list(range(-1, -19201, -1)), rows
    after = messages[messages.index(_response(messages)) + 1 :]
    assert not any(m.get("pcm") is not None or m.get("done") for m in after), after
    assert not any(m.get("unexpectedRecoveryFlush") for m in messages), messages


def test_worker_excludes_pre_press_filter_influence_across_a_timestamp_gap(
    static_page: Page,
) -> None:
    messages = _run(static_page, "gap")
    rows = cast("list[dict[str,object]]", _response(messages)["runs"])
    assert any(cast("float", m.get("firstInputPeak", 0)) > 0.5 for m in messages), (
        messages
    )
    assert len(rows) == 1, rows
    recovered = cast("list[int]", rows[0]["pcm"])
    assert recovered, rows
    assert all(sample == 0 for sample in recovered), rows
    assert not any(m.get("unexpectedRecoveryFlush") for m in messages), messages


def test_worker_rejects_invalid_recovery_without_publishing_audio(
    static_page: Page,
) -> None:
    messages = _run(static_page, "invalid")
    response = _response(messages)
    assert response.get("error"), response
    assert not response.get("runs"), response
    assert not any(m.get("pcm") is not None or m.get("done") for m in messages), (
        messages
    )
