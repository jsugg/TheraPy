"""Recorder input before batching/conversion, original mark replies and object identities."""
import math
from pathlib import Path
from typing import Any

from tests.suites.dom.harness import AppHarness

_STATIC = Path(__file__).parents[3] / "src/therapy/server/static/capture-v62"

NATIVE_READER_COPY_TO_ANCHOR = (
    '          frame.copyTo(channel, {planeIndex: 0, format: "f32-planar"});\n'
    "          if (!relay) lastReadAt.set(source, performance.now());"
)


def instrument_native_capture_core(core: str) -> str:
    assert core.count(NATIVE_READER_COPY_TO_ANCHOR) == 1
    return core.replace(
        NATIVE_READER_COPY_TO_ANCHOR,
        NATIVE_READER_COPY_TO_ANCHOR
        + """
          const fixtureSources=metadata.sourceMarkers&&frame.numberOfChannels===3?new Float32Array(frame.numberOfFrames):null;
          if(fixtureSources)frame.copyTo(fixtureSources,{planeIndex:2,format:'f32-planar'});
          self.postMessage({type:'fixture-native-input',source,rate,timestampUs:frame.timestamp,
            channel:Array.from(channel),sources:fixtureSources&&Array.from(fixtureSources)});""",
    )


def native_storage_pcm(blocks: list[dict[str, Any]]) -> list[int]:
    """Tapped native input at ledger storage indices: stall fill, source marker 0, is never stored."""
    return [int(max(-1, min(1, value)) * (32768 if value < 0 else 32767))
            for block in blocks for i, value in enumerate(block["channel"])
            if block["sources"] is None or block["sources"][i] != 0]


def observe_capture_input(app: AppHarness) -> None:
    app.page.add_init_script(OBSERVE)
    worklet = (_STATIC / "render-worklet.js").read_text()
    anchor = "this.positionEnd = first + length;"
    assert worklet.count(anchor) == 1
    worklet = worklet.replace(anchor, """if(this.batcher)this.port.postMessage({type:'fixture-raw-input',
      source:this.sourceId,sourceEpoch:this.sourceEpoch,epoch:this.frameEpoch,stamp:globalThis.currentFrame,
      length,channel:inputs[0]?.[0]?Array.from(inputs[0][0]):null});
    """ + anchor)
    app.page.context.route("**/capture-v62/render-worklet.js", lambda route: route.fulfill(
        content_type="application/javascript", body=worklet,
    ))
    core = instrument_native_capture_core((_STATIC / "capture-core.js").read_text())
    app.page.context.route("**/capture-v62/capture-core.js", lambda route: route.fulfill(
        content_type="application/javascript", body=core,
    ))


def raw_render_span(observation: dict[str, Any], hold_id: str, *, rate: int = 16_000) -> dict[str, Any]:
    keys: list[dict[str, Any]] = observation["commands"]
    press = next(row for row in keys if row["id"] == hold_id and row["type"] == "arm")
    release = next(row for row in keys if row["id"] == hold_id and row["type"] == "release")
    mark: dict[str, Any] = press["frameMapping"]
    epoch: int = mark["sourceEpoch"]
    event_ms: float = press["pressUs"] / 1000 - observation["origin"]
    prior: list[dict[str, Any]] = [
        block for block in observation["blocks"]
        if block["sourceEpoch"] == epoch and block["arrivedMs"] < event_ms
    ]
    assert prior, (hold_id, "no raw opening bracket")
    first: int = prior[-1]["endFrame"] - prior[-1]["length"]
    replies: list[dict[str, Any]] = observation["replies"]
    reply = next(row for row in replies if row["markId"] == release["frameMapping"]["markId"])
    high: int = reply["frame"]
    blocks: list[tuple[int, int]] = []
    pcm: dict[int, int] = {}
    previous: int | None = None
    raw_blocks: list[dict[str, Any]] = observation["raw"]
    for block in raw_blocks:
        if block["sourceEpoch"] != epoch:
            continue
        stamp: int = block["stamp"]
        length: int = block["length"]
        start = stamp if previous is None else max(previous, stamp)
        previous = start + length
        blocks.append((start, previous))
        channel: list[float] | None = block["channel"]
        assert channel is not None, (hold_id, block)
        pcm.update((start + i, int(max(-1, min(1, value)) * (32768 if value < 0 else 32767)))
                   for i, value in enumerate(channel))
    containing_end = next(end for start, end in blocks if start <= high < end)
    end = next(end for _, end in blocks if end >= containing_end + math.ceil(rate / 10))
    return {"first": first, "end": end, "sourceEpoch": epoch,
            "pcm": [pcm[index] for index in range(first, end)]}


OBSERVE = r"""(() => {
  const ids=new WeakMap();let serial=0;
  const identity=value=>value?(ids.has(value)?ids.get(value):(ids.set(value,++serial),serial)):null;
  const clones=new WeakMap();
  const clone=MediaStreamTrack.prototype.clone;
  MediaStreamTrack.prototype.clone=function(...args){
    const copy=Reflect.apply(clone,this,args);clones.set(this,copy);return copy;
  };
  const state=window.__captureInputObservation={commands:[],effects:[],native:[],raw:[],blocks:[],replies:[],edges:[]};
  const snapshot=()=>{
    const graph=typeof captureGraph==='undefined'?null:captureGraph,source=graph?.source;
    const attached=state.commands.findLast(c=>c.worker===identity(graph?.worker)&&c.type==='attach'&&c.source===source?.id);
    return {worker:identity(graph?.worker),graph:identity(graph),context:identity(graph?.ledger?.renderContext),
      sourceObject:identity(source),source:source?.id??null,sourceEpoch:attached?.sourceEpoch??null,
      node:identity(graph?.ledger?.renderNode),track:identity(source?.track),clone:identity(clones.get(source?.track))};
  };
  window.__captureInputIdentity=snapshot;
  const dispatch=EventTarget.prototype.dispatchEvent;
  EventTarget.prototype.dispatchEvent=function(event){
    if(this!==document||!['therapy:voice-arm','therapy:voice-start','therapy:voice-end'].includes(event.type))
      return Reflect.apply(dispatch,this,[event]);
    const point={type:event.type,before:snapshot()};state.edges.push(point);
    const result=Reflect.apply(dispatch,this,[event]);
    point.after=snapshot();point.id=typeof nativeGesture==='undefined'?null:nativeGesture??externalNativeId;
    return result;
  };
  const Worker=window.Worker;
  window.Worker=new Proxy(Worker,{construct(target,args){
    const worker=Reflect.construct(target,args),workerId=identity(worker),transfers=new Map();
    if(!String(args[0]).includes('/capture-v62/'))return worker;
    const post=worker.postMessage.bind(worker);
    worker.postMessage=(message,...rest)=>{
      const {type,id,source,sourceEpoch,frameEpoch,frameMapping,pressUs,atUs,revision,lowerUs,upperUs}=message??{};
      if(['attach','arm','late-input','release','cancel','evidence'].includes(type))
        state.commands.push({worker:workerId,type,id,source,sourceEpoch,frameEpoch,frameMapping,pressUs,atUs,revision,lowerUs,upperUs});
      return post(message,...rest);
    };
    worker.addEventListener('message',({data})=>{
      if(data.type==='fixture-native-input')state.native.push({...data,worker:workerId});
      if(data.type==='effect')state.effects.push({...data.effect,worker:workerId,observedMs:performance.now()});
      if(data.type==='effect-start')transfers.set(data.id,{effect:data.effect,parts:[]});
      if(data.type==='pcm'){
        const transfer=transfers.get(data.id);if(!transfer)return;
        (transfer.parts[data.part]??=[]).push(...data.pcm);
      }
      if(data.type==='effect-end'){
        const transfer=transfers.get(data.id);if(!transfer)return;
        const effect={...transfer.effect};let part=0;
        if(effect.pcm)effect.pcm=transfer.parts[part++]??[];
        if(effect.raw)effect.raw={...effect.raw,pcm:transfer.parts[part++]??[]};
        if(effect.parts)effect.parts=effect.parts.map(p=>({...p,pcm:transfer.parts[part++]??[]}));
        state.effects.push({...effect,worker:workerId,observedMs:performance.now()});transfers.delete(data.id);
      }
    });
    return worker;
  }});
  const Node=window.AudioWorkletNode;
  window.AudioWorkletNode=new Proxy(Node,{construct(target,args){
    const node=Reflect.construct(target,args),nodeId=identity(node);
    if(args[1]==='capture-render')node.port.addEventListener('message',({data})=>{
      if(data.type==='fixture-raw-input')state.raw.push({...data,node:nodeId});
      if(data.type==='render-frame')state.blocks.push({...data,node:nodeId,arrivedMs:performance.now()});
      if(data.type==='frame-mark')state.replies.push({...data,node:nodeId});
    });
    return node;
  }});
})();"""
