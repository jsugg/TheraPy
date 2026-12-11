from __future__ import annotations

import json
from pathlib import Path

import pytest
from playwright.sync_api import Page

pytestmark = pytest.mark.dom


def test_running_context_brackets_map_monotonic_events_within_the_observation_budget(
    static_page: Page, tmp_path: Path,
) -> None:
    result = static_page.evaluate("""async () => {
      const {FrameClock}=await import('/capture-v62/frame-clock.js');
      const context=new AudioContext({sampleRate:16000});
      const epoch='live-mapper', clock=new FrameClock({epoch,rate:context.sampleRate});
      const source=`class Observe extends AudioWorkletProcessor {
        constructor(){super();this.pending=[];this.end=null;this.port.onmessage=({data})=>this.pending.push(data);}
        process(inputs,outputs) {const first=Math.max(currentFrame,this.end??currentFrame);this.end=first+128;
          this.port.postMessage({endFrame:this.end,length:128,sourceEpoch:'live-mapper-source'});
          for(const data of this.pending.splice(0))this.port.postMessage({...data,type:'mark-receipt',frame:first});return true;}
      } registerProcessor('frame-observer',Observe);`;
      const url=URL.createObjectURL(new Blob([source],{type:'text/javascript'}));
      await context.audioWorklet.addModule(url);URL.revokeObjectURL(url);
      const node=new AudioWorkletNode(context,'frame-observer');node.connect(context.destination);
      const rows=[], pending=new Map(), receipts=[];
      node.port.onmessage=({data})=>{
        if(data.type==='mark-receipt'){
          const request=pending.get(data.markId), mapped=clock.receipt({...data,arrivedMs:performance.now()});
          if(request && mapped){rows.push({...mapped,eventMs:request.eventMs});request.resolve();pending.delete(data.markId);}
        }else clock.observeBlock({epoch,...data,arrivedMs:performance.now()});
      };
      const timer=setInterval(()=>{},clock.periodMs);
      const handle=event=>{
        const postedMs=performance.now();
        const mark=clock.map(event.timeStamp,{sourceEpoch:'live-mapper-source',postedMs});
        receipts.push(new Promise(resolve=>pending.set(mark.markId,{resolve,eventMs:event.timeStamp})));
        node.port.postMessage({markId:mark.markId,epoch,sourceEpoch:'live-mapper-source'});
      };
      document.addEventListener('frame-clock-key',handle);
      try {
        await context.resume();
        await new Promise(resolve=>setTimeout(resolve,64));
        for(let i=0;i<40;i++) {
          document.dispatchEvent(new CustomEvent('frame-clock-key'));
          await new Promise(resolve=>setTimeout(resolve,8));
        }
        await Promise.all(receipts);
      } finally {
        clearInterval(timer);document.removeEventListener('frame-clock-key',handle);
        node.disconnect();await context.close();
      }
      const known=new FrameClock({epoch:'known-truth',rate:16000});
      known.observeBlock({epoch:'known-truth',sourceEpoch:'known-source',endFrame:1152,length:128,arrivedMs:1});
      known.map(2,{markId:'known-event',sourceEpoch:'known-source'});
      const knownRow=known.receipt({epoch:'known-truth',sourceEpoch:'known-source',markId:'known-event',frame:1280,arrivedMs:3});
      const truthRows=[{...knownRow,trueFrame:1152}];
      return {rate:context.sampleRate,periodMs:clock.periodMs,rows,truthRows};
    }""")
    (tmp_path / "frame-mapping.json").write_text(json.dumps(result))
    print("FRAME_MAPPING_LIVE", json.dumps(result), flush=True)
    assert len(result["rows"]) == 40, result
    assert all(row["mappingValid"] for row in result["rows"]), result
    assert all(row["mappingValid"] for row in result["truthRows"]), result
    assert all(row["frameLow"] <= row["trueFrame"] <= row["frameHigh"]
               for row in result["truthRows"]), result
    assert all(row["widthFrames"] <= 1600 for row in result["rows"] + result["truthRows"]), result
    print("FRAME_MAPPING_ABOVE_256", sum(row["widthFrames"] > 256 for row in result["rows"]), flush=True)
