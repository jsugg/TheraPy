"""Measure the browser channel shape used by the frame-clock microphone fixtures."""
import json

import pytest
from playwright.sync_api import Page

pytestmark = pytest.mark.dom


def test_live_tracks_deliver_present_zeros_after_sound_and_while_disabled(static_page: Page) -> None:
    result = static_page.evaluate("""async () => {
      const sleep=ms=>new Promise(resolve=>setTimeout(resolve,ms));
      const code=`class Probe extends AudioWorkletProcessor {
        constructor(){super();this.phase='settle';this.port.onmessage=({data})=>{this.phase=data;};}
        process(inputs){const channel=inputs[0]?.[0];
          this.port.postMessage({phase:this.phase,frame:currentFrame,
            kind:!channel?'absent':channel.every(v=>v===0)?'zeros':'sound'});return true;}
      } registerProcessor('channel-shape',Probe);`;
      const url=URL.createObjectURL(new Blob([code],{type:'text/javascript'}));
      const probe=async(stream,startSound=null)=>{
        const context=new AudioContext({sampleRate:16000});
        await context.audioWorklet.addModule(url);
        const node=new AudioWorkletNode(context,'channel-shape');
        const source=context.createMediaStreamSource(stream);source.connect(node);node.connect(context.destination);
        const rows=[];node.port.onmessage=({data})=>rows.push(data);
        await context.resume();
        const phase=async name=>{node.port.postMessage('settle');await sleep(100);node.port.postMessage(name);await sleep(200);};
        let soundEnded=null;if(startSound)soundEnded=startSound();
        await phase('live');
        if(soundEnded){await soundEnded;await phase('after-sound');}
        const track=stream.getAudioTracks()[0];
        track.enabled=false;await phase('disabled');track.enabled=true;await phase('restored');
        track.stop();await phase('ended');
        await context.close();
        const out={};
        for(const row of rows)if(row.phase!=='settle'){
          const p=out[row.phase]??={zeros:0,sound:0,absent:0,firstFrame:row.frame,lastFrame:row.frame};
          p[row.kind]++;p.lastFrame=row.frame;
        }
        return out;
      };
      const real=await navigator.mediaDevices.getUserMedia({audio:true});
      const native=await probe(real);
      const context=new AudioContext({sampleRate:16000}),destination=context.createMediaStreamDestination();
      const finite=context.createBufferSource();finite.buffer=context.createBuffer(1,8000,16000);
      finite.buffer.getChannelData(0).fill(0.25);finite.connect(destination);
      const ended=new Promise(resolve=>{finite.onended=resolve;});
      const generated=await probe(destination.stream,()=>{void context.resume();finite.start();return ended;});
      await context.close();URL.revokeObjectURL(url);
      return {native,generated};
    }""")
    print('LIVE_CHANNEL_SHAPE '+json.dumps(result), flush=True)
    for phases in result.values():
        assert all(sum(phase[k] for k in ('zeros', 'sound', 'absent')) > 0 for phase in phases.values())
        assert phases['disabled']['absent'] == 0
        assert phases['disabled']['sound'] == 0
    assert result['generated']['after-sound']['absent'] == 0
    assert result['generated']['after-sound']['sound'] == 0
