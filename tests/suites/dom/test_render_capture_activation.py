"""Exercise worklet startup across track and push-to-talk changes."""

import pytest
from playwright.sync_api import Page

pytestmark = pytest.mark.dom


def test_replacing_a_track_while_the_worklet_loads_stops_its_clone(
    static_page: Page,
) -> None:
    result = static_page.evaluate("""async () => {
      const {CaptureGraph} = await import('/capture-v62/capture-graph.js');
      const context = new AudioContext();
      const tracks = [0, 1].map(() => context.createMediaStreamDestination().stream.getAudioTracks()[0]);
      const clones = [];
      for (const track of tracks) {
        const makeClone = track.clone.bind(track);
        track.clone = () => {
          const clone = makeClone();
          clones.push(clone);
          return clone;
        };
      }
      let startWorklet;
      const gate = new Promise(resolve => { startWorklet = resolve; });
      const graph = new CaptureGraph({producer:'render', tailMs:100, route:()=>null,
        onEffect:()=>{}, workletSource:async () => {
          await gate;
          const path = '/capture-v62/';
          const [batcher, processor] = await Promise.all(['render-batcher.js','render-worklet.js']
            .map(file => fetch(path + file).then(response => response.text())));
          return URL.createObjectURL(new Blob([
            batcher.replace(/^export /gm,''), processor.replace(/^import .*$/m,''),
          ], {type:'text/javascript'}));
        }});
      try {
        graph.attach(new MediaStream([tracks[0]]));
        graph.attach(new MediaStream([tracks[1]]));
        startWorklet();
        await graph.renderReady;
        const afterAttach = clones.map(clone => clone.readyState);
        graph.close();
        return {afterAttach, later:clones.map(clone => clone.readyState),
          inputTracks:tracks.map(track => track.readyState)};
      } finally {
        graph.close();
        for (const track of tracks) track.stop();
        await context.close();
      }
    }""")
    assert result == {
        "afterAttach": ["ended", "live"],
        "later": ["ended", "ended"],
        "inputTracks": ["live", "live"],
    }


def test_cancelled_press_clears_its_startup_timer_and_retry_gets_a_full_budget(
    static_page: Page,
) -> None:
    result = static_page.evaluate("""async () => {
      const {CaptureGraph} = await import('/capture-v62/capture-graph.js');
      const context = new AudioContext();
      if (context.state === 'running') await context.suspend();
      const mic = context.createMediaStreamDestination();
      const [track] = mic.stream.getAudioTracks();
      const effects = [], scheduled = new Map();
      let timerId = 0;
      const graph = new CaptureGraph({producer:'render', tailMs:100, pushToTalk:()=>true,
        createContext:()=>context, route:()=>({owner:'owner',session:'session'}), admit:()=>true,
        onEffect:effect=>effects.push(effect),
        timers:{
          start(callback, delay) { scheduled.set(++timerId,{callback,delay}); return timerId; },
          clear(id) { scheduled.delete(id); },
        }});
      const nowUs = () => (performance.timeOrigin + performance.now()) * 1000;
      const press = id => {
        const pressUs = nowUs();
        graph.input({type:'arm',id,mode:'manual',pressUs,deliveredUs:pressUs});
        graph.input({type:'promote',id,mode:'hold'});
      };
      const startup = () => [...scheduled].filter(([,timer]) => timer.delay === 5000).map(([id])=>id);
      try {
        // Keep the actual context suspended, so it supplies neither present PCM nor an activation.
        await graph.renderReady;
        graph.attach(mic.stream);
        for (let i=0; i<200 && !effects.some(e=>e.type==='ready'); i++) {
          await new Promise(resolve=>setTimeout(resolve,5));
        }
        press('cancelled');
        const first = startup();
        graph.input({type:'cancel',id:'cancelled',atUs:nowUs()});
        const idle = startup();
        press('retry');
        const retry = startup();
        return {first,idle,retry,ready:effects.some(e=>e.type==='ready')};
      } finally {
        graph.close();
        track.stop();
      }
    }""")
    assert result["ready"], result
    assert len(result["first"]) == len(result["retry"]) == 1, result
    assert result["idle"] == [], result
    assert result["retry"] != result["first"], result
