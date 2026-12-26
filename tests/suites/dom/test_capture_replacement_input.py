"""Separated acknowledged holds retain their own raw input across a real replacement."""
import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from tests.suites.dom.capture_input_observer import (
    native_storage_pcm,
    observe_capture_input,
    raw_render_span,
)
from tests.suites.dom.harness import CAPTURE_KIND_PARAMS, WORKLET_ONLY, AppHarness
from tests.suites.dom.ramp_microphone import (
    go_live,
    open_ramp_microphone,
    wait_for_phase,
    wire_turns,
)
from tests.suites.dom.scheduled_render_ramp import (
    expected_wire_pcm,
    simulate_default_audio_rate,
)

pytestmark = pytest.mark.dom


@WORKLET_ONLY
def test_render_processorerror_replaces_the_worker_without_changing_either_hold_input(app: AppHarness):
    _replacement(app, "worklet", "processorerror")


@pytest.mark.parametrize("kind", CAPTURE_KIND_PARAMS)
def test_attaching_a_new_microphone_between_settled_holds_keeps_each_own_input(app: AppHarness, kind: str):
    _replacement(app, kind, "attach")


@pytest.mark.parametrize("device_rate", [44_100, 48_000])
@pytest.mark.parametrize("operation", ["attach", "processorerror"])
def test_device_rate_replacement_preserves_each_microphones_own_input(app: AppHarness, device_rate: int, operation: str):
    _replacement(app, "worklet", operation, device_rate=device_rate)


def _replacement(app: AppHarness, kind: str, operation: str, *, device_rate: int | None = None) -> None:
    observe_capture_input(app)
    if device_rate is not None:
        simulate_default_audio_rate(app, device_rate)
    open_ramp_microphone(app, kind, in_capture_context=kind == "worklet")
    go_live(app, kind)
    if device_rate is not None:
        assert app.page.evaluate("() => captureGraph.ledger.renderContext.sampleRate") == device_rate

    def hold(base: int | None) -> str:
        hold_id: str = app.page.evaluate("""async base=>{
          document.dispatchEvent(new CustomEvent('therapy:voice-start',{detail:{mode:'hold'}}));
          const id=nativeGesture??externalNativeId;
          if(base!==null)window.__replacementPlayed=__rampMic.play(8000,base);
          await new Promise(resolve=>setTimeout(resolve,250));
          document.dispatchEvent(new CustomEvent('therapy:voice-end',{detail:{cancelled:false}}));
          return id;
        }""", base)
        app.page.wait_for_function("""id=>!nativeRows.has(id)&&__captureInputObservation.effects.some(
          e=>e.id===id&&['sealed','draft','discarded','not-recorded'].includes(e.type))""", arg=hold_id, timeout=3000)
        return hold_id

    first = hold(0)
    wait_for_phase(app, "end", 1)
    app.receive({"type": "audio_turn_ack", "turn_id": first, "status": "accepted",
                 "acceptance": "durable_audio", "session_id": "test-session"})
    app.page.evaluate("async()=>{await __replacementPlayed;}")
    before: dict[str, Any] = app.page.evaluate("""()=>{
      window.__replacementOldGraph=captureGraph;
      window.__replacementOldContext=__rampMic.input?.context;
      const point=__captureInputIdentity();window.__replacementOldPoint=point;
      window.__replacementOldRawCount=__captureInputObservation.raw.length+__captureInputObservation.native.length;
      const natural=__rampMic.play(16000,16000);
      const closed=new Promise(resolve=>{
        const context=__replacementOldContext;
        if(!context)return;
        context.addEventListener('statechange',()=>{if(context.state==='closed')resolve('context-closed');});
      });
      window.__replacementPlayed=Promise.race([natural,closed]);return point;
    }""")
    app.page.wait_for_function("""()=>__captureInputObservation.raw.length+__captureInputObservation.native.length
      >__replacementOldRawCount""", timeout=3000)
    if operation == "processorerror":
        app.page.evaluate("() => captureGraph.ledger.renderNode.dispatchEvent(new Event('processorerror'))")
        app.page.wait_for_function("""()=>captureGraph&&captureGraph!==__replacementOldGraph
          &&captureGraph.source&&captureGraph.ledger.renderNode""", timeout=8000)
    else:
        app.page.evaluate("""async()=>{
          const stream=await navigator.mediaDevices.getUserMedia({audio:true});
          window.__replacementNewTrack=stream.getAudioTracks()[0];attachCaptureSource(stream);
        }""")
        app.page.wait_for_function("() => captureGraph?.source?.track===__replacementNewTrack", timeout=3000)
    after: dict[str, Any] = app.page.evaluate("() => __captureInputIdentity()")
    app.page.wait_for_function("""point=>__captureInputObservation.native.some(r=>r.worker===point.worker&&r.source===point.source)
      ||__captureInputObservation.raw.some(r=>r.sourceEpoch===point.sourceEpoch&&r.node===point.node)""", arg=after, timeout=3000)
    # The new microphone's first blocks may render before it fills them. The page posts a hold that
    # starts on one of those instead of sending it live.
    app.page.wait_for_function("""point=>__captureInputObservation.effects.some(e=>
      ['native-first-pcm','render-first-pcm'].includes(e.type)&&e.worker===point.worker&&e.source===point.source)""",
      arg=after, timeout=3000)
    second = hold(None)
    wait_for_phase(app, "end", 2)
    app.page.evaluate("async()=>{await __replacementPlayed;}")
    observation: dict[str, Any] = app.page.evaluate("""()=>({...__captureInputObservation,origin:performance.timeOrigin,
      notices:[...document.querySelectorAll('[data-voice-unsent],[data-voice-capture-failed],[data-voice-no-sound],'
        +'[data-voice-storage-full],[data-voice-recovery-unavailable],[data-voice-still-finishing],[role=alert]')]
        .filter(n=>n.getClientRects().length).map(n=>n.innerText)})""")
    wires = wire_turns(app)
    folder = Path(".e2e-tmp/suite4/r74-replacement-input")
    folder.mkdir(parents=True, exist_ok=True)
    (folder / f"{first}.json").write_text(json.dumps({
        "kind": kind, "operation": operation, "before": before, "after": after,
        "first": first, "second": second, "observation": observation, "wire": wires,
    }))
    assert first != second
    if operation == "processorerror":
        for identity in ["worker", "graph", "context", "node", "sourceObject", "clone"]:
            assert before[identity] != after[identity], (identity, before, after)
        assert before["track"] == after["track"], (before, after)
    else:
        for identity in ["worker", "graph", "context", "node"]:
            assert before[identity] == after[identity], (identity, before, after)
        for identity in ["sourceObject", "track", "clone"]:
            assert before[identity] != after[identity], (identity, before, after)
    evidence: dict[str, Any] = {"kind": kind, "operation": operation, "before": before, "after": after,
                "notices": observation["notices"], "holds": []}
    for hold_id, point in [(first, before), (second, after)]:
        effects = [e for e in observation["effects"] if e.get("id") == hold_id and e["worker"] == point["worker"]]
        terminals = [e for e in effects if e["type"] in ["sealed", "draft", "overlap", "not-recorded", "discarded"]]
        assert len(terminals) == 1, (hold_id, terminals)
        sealed = terminals[0]
        assert sealed["type"] == "sealed", sealed
        publication = next((e for e in effects if e["type"] == "publication"
                            and all(e.get(k) == sealed.get(k) for k in ["id", "revision", "source", "first", "end"])), None)
        assert publication is not None, sealed
        assert sealed["source"] == point["source"], (sealed, point)
        if kind == "worklet":
            press = next(command for command in observation["commands"]
                         if command["type"] == "arm" and command["id"] == hold_id
                         and command["worker"] == point["worker"])
            rate = press["frameMapping"]["rate"]
            own = raw_render_span(observation, hold_id, rate=rate)
            expected_pcm = expected_wire_pcm(own["pcm"], rate)
            assert own["sourceEpoch"] == point["sourceEpoch"], (own, point)
            if rate == 16_000:
                assert publication["pcm"] == expected_pcm.tolist(), (
                    "publication changed its own pre-batcher input", hold_id,
                )
            else:
                assert len(publication["pcm"]) == len(expected_pcm), (
                    "publication sample count differs from pre-batcher input",
                    hold_id, len(publication["pcm"]), len(expected_pcm), rate,
                )
                error = np.abs(np.asarray(publication["pcm"], dtype=np.int32) - expected_pcm)
                assert error.size > 0, (hold_id, rate)
                worst = int(error.argmax())
                # One LSB allows floating-point summation and PCM rounding differences. Identity is exact.
                assert int(error[worst]) <= 1, (
                    "publication changed its own pre-batcher input",
                    hold_id, worst, publication["pcm"][worst], int(expected_pcm[worst]), rate,
                )
            sample_count = len(expected_pcm)
        else:
            raw = [r for r in observation["native"] if r["worker"] == point["worker"] and r["source"] == point["source"]]
            assert raw, point
            assert all(r["rate"] == 16000 for r in raw), point
            delivered = native_storage_pcm(raw)
            expected = delivered[sealed["first"]:sealed["end"]]
            assert publication["pcm"] == expected, ("publication changed its own pre-batcher input", hold_id)
            sample_count = len(expected)
        assert wires[hold_id] == publication["pcm"], ("wire changed its published PCM", hold_id)
        evidence["holds"].append({"id": hold_id, "source": sealed["source"], "worker": sealed["worker"],
                                  "first": sealed["first"], "end": sealed["end"], "samples": sample_count})
    assert set(wires) == {first, second}, wires.keys()
    print("REPLACEMENT_RAW_INPUT", json.dumps(evidence), flush=True)
