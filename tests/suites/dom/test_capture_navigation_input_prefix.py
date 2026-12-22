"""A navigation draft keeps a prefix of the real input, including its first speech."""
import json
from pathlib import Path
from typing import Any

import pytest

from tests.suites.dom.capture_input_observer import (
    instrument_native_capture_core,
    native_storage_pcm,
)
from tests.suites.dom.harness import CAPTURE_KIND_PARAMS, AppHarness
from tests.suites.dom.ramp_microphone import go_live, open_ramp_microphone

pytestmark = pytest.mark.dom
_STATIC = Path(__file__).parents[3] / "src/therapy/server/static/capture-v62"


@pytest.mark.parametrize("kind", CAPTURE_KIND_PARAMS)
@pytest.mark.parametrize("hold_ms", [300, 1000, 5000])
def test_navigation_recovers_the_first_speech_as_an_exact_input_prefix(
    app: AppHarness, kind: str, hold_ms: int,
) -> None:
    received: list[dict[str, Any]] = []

    # Playwright tags its handler with an attribute, which a bound built-in rejects.
    def receive(block: dict[str, Any]) -> None:
        received.append(block)

    app.page.expose_function("__receiveNavigationInput", receive)  # pyright: ignore[reportUnknownMemberType]
    app.page.add_init_script(_OBSERVE)
    core = instrument_native_capture_core((_STATIC / "capture-core.js").read_text())
    app.page.context.route("**/capture-v62/capture-core.js", lambda route: route.fulfill(
        content_type="application/javascript", body=core,
    ))
    worklet = (_STATIC / "render-worklet.js").read_text()
    anchor = "this.positionEnd = first + length;"
    assert worklet.count(anchor) == 1
    worklet = worklet.replace(anchor, """if(this.batcher)this.port.postMessage({type:'fixture-render-input',
      source:this.sourceId,first:globalThis.currentFrame,channel:inputs[0]?.[0]?Array.from(inputs[0][0]):null});
    """ + anchor)
    app.page.context.route("**/capture-v62/render-worklet.js", lambda route: route.fulfill(
        content_type="application/javascript", body=worklet,
    ))
    open_ramp_microphone(app, kind, in_capture_context=kind == "worklet")
    go_live(app, kind)
    # A press before the microphone's first sound waits for it, and owns nothing said meanwhile.
    app.page.wait_for_function("() => voiceCaptureWasLive", timeout=8000)
    app.page.evaluate("""() => {
      void __rampMic.play(128000,0);
      document.dispatchEvent(new CustomEvent('therapy:voice-start',{detail:{mode:'hold'}}));
    }""")
    app.page.wait_for_function("() => nativeRows.get(nativeGesture??externalNativeId)?.promoted", timeout=8000)
    app.page.wait_for_timeout(hold_ms)
    observed: dict[str, Any] = app.page.evaluate("""() => ({...__navigationInput,id:nativeGesture??externalNativeId,
      source:captureGraph.source.id,origin:location.origin,kind:captureGraph.kind})""")
    app.page.goto(observed["origin"] + "/manifest.webmanifest")
    raw = [block for block in received if block["source"] == observed["source"]]
    assert raw, observed
    assert all(block["channel"] is not None for block in raw), observed
    delivered = native_storage_pcm(raw) if kind == "mstp" else [
        int(max(-1, min(1, value)) * (32768 if value < 0 else 32767))
        for block in raw for value in block["channel"]]
    first_speech = next(i for i, value in enumerate(delivered) if value)
    recovered: dict[str, Any] = app.page.evaluate(_RECOVER, observed["id"])
    evidence: dict[str, Any] = {
        "kind": kind, "holdMs": hold_ms, "id": observed["id"], "delivered": len(delivered), "firstSpeech": first_speech,
        **{key: value for key, value in recovered.items() if key != "pcm"},
    }
    first: int | None = None
    kept: list[int] | None = None
    if recovered["pcm"]:
        # Storage indices locate the claimed prefix in the independent pre-conversion input.
        first = recovered["first"]
        kept = recovered["pcm"]
        assert first is not None
        assert kept is not None
        missing = len(delivered) - first - len(kept)
        evidence.update(missingTailSamples=missing, missingTailMs=missing / 16)
    folder = Path(".e2e-tmp/suite4/r74-navigation")
    folder.mkdir(parents=True, exist_ok=True)
    (folder / f"{observed['id']}.json").write_text(json.dumps({
        "evidence": evidence, "delivered": delivered, "recovered": recovered,
    }))
    print("NAVIGATION_INPUT_PREFIX", evidence, flush=True)
    assert recovered["exists"], ("navigation lost the sounded hold's durable draft", evidence)
    assert recovered["type"] == "draft", evidence
    assert recovered["pcm"], evidence
    assert first is not None, evidence
    assert kept is not None, evidence
    assert 0 <= first <= first_speech < first + len(kept), (
        "navigation draft omitted the first delivered speech", evidence,
    )
    assert kept == delivered[first:first + len(kept)], (
        "navigation draft is not an exact prefix of its claimed own input", evidence,
    )
    assert kept[first_speech - first] == delivered[first_speech], evidence


_OBSERVE = r"""(() => {
  const evidence=window.__navigationInput={raw:[]};
  const Worker=window.Worker;
  window.Worker=new Proxy(Worker,{construct(target,args){
    const worker=Reflect.construct(target,args);
    if(String(args[0]).includes('/capture-v62/'))worker.addEventListener('message',({data})=>{
      if(data.type==='fixture-native-input'){evidence.raw.push(data);void window.__receiveNavigationInput(data);}
    });
    return worker;
  }});
  const Node=window.AudioWorkletNode;
  window.AudioWorkletNode=new Proxy(Node,{construct(target,args){
    const node=Reflect.construct(target,args);
    if(args[1]==='capture-render')node.port.addEventListener('message',({data})=>{
      if(data.type==='fixture-render-input'){evidence.raw.push(data);void window.__receiveNavigationInput(data);}
    });
    return node;
  }});
})();"""

_RECOVER = r"""async id=>{
  const {RecoveryStore}=await import('/capture-v62/recovery-store.js');
  const store=new RecoveryStore();await store.ready;
  try{
    const entry=store.items().find(({record})=>record.ids.includes(id));
    if(!entry)return {exists:false,pcm:[]};
    const effect=entry.record.effect.type==='checkpoint-draft'?await store.recoverCheckpoint(id):entry.record.effect;
    const raw=effect?.raw??effect;
    return {exists:!!effect,type:effect?.type,first:raw?.first??effect?.first,
      pcm:Array.from(raw?.pcm??[]),durable:entry.durable};
  }finally{store.close();}
}"""
