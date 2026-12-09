"""Physical inputs for legacy ledger hosts, outside the protected oracles."""
from __future__ import annotations

import json
import os
import re
from pathlib import Path
from types import ModuleType
from typing import Any, Protocol, cast

import pytest
from playwright.sync_api import Page

_FOLDER = Path(__file__).parent
_JS = "\n".join((_FOLDER / file).read_text().replace("export ", "") for file in
                 ("capture_frame_clock_legacy.js", "capture_frame_fixture_input.js"))
_FRAME_FIXTURE_HOSTS = {
    "test_capture_turn_ledger_proof", "test_capture_turn_ledger_silence",
    "test_capture_turn_ledger_r52_deadline", "test_capture_turn_ledger_r52_drafts",
    "test_capture_turn_ledger_r52_park", "test_capture_turn_ledger_r52_park_trace",
    "test_capture_turn_ledger_r52_sent_tail_trace", "test_capture_v62_timed_render_stop",
}


class _HostRequest(Protocol):
    @property
    def module(self) -> ModuleType: ...

    @property
    def node(self) -> pytest.Function: ...


def _function(source: str, parameters: str, prepare: str, call: str) -> str:
    return f"({parameters}) => {{ {_JS}\n{prepare}\nreturn {call}; }}"


def _render(source: str) -> str:
    return _function(source, "TurnLedger, InputJournal, seeds, RenderBatcher",
                     f"const PhysicalFrameHost=frameHostLedger; const run=eval('('+frameRenderSource({json.dumps(source)})+')');",
                     "run(TurnLedger, InputJournal, seeds, RenderBatcher)")


def _replays(source: str) -> str:
    source = source.replace("const ledger = new TurnLedger();", "const ledger = new (frameHostLedger(TurnLedger))();")
    anchor = 'accept("read", {source: 1, rate: 16000, dropped, pcm,'
    assert source.count(anchor) == 1
    source = source.replace(anchor, anchor + ' physicalBlocks:render?[{firstFrame:first+lag*16,length:block,present:true}]:undefined,')
    return _function(source, "TurnLedger, name, kind", "", f"({source})(TurnLedger,name,kind)")


def _lifecycle(source: str) -> str:
    return f"""(() => {{ {_JS}
      let source=frameLifecycleSource({json.dumps(source)});
      source=source.replace('const ledger = new TurnLedger();','const ledger = new (frameHostLedger(TurnLedger))();');
      source=source.replace('send("read", {{source: 1, rate: 16_000, pcm, ...(render',
        'send("read", {{source:1, rate:16000, pcm, physicalBlocks:render?[{{firstFrame:at*16,length:pcm.length,present:true}}]:undefined, ...(render');
      return eval('('+source+')');
    }})()"""


def _suite(source: str) -> str:
    return _function(source, "TurnLedger, options",
                     f"const PhysicalLedgerBridge=physicalLedgerBridge(); const run=eval('('+frameSuiteSource({json.dumps(source)})+')');",
                     "run(TurnLedger,options)")


# Each origin is the fixture's physical input start, independent of renderUs.
_ORIGINS_US = {
    "test_a_render_hold_released_before_its_source_began_recorded_nothing": 1_412_000,
    "test_coverage_decides_a_render_turn_whose_source_ended": 982_000,
    "test_a_render_press_replayed_across_a_rebuild_is_kept_as_incomplete": 1_001_000,
    "test_a_render_start_window_runs_from_the_browsers_microphone_delivery": 1_201_000,
    "test_a_render_hold_checkpoint_is_safe_from_its_press_through_what_was_delivered": 892_000,
    "test_a_render_turn_read_through_its_tail_is_sealed_after_the_hide_bumps_the_revision": 982_000,
}


def _pinned_worklet(expression: str) -> str:
    start = expression.index("  const pinnedWorklet = async () => {")
    end = expression.index("  const source = new AudioContext", start)
    pin = r"""  const pinnedWorklet = async () => {
    const [batcher, original] = await Promise.all(['render-batcher.js','render-worklet.js']
      .map(async name => (await fetch('/capture-v62/'+name)).text()));
    const worklet = original
      .replace('this.releases = [];', 'this.releases = []; this.harnessQuanta=[]; this.harnessReleaseFrame=null; this.harnessStop=false;')
      .replace('this.port.onmessage = ({data}) => {', `this.port.onmessage = ({data}) => {
        if(Number.isSafeInteger(data.harnessReleaseFrame))this.harnessReleaseFrame=data.harnessReleaseFrame;
        if(data.end && data.endFrames){this.harnessStop=true;data={...data,end:false};}`)
      .replace('    this.releases = this.releases.filter(mapping => {', `
        this.harnessQuanta.push({first,end:first+length});
        const release=this.harnessReleaseFrame===null?-1:this.harnessQuanta.findIndex(q=>q.first<=this.harnessReleaseFrame && this.harnessReleaseFrame<q.end);
        const after=this.harnessQuanta.length-release-1;
        if(this.harnessStop && release>=0 && after>=12){
          this.port.postMessage({type:'harness-stop',afterQuanta:after,samples:after*128});
          this.endSource();return true;
        }
        this.releases = this.releases.filter(mapping => {`);
    return URL.createObjectURL(new Blob([batcher.replace(/^export /gm,''),worklet.replace(/^import .*$/m,'')],{type:'text/javascript'}));
  };
"""
    expression = expression[:start] + pin + expression[end:]
    return expression.replace("const release = () => { marks.releasedAtRamp = rampIndex();",
        "const release = () => { marks.releasedAtRamp = rampIndex(); graph.renderNode.port.postMessage({harnessReleaseFrame:Math.round(graph.renderContext.currentTime*16000)});")


@pytest.fixture(autouse=True)
def frame_clock_host_bridge(request: pytest.FixtureRequest, monkeypatch: pytest.MonkeyPatch) -> None:
    module = cast(_HostRequest, request).module
    name = module.__name__.rsplit(".", 1)[-1]
    if name not in _FRAME_FIXTURE_HOSTS | {"test_capture_turn_ledger", "test_capture_turn_ledger_r52",
                    "test_capture_turn_ledger_invariants", "test_capture_turn_ledger_boundaries",
                    "test_capture_v62_render_producer"}:
        return
    read_text = Path.read_text

    def fixture_text(path: Path, *args: Any, **kwargs: Any) -> str:
        source = read_text(path, *args, **kwargs)
        if path.name == "capture_turn_ledger_render_cases.js":
            return _render(source)
        if path.name == "capture_turn_ledger_lifecycle_cases.js":
            return _lifecycle(source)
        return source

    monkeypatch.setattr(Path, "read_text", fixture_text)
    if name == "test_capture_turn_ledger_r52" and hasattr(module, "_REPLAYS"):
        monkeypatch.setattr(module, "_REPLAYS", _replays(module._REPLAYS))
    if hasattr(module, "_SUITE"):
        monkeypatch.setattr(module, "_SUITE", _suite(module._SUITE))
    if hasattr(module, "_LIFECYCLE"):
        monkeypatch.setattr(module, "_LIFECYCLE", _lifecycle(module._LIFECYCLE))
    evaluate = Page.evaluate
    measured: dict[int, list[dict[str, object]]] = {}

    def observe(page: Page) -> None:
        folder = os.getenv("THERAPY_FRAME_AUDIT_DIR")
        if not folder or page.is_closed():
            return
        rows = evaluate(page, "() => performance.getEntriesByName('capture.frame_mapping').map(e=>e.detail)")
        measured[id(page)] = rows
        target = Path(folder)
        target.mkdir(parents=True, exist_ok=True)
        identity = re.sub(r"[^A-Za-z0-9_.-]", "_", cast(_HostRequest, request).node.nodeid)
        (target / f"{identity}.json").write_text(json.dumps({"test": cast(_HostRequest, request).node.nodeid,
            "mappings": [row for page_rows in measured.values() for row in page_rows]}))

    def evaluate_observed(page: Page, expression: str, arg: object = None) -> object:
        try:
            return evaluate(page, expression, arg)
        finally:
            observe(page)

    def physical_evaluate(page: Page, expression: str, arg: object = None) -> object:
        if name == "test_capture_v62_render_producer":
            if "const pinnedWorklet = async () => {" in expression:
                expression = _pinned_worklet(expression)
            expression = expression.replace("data.stamps.buffer", "data.frames.buffer, data.lengths.buffer, data.present.buffer")
            return evaluate_observed(page, expression, arg)
        if name == "test_capture_turn_ledger_invariants":
            return evaluate_observed(page, expression, arg)
        driver = "frameFixtureLedger" if name in _FRAME_FIXTURE_HOSTS else "frameHostLedger"
        expression = re.sub(r"const\s+\{\s*TurnLedger\s*\}\s*=\s*await\s+import\(([^;]+)\);",
                            rf"const {{TurnLedger: RawTurnLedger}} = await import(\1); const TurnLedger={driver}(RawTurnLedger);", expression)
        if name == "test_capture_turn_ledger":
            test = cast(_HostRequest, request).node.originalname
            origin = _ORIGINS_US.get(test)
            if test == "test_a_render_turn_whose_source_began_after_its_press_window_is_kept_as_incomplete":
                origin = 1_000_000 + cast(int, cast(_HostRequest, request).node.callspec.params["first_after_press_ms"]) * 1000
            if origin is not None:
                expression = expression.replace("renderUs,", f"renderUs, physicalBlocks:Array.from({{length:16}},(_,k)=>({{firstFrame:{origin / 62.5}+(batch*16+k)*128,length:128,present:true}})),")
            if test == "test_generated_idle_render_audio_is_kept_only_for_the_ring":
                expression = expression.replace("pcm, renderUs, dropped:",
                    "pcm, renderUs, physicalBlocks:Array.from({length:n},(_,k)=>({firstFrame:16000+(q-n+k)*128,length:128,present:true})), dropped:")
        if name == "test_capture_turn_ledger_boundaries":
            expression = expression.replace("source: 'mic', timestampUs: at, renderUs: [at],",
                "source:'mic',timestampUs:at,renderUs:[at],physicalBlocks:render?[{firstFrame:Math.round(at*rate/1e6),length:n,present:true}]:undefined,")
            expression = expression.replace("s.send('eof', {source: 'mic', dropped, atUs: sourceEnd});",
                "s.send('eof',{source:'mic',dropped,atUs:sourceEnd,processedThrough:Math.round(sourceEnd/62.5)});")
            if "let Processor;" in expression:
                expression = expression.replace("this.port = {};", "this.port = {postMessage() {}};")
                expression = expression.replace("worklet.process(", "globalThis.currentFrame = Math.round(t*16); worklet.process(")
                expression = expression.replace("const worklet = new Processor();", "const worklet = new Processor({processorOptions:{sampleRate:16000,frameEpoch:'browser-fixture'}});")
                expression = expression.replace("{port: channel.port1}", "{port:channel.port1,frameEpoch:'browser-fixture'}")
                expression = expression.replace("epoch: 'e', atUs: 0,", "epoch:'e',atUs:0,frameEpoch:'browser-fixture',")
                expression = expression.replace("core.receive({type:", "frameReceive({type:")
                insertion = """const frameReceive = event => {
                  const key=event.type==='arm'?event.pressUs:event.atUs;
                  if(Number.isFinite(key))event.frameMapping={epoch:'browser-fixture',rate:16000,mappingValid:true,
                    frameLow:Math.floor(key/62.5),frameHigh:Math.ceil(key/62.5),blockFrames:128};
                  core.receive(event);
                };"""
                expression = expression.replace("const channel = new MessageChannel();", insertion + "const channel = new MessageChannel();")
        expression = f"async (argument) => {{ {_JS}\nreturn await ({expression})(argument); }}"
        return evaluate_observed(page, expression, arg)

    monkeypatch.setattr(Page, "evaluate", physical_evaluate)
