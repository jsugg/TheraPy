"""Clock evidence owns its resources and refuses unsupported/uncertain sources."""

from __future__ import annotations

import json
from pathlib import Path
from typing import cast

import pytest
from playwright.sync_api import Page

from tests.suites.dom.capture_clock_diagnostics import (
    CLOCK_OBSERVER_SCRIPT,
    capture_clock_observation,
)
from tests.suites.dom.harness import AppHarness
from tests.suites.dom.ramp_microphone import (
    assert_whole_ramp,
    open_ramp_microphone,
    play,
)
from tests.suites.dom.voice_capture_observer import (
    observe_native_capture,
    wait_for_capture_progress,
)

pytestmark = pytest.mark.dom
_STATIC = Path(__file__).parents[3] / "src/therapy/server/static"

_FAKE = r"""
const counts={contexts:0,closed:0,nodes:0,disconnected:0,tracks:0,stopped:0,sources:0,sourceStops:0,frames:0,frameCloses:0,urls:0,revoked:0,cancelled:0};
let time=1000;
let entered;
let deliverFrame=()=>{};
const events=[];
let quantumNode=null;
let onContextClose=()=>{};
const scripts={'phone':['phone','ok'],'wide-once':['wide','ok'],'wide-silent':['wide','silent'],
 'wide-disjoint':['wide','disjoint'],'wide-format':['wide','format'],
 'wide-pending':['wide','pending']};
const script=scripts[mode]??[mode];
const behavior=id=>script[Math.min(id-1,script.length-1)];
const readEntered=new Promise(resolve=>{entered=resolve;});
class Context {
 constructor(){counts.contexts++;this.state='suspended';this.sampleRate=16000;this.destination={};this.audioWorklet={addModule:async()=>{if(mode==='module')throw new Error('module');}};}
 async resume(){this.state='running';}
 async close(){counts.closed++;this.state='closed';onContextClose();}
 createConstantSource(){
  counts.sources++;let owner=null;
  return {offset:{value:0},connect(destination){owner=destination.clockDestination;
    events.push({event:'connect',observation:owner.id});owner.connected=true;owner.produce();},
   disconnect(){},start(){},stop(){counts.sourceStops++;
    events.push({event:'source_stop',observation:owner?.id??null});}};
 }
}
class Quantum {
 constructor(){counts.nodes++;this.port={onmessage:null};quantumNode=this;}
 connect(){queueMicrotask(()=>this.port.onmessage?.({data:{frames:mode==='quantum'?256:128,rate:16000}}));}
 disconnect(){counts.disconnected++;}
}
class Destination {
 constructor(){
  const owner={id:++counts.tracks,connected:false,delivered:false,produce:()=>{}};
  this.clockDestination=owner;events.push({event:'create',observation:owner.id});
  const track={clockDestination:owner,stop(){counts.stopped++;
    events.push({event:'track_stop',observation:owner.id});}};
  this.stream={getTracks:()=>[track],getAudioTracks:()=>[track]};
 }
 disconnect(){}
}
class Processor {
 constructor({track}){
  const owner=track.clockDestination,which=behavior(owner.id);
  if(mode==='construct-slow')time+=100;
  this.readable=new ReadableStream({pull(controller){
   events.push({event:'read',observation:owner.id});
   entered();
   const frame=timestamp=>({timestamp,sampleRate:which==='format'?8000:16000,numberOfFrames:160,duration:10000,
    copyTo(target){target.fill(which==='silent'?0:0.125);},close(){counts.frameCloses++;
      events.push({event:'frame_close',observation:owner.id});}});
   const deliver=timestamp=>{counts.frames++;events.push({event:'frame',observation:owner.id});
     controller.enqueue(frame(timestamp));};
   owner.produce=()=>{
    if(owner.delivered)return;owner.delivered=true;
    if(which.startsWith('dispose')){deliverFrame=()=>deliver(4999000000);return;}
    if(which==='pending')return;
    if(which==='read'){controller.error(new Error('read'));return;}
    const timestamp=(5000000+time-2000)*1000+(which==='disjoint'?1000000:0);
    if(which.startsWith('wide'))time+=200;
    if(which==='phone')time+=73; // first interval is 85 ms including calibration slack
    deliver(timestamp);
   };
   if(owner.connected)owner.produce();
  },cancel(){events.push({event:'cancel',observation:owner.id});
    if(mode==='quantum-cleanup'||mode==='wide-quantum-cleanup'||mode==='wide-late-quantum'){
      events.push({event:'invalid_quantum_delivered',observation:owner.id});
      quantumNode.port.onmessage?.({data:{frames:256,rate:16000}});
    }
    if(mode==='wide-abort-between')onContextClose();
    if(which==='wide-cancel-fail')throw new Error('controlled_cancel_failure');
    counts.cancelled++;}},{highWaterMark:0});
 }
}
const env={navigator:{userAgentData:{brands:[{brand:'Chromium',version:String(major)}]}},performance:{timeOrigin:5000000,now:()=>time},AudioContext:Context,AudioWorkletNode:Quantum,MediaStreamAudioDestinationNode:Destination,MediaStreamTrackProcessor:Processor,AudioData:function(){},Blob:window.Blob,URL:{createObjectURL(){counts.urls++;return 'blob:owned-clock';},revokeObjectURL(){counts.revoked++;}},setTimeout:window.setTimeout.bind(window),clearTimeout:window.clearTimeout.bind(window)};
"""


def _run(page: Page, mode: str, major: int = 149) -> dict[str, object]:
    assert (_STATIC / "mic-capture-clock.js").is_file(), (
        "native capture clock provider is missing"
    )
    page.add_script_tag(url="/mic-capture-clock.js")
    return cast(
        "dict[str, object]",
        page.evaluate(
            """async ({mode,major})=>{
        """
            + _FAKE
            + """
          const supported=NativeCaptureClock.supported(env);
          const provider=new NativeCaptureClock.Provider({environment:env,
            maxWidthUs:mode==='phone'?()=>80000:undefined,
            timeoutMs:['wide-deadline','wide-pending'].includes(mode)?450:5000});
          if(mode==='abort-cleanup'||mode==='wide-abort-between')onContextClose=()=>provider.abortController.abort();
          const pending=provider.ensure().then(evidence=>({ok:true,evidence}),error=>({ok:false,error:error.message,lowerUs:error.lowerUs,upperUs:error.upperUs,widthUs:error.widthUs}));
          if(mode.startsWith('dispose')){await readEntered;if(mode==='dispose-delivery')deliverFrame();await provider.dispose();}
          const outcome=await pending;
          await provider.dispose();
          return {supported,outcome,counts,events,status:provider.status,elapsedMs:time-1000};
        }""",
            {"mode": mode, "major": major},
        ),
    )


def test_review_clock_refines_to_the_observed_twenty_ms_frame_budget(
    static_page: Page,
) -> None:
    result = _run(static_page, "phone")
    outcome = cast("dict[str,object]", result["outcome"])
    assert outcome["ok"] is True, result
    evidence = cast("dict[str, float]", outcome["evidence"])
    width = evidence["upperUs"] - evidence["lowerUs"]
    assert width <= 100_000 - 20_000, width
    assert cast("dict[str,int]", result["counts"])["frames"] == 2, result


@pytest.mark.parametrize("major", [149, 150])
def test_a_supported_clock_provider_returns_a_bound_and_closes_every_owner(
    static_page: Page, major: int
) -> None:
    result = _run(static_page, "success", major)
    print("NATIVE_CLOCK_PROVIDER " + json.dumps(result, sort_keys=True), flush=True)
    outcome = cast("dict[str, object]", result["outcome"])
    assert result["supported"] is True, result
    assert outcome["ok"] is True, result
    evidence = cast("dict[str, float]", outcome["evidence"])
    assert evidence["lowerUs"] <= 2_000_000 <= evidence["upperUs"], result
    assert evidence["upperUs"] - evidence["lowerUs"] <= 90_000, result
    _closed(result)


@pytest.mark.parametrize(
    "mode", ["module", "read", "quantum", "wide", "dispose", "dispose-delivery"]
)
def test_an_uncertain_or_disposed_clock_never_leaks_resources_or_authority(
    static_page: Page, mode: str
) -> None:
    result = _run(static_page, mode)
    print("NATIVE_CLOCK_REFUSED " + json.dumps(result, sort_keys=True), flush=True)
    assert cast("dict[str, object]", result["outcome"])["ok"] is False, result
    if mode == "read":
        assert cast("dict[str, object]", result["outcome"])["error"] == "read", result
    _closed(result)


def test_an_unverified_major_builds_no_native_calibration_graph(
    static_page: Page,
) -> None:
    result = _run(static_page, "success", 157)
    assert result["supported"] is False, result
    assert cast("dict[str, object]", result["outcome"])["ok"] is False, result
    assert cast("dict[str, int]", result["counts"])["contexts"] == 0, result


def _closed(result: dict[str, object]) -> None:
    counts = cast("dict[str,int]", result["counts"])
    assert counts["contexts"] == counts["closed"] == 1, result
    assert counts["nodes"] == counts["disconnected"], result
    assert counts["tracks"] == counts["stopped"], result
    assert counts["sources"] == counts["sourceStops"], result
    assert counts["frames"] == counts["frameCloses"], result
    assert counts["urls"] == counts["revoked"], result


def test_shared_clock_cleanup_waits_for_the_last_graph_owner(static_page: Page) -> None:
    static_page.add_script_tag(url="/mic-capture-clock.js")
    result = cast(
        "dict[str,object]",
        static_page.evaluate(
            """async()=>{
      const mode='dispose',major=149;
    """
            + _FAKE
            + """
      const provider=new NativeCaptureClock.Provider({environment:env});
      const first=provider.acquire(),second=provider.acquire();
      const outcomes=Promise.all([first.promise,second.promise].map(p=>p.then(()=>true,()=>false)));
      await readEntered;
      await first.release();
      const afterFirst={closed:counts.closed,status:provider.status};
      await second.release();
      return {afterFirst,outcomes:await outcomes,counts,status:provider.status};
    }"""
        ),
    )
    assert cast("dict[str,object]", result["afterFirst"])["closed"] == 0, result
    assert cast("dict[str,object]", result["afterFirst"])["status"] == "measuring", (
        result
    )
    assert result["outcomes"] == [False, False], result
    _closed(result)


def test_slow_processor_construction_does_not_spend_clock_uncertainty_margin(
    static_page: Page,
) -> None:
    result = _run(static_page, "construct-slow")
    print("SLOW_CONSTRUCTOR_CLOCK " + json.dumps(result, sort_keys=True), flush=True)
    outcome = cast("dict[str,object]", result["outcome"])
    assert outcome["ok"] is True, result
    evidence = cast("dict[str,float]", outcome["evidence"])
    assert evidence["lowerUs"] <= 2_000_000 <= evidence["upperUs"], result
    assert evidence["upperUs"] - evidence["lowerUs"] <= 90_000, result
    _closed(result)


def test_a_silent_calibration_frame_cannot_prove_the_owned_source_started(
    static_page: Page,
) -> None:
    result = _run(static_page, "silent")
    print("SILENT_CLOCK_SOURCE " + json.dumps(result, sort_keys=True), flush=True)
    assert cast("dict[str,object]", result["outcome"])["ok"] is False, result
    _closed(result)


def test_the_clock_observer_records_an_actual_silent_source_refusal(
    app: AppHarness,
) -> None:
    with capture_clock_observation(app, "synthetic_silent_calibration"):
        app.page.evaluate("""()=>{
          const create=AudioContext.prototype.createConstantSource;
          AudioContext.prototype.createConstantSource=function(...args){
            const source=Reflect.apply(create,this,args);
            source.offset.value=0;
            Object.defineProperty(source.offset,'value',{configurable:true,get:()=>0,set:()=>{}});
            return source;
          };
        }""")
        app.start_conversation()
        app.open_channel()
        app.drive("connected")
        app.page.wait_for_function(
            "() => window.__captureClockObservation.outcomes.some(o=>o.error==='capture_clock_signal')",
            timeout=8000,
        )
        observed = cast(
            "dict[str,object]",
            app.page.evaluate("() => window.__captureClockSnapshot()"),
        )
        assert cast("dict[str,object]", observed["fields"])["pinned"] is True, observed
        frames = cast("list[dict[str,int]]", observed["frames"])
        assert frames, observed
        assert any(
            frame["samples"] == 160 and frame["zeros"] == 160 and frame["markers"] == 0
            for frame in frames
        ), observed


def test_a_rejected_wide_clock_retains_its_measured_interval(static_page: Page) -> None:
    result = _run(static_page, "wide")
    outcome = cast("dict[str,object]", result["outcome"])
    print("REJECTED_CLOCK_INTERVAL " + json.dumps(result, sort_keys=True), flush=True)
    assert outcome["ok"] is False, result
    assert outcome["error"] == "capture_clock_uncertain", result
    assert outcome.get("widthUs") == 212_000, result
    assert (
        cast("float", outcome["lowerUs"])
        <= 2_000_000
        <= cast("float", outcome["upperUs"])
    ), result
    _closed(result)


def test_the_clock_observer_records_failure_before_processor_construction(
    app: AppHarness,
) -> None:
    with capture_clock_observation(app, "synthetic_module_refusal"):
        app.page.evaluate("""()=>{
          const Native=window.AudioContext;
          window.AudioContext=class extends Native{
            constructor(...args){super(...args);this.audioWorklet.addModule=()=>Promise.reject(new Error('clock_module_probe'));}
          };
        }""")
        app.start_conversation()
        app.open_channel()
        app.drive("connected")
        app.page.wait_for_function(
            "() => window.__captureClockObservation.outcomes.some(o=>o.error==='clock_module_probe')",
            timeout=8000,
        )
        observed = cast(
            "dict[str,object]",
            app.page.evaluate("() => window.__captureClockSnapshot()"),
        )
        assert observed["outcomes"], observed
        assert observed["frames"] == [], observed
        assert not any(
            cast("dict[str,object]", row)["status"] == "measuring"
            for row in cast("list[object]", observed["constructors"])
        ), observed
        assert cast("dict[str,object]", observed["fields"])["pinned"] is True, observed


def test_clock_snapshot_keeps_records_when_app_fields_are_absent(
    static_page: Page,
) -> None:
    static_page.evaluate(CLOCK_OBSERVER_SCRIPT)
    observed = cast(
        "dict[str,object]",
        static_page.evaluate("""()=>{
      window.__captureClockObservation.outcomes.push({ok:false,error:'kept-primary-observation'});
      return window.__captureClockSnapshot();
    }"""),
    )
    assert observed["outcomes"] == [
        {"ok": False, "error": "kept-primary-observation"}
    ], observed
    assert observed["errors"], observed
    assert "providers" in cast("dict[str,object]", observed["fields"]), observed


def test_shared_console_evidence_survives_a_client_reopen(app: AppHarness) -> None:
    app.page.evaluate("() => console.warn('capture-console-before-reopen')")
    app.reopen()
    app.page.evaluate("() => console.warn('capture-console-after-reopen')")
    records = getattr(app, "console_messages", [])
    matching = [row for row in records if row["text"].startswith("capture-console-")]
    assert [row["text"] for row in matching] == [
        "capture-console-before-reopen",
        "capture-console-after-reopen",
    ], records
    assert all(row["type"] == "warning" for row in matching), matching
    assert matching[0]["monotonic_ns"] <= matching[1]["monotonic_ns"], matching


def test_clock_snapshot_records_turn_transitions_and_admission_state(
    app: AppHarness,
) -> None:
    with capture_clock_observation(app, "admission_observer_control"):
        app.page.evaluate("() => { Turn.capture(); Turn.reset(); }")
        observed = cast(
            "dict[str,object]",
            app.page.evaluate("() => __captureClockSnapshot()"),
        )
        transitions = cast("list[dict[str,object]]", observed.get("turns", []))
        assert [row["state"] for row in transitions] == ["idle", "capturing", "idle"], (
            observed
        )
        fields = cast("dict[str,object]", observed["fields"])
        assert fields.get("outboxSize") == 0, observed
        assert fields.get("draftsSize") == 0, observed
        assert fields.get("admissionReserved") is False, observed
        assert fields.get("pendingAdmission") is False, observed
        assert fields.get("hydrationState") == "ready", observed


def _hold_real_clock_with_one_connect_stall(app: AppHarness) -> None:
    app.page.evaluate("""() => {
          const measure=NativeCaptureClock.Provider.prototype.measure;
          let release;
          const gate=new Promise(resolve=>{release=resolve;});
          window.__releaseNativeClock=release;
          NativeCaptureClock.Provider.prototype.measure=function(...args){
            return gate.then(()=>Reflect.apply(measure,this,args));
          };
          const create=AudioContext.prototype.createConstantSource;
          window.__nativeClockStalls=[];
          AudioContext.prototype.createConstantSource=function(...args){
            const source=Reflect.apply(create,this,args);
            const connect=source.connect;
            source.connect=function(...targets){
              const result=Reflect.apply(connect,this,targets);
              if(this.offset.value===0.125&&window.__nativeClockStalls.length===0){
                const before=performance.now();
                while(performance.now()-before<100){}
                window.__nativeClockStalls.push({before,after:performance.now(),minimumMs:100});
              }
              return result;
            };
            return source;
          };
        }""")


def test_one_slow_clock_observation_does_not_end_an_admitted_native_press(
    app: AppHarness,
) -> None:
    """A coarse causal interval can be followed by independent usable evidence.

    Window: real begin/outbox admission through one provider outcome and first
    classified PCM. One 100 ms connect stall, no marker or width relaxation.
    """
    with capture_clock_observation(app, "one_slow_native_observation"):
        _hold_real_clock_with_one_connect_stall(app)
        try:
            app.start_conversation()
            app.open_channel()
            app.drive("connected")
            observe_native_capture(app)
            app.page.evaluate("""()=>document.dispatchEvent(new CustomEvent(
              'therapy:voice-start',{detail:{mode:'tap'}}))""")
            app.page.wait_for_function("""() => captureGraph?.ledger
              ? nativeRows.get(nativeGesture)?.policyAdmitted
              : audioTurnOutbox.size===1""", timeout=8000)
            ids = """() => captureGraph?.ledger
              ? [...nativeRows.keys()] : [...audioTurnOutbox.keys()]"""
            before = app.page.evaluate(ids)
            assert len(before) == 1, before
            app.page.evaluate("() => __releaseNativeClock()")
            app.page.wait_for_function(
                "() => __captureClockObservation.outcomes.length>0", timeout=8000
            )
            observed = cast(
                "dict[str,object]", app.page.evaluate("() => __captureClockSnapshot()")
            )
            stalls = cast(
                "list[dict[str,float]]", app.page.evaluate("() => __nativeClockStalls")
            )
            observations = cast(
                "list[dict[str,float]]",
                app.page.evaluate("()=>NativeCaptureClock.forPage().observations"),
            )
            print(
                "SLOW_NATIVE_CLOCK "
                + json.dumps(
                    {"before": before, "stalls": stalls, "observations": observations, **observed}, sort_keys=True
                ),
                flush=True,
            )
            assert len(stalls) == 1, observed
            assert stalls[0]["after"] - stalls[0]["before"] >= stalls[0]["minimumMs"], (
                stalls
            )
            assert len(observations) >= 2, observations
            assert observations[0]["widthUs"] > 90000, observations
            frames = cast("list[dict[str,int]]", observed["frames"])
            assert frames, observed
            assert all(row["samples"] == row["markers"] == 160 for row in frames), (
                observed
            )
            outcomes = cast("list[dict[str,object]]", observed["outcomes"])
            assert outcomes[-1]["ok"] is True, observed
            wait_for_capture_progress(app, turn_id=before[0])
            assert app.page.evaluate(ids) == before, (
                observed
            )
            assert app.page.evaluate(
                "() => captureGraph?.kind==='mstp' && Turn.state==='capturing'"
            ), observed
        finally:
            app.page.evaluate("""()=>{
              window.__releaseNativeClock?.();
              document.dispatchEvent(new CustomEvent('therapy:voice-end',{detail:{cancelled:true}}));
            }""")


def test_a_fresh_native_observation_agrees_with_a_slow_one_on_the_same_page(
    static_page: Page,
) -> None:
    """Refined and fresh native providers agree across separate contexts."""
    static_page.add_script_tag(url="/mic-capture-clock.js")
    result = cast(
        "dict[str,object]",
        static_page.evaluate("""async()=>{
      const create=AudioContext.prototype.createConstantSource;
      const stalls=[];
      AudioContext.prototype.createConstantSource=function(...args){
        const source=Reflect.apply(create,this,args),connect=source.connect;
        source.connect=function(...targets){
          const result=Reflect.apply(connect,this,targets);
          if(this.offset.value===0.125&&stalls.length===0){
            const before=performance.now();
            while(performance.now()-before<100){}
            stalls.push({before,after:performance.now(),minimumMs:100});
          }
          return result;
        };
        return source;
      };
      const observe=async()=>{
        const provider=new NativeCaptureClock.Provider();
        try{return {ok:true,...await provider.ensure(),observations:provider.observations};}
        catch(error){return {ok:false,error:error.message,lowerUs:error.lowerUs,
          upperUs:error.upperUs,widthUs:error.widthUs};}
        finally{await provider.dispose();}
      };
      const slow=await observe(),fresh=await observe();
      return {slow,fresh,stalls,origin:performance.timeOrigin,brands:navigator.userAgentData.brands,
        intersection:{lowerUs:Math.max(slow.lowerUs,fresh.lowerUs),
          upperUs:Math.min(slow.upperUs,fresh.upperUs)}};
    }"""),
    )
    print("FRESH_AFTER_SLOW_CLOCK " + json.dumps(result, sort_keys=True), flush=True)
    slow = cast("dict[str,object]", result["slow"])
    fresh = cast("dict[str,object]", result["fresh"])
    assert slow["ok"] is True, result
    slow_observations = cast("list[dict[str,float]]", slow["observations"])
    assert len(slow_observations) >= 2, result
    stall = cast("list[dict[str,float]]", result["stalls"])
    assert len(stall) == 1, result
    assert stall[0]["after"] - stall[0]["before"] >= 100, result
    # Epoch-double subtraction can round below the bracket by <1 microsecond.
    assert slow_observations[0]["widthUs"] + 1 >= (
        stall[0]["after"] - stall[0]["before"]
    ) * 1000 + 12000, result
    assert fresh["ok"] is True, result
    for provider in [slow, fresh]:
        observations = cast("list[dict[str,float]]", provider["observations"])
        assert provider["lowerUs"] == max(row["lowerUs"] for row in observations), result
        assert provider["upperUs"] == min(row["upperUs"] for row in observations), result
        assert provider["contributors"] == [row["index"] for row in observations], result
        assert cast("float", provider["upperUs"]) - cast("float", provider["lowerUs"]) <= 90000, result
    assert (
        cast("float", fresh["upperUs"]) - cast("float", fresh["lowerUs"]) <= 90_000
    ), result
    intersection = cast("dict[str,float]", result["intersection"])
    assert intersection["lowerUs"] <= intersection["upperUs"], result


@pytest.mark.parametrize("major", [149, 150])
def test_one_coarse_observation_keeps_the_same_operation_open_for_fresh_evidence(
    static_page: Page,
    major: int,
) -> None:
    result = _run(static_page, "wide-once", major)
    print("COARSE_THEN_FRESH_CLOCK " + json.dumps(result, sort_keys=True), flush=True)
    outcome = cast("dict[str,object]", result["outcome"])
    assert outcome["ok"] is True, result
    evidence = cast("dict[str,float]", outcome["evidence"])
    assert evidence["lowerUs"] <= 2_000_000 <= evidence["upperUs"], result
    assert evidence["upperUs"] - evidence["lowerUs"] <= 90_000, result
    counts = cast("dict[str,int]", result["counts"])
    assert counts["frames"] == 2, result
    assert counts["contexts"] == counts["nodes"] == counts["urls"] == 1, result
    events = cast("list[dict[str,object]]", result["events"])
    second_create = next(i for i, row in enumerate(events) if row == {"event": "create", "observation": 2})
    for event in ["cancel", "frame_close", "source_stop", "track_stop"]:
        assert {"event": event, "observation": 1} in events[:second_create], result
    assert evidence["contributors"] == [1, 2], result
    _closed(result)


@pytest.mark.parametrize(
    ("mode", "reason", "frames"),
    [
        ("wide-silent", "capture_clock_signal", 2),
        ("wide-format", "capture_clock_format", 2),
        ("wide-disjoint", "capture_clock_contradictory", 2),
        ("wide-abort-between", "capture_clock_disposed", 1),
        ("wide-cancel-fail", "capture_clock_cleanup", 1),
        ("wide-late-quantum", "capture_clock_quantum", 1),
    ],
)
def test_refinement_stops_at_the_first_revoked_observation(
    static_page: Page, mode: str, reason: str, frames: int
) -> None:
    result = _run(static_page, mode)
    print("REVOKED_CLOCK_OBSERVATION " + json.dumps(result, sort_keys=True), flush=True)
    outcome = cast("dict[str,object]", result["outcome"])
    assert outcome["ok"] is False, result
    assert outcome["error"] == reason, result
    assert outcome.get("lowerUs") is None, result
    assert outcome.get("upperUs") is None, result
    assert cast("dict[str,int]", result["counts"])["frames"] == frames, result
    _closed(result)


@pytest.mark.parametrize("mode", ["wide", "wide-deadline"])
def test_permanent_coarse_evidence_has_one_deadline_and_bounded_observations(
    static_page: Page, mode: str
) -> None:
    result = _run(static_page, mode)
    print("BOUNDED_COARSE_CLOCK " + json.dumps(result, sort_keys=True), flush=True)
    outcome = cast("dict[str,object]", result["outcome"])
    assert outcome["ok"] is False, result
    assert outcome["error"] == "capture_clock_uncertain", result
    counts = cast("dict[str,int]", result["counts"])
    assert counts["frames"] == (3 if mode == "wide-deadline" else 16), result
    assert result["elapsedMs"] == (600 if mode == "wide-deadline" else 3200), result
    assert outcome["widthUs"] == 212000, result
    _closed(result)


def test_a_pending_read_deadline_keeps_prior_valid_coarse_bounds(static_page: Page) -> None:
    result = _run(static_page, "wide-pending")
    print("PENDING_CLOCK_DEADLINE " + json.dumps(result, sort_keys=True), flush=True)
    outcome = cast("dict[str,object]", result["outcome"])
    assert outcome["ok"] is False, result
    assert outcome["error"] == "capture_clock_uncertain", result
    assert outcome["widthUs"] == 212000, result
    counts = cast("dict[str,int]", result["counts"])
    assert counts["tracks"] == 2, result
    assert counts["frames"] == 1, result
    _closed(result)


@pytest.mark.realtime_audio
def test_permanently_stalled_native_observations_export_a_real_coarse_refusal(
    static_page: Page,
) -> None:
    """Keep a real rejection-payload witness after refinement was adopted."""
    static_page.add_script_tag(url="/mic-capture-clock.js")
    result = cast("dict[str,object]", static_page.evaluate("""async()=>{
      const contexts=[],tracks=[],stalls=[];
      const NativeContext=AudioContext,NativeDestination=MediaStreamAudioDestinationNode;
      window.AudioContext=new Proxy(NativeContext,{construct(target,args){
        const context=Reflect.construct(target,args,target);contexts.push(context);
        const create=context.createConstantSource;
        context.createConstantSource=function(...args){
          const source=Reflect.apply(create,this,args),connect=source.connect;
          source.connect=function(...targets){
            const result=Reflect.apply(connect,this,targets),before=performance.now();
            while(performance.now()-before<100){}
            stalls.push({before,after:performance.now()});return result;
          };return source;
        };return context;
      }});
      window.MediaStreamAudioDestinationNode=new Proxy(NativeDestination,{construct(target,args){
        const destination=Reflect.construct(target,args,target);
        tracks.push(...destination.stream.getTracks());return destination;
      }});
      const provider=new NativeCaptureClock.Provider();let outcome;
      try{outcome={ok:true,evidence:await provider.ensure()};}
      catch(error){outcome={ok:false,error:error.message,lowerUs:error.lowerUs,
        upperUs:error.upperUs,widthUs:error.widthUs,contributors:error.contributors};}
      finally{await provider.dispose();}
      return {outcome,observations:provider.observations,stalls,
        contexts:contexts.map(c=>c.state),tracks:tracks.map(t=>t.readyState)};
    }"""))
    print("PERMANENT_NATIVE_COARSE " + json.dumps(result, sort_keys=True), flush=True)
    outcome = cast("dict[str,object]", result["outcome"])
    assert outcome["ok"] is False, result
    assert outcome["error"] == "capture_clock_uncertain", result
    assert cast("float", outcome["widthUs"]) > 90000, result
    observations = cast("list[dict[str,float]]", result["observations"])
    assert len(observations) == 16, result
    assert outcome["contributors"] == list(range(1, 17)), result
    assert outcome["lowerUs"] == max(row["lowerUs"] for row in observations), result
    assert outcome["upperUs"] == min(row["upperUs"] for row in observations), result
    assert cast("float", outcome["lowerUs"]) <= cast("float", outcome["upperUs"]), result
    stalls = cast("list[dict[str,float]]", result["stalls"])
    assert len(stalls) == 16, result
    assert all(row["after"] - row["before"] >= 100 for row in stalls), result
    assert result["contexts"] == ["closed"], result
    assert result["tracks"] == ["ended"] * 16, result


def test_three_sequential_destinations_share_one_native_context_clock(
    static_page: Page,
) -> None:
    result = cast(
        "dict[str,object]",
        static_page.evaluate("""async()=>{
      const rows=[],errors=[],quantums=[];
      const began=performance.now(),deadline=began+8000;
      const bounded=promise=>new Promise((resolve,reject)=>{
        const timer=setTimeout(()=>reject(new Error('capability_deadline')),
          Math.max(1,deadline-performance.now()));
        Promise.resolve(promise).then(value=>{clearTimeout(timer);resolve(value);},
          error=>{clearTimeout(timer);reject(error);});
      });
      const context=new AudioContext({sampleRate:16000});
      let node,url;
      try{
        url=URL.createObjectURL(new Blob([`
          class ClockPhase extends AudioWorkletProcessor {
            process(_input,output){
              this.port.postMessage({frames:output[0][0].length,rate:sampleRate});
              return true;
            }
          };registerProcessor('clock-phase',ClockPhase);`],{type:'text/javascript'}));
        await bounded(context.audioWorklet.addModule(url));
        let quantumReady;
        const quantum=new Promise(resolve=>{quantumReady=resolve;});
        node=new AudioWorkletNode(context,'clock-phase');
        node.port.onmessage=({data})=>{quantums.push(data);quantumReady();};
        node.connect(context.destination);
        await bounded(context.resume());await bounded(quantum);
        for(let i=0;i<3;i++){
          const destination=new MediaStreamAudioDestinationNode(context,{channelCount:1});
          const track=destination.stream.getAudioTracks()[0];
          const source=context.createConstantSource();source.offset.value=0.125;
          let reader,first,frame;
          const row={index:i,contextTime:context.currentTime,trackId:track.id};rows.push(row);
          try{
            reader=new MediaStreamTrackProcessor({track,maxBufferSize:1000}).readable.getReader();
            first=reader.read().then(packet=>{if(!packet.done)frame=packet.value;return packet;});
            source.start();
            row.beforeMs=performance.timeOrigin+performance.now();
            source.connect(destination);
            const packet=await bounded(first);
            row.afterMs=performance.timeOrigin+performance.now();
            if(packet.done)throw new Error('unexpected_eof');
            const pcm=new Float32Array(frame.numberOfFrames);
            frame.copyTo(pcm,{planeIndex:0,format:'f32-planar'});
            Object.assign(row,{timestampUs:frame.timestamp,durationUs:frame.duration,
              rate:frame.sampleRate,samples:pcm.length,markers:pcm.filter(v=>v===0.125).length,
              zeros:pcm.filter(v=>v===0).length,
              lowerUs:row.beforeMs*1000-frame.timestamp-11000,
              upperUs:row.afterMs*1000-frame.timestamp+1000});
          }finally{
            if(reader)await reader.cancel();
            if(first)await first;
            if(frame){frame.close();row.frameClosed=true;}
            source.stop();source.disconnect();track.stop();destination.disconnect();
            row.trackState=track.readyState;
          }
        }
      }catch(error){errors.push(String(error.message));}
      finally{
        if(node){node.port.onmessage=null;node.disconnect();}
        if(url)URL.revokeObjectURL(url);
        await context.close();
      }
      return {rows,errors,quantums,contextState:context.state,
        elapsedMs:performance.now()-began,limitMs:8000,
        intersection:{lowerUs:Math.max(...rows.map(r=>r.lowerUs)),
          upperUs:Math.min(...rows.map(r=>r.upperUs))}};
    }"""),
    )
    print(
        "SEQUENTIAL_NATIVE_DESTINATIONS " + json.dumps(result, sort_keys=True),
        flush=True,
    )
    assert result["errors"] == [], result
    rows = cast("list[dict[str,object]]", result["rows"])
    assert len(rows) == 3, result
    assert len({row["trackId"] for row in rows}) == 3, result
    for row in rows:
        assert row["rate"] == 16_000, result
        assert row["samples"] == row["markers"] == 160, result
        assert row["durationUs"] == 10_000, result
        assert row["frameClosed"] is True, result
        assert row["trackState"] == "ended", result
    quantums = cast("list[dict[str,int]]", result["quantums"])
    assert quantums, result
    assert all(row == {"frames": 128, "rate": 16000} for row in quantums), result
    intersection = cast("dict[str,float]", result["intersection"])
    assert intersection["lowerUs"] <= intersection["upperUs"], result
    assert result["contextState"] == "closed", result
    assert cast("float", result["elapsedMs"]) <= cast("float", result["limitMs"]), (
        result
    )


def test_fake_destinations_wait_for_their_own_source_connection(
    static_page: Page,
) -> None:
    result = cast(
        "dict[str,object]",
        static_page.evaluate(
            """async()=>{
      const mode='success',major=149;
    """
            + _FAKE
            + """
      const rows=[];
      for(let i=0;i<2;i++){
        const destination=new env.MediaStreamAudioDestinationNode();
        const source=new env.AudioContext().createConstantSource();
        const reader=new env.MediaStreamTrackProcessor({track:destination.stream.getAudioTracks()[0]})
          .readable.getReader();
        const before=counts.frames;
        const pending=reader.read();
        await Promise.resolve();await Promise.resolve();
        const beforeConnect=counts.frames;
        source.connect(destination);
        const packet=await pending;
        const samples=new Float32Array(160);packet.value.copyTo(samples);
        rows.push({before,beforeConnect,after:counts.frames,markers:samples.filter(v=>v===0.125).length});
        packet.value.close();await reader.cancel();source.stop();
        destination.stream.getAudioTracks()[0].stop();
      }
      return {rows};
        }"""
        ),
    )
    print("FAKE_CONNECTION_CAUSALITY " + json.dumps(result, sort_keys=True), flush=True)
    rows = cast("list[dict[str,int]]", result["rows"])
    assert len(rows) == 2, result
    for row in rows:
        assert row["beforeConnect"] == row["before"], result
        assert row["after"] == row["before"] + 1, result
        assert row["markers"] == 160, result


@pytest.mark.parametrize(
    ("mode", "reason"),
    [
        ("quantum-cleanup", "capture_clock_quantum"),
        ("wide-quantum-cleanup", "capture_clock_quantum"),
        ("abort-cleanup", "capture_clock_disposed"),
        ("wide-cancel-fail", "capture_clock_cleanup"),
    ],
)
def test_terminal_cleanup_cannot_publish_or_authorize_coarse_recovery(
    static_page: Page,
    mode: str,
    reason: str,
) -> None:
    result = _run(static_page, mode)
    print("TERMINAL_CLOCK_PROVENANCE " + json.dumps(result, sort_keys=True), flush=True)
    outcome = cast("dict[str,object]", result["outcome"])
    if "quantum" in mode:
        assert any(
            row["event"] == "invalid_quantum_delivered"
            for row in cast("list[dict[str,object]]", result["events"])
        ), result
    assert outcome["ok"] is False, result
    assert outcome["error"] == reason, result
    assert outcome.get("lowerUs") is None, result
    assert outcome.get("upperUs") is None, result
    _closed(result)


@pytest.mark.realtime_audio
@pytest.mark.parametrize("placement", ["symmetric", "lower", "upper"])
def test_a_terminal_coarse_clock_keeps_known_speech_as_an_uncertain_draft(
    app: AppHarness,
    placement: str,
) -> None:
    """Native PCM proves content/fate; pure recovery tests prove inward bounds.

    A closed independent provider supplies valid coarse bounds at the shared
    provider rejection seam. Acquisition retry cannot erase this terminal case.
    """
    app.page.add_init_script("""(() => {
      window.__clockRecoveryLevels=[];
      window.__clockRecoveryRetired=new WeakSet();
      const Native=window.Worker;
      window.Worker=new Proxy(Native,{construct(target,args){
        const worker=Reflect.construct(target,args,target);
        const terminate=worker.terminate.bind(worker);
        worker.terminate=()=>{__clockRecoveryRetired.add(worker);terminate();};
        worker.addEventListener('message',({data})=>{
          const reading=data?.type==='effect'?data.effect:data;
          if(typeof reading?.level==='number')window.__clockRecoveryLevels.push({
            level:reading.level,source:reading.source,at:performance.now(),
            timestampUs:reading.readThroughUs??reading.timestampUs});
        });
        return worker;
      }});
    })()""")
    open_ramp_microphone(app)
    measured = app.page.evaluate("""async placement=>{
      const independent=new NativeCaptureClock.Provider();
      const narrow=await independent.ensure();await independent.dispose();
      const width=narrow.upperUs-narrow.lowerUs;
      const lowerUs=placement==='lower'?narrow.lowerUs:placement==='upper'?
        narrow.upperUs-160000:narrow.lowerUs-(160000-width)/2;
      const bounds={lowerUs,upperUs:lowerUs+160000,widthUs:160000};
      let release;const gate=new Promise(resolve=>{release=resolve;});
      window.__releaseNativeClock=release;
      NativeCaptureClock.Provider.prototype.measure=function(){
        return gate.then(()=>{throw Object.assign(new Error('capture_clock_uncertain'),bounds);});
      };
      return {narrow,bounds,contextClosed:independent.context===null};
    }""", placement)
    with capture_clock_observation(app, "coarse_clock_known_speech"):
        try:
            app.start_conversation()
            app.open_channel()
            app.drive("connected")
            baseline = app.page.evaluate("() => __clockRecoveryLevels.length")
            app.page.evaluate("""()=>document.dispatchEvent(new CustomEvent(
              'therapy:voice-start',{detail:{mode:'hold'}}))""")
            ledger = app.page.evaluate("() => !!captureGraph?.ledger") is True
            if ledger:
                app.page.wait_for_function(
                    "() => nativeRows.get(nativeGesture)?.policyAdmitted", timeout=8000
                )
                turn_id = app.page.evaluate("""() => {
                  window.__coarseClockWorker=captureGraph.worker;
                  return nativeGesture;
                }""")
            else:
                app.page.wait_for_function("() => audioTurnOutbox.size===1", timeout=8000)
                turn_id = app.page.evaluate("() => [...audioTurnOutbox.keys()][0]")
            app.page.wait_for_function(
                "n => __clockRecoveryLevels.length>=n+6", arg=baseline, timeout=8000
            )
            play(app, 8000, 0)
            app.page.wait_for_function(
                """() => {
              const rows=__clockRecoveryLevels;
              return rows.some(row=>row.level>0.01)
                && rows.slice(-4).length===4 && rows.slice(-4).every(row=>row.level===0);
            }""",
                timeout=8000,
            )
            received = app.page.evaluate("() => __clockRecoveryLevels")
            app.page.evaluate("() => __releaseNativeClock()")
            app.page.wait_for_function(
                "() => __captureClockObservation.outcomes.length>0", timeout=8000
            )
            if ledger:
                app.page.wait_for_function(
                    "id => !nativeRows.has(id) && __clockRecoveryRetired.has(__coarseClockWorker)",
                    arg=turn_id,
                    timeout=8000,
                )
            else:
                app.page.wait_for_function(
                    "id => !audioTurnOutbox.has(id)", arg=turn_id, timeout=8000
                )
                app.page.wait_for_function("()=>captureRecoveryGraphs.size===0", timeout=4000)
            observed = cast(
                "dict[str,object]", app.page.evaluate("() => __captureClockSnapshot()")
            )
            drafts = cast(
                "dict[str,dict[str,object]]",
                app.page.evaluate("""ledger=>ledger?Object.fromEntries(
              captureRecoveryStore.items().map(({record})=>[record.id,{
                pcm:Array.from(record.effect.pcm??[]),
                unconfirmed:['unsent-incomplete','unsent-partial'].includes(record.effect.disposition),
                sessionId:record.session}])):Object.fromEntries(
              [...unsentAudioTurnDrafts].map(([id,draft])=>[id,{pcm:Array.from(draft.record.pcm),
                unconfirmed:draft.record.capture_unconfirmed,sessionId:draft.record.session_id}]))""",
                    ledger,
                ),
            )
            print(
                "COARSE_CLOCK_RECOVERY "
                + json.dumps(
                    {
                        "turn": turn_id,
                        "independent": measured,
                        "placement": placement,
                        "levels": received,
                        "draftSamples": {
                            key: len(cast("list[int]", value["pcm"]))
                            for key, value in drafts.items()
                        },
                        "coarseEligibilityCeilingUs": 180000,
                        "publishedWidthCeilingUs": 90000,
                        **observed,
                    },
                    sort_keys=True,
                ),
                flush=True,
            )
            outcomes = cast("list[dict[str,object]]", observed["outcomes"])
            assert outcomes[-1]["error"] == "capture_clock_uncertain", observed
            assert 90_000 < cast("float", outcomes[-1]["widthUs"]) <= 180_000, observed
            assert measured["contextClosed"] is True, measured
            assert turn_id in drafts, {
                "turn": turn_id,
                "drafts": drafts,
                "observed": observed,
            }
            assert drafts[turn_id]["unconfirmed"] is True, drafts
            assert drafts[turn_id]["sessionId"] == "test-session", drafts
            assert_whole_ramp(cast("list[int]", drafts[turn_id]["pcm"]), 0, 8000)
            frames = [
                m
                for m in app.sent()
                if m.get("type") == "audio_turn" and m.get("turn_id") == turn_id
            ]
            if ledger:
                # The ordered dispatcher releases its metadata-only slot with
                # the next-sequence empty close. No recording has been sent.
                assert [(m["phase"], m["seq"]) for m in frames] == [("begin", 0), ("end", 1)]
                assert all("pcm" not in m for m in frames), frames
                assert app.page.evaluate("id => !audioTurnOutbox.has(id)", turn_id)
            else:
                assert [m["phase"] for m in frames] == ["begin"], frames
        finally:
            app.page.evaluate("""()=>{
              window.__releaseNativeClock?.();
              document.dispatchEvent(new CustomEvent('therapy:voice-end',{detail:{cancelled:true}}));
            }""")
