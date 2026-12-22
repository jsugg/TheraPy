"""Terminal capture recovery parks identity before awaiting the old worker."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import cast

import pytest
from playwright.sync_api import Route

from tests.suites.dom.harness import WORKLET_ONLY, AppHarness
from tests.suites.dom.ledger_diag import install_ledger_diag
from tests.suites.dom.ramp_microphone import (
    ask_for_relay_clock,
    go_live,
    open_ramp_microphone,
    wait_for_phase,
    wire_turns,
)
from tests.suites.dom.render_relay import RENDER_RELAY, frame_turn_input
from tests.suites.dom.sender_stability import (
    observe_native_microphone_clones,
    restore_hands_free_vad,
    silence_hands_free_vad,
)
from tests.suites.dom.test_capture_graph_failure_recovery import (
    _Deliveries,  # pyright: ignore[reportPrivateUsage]
    _spy_on_retained_drafts,  # pyright: ignore[reportPrivateUsage]
)
from tests.suites.dom.worklet_capture import connect_worklet_ramp, open_worklet_ramp

pytestmark = pytest.mark.dom

_NATIVE_WORKER = Path(__file__).parents[3] / "src/therapy/server/static/capture-v62/mic-capture-worker.js"
_HOLD_RECOVERY_RESULTS = """
// The capture core posts each effect as one message, or, with PCM, as effect-start, pcm packets
// it waits on, and effect-end. A draft or not-recorded result is held whole until the test
// delivers it; its packets are acknowledged here so later effects keep flowing.
const emitRecovery = self.postMessage.bind(self);
const handleRecoveryMessage = self.onmessage;
const heldTransfers = new Map();
const heldRecovery = [];
const recoveryResult = effect => effect?.type === 'draft' || effect?.type === 'not-recorded';
self.postMessage = (message, transfer) => {
  if ((message?.type === 'effect' || message?.type === 'effect-start') && recoveryResult(message.effect)) {
    const packets = [[message, transfer]];
    if (message.type === 'effect-start') heldTransfers.set(message.id, packets);
    heldRecovery.push(packets);
    emitRecovery({type:'test-recovery-ready',id:message.effect.id});
    return;
  }
  const packets = heldTransfers.get(message?.id);
  if (packets && (message.type === 'pcm' || message.type === 'effect-end')) {
    packets.push([message, transfer]);
    if (message.type === 'pcm') {
      queueMicrotask(() => handleRecoveryMessage.call(self, {data: {type: 'pcm-accepted', id: message.id}}));
    } else heldTransfers.delete(message.id);
    return;
  }
  emitRecovery(message, transfer);
};
self.onmessage = event => {
  if (event.data.type === 'test-deliver-recovery') {
    for (const packets of heldRecovery.splice(0)) for (const [message, transfer] of packets) emitRecovery(message, transfer);
  } else if (event.data.type === 'test-deliver-malformed-recovery') {
    const id=999999;
    emitRecovery({type:'effect-start',id,effect:{
      type:'draft',id:event.data.id,pcm:{length:1},
    }});
    emitRecovery({type:'effect-end',id});
  } else handleRecoveryMessage.call(self,event);
};
"""


def _open_with_held_native_drafts(app: AppHarness) -> _Deliveries:
    def route_with_held_drafts(route: Route) -> None:
        route.fulfill(
            content_type="application/javascript",
            body=_NATIVE_WORKER.read_text() + _HOLD_RECOVERY_RESULTS,
        )

    app.page.context.route("**/capture-v62/mic-capture-worker.js", route_with_held_drafts)
    app.reopen()
    observe_native_microphone_clones(app)
    deliveries = _Deliveries(app)
    _open(app)
    return deliveries


def _open(app: AppHarness) -> None:
    app.page.evaluate("""()=>{
      NativeCaptureClock.Provider.prototype.measure=function(){
        return new Promise((resolve,reject)=>{
          window.__rejectParkedClock=()=>reject(new Error('capture_clock_timeout'));
          this.abortController.signal.addEventListener('abort',
            ()=>reject(new Error('capture_clock_disposed')),{once:true});
        });
      };
      const post=Worker.prototype.postMessage;
      Worker.prototype.postMessage=function(message,...rest){
        if(message?.type==='attach')window.__parkedFrameAnchor=message.frameAnchor;
        return post.call(this,message,...rest);
      };
    }""")
    app.start_conversation()
    app.open_channel()
    app.drive("connected")
    app.page.wait_for_function(
        "()=>captureGraph?.kind==='mstp' && captureSource!==null", timeout=8000
    )
    ask_for_relay_clock(app)
    app.page.wait_for_function("()=>typeof __rejectParkedClock==='function'", timeout=8000)
    _observe_parked_graph(app)


def _observe_parked_graph(app: AppHarness) -> None:
    _spy_on_retained_drafts(app)
    app.page.evaluate("""() => {
      const graph=window.__parkedGraph=captureGraph;
      window.__parkedResponse=[];
      window.__parkedStates=[];
      window.__parkedLevels=0;
      window.__parkedSound=false;
      window.__parkedTerminated=false;
      window.__parkedEffects={};
      window.__parkedFailures=[];
      const notice=window.showAudioTurnCaptureFailedNotice;
      window.showAudioTurnCaptureFailedNotice=(...args)=>{
        __parkedFailures.push(new Error().stack.split('\\n').slice(2,4).map(l=>l.trim()).join(' < '));
        return notice(...args);
      };
      Turn.subscribe(state=>__parkedStates.push(state));
      const terminate=graph.worker.terminate.bind(graph.worker);
      graph.worker.terminate=()=>{
        window.__parkedTerminated=true;
        return terminate();
      };
      graph.worker.addEventListener('message',({data})=>{
        if(data.type==='effect' && data.effect.type==='level') {
          window.__parkedLevels++;
          window.__parkedSound||=data.effect.level>0;
          window.__parkedLastRead=data.effect;
        }
        else if(data.type==='test-recovery-ready') window.__parkedResponse.push(data.id);
        if((data.type==='effect' || data.type==='effect-start') && data.effect.id!==undefined) {
          const {type,reason,disposition}=data.effect;
          (__parkedEffects[data.effect.id]??=[]).push([type,reason,disposition].filter(Boolean).join(':'));
        }
      });
      const channel=window.__rtc.channel();
      const send=channel.send.bind(channel);
      channel.send=raw=>{
        const message=JSON.parse(raw);
        const result=send(raw);
        if (message.type==='audio_turn' && message.phase==='end' && message.seq===1) {
          setTimeout(()=>window.__rtc.deliver({type:'audio_turn_ack',
            status:'rejected',reason:'empty',turn_id:message.turn_id}),0);
        }
        return result;
      };
      window.__deliverParked=()=>graph.worker.postMessage({type:'test-deliver-recovery'});
    }""")


def _press_native(app: AppHarness) -> str:
    app.page.evaluate("""()=>document.dispatchEvent(new CustomEvent('therapy:voice-start',
      {detail:{mode:'hold'}}))""")
    app.page.wait_for_function("() => nativeRows.get(nativeGesture)?.policyAdmitted", timeout=4000)
    return cast("str", app.page.evaluate("() => nativeGesture"))


def _end(app: AppHarness, *, cancelled: bool = False) -> None:
    app.page.evaluate(
        """cancelled=>document.dispatchEvent(new CustomEvent('therapy:voice-end',
      {detail:{cancelled}}))""",
        cancelled,
    )


def _state(app: AppHarness) -> dict[str, object]:
    result = cast(
        "dict[str,object]",
        app.page.evaluate("""()=>({
      outbox:[...audioTurnOutbox.keys()],unresolved:unresolvedAudioTurnCount(),
      states:__parkedStates,drafts:__parkedGraph.ledger
        ? __retained.filter(({kept,type})=>kept && type==='draft').map((draft)=>({id:draft.id,
          session:draft.session,unconfirmed:draft.disposition!=='unsent-complete',
          samples:draft.pcm.length}))
        : [...unsentAudioTurnDrafts].map(([id,d])=>({
        id,session:d.record.session_id,unconfirmed:d.record.capture_unconfirmed,
        samples:d.record.pcm.length})),turn:Turn.state,
      closed:__parkedGraph.ledger ? window.__parkedTerminated : __parkedGraph.closing,
      failedNotice:!!document.querySelector('[data-voice-capture-failed]'),
      phases:(window.__rtc.channel()?.sent??[]).map(JSON.parse)
        .filter(m=>m.type==='audio_turn').map(m=>({id:m.turn_id,phase:m.phase}))})"""),
    )
    print("PARKED_RECOVERY_STATE " + json.dumps(result, sort_keys=True), flush=True)
    return result


def _diagnosis(app: AppHarness, turn_id: str) -> dict[str, object]:
    result = cast(
        "dict[str,object]",
        app.page.evaluate(
            """id=>({failureCalls:__parkedFailures,turnState:Turn.state,
          lastEffect:(__parkedEffects[id]??[]).at(-1)??null,effects:__parkedEffects[id]??[]})""",
            turn_id,
        ),
    )
    print("PARKED_RECOVERY_DIAGNOSIS " + json.dumps(result, sort_keys=True), flush=True)
    return result


def _wait_until_let_go(app: AppHarness, deliveries: _Deliveries, posted: list[str]) -> None:
    """The outbox sends each released turn once and drops the rest; no card is drawn for any."""
    app.page.wait_for_function("() => captureRecoveryStore.items().length === 0", timeout=5000)
    app.page.wait_for_timeout(300)
    assert [path.rsplit("/", 1)[-1] for path, _ in deliveries.posted] == posted, deliveries.posted
    assert app.page.locator("[data-voice-unsent]").count() == 0


def _wait_for_parked_sound(app: AppHarness) -> None:
    """Push-to-talk opens the microphone at the press, and a turn of zeros alone is not kept."""
    app.page.wait_for_function("() => window.__parkedLevels>=6 && window.__parkedSound", timeout=4000)


def _reject_native_clock_and_wait_for_drafts(app: AppHarness, ids: list[str]) -> None:
    _wait_for_parked_sound(app)
    app.page.evaluate("() => window.__rejectParkedClock()")
    app.page.wait_for_function("ids => ids.every(id=>window.__parkedResponse.includes(id))",
                               arg=ids, timeout=5000)


def _assert_native_draft_wire(app: AppHarness, turn_id: str) -> None:
    messages = [m for m in app.sent_on_every_peer() if m.get("type") == "audio_turn"]
    assert [(m["turn_id"], m["phase"], m["seq"]) for m in messages] == [
        (turn_id, "begin", 0), (turn_id, "end", 1),
    ], messages
    assert all("pcm" not in m for m in messages), messages


# Needs the track processor: `_open` parks the turn on a refused `NativeCaptureClock` measure, which only its graph leases.
@pytest.mark.mstp
@pytest.mark.parametrize(
    "ending",
    [
        "reply",
        "release",
        "cancel",
        "close",
        "worker-error",
        "lifecycle",
        "timeout",
        "foreign",
        "cancel-after-reply",
        "malformed",
    ],
)
def test_parked_recovery_cannot_send_or_resurrect_a_retired_gesture(
    app: AppHarness, ending: str
) -> None:
    deliveries = _open_with_held_native_drafts(app)
    turn = _press_native(app)
    try:
        _reject_native_clock_and_wait_for_drafts(app, [turn])
        parked = _state(app)
        assert parked["outbox"] == [], parked
        assert parked["drafts"] == [], parked
        assert parked["turn"] == "idle", parked
        assert parked["closed"] is False, parked
        assert parked["unresolved"] == 1, parked
        assert "capturing" in cast("list[str]", parked["states"]), parked
        assert "sending" not in cast("list[str]", parked["states"]), parked
        if ending in {"release", "cancel"}:
            _end(app, cancelled=ending == "cancel")
        if ending == "foreign":
            app.page.evaluate("""() => __parkedGraph.worker.dispatchEvent(
                new MessageEvent('message',{data:{type:'effect-end',id:999999}}))""")
            foreign = _state(app)
            assert foreign["closed"] is False, foreign
            assert foreign["drafts"] == [], foreign
        if ending == "lifecycle":
            app.page.evaluate("""() => {
              releaseVoiceCaptureForEndedConversation();
              setOpenSession('replacement-conversation');
            }""")
        if ending in {"close","worker-error","timeout","malformed"}:
            if ending == "close":
                app.page.evaluate("() => window.__parkedGraph.close()")
            elif ending == "worker-error":
                app.page.evaluate("""() => __parkedGraph.worker.dispatchEvent(new ErrorEvent('error'))""")
            elif ending == "malformed":
                app.page.evaluate("""id => __parkedGraph.worker.postMessage({
                  type:'test-deliver-malformed-recovery',id,
                })""", turn)
            app.page.wait_for_function("""id => window.__parkedTerminated && !nativeRows.has(id)""",
                                       arg=turn, timeout=14_000 if ending == "timeout" else 4000)
            app.page.evaluate("() => window.__deliverParked()")
            state = _state(app)
            assert state["outbox"] == [], state
            assert not any(d["samples"] for d in cast("list[dict[str, object]]", state["drafts"])), state
            assert state["unresolved"] == 0, state
            _assert_native_draft_wire(app, turn)
            _wait_until_let_go(app, deliveries, [])
            return
        app.page.evaluate("() => window.__deliverParked()")
        app.page.wait_for_function("() => window.__parkedTerminated", timeout=3000)
        state = _state(app)
        drafts = cast("list[dict[str,object]]", state["drafts"])
        if ending != "cancel":
            assert len(drafts) == 1, (state, _diagnosis(app, turn))
            assert drafts[0]["id"] == turn, state
            assert drafts[0]["session"] == "test-session", state
            assert drafts[0]["unconfirmed"] is True, state
            assert cast("int", drafts[0]["samples"]) > 0, state
        if ending == "cancel":
            assert drafts == [], state
        if ending == "cancel-after-reply":
            _end(app, cancelled=True)
        if ending == "lifecycle":
            app.page.evaluate("() => setOpenSession('test-session')")
        _wait_until_let_go(app, deliveries, [])
        assert _state(app)["outbox"] == [], state
        _assert_native_draft_wire(app, turn)
    finally:
        _end(app, cancelled=True)
        app.page.evaluate("() => window.__parkedGraph.close()")


# Needs the track processor: `_open` parks the turn on a refused `NativeCaptureClock` measure, which only its graph leases.
@pytest.mark.mstp
def test_stopping_and_current_turns_are_parked_in_original_order(
    app: AppHarness,
) -> None:
    deliveries = _open_with_held_native_drafts(app)
    first = _press_native(app)
    try:
        _wait_for_parked_sound(app)
        _end(app)
        app.page.evaluate("() => { window.__parkedLevels=0; }")
        second = _press_native(app)
        _reject_native_clock_and_wait_for_drafts(app, [first, second])
        assert app.page.evaluate("() => window.__parkedResponse") == [first, second]
        assert _state(app)["outbox"] == []
        app.page.evaluate("() => window.__deliverParked()")
        app.page.wait_for_function("() => window.__parkedTerminated", timeout=3000)
        state = _state(app)
        drafts = cast("list[dict[str,object]]", state["drafts"])
        assert [d["id"] for d in drafts] == [first, second], state
        assert all(cast("int", d["samples"]) > 0 and d["unconfirmed"] for d in drafts), state
        assert not any(m.get("phase") == "chunk" for m in app.sent_on_every_peer())
        _wait_until_let_go(app, deliveries, [first])
    finally:
        _end(app, cancelled=True)
        app.page.evaluate("() => window.__parkedGraph.close()")


# Needs the track processor: `_open` parks the turn on a refused `NativeCaptureClock` measure, which only its graph leases.
@pytest.mark.mstp
def test_a_recovery_reply_cannot_finish_a_new_worklet_gesture(app: AppHarness) -> None:
    deliveries = _open_with_held_native_drafts(app)
    first = _press_native(app)
    try:
        _reject_native_clock_and_wait_for_drafts(app, [first])
        _end(app)
        app.page.wait_for_function("""() => captureGraph?.kind==='worklet' && captureSource !== null""",
                                   timeout=5000)
        # The worklet graph is a ledger graph too: its press is a native gesture.
        second = _press_native(app)
        assert first != second
        app.page.evaluate("() => window.__deliverParked()")
        app.page.wait_for_function("() => window.__parkedTerminated", timeout=3000)
        state = _state(app)
        live = app.page.evaluate(
            """(id) => nativeGesture === id && nativeRows.get(id)?.graph === captureGraph
                && nativeRows.get(id)?.ended === false""",
            second,
        )
        assert state["turn"] == "capturing", state
        assert live is True, state
        assert [d["id"] for d in cast("list[dict[str,object]]", state["drafts"])] == [first], state
        _wait_until_let_go(app, deliveries, [])
    finally:
        _end(app, cancelled=True)
        app.page.evaluate("() => window.__parkedGraph.close()")


# Needs the track processor: `_open` parks the turn on a refused `NativeCaptureClock` measure, which only its graph leases.
@pytest.mark.mstp
def test_hands_free_recovery_excludes_idle_before_its_preroll_cap(app: AppHarness) -> None:
    deliveries = _open_with_held_native_drafts(app)
    silence_hands_free_vad(app)
    try:
        app.page.click("#hands-free")
        app.page.wait_for_function("() => !pushToTalk && window.__parkedLevels>=20", timeout=5000)
        app.page.evaluate("""() => {
          window.__handsFreeAdmissionAt=performance.now()-100;
          const {source,readThroughUs:nativeUs}=window.__parkedLastRead;
          // The edge is a sample index: what the graph has rendered since its source was attached,
          // less 100 ms the worker may not have read yet.
          const rendered=Math.floor(__parkedGraph.ledger.renderContext.currentTime*16000);
          const sample=rendered-window.__parkedFrameAnchor-1600;
          window.__parkedLevels=0;
          __parkedGraph.worker.dispatchEvent(new MessageEvent('message',{data:{
            type:'effect',effect:{type:'detector',source,sample,nativeUs,edge:'onset'},
          }}));
        }""")
        app.page.wait_for_function("""() => nativeRows.get(nativeGesture)?.policyAdmitted
          && nativeRows.get(nativeGesture)?.mode==='hands-free'""", timeout=3000)
        turn = cast("str", app.page.evaluate("() => nativeGesture"))
    finally:
        restore_hands_free_vad(app)
    try:
        _reject_native_clock_and_wait_for_drafts(app, [turn])
        elapsed = cast("float", app.page.evaluate("() => performance.now()-__handsFreeAdmissionAt"))
        app.page.evaluate("() => window.__deliverParked()")
        app.page.wait_for_function("() => window.__parkedTerminated", timeout=3000)
        state = _state(app)
        drafts = cast("list[dict[str, object]]", state["drafts"])
        assert len(drafts) == 1, state
        assert drafts[0]["id"] == turn, state
        assert 0 < cast("int", drafts[0]["samples"]) <= (elapsed + 400) * 16, state
        _assert_native_draft_wire(app, turn)
        _wait_until_let_go(app, deliveries, [])
    finally:
        app.page.evaluate("() => window.__parkedGraph.close()")


# Needs the track processor: `_open` parks the turn on a refused `NativeCaptureClock` measure, which only its graph leases.
@pytest.mark.mstp
def test_an_empty_ended_source_cannot_discard_an_older_live_turn(app: AppHarness) -> None:
    deliveries = _open_with_held_native_drafts(app)
    first = _press_native(app)
    try:
        _wait_for_parked_sound(app)
        _end(app)
        app.page.evaluate("""()=>{
          const ended=micTrack.clone();ended.stop();
          attachCaptureSource(new MediaStream([ended]));
        }""")
        second = _press_native(app)
        assert first != second
        _reject_native_clock_and_wait_for_drafts(app, [first, second])
        app.page.evaluate("() => window.__deliverParked()")
        app.page.wait_for_function("() => window.__parkedTerminated", timeout=3000)
        state = _state(app)
        drafts = cast("list[dict[str, object]]", state["drafts"])
        # The live microphone stays under the released turn, so the second press records too.
        assert [d["id"] for d in drafts] == [first, second], state
        assert cast("int", drafts[0]["samples"]) > 0, state
        assert state["outbox"] == [], state
        assert not any(m.get("phase") == "chunk" for m in app.sent_on_every_peer())
        _wait_until_let_go(app, deliveries, [first])
    finally:
        _end(app, cancelled=True)
        app.page.evaluate("() => window.__parkedGraph.close()")


# Needs the track processor: `_open` parks the turn on a refused `NativeCaptureClock` measure, which only its graph leases.
@pytest.mark.mstp
def test_recovery_retires_sending_when_only_a_stopped_turn_is_parked(app: AppHarness) -> None:
    deliveries = _open_with_held_native_drafts(app)
    turn = _press_native(app)
    try:
        _wait_for_parked_sound(app)
        _end(app)
        assert _state(app)["turn"] == "sending"
        _reject_native_clock_and_wait_for_drafts(app, [turn])
        assert _state(app)["turn"] == "idle"
        app.page.evaluate("() => window.__deliverParked()")
        app.page.wait_for_function("() => window.__parkedTerminated", timeout=3000)
        state = _state(app)
        assert state["turn"] == "idle", state
        drafts = cast("list[dict[str, object]]", state["drafts"])
        assert [d["id"] for d in drafts] == [turn], state
        assert cast("int", drafts[0]["samples"]) > 0, state
        _assert_native_draft_wire(app, turn)
        _wait_until_let_go(app, deliveries, [turn])
    finally:
        _end(app, cancelled=True)
        app.page.evaluate("() => window.__parkedGraph.close()")


@WORKLET_ONLY
@pytest.mark.parametrize(
    "ending",
    [
        "reply",
        "release",
        "cancel",
        "close",
        "worker-error",
        "lifecycle",
        "timeout",
        "foreign",
        "cancel-after-reply",
        "malformed",
    ],
)
def test_worklet_parked_recovery_cannot_send_or_resurrect_a_retired_gesture(
    app: AppHarness, ending: str
) -> None:
    _open_with_held_render_drafts(app)
    turn = _press_native(app)
    try:
        _fail_render_and_wait_for_drafts(app, [turn])
        parked = _state(app)
        assert parked["outbox"] == [], parked
        assert parked["drafts"] == [], parked
        assert parked["turn"] == "idle", parked
        assert parked["closed"] is False, parked
        assert parked["unresolved"] == 1, parked
        assert "capturing" in cast("list[str]", parked["states"]), parked
        assert "sending" not in cast("list[str]", parked["states"]), parked
        if ending in {"release", "cancel"}:
            _end(app, cancelled=ending == "cancel")
        if ending == "foreign":
            app.page.evaluate("""() => __parkedGraph.worker.dispatchEvent(
                new MessageEvent('message',{data:{type:'effect-end',id:999999}}))""")
            foreign = _state(app)
            assert foreign["closed"] is False, foreign
            assert foreign["drafts"] == [], foreign
        if ending == "lifecycle":
            app.page.evaluate("""() => {
              releaseVoiceCaptureForEndedConversation();
              setOpenSession('replacement-conversation');
            }""")
        if ending in {"close","worker-error","timeout","malformed"}:
            if ending == "close":
                app.page.evaluate("() => window.__parkedGraph.close()")
            elif ending == "worker-error":
                app.page.evaluate("""() => __parkedGraph.worker.dispatchEvent(new ErrorEvent('error'))""")
            elif ending == "malformed":
                app.page.evaluate("""id => __parkedGraph.worker.postMessage({
                  type:'test-deliver-malformed-recovery',id,
                })""", turn)
            app.page.wait_for_function("""id => window.__parkedTerminated && !nativeRows.has(id)""",
                                       arg=turn, timeout=14_000 if ending == "timeout" else 4000)
            app.page.evaluate("() => window.__deliverParked()")
            state = _state(app)
            assert state["outbox"] == [], state
            assert state["drafts"] == [], state
            assert state["unresolved"] == 0, state
            _assert_native_draft_wire(app, turn)
            return
        app.page.evaluate("() => window.__deliverParked()")
        app.page.wait_for_function("() => window.__parkedTerminated", timeout=3000)
        state = _state(app)
        drafts = cast("list[dict[str,object]]", state["drafts"])
        if ending != "cancel":
            assert len(drafts) == 1, (state, _diagnosis(app, turn))
            assert drafts[0]["id"] == turn, state
            assert drafts[0]["session"] == "test-session", state
            assert drafts[0]["unconfirmed"] is True, state
            assert cast("int", drafts[0]["samples"]) > 0, state
        if ending == "cancel-after-reply":
            _end(app, cancelled=True)
        if ending in {"cancel","cancel-after-reply"}:
            assert _state(app)["drafts"] == [], state
            assert app.page.evaluate("() => captureRecoveryStore.flush()")
        if ending == "lifecycle":
            # Another conversation offers it to be opened, never sent from there.
            kept = app.page.locator('[data-voice-unsent][data-voice-kept-for="test-session"]')
            assert app.page.locator("[data-voice-unsent]").count() == 1
            assert kept.locator("[data-voice-kept-open]").count() == 1
            assert app.page.locator("[data-voice-unsent-send]").count() == 0
            assert app.page.evaluate("() => captureRecoveryStore.flush()")
            app.page.evaluate("() => setOpenSession('test-session')")
            assert app.page.locator("[data-voice-unsent]").count() == 1
            assert kept.count() == 0
        assert _state(app)["outbox"] == [], state
        _assert_native_draft_wire(app, turn)
    finally:
        _end(app, cancelled=True)
        app.page.evaluate("() => window.__parkedGraph.close()")



@WORKLET_ONLY
def test_worklet_stopping_and_current_turns_are_parked_in_original_order(
    app: AppHarness,
) -> None:
    _open_with_held_render_drafts(app)
    app.page.evaluate("""() => {
      captureRecoveryStore.stagePublication = () => new Promise(() => {});
    }""")
    first = _press_native(app)
    try:
        app.page.wait_for_function("() => window.__parkedLevels>=6", timeout=4000)
        _end(app)
        app.page.evaluate("() => { window.__parkedLevels=0; }")
        second = _press_native(app)
        _fail_render_and_wait_for_drafts(app, [first, second])
        assert app.page.evaluate("() => window.__parkedResponse") == [first, second]
        assert _state(app)["outbox"] == []
        app.page.evaluate("() => window.__deliverParked()")
        app.page.wait_for_function("() => window.__parkedTerminated", timeout=3000)
        state = _state(app)
        drafts = cast("list[dict[str,object]]", state["drafts"])
        assert [d["id"] for d in drafts] == [first, second], state
        assert all(cast("int", d["samples"]) > 0 and d["unconfirmed"] for d in drafts), state
        assert not any(m.get("phase") == "chunk" for m in app.sent_on_every_peer())
    finally:
        _end(app, cancelled=True)
        app.page.evaluate("() => window.__parkedGraph.close()")



@WORKLET_ONLY
def test_worklet_a_recovery_reply_cannot_finish_a_new_worklet_gesture(app: AppHarness) -> None:
    _open_with_held_render_drafts(app)
    first = _press_native(app)
    try:
        _fail_render_and_wait_for_drafts(app, [first])
        _end(app)
        app.page.wait_for_function("""() => captureGraph?.kind==='worklet' && captureSource !== null""",
                                   timeout=5000)
        # The worklet graph is a ledger graph too: its press is a native gesture.
        second = _press_native(app)
        assert first != second
        app.page.evaluate("() => window.__deliverParked()")
        app.page.wait_for_function("() => window.__parkedTerminated", timeout=3000)
        state = _state(app)
        live = app.page.evaluate(
            """(id) => nativeGesture === id && nativeRows.get(id)?.graph === captureGraph
                && nativeRows.get(id)?.ended === false""",
            second,
        )
        assert state["turn"] == "capturing", state
        assert live is True, state
        assert [d["id"] for d in cast("list[dict[str,object]]", state["drafts"])] == [first], state
    finally:
        _end(app, cancelled=True)
        app.page.evaluate("() => window.__parkedGraph.close()")



@WORKLET_ONLY
def test_worklet_hands_free_recovery_excludes_idle_before_its_preroll_cap(app: AppHarness) -> None:
    _open_with_held_render_drafts(app, sound=False)
    silence_hands_free_vad(app)
    try:
        app.page.click("#hands-free")
        app.page.wait_for_function("() => !pushToTalk && window.__parkedLevels>=20", timeout=5000)
        app.page.evaluate("""() => {
          window.__handsFreeAdmissionAt=performance.now();
          const {source, offset} = window.__rampAnchors.get(captureGraph.worker);
          const sample = window.__rampMic.indexNow() - offset;
          window.__parkedLevels=0;
          window.__renderRecoveryDetector({type:'detector', source, sample,
            nativeUs:Date.now()*1000, edge:'onset'});
        }""")
        app.page.wait_for_function("""() => nativeRows.get(nativeGesture)?.policyAdmitted
          && nativeRows.get(nativeGesture)?.mode==='hands-free'""", timeout=3000)
        turn = cast("str", app.page.evaluate("() => nativeGesture"))
    finally:
        restore_hands_free_vad(app)
    try:
        _fail_render_and_wait_for_drafts(app, [turn])
        elapsed = cast("float", app.page.evaluate("() => performance.now()-__handsFreeAdmissionAt"))
        app.page.evaluate("() => window.__deliverParked()")
        app.page.wait_for_function("() => window.__parkedTerminated", timeout=3000)
        state = _state(app)
        drafts = cast("list[dict[str, object]]", state["drafts"])
        assert len(drafts) == 1, state
        assert drafts[0]["id"] == turn, state
        assert 0 < cast("int", drafts[0]["samples"]) <= (elapsed + 400) * 16, state
        _assert_native_draft_wire(app, turn)
    finally:
        app.page.evaluate("() => window.__parkedGraph.close()")



def _observe_ended_source_input(app: AppHarness, hold: str | None = None) -> None:
    app.page.evaluate("""hold => {
      const worker = captureGraph.worker;
      const probe = window.__endedSourceProbe = {
        worker, hold, previousSource:captureGraph.source.id, commands:[], ready:[], messages:[],
      };
      const post = worker.postMessage.bind(worker);
      worker.postMessage = (message, ...transfer) => {
        probe.commands.push({type:message.type,id:message.id,source:message.source,
          hasReadable:Boolean(message.readable),hasPort:Boolean(message.port),
          timeKind:message.timeKind,frameEpoch:message.frameEpoch,sourceEpoch:message.sourceEpoch,frameMapping:message.frameMapping,
          pending:hold !== null && nativeRows.has(hold)});
        return post(message,...transfer);
      };
      worker.addEventListener('message',({data})=>{
        probe.messages.push({type:data.type,id:data.effect?.id??data.id,effect:data.effect?.type,reason:data.effect?.reason});
        if(data.type==='test-recovery-ready')probe.ready.push(data.id);
      });
    }""", hold)


def _ended_source_input(app: AppHarness) -> dict[str, object]:
    return cast("dict[str, object]", app.page.evaluate("""() => {
      const p=__endedSourceProbe;
      const arm=p.commands.find(c=>c.type==='arm');
      const attachIndex=p.commands.findIndex(c=>c.type==='attach'&&c.source!==p.previousSource);
      return {previousSource:p.previousSource,selectedSource:p.selectedSource,
        readyState:p.readyState,commands:p.commands,attachment:p.commands[attachIndex]??null,
        attachIndex,armIndex:p.commands.indexOf(arm)};
    }"""))


def _stop_deadline_ms() -> int:
    core = _NATIVE_WORKER.with_name("capture-core.js").read_text()
    match = re.search(r"const STOP_DEADLINE_MS = ([\d_]+);", core)
    assert match is not None, "capture core stop deadline constant not found"
    return int(match[1].replace("_", ""))


@WORKLET_ONLY
def test_worklet_an_empty_ended_source_cannot_discard_an_older_held_draft(app: AppHarness) -> None:
    """An ended empty source admits a held gesture until release.

    Pre-existing defect empty-ended-arm-no-source leaves its released hold pending until
    STOP_DEADLINE_MS. Allow that deadline plus the ordinary 3 s recovery settle margin;
    the property here is retention of the older held draft, not B's terminal reason.
    """
    _open_with_held_render_drafts(app)
    first = _press_native(app)
    try:
        app.page.wait_for_function("() => window.__parkedLevels>=6", timeout=4000)
        _fail_render_and_wait_for_drafts(app, [first])
        _end(app)
        app.page.wait_for_function("""() => captureGraph?.kind==='worklet' && captureSource !== null
          && captureGraph !== window.__parkedGraph
          && window.__rampMic.input?.context===captureGraph.ledger.renderContext""", timeout=5000)
        _observe_ended_source_input(app)
        app.page.evaluate("""()=>{
          const ended=micTrack.clone();ended.stop();
          attachCaptureSource(new MediaStream([ended]));
          __endedSourceProbe.readyState=captureGraph.source.track.readyState;
          __endedSourceProbe.selectedSource=captureGraph.source.id;
        }""")
        app.page.wait_for_function("""() => __endedSourceProbe.commands.some(c=>c.type==='attach'
          &&c.source===__endedSourceProbe.selectedSource&&!c.hasReadable&&!c.hasPort)""", timeout=5000)
        app.page.evaluate("""()=>document.dispatchEvent(new CustomEvent('therapy:voice-start',
          {detail:{mode:'hold'}}))""")
        app.page.wait_for_function("() => __endedSourceProbe.commands.some(c=>c.type==='arm')", timeout=4000)
        second = cast("str", app.page.evaluate("() => __endedSourceProbe.commands.find(c=>c.type==='arm').id"))
        assert first != second
        _end(app)
        app.page.wait_for_function(
            "id => __endedSourceProbe.ready.includes(id)", arg=second,
            timeout=_stop_deadline_ms() + 3000,
        )
        app.page.evaluate("() => __endedSourceProbe.worker.postMessage({type:'test-deliver-recovery'})")
        app.page.wait_for_function("id => !nativeRows.has(id)", arg=second, timeout=5000)
        probe = _ended_source_input(app)
        attachment = cast("dict[str, object]", probe["attachment"])
        assert probe["readyState"] == "ended", probe
        assert probe["selectedSource"] != probe["previousSource"], probe
        assert attachment["source"] == probe["selectedSource"], probe
        assert attachment["hasReadable"] is False, probe
        assert attachment["hasPort"] is False, probe
        assert cast("int", probe["attachIndex"]) < cast("int", probe["armIndex"]), probe
        assert isinstance(second, str), probe
        assert second, probe
        app.page.evaluate("() => window.__deliverParked()")
        app.page.wait_for_function("() => window.__parkedTerminated", timeout=3000)
        state = _state(app)
        drafts = cast("list[dict[str, object]]", state["drafts"])
        assert [d["id"] for d in drafts] == [first], state
        assert cast("int", drafts[0]["samples"]) > 0, state
        assert state["outbox"] == [], state
        assert not any(m.get("phase") == "chunk" for m in app.sent_on_every_peer())
    finally:
        _end(app, cancelled=True)
        app.page.evaluate("() => window.__parkedGraph.close()")


@WORKLET_ONLY
def test_worklet_a_hold_armed_on_an_ended_empty_source_ends_at_release_like_one_ended_under_it(
    app: AppHarness,
) -> None:
    """Known red empty-ended-arm-no-source, excluded from step 3's stop.

    A bound empty source ending yields unproved_capture and the capture-failed notice.
    Arming after that end must reach the same outcome promptly after release.
    """
    app.show_debug_notices()
    open_worklet_ramp(app)
    connect_worklet_ramp(app)
    _observe_ended_source_input(app)
    app.page.evaluate("""() => {
      const ended=micTrack.clone();ended.stop();
      attachCaptureSource(new MediaStream([ended]));
      __endedSourceProbe.readyState=captureGraph.source.track.readyState;
      __endedSourceProbe.selectedSource=captureGraph.source.id;
    }""")
    app.page.wait_for_function("""() => __endedSourceProbe.commands.some(c=>c.type==='attach'
      &&c.source===__endedSourceProbe.selectedSource&&!c.hasReadable&&!c.hasPort)""", timeout=5000)
    app.page.evaluate("""()=>document.dispatchEvent(new CustomEvent('therapy:voice-start',
      {detail:{mode:'hold'}}))""")
    app.page.wait_for_function("() => __endedSourceProbe.commands.some(c=>c.type==='arm')", timeout=4000)
    turn = cast("str", app.page.evaluate("() => __endedSourceProbe.commands.find(c=>c.type==='arm').id"))
    probe = _ended_source_input(app)
    attachment = cast("dict[str, object]", probe["attachment"])
    assert probe["readyState"] == "ended", probe
    assert attachment["source"] == probe["selectedSource"], probe
    assert attachment["hasReadable"] is False, probe
    assert attachment["hasPort"] is False, probe
    assert cast("int", probe["attachIndex"]) < cast("int", probe["armIndex"]), probe
    assert 3000 < _stop_deadline_ms()
    # Held past a tap, which would say nothing.
    app.page.wait_for_timeout(600)
    _end(app)
    app.page.wait_for_function("""id => !nativeRows.has(id) && __endedSourceProbe.messages.some(
      m=>m.id===id&&m.effect==='not-recorded'&&m.reason==='unproved_capture')""", arg=turn, timeout=3000)
    assert app.page.locator("[data-voice-capture-failed]").is_visible()
    assert not app.page.locator("[data-voice-no-sound]").is_visible()
    assert app.page.evaluate("() => captureRecoveryStore.items().map(({record})=>record.id)") == []
    assert app.page.evaluate("() => [...audioTurnOutbox.keys()]") == []
    assert not any(m.get("phase") == "chunk" for m in app.sent_on_every_peer())


@pytest.mark.mstp
def test_native_a_hold_armed_on_an_ended_empty_source_ends_at_release_like_one_ended_under_it(
    app: AppHarness,
) -> None:
    app.show_debug_notices()
    open_ramp_microphone(app)
    go_live(app)
    _observe_ended_source_input(app)
    app.page.evaluate("""() => {
      const ended=micTrack.clone();ended.stop();
      attachCaptureSource(new MediaStream([ended]));
      __endedSourceProbe.readyState=captureGraph.source.track.readyState;
      __endedSourceProbe.selectedSource=captureGraph.source.id;
    }""")
    app.page.wait_for_function("""() => __endedSourceProbe.commands.some(c=>c.type==='attach'
      &&c.source===__endedSourceProbe.selectedSource&&!c.hasReadable&&!c.hasPort)""", timeout=5000)
    app.page.evaluate("""()=>document.dispatchEvent(new CustomEvent('therapy:voice-start',
      {detail:{mode:'hold'}}))""")
    app.page.wait_for_function("() => __endedSourceProbe.commands.some(c=>c.type==='arm')", timeout=4000)
    turn = cast("str", app.page.evaluate("() => __endedSourceProbe.commands.find(c=>c.type==='arm').id"))
    probe = _ended_source_input(app)
    attachment = cast("dict[str, object]", probe["attachment"])
    assert probe["readyState"] == "ended", probe
    assert attachment["source"] == probe["selectedSource"], probe
    assert attachment["hasReadable"] is False, probe
    assert attachment["hasPort"] is False, probe
    assert cast("int", probe["attachIndex"]) < cast("int", probe["armIndex"]), probe
    assert 3000 < _stop_deadline_ms()
    # Held past a tap, which would say nothing.
    app.page.wait_for_timeout(600)
    _end(app)
    app.page.wait_for_function("""id => !nativeRows.has(id) && __endedSourceProbe.messages.some(
      m=>m.id===id&&m.effect==='not-recorded'&&m.reason==='unproved_capture')""", arg=turn, timeout=3000)
    assert app.page.locator("[data-voice-capture-failed]").is_visible()
    assert not app.page.locator("[data-voice-no-sound]").is_visible()
    assert app.page.evaluate("() => captureRecoveryStore.items().map(({record})=>record.id)") == []
    assert app.page.evaluate("() => [...audioTurnOutbox.keys()]") == []
    assert not any(m.get("phase") == "chunk" for m in app.sent_on_every_peer())


@pytest.mark.mstp
@pytest.mark.parametrize("when", ["during-hold", "after-release"])
def test_an_empty_native_readable_ends_the_released_hold_without_deadline(app: AppHarness, when: str) -> None:
    app.show_debug_notices()
    open_ramp_microphone(app)
    go_live(app)
    _observe_ended_source_input(app)
    app.page.evaluate("""when => {
      const worker = captureGraph.worker;
      const post = worker.postMessage.bind(worker);
      const probe = window.__emptyReadable = {};
      worker.postMessage = (message, ...transfer) => {
        if (message.type === 'attach' && message.relayReadable) {
          const relayReadable = new ReadableStream({start(controller) {
            // A track that ends closes its stream and says so on the clone the graph reads.
            probe.end = () => {
              controller.close();
              probe.clone.stop();
              probe.clone.dispatchEvent(new Event('ended'));
            };
          }});
          probe.source = message.source;
          message.relayReadable.cancel().catch(() => {});
          const [transferred] = transfer;
          return post({...message, relayReadable},
            [relayReadable, ...transferred.filter(item => item !== message.relayReadable)]);
        }
        const result = post(message, ...transfer);
        if (message.type === 'release' && when === 'after-release') setTimeout(probe.end, 5);
        return result;
      };
      worker.addEventListener('message', ({data}) => {
        const effect = data.effect ?? data;
        if (effect.type === 'source-ended' && effect.source === probe.source) probe.ended = true;
      });
      const track = micTrack.clone();
      if (track.readyState !== 'live') throw new Error('expected a live microphone clone');
      const clone = track.clone.bind(track);
      track.clone = () => probe.clone = clone();
      attachCaptureSource(new MediaStream([track]));
    }""", when)
    app.page.wait_for_function("() => !!__emptyReadable.end")
    turn = _press_native(app)
    if when == "during-hold":
        app.page.evaluate("() => __emptyReadable.end()")
        app.page.wait_for_function("() => __emptyReadable.ended", timeout=3000)
    # Held past a tap, which would say nothing.
    app.page.wait_for_timeout(600)
    _end(app)
    app.page.wait_for_function("() => __emptyReadable.ended", timeout=3000)
    app.page.wait_for_function("""id => !nativeRows.has(id) && __endedSourceProbe.messages.some(
      m => m.id === id && m.effect === 'not-recorded' && m.reason === 'unproved_capture')""", arg=turn, timeout=3000)
    assert app.page.locator("[data-voice-capture-failed]").is_visible()
    assert not app.page.locator("[data-voice-no-sound]").is_visible()
    assert app.page.evaluate("() => [captureRecoveryStore.items().length, audioTurnOutbox.size]") == [0, 0]
    assert not any(m.get("phase") == "chunk" for m in app.sent_on_every_peer())


@WORKLET_ONLY
def test_worklet_an_ended_source_attached_during_a_live_hold_is_deferred_and_cannot_discard_it(
    app: AppHarness,
) -> None:
    app.page.add_init_script(RENDER_RELAY)
    open_worklet_ramp(app)
    connect_worklet_ramp(app)
    app.page.evaluate("() => { void __rampMic.play(32_000,0); }")
    app.page.wait_for_function("() => __rampMic.indexNow()>=512", timeout=4000)
    turn = _press_native(app)
    _observe_ended_source_input(app, turn)
    app.page.evaluate("""() => {
      const p=__endedSourceProbe;
      const stream=__renderRelay.streams.find(s=>s.source===p.previousSource);
      p.framesBefore=stream.frames.length;
      const ended=micTrack.clone();ended.stop();
      p.readyState=ended.readyState;
      attachCaptureSource(new MediaStream([ended]));
      p.attachWhileLive=p.commands.filter(c=>c.type==='attach');
    }""")
    before = cast("dict[str, object]", app.page.evaluate("""() => ({
      readyState:__endedSourceProbe.readyState,
      attachWhileLive:__endedSourceProbe.attachWhileLive,
      live:nativeRows.has(__endedSourceProbe.hold),
    })"""))
    assert before["readyState"] == "ended", before
    assert before["live"] is True, before
    assert before["attachWhileLive"] == [], before
    app.page.wait_for_function("""() => {
      const p=__endedSourceProbe;
      return __renderRelay.streams.some(s=>s.source===p.previousSource&&s.frames.length>=p.framesBefore+3);
    }""", timeout=4000)
    _end(app)
    wait_for_phase(app, "end")
    app.page.wait_for_function("""() => __endedSourceProbe.commands.some(c=>c.type==='attach'
      &&c.source!==__endedSourceProbe.previousSource)""", timeout=5000)
    probe = _ended_source_input(app)
    attachment = cast("dict[str, object]", probe["attachment"])
    assert attachment["source"] != probe["previousSource"], probe
    assert attachment["pending"] is False, probe
    assert attachment["hasReadable"] is False, probe
    assert attachment["hasPort"] is False, probe
    case = frame_turn_input(app, turn)
    assert case is not None, ("live source did not deliver the hold through its inclusive end", probe)
    assert case["source"] == probe["previousSource"], (case, probe)
    turns = wire_turns(app)
    assert set(turns) == {turn}, turns.keys()
    assert turns[turn] == case["pcm"], (turn, case["frameFirst"], case["frameEnd"])
    drafts = app.page.evaluate("() => captureRecoveryStore.items().map(({record})=>record.id)")
    assert drafts == [], drafts



@WORKLET_ONLY
def test_worklet_recovery_retires_sending_when_only_a_stopped_turn_is_parked(app: AppHarness) -> None:
    _open_with_held_render_drafts(app)
    turn = _press_native(app)
    try:
        app.page.wait_for_function("() => window.__parkedLevels>=6", timeout=4000)
        _end(app)
        assert _state(app)["turn"] == "sending"
        _fail_render_and_wait_for_drafts(app, [turn])
        assert _state(app)["turn"] == "idle"
        app.page.evaluate("() => window.__deliverParked()")
        app.page.wait_for_function("() => window.__parkedTerminated", timeout=3000)
        state = _state(app)
        assert state["turn"] == "idle", state
        drafts = cast("list[dict[str, object]]", state["drafts"])
        assert [d["id"] for d in drafts] == [turn], state
        assert cast("int", drafts[0]["samples"]) > 0, state
        _assert_native_draft_wire(app, turn)
    finally:
        _end(app, cancelled=True)
        app.page.evaluate("() => window.__parkedGraph.close()")



def _open_with_held_render_drafts(app: AppHarness, *, sound: bool = True) -> None:
    def route_with_held_drafts(route: Route) -> None:
        route.fulfill(
            content_type="application/javascript",
            body=_NATIVE_WORKER.read_text() + _HOLD_RECOVERY_RESULTS,
        )

    app.page.context.route("**/capture-v62/mic-capture-worker.js", route_with_held_drafts)
    install_ledger_diag(app, anchor_ramp=True)
    open_worklet_ramp(app)
    connect_worklet_ramp(app)
    _observe_parked_graph(app)
    app.page.evaluate("""() => {
      const dock = captureGraph.ledger.mountDock();
      const deliver = dock.effect;
      dock.effect = effect => {
        if (effect.type !== "detector") deliver(effect);
      };
      window.__renderRecoveryDetector = deliver;
      void window.__rampMic.play(32_000, 0);
    }""")
    if sound:
        app.page.wait_for_function("() => window.__rampMic.indexNow() >= 512", timeout=4_000)


def _fail_render_and_wait_for_drafts(app: AppHarness, ids: list[str]) -> None:
    app.page.wait_for_function("() => window.__parkedLevels>=6", timeout=4_000)
    app.page.evaluate("() => captureGraph.ledger.renderNode.dispatchEvent(new Event('processorerror'))")
    try:
        app.page.wait_for_function(
            "ids => ids.every(id => window.__parkedResponse.includes(id))", arg=ids, timeout=5_000,
        )
    finally:
        print("WORKLET_RECOVERY", app.page.evaluate("""ids => ({
          expected:ids, received:window.__parkedResponse, effects:window.__parkedEffects,
          state:Turn.state, rows:[...nativeRows.keys()],
        })""", ids), flush=True)
