"""Separate a refused press from an entry removed before a poll can see it.

These are diagnostic controls, not a calibration implementation or AC proof.
The page's own provider promise is held while the real admission path runs.
"""

from __future__ import annotations

import json
from typing import cast

import pytest

from tests.suites.dom.capture_clock_diagnostics import capture_clock_observation
from tests.suites.dom.harness import WORKLET_ONLY, AppHarness
from tests.suites.dom.ramp_microphone import (
    ask_for_relay_clock,
    assert_whole_ramp,
    play,
    wait_for_phase,
    wire_turns,
)
from tests.suites.dom.test_capture_graph_failure_recovery import (
    _Deliveries,  # pyright: ignore[reportPrivateUsage]
    _retained_drafts,  # pyright: ignore[reportPrivateUsage]
    _spy_on_retained_drafts,  # pyright: ignore[reportPrivateUsage]
)
from tests.suites.dom.voice_capture_observer import observe_native_capture
from tests.suites.dom.worklet_capture import connect_worklet_ramp, open_worklet_ramp

pytestmark = pytest.mark.dom

_HELD_CLOCK = """() => {
  NativeCaptureClock.Provider.prototype.measure = function() {
    return new Promise((resolve,reject) => {
      window.__rejectAdmissionClock = reject;
      this.abortController.signal.addEventListener('abort',
        () => reject(new Error('capture_clock_disposed')), {once:true});
    });
  };
}"""
_PRESS = """document.dispatchEvent(new CustomEvent('therapy:voice-start',
  {detail:{mode:'tap'}}));"""
_REJECT = """const pending=NativeCaptureClock.forPage().pending;
  window.__rejectAdmissionClock(new Error('capture_clock_uncertain'));
  await pending.catch(()=>{});"""
_CANCEL = """() => document.dispatchEvent(new CustomEvent('therapy:voice-end',
  {detail:{cancelled:true}}))"""


def _open(app: AppHarness) -> None:
    app.page.evaluate("""() => {
      const input=new AudioContext();
      const silent=input.createMediaStreamDestination();
      navigator.mediaDevices.getUserMedia=async()=>silent.stream;
      window.__startSilentAdmissionMicrophone=async()=>{
        const silence=input.createConstantSource({offset:0});
        silence.connect(silent);
        silence.start();
        await input.resume();
      };
      window.__resumeAdmissionMicrophone=async()=>{
        const tone=input.createConstantSource({offset:0.125});
        tone.connect(silent);
        tone.start();
        await input.resume();
      };
    }""")
    app.page.evaluate(_HELD_CLOCK)
    app.start_conversation()
    app.open_channel()
    app.drive("connected")
    app.page.wait_for_function(
        "() => captureGraph?.kind==='mstp' && captureSource!==null", timeout=8000
    )
    ask_for_relay_clock(app)
    app.page.wait_for_function(
        """() => typeof __rejectAdmissionClock==='function'
      && audioTurnOutboxHydrationState==='ready'""",
        timeout=8000,
    )


def _snapshot(app: AppHarness, label: str) -> dict[str, object]:
    observed = cast(
        "dict[str, object]", app.page.evaluate("() => __captureClockSnapshot()")
    )
    print(
        "ADMISSION_SIGNATURE "
        + json.dumps({"label": label, **observed}, sort_keys=True),
        flush=True,
    )
    return observed


def _wait_for_refusal(app: AppHarness, *, timeout: int = 3000) -> None:
    app.page.wait_for_function(
        "() => Turn.state === 'failed' && Turn.reason === 'not_recorded'",
        timeout=timeout,
    )


def _refused(
    app: AppHarness, observed: dict[str, object], *, began: int, pending: bool
) -> None:
    fields = cast("dict[str, object]", observed["fields"])
    assert fields["outboxSize"] == 0, observed
    assert fields["turn"] == "failed", observed
    assert fields["turnReason"] == "not_recorded", observed
    assert fields["failedGesturePending"] is pending, observed
    assert fields["beginsSent"] == began, observed
    assert any(
        row["text"] == "[voice-turn capture graph failed: clock_unavailable]"
        for row in app.console_messages
    ), app.console_messages
    outcomes = cast("list[dict[str, object]]", observed["outcomes"])
    assert any(
        row.get("error") == "capture_clock_uncertain" and row["ok"] is False
        for row in outcomes
    ), observed
    transitions = cast("list[dict[str, object]]", observed["turns"])
    assert any(row["state"] == "capturing" for row in transitions), observed
    events = cast("list[dict[str, object]]", observed["events"])
    assert any(row["type"] == "therapy:voice-start" for row in events), observed


# Needs the track processor: the refusal comes from `NativeCaptureClock`, which only its graph leases.
@pytest.mark.mstp
def test_idle_clock_refusal_and_the_next_recovered_press_have_distinct_evidence(
    app: AppHarness,
) -> None:
    with capture_clock_observation(app, "idle_refusal_then_press"):
        _open(app)
        app.page.evaluate("async()=>{" + _REJECT + _PRESS + "}")
        _wait_for_refusal(app)
        _refused(app, _snapshot(app, "idle_refusal"), began=0, pending=False)
        app.page.wait_for_function(
            """() => captureGraph?.kind==='worklet'
          && captureSource!==null && !captureUnavailable""",
            timeout=8000,
        )
        app.page.evaluate("() => window.__resumeAdmissionMicrophone?.()")
        app.page.evaluate("()=>{" + _PRESS + "}")
        try:
            app.page.wait_for_function(
                """() => captureGraph?.ledger
              ? nativeRows.get(nativeGesture)?.policyAdmitted && captureGraph.source !== null
                && window.__rtc.channel()?.sent.map(JSON.parse).some(m=>m.type==='audio_turn'&&m.phase==='begin')
              : audioTurnOutbox.size===1 && capturedChunks.some(chunk=>chunk.length>0)""",
                timeout=8000,
            )
            fields = cast(
                "dict[str, object]", _snapshot(app, "recovered_press")["fields"]
            )
            assert fields["activeKind"] == "worklet", fields
            assert fields["beginsSent"] == 1, fields
            assert fields["turn"] == "capturing", fields
        finally:
            app.page.evaluate(_CANCEL)


# Needs the track processor: the refusal comes from `NativeCaptureClock`, which only its graph leases.
@pytest.mark.mstp
def test_clock_refusal_behind_policy_completion_ends_a_never_admitted_gesture_at_once(
    app: AppHarness,
) -> None:
    """Lead ruling (refused clock during a press): a definitive refusal ends the press at once; with
    no audio captured, the not_recorded notice. Reds when it takes more than 1 s or no notice shows."""
    app.show_debug_notices()
    with capture_clock_observation(app, "refusal_before_admission"):
        _open(app)
        app.page.evaluate("""() => {
          const reconcile=reconcileMicInputPolicy;
          reconcileMicInputPolicy=async(...args)=>{
            const named = captureGraph?.ledger
              ? nativeRows.get(nativeGesture)?.mode === 'tap' : bufferedTurnMode === 'tap';
            const settled=await reconcile(...args);
            if(named && !window.__heldAdmissionPolicy){
              window.__heldAdmissionPolicy=true;
              await new Promise(resolve=>{window.__releaseAdmissionPolicy=resolve;});
            }
            return settled;
          };
        }""")
        # The policy runs once the microphone delivers, so it delivers silence.
        app.page.evaluate("() => window.__startSilentAdmissionMicrophone()")
        app.page.evaluate("()=>{" + _PRESS + "}")
        try:
            app.page.wait_for_function(
                """() => typeof __releaseAdmissionPolicy==='function'
              && (captureGraph?.ledger
                  ? nativeRows.get(nativeGesture)?.promoted && !nativeRows.get(nativeGesture).policyAdmitted
                  : bufferedTurnMode==='tap' && audioTurnAdmissionReserved)
              && audioTurnOutbox.size===0 && Turn.state==='capturing'""",
                timeout=8000,
            )
            before = cast(
                "dict[str, object]", _snapshot(app, "policy_completion_held")["fields"]
            )
            assert before["policyReady"] is True, before
            app.page.evaluate("async()=>{" + _REJECT + "}")
            _wait_for_refusal(app, timeout=1000)
            _refused(
                app,
                _snapshot(app, "refused_behind_policy_completion"),
                began=0,
                pending=True,
            )
            assert app.page.locator("[data-voice-capture-failed]").is_visible()
            assert app.page.locator("[data-voice-unsent]").count() == 0
        finally:
            app.page.evaluate("async()=>{await window.__releaseAdmissionPolicy?.();}")
            app.page.evaluate(_CANCEL)


# Needs the track processor: the refusal comes from `NativeCaptureClock`, which only its graph leases.
@pytest.mark.mstp
def test_clock_refusal_after_begin_ends_the_press_at_once_and_lets_the_fragment_go(
    app: AppHarness,
) -> None:
    """Lead ruling (refused clock during a press): a definitive refusal ends the press at once.
    The owner never finished the message, so the ledger keeps what it heard, with its reason, and
    the outbox lets it go: no card, and nothing reaches the server.
    Reds when the press is still capturing 1 s after the refusal, or when the ledger's draft
    lacks the captured audio or a reason."""
    deliveries = _Deliveries(app)
    with capture_clock_observation(app, "refusal_after_admission"):
        _open(app)
        _spy_on_retained_drafts(app)
        observe_native_capture(app)
        app.page.evaluate("() => window.__resumeAdmissionMicrophone()")
        app.page.evaluate("()=>{" + _PRESS + "}")
        try:
            app.page.wait_for_function(
                """() => captureGraph?.ledger
              ? nativeRows.get(nativeGesture)?.policyAdmitted
                && window.__rtc.channel()?.sent.map(JSON.parse).some(m=>m.type==='audio_turn'&&m.phase==='begin')
              : audioTurnOutbox.size===1""",
                timeout=8000,
            )
            # The clock is still pending, so no checkpoint can show the capture (R39 ruling 3): the
            # graph's meter shows the admitted press is reading sound.
            app.page.wait_for_function("() => captureGraph?.level > 0", timeout=5000)
            app.page.evaluate("async()=>{" + _REJECT + "}")
            app.page.wait_for_function(
                "() => Turn.state !== 'capturing' && window.__retained.length > 0", timeout=1000,
            )
            _snapshot(app, "refused_with_audio")
            (kept,) = _retained_drafts(app)
            assert kept["disposition"] == "unsent-partial", kept["disposition"]
            assert any(cast("list[int]", kept["pcm"])), "the ledger kept no sound"
            assert kept["reason"] is not None, kept["reason"]
            app.page.wait_for_function("() => captureRecoveryStore.items().length === 0", timeout=5000)
            assert app.page.locator("[data-voice-unsent]").count() == 0
            assert deliveries.posted == [], "a message the owner never finished was sent"
        finally:
            app.page.evaluate(_CANCEL)


def _open_render(app: AppHarness) -> None:
    open_worklet_ramp(app)
    connect_worklet_ramp(app)
    app.page.wait_for_function("() => audioTurnOutboxHydrationState === 'ready'")


_RENDER_FAULT = "captureGraph.ledger.renderNode.dispatchEvent(new Event('processorerror'));"


def _assert_empty_render_failure(app: AppHarness) -> None:
    app.show_debug_notices()
    app.page.locator("[data-voice-capture-failed]").wait_for(timeout=1_000)
    assert app.page.locator("[data-voice-unsent]").count() == 0
    assert app.page.evaluate("() => audioTurnOutbox.size") == 0
    assert not any(m.get("phase") == "begin" for m in app.sent_on_every_peer())
    assert any("capture graph failed: processor_error" in str(row["text"]) for row in app.console_messages)


@WORKLET_ONLY
def test_worklet_idle_render_fault_and_recovered_press_have_distinct_evidence(app: AppHarness) -> None:
    _open_render(app)
    app.page.evaluate("""() => {
      window.__oldRenderGraph = captureGraph;
      window.__rebuildOriginal = createCaptureGraph;
      closeCaptureGraph(captureStandbyGraph);
      captureStandbyGraph = null;
      createCaptureGraph = async () => {throw new Error('renderer unavailable')};
    }""")
    fault = app.page.evaluate("() => {" + _RENDER_FAULT + _PRESS + """
      return {graph: captureGraph?.kind, failed: captureUnavailable, pending: pendingLedgerPress,
        turn: Turn.state, rows: [...nativeRows].map(([id,r]) => [id,r.mode,r.promoted,r.policyAdmitted])};
    }""")
    print("WORKLET_IDLE_FAULT", fault, flush=True)
    _assert_empty_render_failure(app)
    app.page.evaluate("""() => {
      createCaptureGraph = window.__rebuildOriginal;
      resumeAudioCaptureGraph();
    }""")
    app.page.wait_for_function("""() => captureGraph?.kind === 'worklet'
      && captureGraph !== window.__oldRenderGraph && captureSource !== null""", timeout=8_000)
    app.page.evaluate("() => {" + _PRESS + "}")
    wait_for_phase(app, "begin")
    assert app.page.evaluate("() => Turn.state") == "capturing"
    app.page.evaluate(_CANCEL)


@WORKLET_ONLY
def test_worklet_render_failure_behind_policy_completion_ends_never_admitted_gesture(
    app: AppHarness,
) -> None:
    _open_render(app)
    app.page.evaluate("""() => {
      const reconcile = reconcileMicInputPolicy;
      reconcileMicInputPolicy = async (...args) => {
        const named = nativeRows.get(nativeGesture)?.mode === 'tap';
        const settled = await reconcile(...args);
        if (named && !window.__releaseAdmissionPolicy) {
          await new Promise(resolve => {window.__releaseAdmissionPolicy = resolve});
        }
        return settled;
      };
    }""")
    app.page.evaluate("() => {" + _PRESS + "}")
    try:
        print("WORKLET_ADMISSION", app.page.evaluate("""() => ({
          gesture:nativeGesture, external:externalNativeId,
          rows:[...nativeRows].map(([id,r])=>[id,r.mode,r.promoted,r.policyAdmitted]),
          gate: Boolean(window.__releaseAdmissionPolicy),
        })"""), flush=True)
        app.page.wait_for_function("""() => window.__releaseAdmissionPolicy
            && nativeRows.get(nativeGesture)?.promoted
            && !nativeRows.get(nativeGesture)?.policyAdmitted""", timeout=8_000)
        app.page.evaluate("() => {" + _RENDER_FAULT + "}")
        _assert_empty_render_failure(app)
    finally:
        app.page.evaluate("() => window.__releaseAdmissionPolicy?.()")
        app.page.evaluate(_CANCEL)


@WORKLET_ONLY
def test_worklet_render_failure_after_begin_keeps_the_captured_audio_at_once(app: AppHarness) -> None:
    _open_render(app)
    app.page.evaluate("() => {" + _PRESS + "}")
    wait_for_phase(app, "begin")
    play(app, 4_000, 0)
    app.page.evaluate("() => captureGraph.ledger.renderNode.port.postMessage({flush:true})")
    app.page.wait_for_timeout(80)
    app.page.evaluate("() => {" + _RENDER_FAULT + "}")
    app.page.locator("[data-voice-unsent]").wait_for(timeout=1_000)
    assert app.page.evaluate("() => Turn.state !== 'capturing'")
    [kept] = cast("list[dict[str, object]]", app.page.evaluate("""() =>
      captureRecoveryStore.items().map(({record}) => ({
        type: record.effect.type, reason: record.effect.reason,
        pcm: Array.from(record.effect.pcm ?? record.effect.raw?.pcm ?? []),
      }))"""))
    assert kept["type"] == "draft"
    assert_whole_ramp(cast("list[int]", kept["pcm"]), 0, 4_000)
    assert kept["reason"]
    assert not wire_turns(app)
    app.page.evaluate(_CANCEL)
