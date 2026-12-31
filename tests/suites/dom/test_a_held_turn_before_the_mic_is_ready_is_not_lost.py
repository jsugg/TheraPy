"""A message spoken before the microphone is ready must not vanish without a word.

Recording here runs through an audio worklet, and on a cold start that worklet's
module is still being fetched and compiled when the owner reaches for the button.
The mid-hold case is already handled: if the worklet comes up while the button is
still down, `setupAudioCapture` starts the turn from that instant. The case that
was not handled is a short utterance with the press and release both inside the
load window. There is genuinely no audio: with no worklet
there is no capture source, so not one sample of that turn was ever taken.

That much is physics. What was a defect is what happened next: the release ran
`finishAudioTurnCapture`, which cleared the pending request and returned on
`!captureActive`, and the turn was gone — no id, no outbox entry, no bubble, no
word to the owner. The owner had pressed the button and spoken, and the app
answered with a microphone that switched itself off and a message that was never
there. It is exactly how the owner's opening turn disappeared while the second
turn they spoke was the only one that ever showed.

A turn nobody could record is still a turn the owner spoke. It must surface as a
turn that failed to record — visible, and theirs to retry — never as silence.
"""

from __future__ import annotations

import json
import subprocess
from pathlib import Path
from typing import cast

import pytest

from tests.suites.dom.harness import PIN_WORKLET_CAPTURE, AppHarness
from tests.suites.dom.ramp_microphone import (
    RAMP_IN_THE_CAPTURE_CONTEXT,
    RAMP_MICROPHONE,
    RATE,
    wait_for_phase,
    wire_turns,
    zero_runs,
)
from tests.suites.dom.render_relay import RENDER_RELAY, frame_turn_input, render_streams
from tests.suites.dom.scheduled_render_ramp import simulate_default_audio_rate
from tests.utils.capture_attribution import attribute_capture_loss
from tests.utils.ramp_clips import locate_with_whole_buffer_inserts

pytestmark = pytest.mark.dom


def _hold(app: AppHarness, mode: str = "hold") -> None:
    """Press and hold the button, as the dock reports a finger going down."""
    app.page.evaluate(
        """(mode) => document.dispatchEvent(
            new CustomEvent("therapy:voice-start", { detail: { mode } }),
        )""",
        mode,
    )


def _release(app: AppHarness) -> None:
    """Lift the button, ending the held turn the ordinary way (not a cancel)."""
    app.page.evaluate(
        """() => document.dispatchEvent(
            new CustomEvent("therapy:voice-end", { detail: {} }),
        )""",
    )


def test_a_hold_released_before_the_worklet_loads_surfaces_not_vanishes(
    app: AppHarness,
) -> None:
    """The point: a turn spoken before capture exists fails out loud, not silent.

    Worklet registration is held from page setup through the whole gesture.
    The owner presses, speaks, and releases inside it. Nothing could be recorded —
    but the turn must not disappear. It has to land as a turn that failed to
    record, which the owner can see and retry, instead of a button that quietly
    turned itself off and a message that was never anywhere.
    """
    # Install before navigation: graph preparation now begins during page setup,
    # so patching after load would miss the boundary this test owns. The held
    # boundary is the worklet's module load; the track-processor producer has
    # none (`test_mstp_capture_backend.py` covers a press before its worker).
    app.page.add_init_script(PIN_WORKLET_CAPTURE)
    app.page.add_init_script(
        """(() => {
          window.__heldWorkletLoads = 0;
          window.AudioWorklet.prototype.addModule = () => {
            window.__heldWorkletLoads += 1;
            return new Promise(() => {});
          };
        })();"""
    )
    app.reopen()
    app.page.wait_for_function("() => window.__heldWorkletLoads > 0", timeout=3000)
    app.begin_conversation()

    _hold(app)
    _release(app)

    app.page.wait_for_function(
        "() => window.Turn.state === 'failed'",
        timeout=4000,
    )
    assert app.turn == {"state": "failed", "reason": "not_recorded"}, (
        "I pressed the button, said something, and let go before the microphone "
        "had finished waking up — and instead of telling me my message did not "
        f"record, the app left the turn at {app.turn} and said nothing, which is "
        "the same silence as losing it"
    )

    app.page.evaluate("() => Companion.onMicMode('open')")
    app.page.wait_for_function(
        """() => pushToTalk === false
            && micTrack !== null
            && micTrack.kind === "audio"
            && micTrack.readyState === "live"
            && micTrack.enabled === true
            && micSenderRoute.sender.track === (captureGraph?.ledger ? null : micTrack)
            && micSenderRoute.desiredTrack === (captureGraph?.ledger ? null : micTrack)
            && micSenderRoute.appliedRevision === micSenderRoute.revision""",
        timeout=3_000,
    )


#: Holds every microphone request until `__releaseMicrophone()`; the ramp microphone answers it.
_HELD_MICROPHONE = """(() => {
  const open = navigator.mediaDevices.getUserMedia.bind(navigator.mediaDevices);
  let release;
  const gate = new Promise((resolve) => { release = resolve; });
  window.__micRequests = 0;
  window.__releaseMicrophone = () => release();
  navigator.mediaDevices.getUserMedia = async (...args) => {
    window.__micRequests += 1;
    await gate;
    return open(...args);
  };
})();"""


_SCHEDULED_RAMP = RAMP_IN_THE_CAPTURE_CONTEXT.replace(
    "source.start(0, offset / RATE);\n    input.startedAt = context.currentTime - offset / RATE;",
    """const first = Math.round(context.currentTime * RATE) + 512;
    source.start(first / RATE, offset / RATE);
    input.startedAt = (first - offset) / RATE;
    input.offset = offset;""",
)


def _open_cold_worklet_ramp(
    app: AppHarness, *, held: bool = False, ramp: str = _SCHEDULED_RAMP,
) -> None:
    # Schedule an exact ramp past the source bind on the 16 kHz worklet's own clock.
    simulate_default_audio_rate(app, RATE)
    script = "\n".join((PIN_WORKLET_CAPTURE, RAMP_MICROPHONE, ramp))
    app.page.add_init_script(f"{script}\n{_HELD_MICROPHONE}" if held else script)
    app.reopen()
    app.page.wait_for_function(
        "() => (captureGraph ?? captureStandbyGraph)?.ledger?.renderNode", timeout=8_000,
    )


def test_a_hold_pressed_before_the_microphone_arrives_records_what_follows(
    app: AppHarness,
) -> None:
    """Push-to-talk, the button held well before the microphone opens: once it arrives, what the
    owner says is recorded, by content, not silence, and sent. The browser's delay in opening the
    microphone is not the app's loss (2026-10-09 ruling, option C; ruling 1 of 2026-11-26)."""
    _open_cold_worklet_ramp(app, held=True)
    app.begin_conversation()
    app.page.wait_for_function(
        """() => window.__rtc.latest() !== null
            && document.getElementById('controls').hidden === false""",
        timeout=8_000,
    )
    app.page.evaluate(
        """() => document.getElementById("mic").dispatchEvent(new PointerEvent("pointerdown", {
            pointerId: 1, isPrimary: true, button: 0, buttons: 1, clientY: 200, bubbles: true,
        }))"""
    )
    app.page.wait_for_function(
        """() => window.__micRequests === 1
            && captureGraph?.ledger?.waitingForMicrophone === true && nativeRows.size === 0""",
        timeout=8_000,
    )
    app.page.evaluate("() => window.__releaseMicrophone()")
    # Past the new source's start-up window, where the WebAudio sink may pad (AC-1 rulings):
    # what is judged here is whether the hold records at all.
    app.page.wait_for_function(
        """() => {
          if (captureSource === null || !captureContext) return false;
          window.__sourceAt ??= captureContext.currentTime;
          return captureContext.currentTime >= window.__sourceAt + 0.25;
        }""",
        timeout=8_000,
    )
    app.page.evaluate("() => { void window.__rampMic.play(8_000, 0); }")
    app.page.wait_for_function("() => window.__rampMic.indexNow() >= 8_000 + 1_600", timeout=8_000)
    app.page.evaluate(
        """() => document.getElementById("mic").dispatchEvent(new PointerEvent("pointerup", {
            pointerId: 1, isPrimary: true, button: 0, bubbles: true,
        }))"""
    )
    app.open_channel()
    app.drive("connected")
    wait_for_phase(app, "end")
    (turn,) = wire_turns(app).values()
    print(f"B2_ZERO_RUNS {zero_runs(turn)}", flush=True)
    # The worklet path is read by the matcher ruled for its capture sink, unchanged.
    spoken = [-(index + 1) for index in range(8_000)]
    located = locate_with_whole_buffer_inserts(turn, spoken)
    print(f"B2_WORKLET {json.dumps(located)}", flush=True)
    assert located["mismatch"] is None, (
        "the turn breaks the utterance beyond the worklet's ruled bounds: "
        f"{json.dumps(attribute_capture_loss(spoken, turn, None).evidence['app'])}"
    )
    assert app.page.locator("[data-voice-unsent]").count() == 0, "the delivered turn was also kept"


def test_a_press_at_t0_before_the_microphone_is_requested_is_delivered(
    app: AppHarness,
) -> None:
    """AC-1's press shape: a new conversation and the press in one task, so the press lands
    before the microphone is even requested. AC-1: the utterance is delivered, losing at most the
    ruled start-up window (800 samples)."""
    _open_cold_worklet_ramp(app)
    at_click = app.page.evaluate(
        """() => {
            const graphReady = Boolean(captureGraph?.ledger) || captureStandbyGraph !== null;
            document.getElementById("session-new").click();
            document.getElementById("mic").dispatchEvent(new PointerEvent("pointerdown", {
                pointerId: 71, isPrimary: true, pointerType: "mouse", button: 0, buttons: 1,
                clientY: 200, bubbles: true, cancelable: true,
            }));
            void window.__rampMic.play(8_000, 0);
            return {graphReady, held: pendingLedgerPress !== null};
        }"""
    )
    # AC-1 is judged only on a page whose graph was ready at the click; a press held because no
    # graph existed is not this case.
    assert at_click == {"graphReady": True, "held": False}, at_click
    app.page.wait_for_function("() => window.__rampMic.indexNow() >= 8_000 + 1_600", timeout=8_000)
    app.page.evaluate(
        """() => document.getElementById("mic").dispatchEvent(new PointerEvent("pointerup", {
            pointerId: 71, isPrimary: true, pointerType: "mouse", button: 0, bubbles: true,
        }))"""
    )
    app.await_connection_attempt()
    app.open_channel()
    app.drive("connected")
    wait_for_phase(app, "end")
    sent = [sample for turn in wire_turns(app).values() for sample in turn]
    unsent = app.page.locator("[data-voice-unsent]").count()
    spoken = [-(index + 1) for index in range(8_000)]
    located = locate_with_whole_buffer_inserts(sent, spoken)
    print(f"AC1_SHAPE sent={len(sent)} unsent={unsent} located={json.dumps(located)}", flush=True)
    assert sent, f"nothing was sent; {unsent} unsent draft(s) shown instead"
    assert unsent == 0
    # Judged from the first delivered sample, past the ruled start-up window.
    judged = spoken[800:]
    assert locate_with_whole_buffer_inserts(sent, judged)["mismatch"] is None, located


def test_a_press_in_a_conversation_the_channel_names_late_is_delivered(app: AppHarness) -> None:
    """A new conversation's offer answer names no session; the channel's `session` frame is the
    first to name it, after the owner already let go. The turn is sent in that conversation,
    not kept until the core's deadline (AC-1 on the real server)."""
    _open_cold_worklet_ramp(app)
    app.api["/api/offer"] = {**app.api["/api/offer"], "session_id": None}
    app.page.evaluate(
        """() => {
            document.getElementById("session-new").click();
            document.getElementById("mic").dispatchEvent(new PointerEvent("pointerdown", {
                pointerId: 71, isPrimary: true, pointerType: "mouse", button: 0, buttons: 1,
                clientY: 200, bubbles: true, cancelable: true}));
            void window.__rampMic.play(8_000, 0);
        }"""
    )
    app.page.wait_for_function("() => window.__rampMic.indexNow() >= 8_000 + 1_600", timeout=8_000)
    app.page.evaluate(
        """() => document.getElementById("mic").dispatchEvent(new PointerEvent("pointerup", {
            pointerId: 71, isPrimary: true, pointerType: "mouse", button: 0, bubbles: true}))"""
    )
    app.await_connection_attempt()
    app.open_channel()
    app.drive("connected")
    app.receive({"type": "session", "session_id": "named-by-the-channel", "turns": [], "resumed": False})
    app.page.wait_for_function(
        """() => document.querySelector('[data-voice-unsent]') !== null
            || (window.__rtc.channel()?.sent || []).map(JSON.parse)
                .some((m) => m.type === 'audio_turn' && m.phase === 'end')""",
        timeout=15_000,
    )
    sent = [sample for turn in wire_turns(app).values() for sample in turn]
    unsent = app.page.locator("[data-voice-unsent]").count()
    # Every voice turn names the conversation it was recorded in (route by ownership).
    begins = [m for m in app.sent_on_every_peer() if m.get("type") == "audio_turn" and m.get("phase") == "begin"]
    assert begins, "no begin on the wire"
    assert all(m.get("session_id") == "named-by-the-channel" for m in begins), begins
    located = locate_with_whole_buffer_inserts(sent, [-(index + 1) for index in range(8_000)][800:])
    print(f"LATE_NAMED sent={len(sent)} unsent={unsent} located={json.dumps(located)}", flush=True)
    assert sent, f"nothing was sent; {unsent} unsent draft(s) shown instead"
    assert located["mismatch"] is None, located


_HOLD_RENDER_FIRST_PCM = """(() => {
    window.Worker = new Proxy(window.Worker, {
        construct(target, args) {
            const worker = Reflect.construct(target, args, target);
            worker.addEventListener("message", function holdFirstPcm(event) {
                if (event.data?.effect?.type !== "render-first-pcm") return;
                event.stopImmediatePropagation();
                worker.removeEventListener("message", holdFirstPcm);
                window.__releaseColdPcm = () => worker.dispatchEvent(
                    new MessageEvent("message", {data: event.data}),
                );
            });
            return worker;
        },
    });
})();"""


def test_a_press_whose_microphone_the_browser_opens_late_is_sent_from_its_first_sample(
    app: AppHarness,
) -> None:
    """AC-1's press, the browser delivering the microphone ~250 ms later and the page attaching it
    in that task: the browser's latency is not the app's loss (2026-10-09 ruling, option C), so
    the turn is sent, exact from the first sample delivered (ruling 1, 2026-11-26)."""
    app.page.add_init_script(f"{RENDER_RELAY}\n{_HOLD_RENDER_FIRST_PCM}")
    _open_cold_worklet_ramp(app, held=True)
    app.page.evaluate(
        """() => {
            document.getElementById("session-new").click();
            document.getElementById("mic").dispatchEvent(new PointerEvent("pointerdown", {
                pointerId: 71, isPrimary: true, pointerType: "mouse", button: 0, buttons: 1,
                clientY: 200, bubbles: true, cancelable: true}));
            void window.__rampMic.play(16_000, 0);
        }"""
    )
    app.page.wait_for_function("() => window.__rampMic.indexNow() >= 4_000", timeout=8_000)
    delivered_at: int = app.page.evaluate(
        "() => { const at = window.__rampMic.indexNow(); window.__releaseMicrophone(); return at; }"
    )
    app.page.wait_for_function(
        """() => typeof window.__releaseColdPcm === "function"
            && window.__rampMic.indexNow() >= window.__rampMic.input?.offset + 1_280""",
        timeout=8_000,
    )
    assert app.page.evaluate("() => captureGraph.ledger.waitingForMicrophone && nativeRows.size === 0")
    app.page.evaluate("() => window.__releaseColdPcm()")
    app.page.wait_for_function("() => window.__rampMic.indexNow() >= 16_000 + 1_600", timeout=8_000)
    app.page.evaluate(
        """() => document.getElementById("mic").dispatchEvent(new PointerEvent("pointerup", {
            pointerId: 71, isPrimary: true, pointerType: "mouse", button: 0, bubbles: true}))"""
    )
    app.await_connection_attempt()
    app.open_channel()
    app.drive("connected")
    app.page.wait_for_function(
        """() => document.querySelector('[data-voice-unsent]') !== null
            || (window.__rtc.channel()?.sent || []).map(JSON.parse)
                .some((m) => m.type === 'audio_turn' && m.phase === 'end')""",
        timeout=15_000,
    )
    sent = [sample for turn in wire_turns(app).values() for sample in turn]
    unsent = app.page.locator("[data-voice-unsent]").count()
    first = next((-sample for sample in sent if sample < 0), None)
    first_delivered: int = app.page.evaluate("() => window.__rampMic.input.offset + 1")
    evidence = {
        "sent": len(sent), "unsent": unsent, "delivered_at_ramp": delivered_at,
        "first_delivered": first_delivered, "first_ramp": first,
    }
    print(f"LATE_MICROPHONE {json.dumps(evidence)}", flush=True)
    assert sent, evidence
    assert unsent == 0, evidence
    assert first is not None, evidence
    (rendered,) = render_streams(app)
    assert next((sample for sample in rendered if sample < 0), None) == -first_delivered, evidence
    assert first <= delivered_at + 800, ("app-owned loss after delivery", evidence)
    assert first == first_delivered, ("the delivered opening sample was lost", evidence)
    located = locate_with_whole_buffer_inserts(sent, [-index for index in range(first, 16_001)])
    assert located["mismatch"] is None, (evidence, located)


_STALL_PAGE_AFTER_RENDER_ATTACH = """(() => {
    const post = MessagePort.prototype.postMessage;
    MessagePort.prototype.postMessage = function (message, transfer) {
        const result = post.call(this, message, transfer);
        if (message?.port && message.source && message.frameEpoch && !window.__coldAttachStallMs) {
            const start = performance.now();
            while (performance.now() - start < 120) {}
            window.__coldAttachStallMs = performance.now() - start;
        }
        return result;
    };
})();"""


def test_cold_worklet_clock_sampling() -> None:
    runner = Path(__file__).with_name("capture_cold_worklet_page_stall.mjs")
    result = subprocess.run(
        ["node", "--test", str(runner)], capture_output=True, text=True, timeout=30,
    )
    assert result.returncode == 0, result.stdout + result.stderr


def test_a_cold_hold_sends_its_buffered_opening_after_a_page_stall(app: AppHarness) -> None:
    app.page.add_init_script(f"{RENDER_RELAY}\n{_STALL_PAGE_AFTER_RENDER_ATTACH}")
    voiced = _SCHEDULED_RAMP.replace("silence.offset.value = 0;", "silence.offset.value = 0.125;")
    _open_cold_worklet_ramp(app, held=True, ramp=voiced)
    app.page.evaluate(
        """() => {
            document.getElementById("session-new").click();
            document.getElementById("mic").dispatchEvent(new PointerEvent("pointerdown", {
                pointerId: 71, isPrimary: true, pointerType: "mouse", button: 0, buttons: 1,
                clientY: 200, bubbles: true, cancelable: true}));
            void window.__rampMic.play(8_000, 0);
        }"""
    )
    app.page.wait_for_function(
        "() => captureGraph?.ledger?.waitingForMicrophone && window.__micRequests === 1", timeout=8_000,
    )
    app.page.evaluate("() => window.__releaseMicrophone()")
    app.page.wait_for_function(
        """() => window.__coldAttachStallMs >= 120
            && window.__rampMic.indexNow() >= window.__rampMic.input?.offset + 5_000""",
        timeout=8_000,
    )
    app.page.evaluate(
        """() => document.getElementById("mic").dispatchEvent(new PointerEvent("pointerup", {
            pointerId: 71, isPrimary: true, pointerType: "mouse", button: 0, bubbles: true}))"""
    )
    app.await_connection_attempt()
    app.open_channel()
    app.drive("connected")
    app.page.wait_for_function(
        """() => document.querySelector('[data-voice-unsent]') !== null
            || (window.__rtc.channel()?.sent || []).map(JSON.parse)
                .some(m => m.type === 'audio_turn' && m.phase === 'end')""",
        timeout=15_000,
    )
    (rendered,) = render_streams(app)
    assert len(rendered) >= 128
    assert all(rendered[:128]), "the first quantum must contain sound"
    sent = wire_turns(app)
    assert sent, "the fully buffered hold was kept as an unsent draft"
    ((turn_id, pcm),) = sent.items()
    expected = frame_turn_input(app, turn_id)
    assert expected is not None
    assert pcm == rendered[:cast("int", expected["end"])]


def test_the_microphone_is_requested_in_the_task_that_starts_voice(app: AppHarness) -> None:
    """The press asks for the microphone before its own task ends, so capture starts at delivery."""
    app.page.add_init_script(PIN_WORKLET_CAPTURE)
    app.page.add_init_script(RAMP_MICROPHONE)
    app.page.add_init_script(
        """(() => {
            const request = navigator.mediaDevices.getUserMedia.bind(navigator.mediaDevices);
            window.__task = null;
            window.__micRequests = [];
            navigator.mediaDevices.getUserMedia = (...args) => {
                window.__micRequests.push(window.__task);
                return request(...args);
            };
        })();"""
    )
    app.reopen()
    app.page.evaluate(
        """() => {
            window.__task = "click";
            document.getElementById("session-new").click();
            window.__task = null;
        }"""
    )
    app.page.evaluate(
        """() => {
            window.__task = "press";
            document.getElementById("mic").dispatchEvent(new PointerEvent("pointerdown", {
                pointerId: 71, isPrimary: true, pointerType: "mouse", button: 0, buttons: 1,
                clientY: 200, bubbles: true, cancelable: true}));
            window.__task = null;
        }"""
    )
    assert app.page.evaluate("() => window.__micRequests") == ["press"]
