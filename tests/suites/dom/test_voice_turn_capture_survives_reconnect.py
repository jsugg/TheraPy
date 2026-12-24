"""A turn interrupted mid-speech survives the reconnect it was interrupted by.

A held turn is captured as PCM on the client and only put on the wire when the
owner lets go. If the connection drops *while the owner is still speaking*, the
client rebuilds it — and rebuilding acquires a fresh microphone and a fresh
capture graph. The words spoken before the drop are sitting in the capture
buffer at that moment; tearing the old graph down must not take them with it.

So: press and hold, let real PCM buffer, drop and rebuild the connection without
letting go, then finish. The turn that lands on the new channel has to be whole
— one begin, its audio, one end, under one id — not just its framing.

The mirror case is cancellation. A turn the owner abandons on its way through a
reconnect must leave nothing behind, so no later rebuild can bring its framing
back as a message they never meant to send.

The hold is driven through the `therapy:voice-start`/`voice-end` events app.js
binds to, not a pointer gesture: the defect under test is the capture lifecycle
in app.js, and a real pointer's capture is released the moment a reconnect
disables the mic — which would cancel the hold and hide the very thing asserted.
"""

from __future__ import annotations

import json
from typing import cast

import pytest
from playwright.sync_api import Error as PlaywrightError

from tests.suites.dom.harness import (
    CAPTURE_KIND_PARAMS,
    MSTP_WITH_WORKLET_TWIN,
    AppHarness,
    use_capture_kind,
)
from tests.suites.dom.ramp_microphone import (
    RAMP_MICROPHONE,
    RATE,
    assert_whole_ramp,
    ramp_span,
    wait_for_phase,
    wire_turns,
    zero_runs,
)
from tests.suites.dom.render_relay import frame_turn_input
from tests.suites.dom.scheduled_render_ramp import (
    DEVICE_RATES,
    assert_scheduled_render_pcm,
    observe_scheduled_render,
    simulate_default_audio_rate,
)
from tests.suites.dom.voice_capture_observer import wait_until_heard
from tests.utils.capture_attribution import attribute_capture_loss
from tests.utils.ramp_clips import locate_with_whole_buffer_inserts

pytestmark = pytest.mark.dom


def _begin_hold(app: AppHarness) -> None:
    """Start a press-and-hold turn the way the dock's own gesture does."""
    app.page.evaluate(
        """() => document.dispatchEvent(
            new CustomEvent("therapy:voice-start", { detail: { mode: "hold" } }),
        )""",
    )


def _end_hold(app: AppHarness, *, cancelled: bool = False) -> None:
    """Release the hold, sending the captured turn (or abandoning it)."""
    app.page.evaluate(
        "(cancelled) => document.dispatchEvent("
        "new CustomEvent('therapy:voice-end', { detail: { cancelled } }))",
        cancelled,
    )


def _audio_turns(app: AppHarness) -> list[dict[str, object]]:
    """The audio_turn messages on the channel the client is using now, in order."""
    return [message for message in app.sent() if message.get("type") == "audio_turn"]


def _reconnect_while_held(app: AppHarness) -> None:
    """Drop the connection mid-utterance and rebuild it, without releasing.

    A fresh peer means a fresh `getUserMedia` and a fresh capture graph — the
    exact teardown that must not discard what has already been captured.
    """
    before = app.page.evaluate("() => window.__rtc.peers.length")
    app.close_channel()
    app.page.evaluate(
        "() => { startConversation().catch(observeConnectionRejection); }",
    )
    # The channel close also armed the app's own Reconnect retry (~500ms
    # jittered). Our manual reconnect already replaces the peer; if the
    # scheduled retry fires afterwards it builds a THIRD peer that supersedes
    # this one, and every probe reads the empty newest channel (m27 phases=[]).
    # Stop it: this test owns reconnection.
    app.page.evaluate("() => window.Reconnect.stop()")
    app.page.wait_for_function(
        "(n) => window.__rtc.peers.length > n",
        arg=before,
        timeout=8000,
    )
    app.await_connection_attempt()
    app.drive("connected")
    app.open_channel()


def _settle_release(app: AppHarness, timeout: int = 3000) -> None:
    """Wait for the released turn's ``end`` to reach the new channel.

    Bounded and swallowed: the whole point of the failing case is that no ``end``
    ever comes, and the assertions below say that far more clearly than a raw
    timeout would.
    """
    try:
        app.page.wait_for_function(
            """() => (window.__rtc.channel()?.sent || [])
                .map((raw) => JSON.parse(raw))
                .some((m) => m.type === "audio_turn" && m.phase === "end")""",
            timeout=timeout,
        )
    except PlaywrightError:
        pass


@pytest.mark.parametrize("kind", CAPTURE_KIND_PARAMS)
def test_a_turn_interrupted_mid_speech_survives_a_reconnect(
    app: AppHarness,
    kind: str,
) -> None:
    """The point: words spoken before a mid-utterance drop are not lost.

    They are captured, the connection dies under them, a new one is built, the
    owner finishes — and the whole turn, audio and all, lands on the new channel
    under the id it began with, for the server to store once.
    """
    use_capture_kind(app, kind)
    app.start_conversation()
    app.open_channel()
    app.drive("connected")

    _begin_hold(app)
    wait_until_heard(app)
    app.page.wait_for_timeout(400)  # words spoken before the drop are captured
    _reconnect_while_held(app)  # the connection dies mid-utterance, then returns
    app.page.wait_for_timeout(200)  # and the owner keeps speaking into the new one
    _end_hold(app)
    _settle_release(app)

    turns = _audio_turns(app)
    phases = [message.get("phase") for message in turns]
    assert (phases.count("begin"), phases.count("end")) == (1, 1), (
        "the utterance interrupted mid-speech was not delivered whole on the new "
        f"channel; a message spoken across a reconnect was lost (phases={phases})"
    )
    assert any(
        message.get("phase") == "chunk" and message.get("pcm") for message in turns
    ), (
        "the turn came back without its audio: the words captured before the drop "
        "were wiped when the capture graph was torn down for the reconnect"
    )
    ids = {message.get("turn_id") for message in turns}
    assert ids, f"the interrupted turn did not travel under a single id (ids={ids})"
    assert None not in ids, (
        f"the interrupted turn did not travel under a single id (ids={ids})"
    )
    assert len(ids) == 1, (
        f"the interrupted turn did not travel under a single id (ids={ids})"
    )


@pytest.mark.parametrize("kind", CAPTURE_KIND_PARAMS)
def test_a_cancelled_turn_interrupted_mid_speech_is_not_resent(
    app: AppHarness,
    kind: str,
) -> None:
    """The point: abandoning an interrupted turn leaves nothing to resend.

    The hold crosses one reconnect and is then cancelled. A later reconnect
    must not bring its retained ``begin`` back after the owner abandoned it.
    """
    use_capture_kind(app, kind)
    app.start_conversation()
    app.open_channel()
    app.drive("connected")

    _begin_hold(app)
    wait_until_heard(app)
    app.page.wait_for_timeout(400)
    _reconnect_while_held(app)
    app.page.wait_for_timeout(200)
    _end_hold(app, cancelled=True)
    _settle_release(app)

    _reconnect_while_held(app)

    turns = _audio_turns(app)
    assert not turns, (
        "the cancelled turn remained resendable after another reconnect "
        f"(messages={turns})"
    )


@pytest.mark.parametrize(
    ("kind", "device_rate"),
    [
        pytest.param("mstp", RATE, id="mstp", marks=MSTP_WITH_WORKLET_TWIN),
        pytest.param("worklet", RATE, id="worklet"),
        *(pytest.param("worklet", rate, id=f"worklet-{rate}") for rate in DEVICE_RATES[1:]),
    ],
)
def test_what_is_said_across_a_reconnect_reaches_the_turn_whole(
    app: AppHarness,
    kind: str,
    device_rate: int,
) -> None:
    """By content: a ramp spoken before, during and after a mid-hold reconnect is in the turn
    from its first sample to its last, with nothing missing or inserted."""
    use_capture_kind(app, kind)
    app.page.add_init_script(RAMP_MICROPHONE)
    if kind == "worklet":
        if device_rate == RATE:
            simulate_default_audio_rate(app, device_rate)
        else:
            observe_scheduled_render(app, device_rate, direct_mic=True)
    app.reopen()
    app.start_conversation()
    app.open_channel()
    app.drive("connected")

    if kind == "worklet":
        assert app.page.evaluate("() => captureContext.sampleRate") == device_rate
    _begin_hold(app)
    app.page.wait_for_function(
        "() => nativeRows.get(nativeGesture ?? externalNativeId)?.promoted === true",
        timeout=8_000,
    )
    app.page.evaluate("() => { void window.__rampMic.play(24_000, 0); }")
    app.page.wait_for_function("() => window.__rampMic.indexNow() >= 4_000", timeout=8_000)
    schedule = None
    if device_rate != RATE:
        schedule = app.page.evaluate("() => window.__rampMic.input.scheduledRamp")
        assert schedule is not None
        assert schedule["rate"] == device_rate, schedule
    _reconnect_while_held(app)
    if schedule is not None:
        frame = app.page.evaluate("() => Math.floor(captureContext.currentTime * captureContext.sampleRate)")
        assert schedule["first"] < frame < schedule["end"], (frame, schedule)
    app.page.wait_for_function(
        "() => window.__rampMic.indexNow() >= 24_000 + 1_600", timeout=8_000
    )
    _end_hold(app)
    wait_for_phase(app, "end")
    wire = wire_turns(app)
    if schedule is not None:
        assert len(wire) == 1, list(wire)
        (turn_id, pcm), = wire.items()
        cut = frame_turn_input(app, turn_id)
        assert cut is not None, "the input witness cannot prove the press and release across reconnect"
        first, end = assert_scheduled_render_pcm(app, pcm, cast("dict[str, int]", cut), schedule)
        assert first <= schedule["first"] < schedule["end"] <= end, (first, end, schedule)
        return
    turns = list(wire.values())
    spans = [ramp_span(turn) for turn in turns]
    print(f"RECONNECT_RAMP kind={kind} spans={spans}", flush=True)
    sent = [sample for turn in turns for sample in turn]
    # By content first: what was said reached the wire before how many turns carried it. The
    # worklet path is read by the matcher ruled for its capture sink, unchanged; mstp whole.
    print(f"RECONNECT_ZERO_RUNS {zero_runs(sent)}", flush=True)
    if kind == "worklet":
        spoken = [-(index + 1) for index in range(24_000)]
        located = locate_with_whole_buffer_inserts(sent, spoken)
        print(f"RECONNECT_V62_WORKLET {json.dumps(located)}", flush=True)
        assert located["mismatch"] is None, (
            "the turn breaks the utterance beyond the worklet's ruled bounds: "
            f"{json.dumps(attribute_capture_loss(spoken, sent, None).evidence['app'])}"
        )
    else:
        assert_whole_ramp(sent, 0, 24_000)
    assert len(turns) == 1, spans


@pytest.mark.parametrize("kind", CAPTURE_KIND_PARAMS)
def test_what_is_said_through_an_outage_is_whole_and_one_microphone_records_it(
    app: AppHarness, kind: str
) -> None:
    """The app goes on trying while I speak, and every try used to stop the microphone and ask
    for it again: a phone's indicator blinking for as long as the server is away, and a new
    source under a recording each time. Mutation: let a retry stop the microphone -> RED."""
    use_capture_kind(app, kind)
    app.page.add_init_script(RAMP_MICROPHONE)
    if kind == "worklet":
        simulate_default_audio_rate(app, RATE)
    app.reopen()
    app.start_conversation()
    app.open_channel()
    app.drive("connected")
    asked = app.page.evaluate("() => window.__rampMic.requests")

    _begin_hold(app)
    app.page.wait_for_function(
        "() => nativeRows.get(nativeGesture ?? externalNativeId)?.promoted === true", timeout=8_000,
    )
    app.page.evaluate("() => { void window.__rampMic.play(32_000, 0); }")
    app.break_endpoint("/api/offer")
    app.drive("failed")
    for tries in range(1, 5):
        app.page.wait_for_function("(n) => Reconnect.attempts >= n && connectionAttempt === null", arg=tries, timeout=8_000)
        app.page.evaluate("() => Reconnect.now()")
    assert app.page.evaluate("() => window.__rampMic.indexNow()") < 32_000, "the tries outlasted the speech"
    app.page.wait_for_function("() => window.__rampMic.indexNow() >= 32_000 + 1_600", timeout=8_000)
    _end_hold(app)
    app.page.wait_for_function("() => connectionAttempt === null", timeout=8_000)
    peers = app.page.evaluate("() => window.__rtc.peers.length")
    app.repair_endpoint("/api/offer")
    app.page.evaluate("() => Reconnect.now()")
    app.page.wait_for_function("(n) => window.__rtc.peers.length > n", arg=peers, timeout=8_000)
    app.await_connection_attempt()
    app.drive("connected")
    app.open_channel()

    wait_for_phase(app, "end")
    turns = list(wire_turns(app).values())
    assert len(turns) == 1, [ramp_span(turn) for turn in turns]
    if kind == "worklet":
        located = locate_with_whole_buffer_inserts(turns[0], [-(index + 1) for index in range(32_000)])
        assert located["mismatch"] is None, json.dumps(located)
    else:
        assert_whole_ramp(turns[0], 0, 32_000)
    again = app.page.evaluate("() => window.__rampMic.requests") - asked
    assert again <= 1, f"the microphone was asked for {again} more times during one outage"
