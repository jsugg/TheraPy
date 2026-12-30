"""Every voice gesture keeps one whole, resendable copy of what the owner said.

Tap and hands-free used to entrust speech to RTP alone. A channel or peer drop
mid-utterance then lost the words already sent, with no id, acknowledgement, or
way to retry them. Their turns now take the same ``audio_turn`` path as hold:
one begin, PCM chunks, and one end retained under one id until the server
accepts it.

The local microphone must remain alive while those turns are captured because
its level is what closes a latched tap and opens and closes hands-free turns.
Only the sender's RTP copy is detached. Hands-free also keeps a bounded slice of
audio from before detected onset, so the reliable copy does not begin halfway
through the first syllable.
"""

from __future__ import annotations

import math
from base64 import b64decode
from typing import Any, Literal, cast

import numpy as np
import pytest
from playwright.sync_api import TimeoutError as PlaywrightTimeoutError

from tests.suites.dom.capture_input_observer import observe_capture_input
from tests.suites.dom.harness import CAPTURE_KIND_PARAMS, AppHarness, use_capture_kind
from tests.suites.dom.ramp_microphone import (
    assert_whole_ramp,
    open_ramp_microphone,
    play,
    wait_for_phase,
    wire_turn_order,
    wire_turns,
)
from tests.suites.dom.scheduled_render_ramp import (
    DEVICE_RAMP_PERIOD,
    DEVICE_RAMP_STEP,
    expected_wire_pcm,
    simulate_default_audio_rate,
)
from tests.suites.dom.sender_stability import (
    observe_native_microphone_clones,
    restore_hands_free_vad,
    silence_hands_free_vad,
    wait_for_silent_native_read,
)
from tests.suites.dom.test_capture_graph_failure_recovery import (
    _spy_on_retained_drafts,  # pyright: ignore[reportPrivateUsage]
)
from tests.suites.dom.voice_capture_observer import (
    observe_native_capture,
    wait_for_capture_progress,
)
from tests.utils.ramp_clips import locate_with_whole_buffer_inserts

pytestmark = pytest.mark.dom

type VoiceMode = Literal["tap", "hands-free"]


def _live(app: AppHarness) -> None:
    """Take the current peer to an open channel that can carry a turn."""
    app.start_conversation()
    app.open_channel()
    app.drive("connected")
    # A press before the microphone's first sound waits for it.
    app.page.wait_for_function("() => !captureGraph?.ledger || voiceCaptureWasLive", timeout=8_000)
    observe_native_capture(app)


def _begin_turn(app: AppHarness, mode: VoiceMode) -> None:
    """Open a turn through the event the dock itself emits."""
    app.page.evaluate(
        """(mode) => document.dispatchEvent(
            new CustomEvent("therapy:voice-start", { detail: { mode } }),
        )""",
        mode,
    )


def _end_turn(app: AppHarness, *, cancelled: bool = False) -> None:
    """Close or abandon a turn through the event the dock itself emits."""
    app.page.evaluate(
        """(cancelled) => document.dispatchEvent(
            new CustomEvent("therapy:voice-end", { detail: { cancelled } }),
        )""",
        cancelled,
    )


def _audio_turns(app: AppHarness) -> list[dict[str, object]]:
    """The buffered voice messages on the channel carrying now, in order."""
    return [message for message in app.sent() if message.get("type") == "audio_turn"]


def _wait_for_phase(app: AppHarness, phase: str, timeout: int = 3000) -> None:
    """Wait until the current channel carries one requested turn phase."""
    app.page.wait_for_function(
        """(want) => (window.__rtc.channel()?.sent || [])
            .map((raw) => JSON.parse(raw))
            .some((message) => message.type === "audio_turn"
                && message.phase === want)""",
        arg=phase,
        timeout=timeout,
    )


def _watch_capture_port(app: AppHarness) -> None:
    """Count stops answered and later frames without replacing the real path.

    Both producers answer every stop with exactly one `done`, so each `done`
    message counts once.
    """
    app.page.wait_for_function("() => captureGraph !== null", timeout=8_000)
    app.page.evaluate(
        """() => {
            window.__captureProbe = { done: 0, framesAfterDone: 0 };
            if (captureGraph.ledger) {
                const witness = window.__ledgerCaptureProgress;
                window.__captureProbe = {
                    get done() { return witness.settled.size; },
                    get framesAfterDone() { return witness.framesAfterDone; },
                };
                return;
            }
            const watch = (port, isFrame) => {
                const handleMessage = port.onmessage;
                port.onmessage = (event) => {
                    if (event.data?.done) window.__captureProbe.done += 1;
                    else if (isFrame(event.data) && window.__captureProbe.done > 0) {
                        window.__captureProbe.framesAfterDone += 1;
                    }
                    handleMessage.call(port, event);
                };
            };
            if (captureNode) watch(captureNode.port, (data) => data instanceof Int16Array);
            else watch(captureGraph.worker, (data) => data?.pcm instanceof Int16Array);
        }""",
    )


def _wait_for_capture_done(app: AppHarness, count: int) -> None:
    """Wait for the real worklet to complete the requested number of stops."""
    app.page.wait_for_function(
        "(count) => window.__captureProbe.done >= count",
        arg=count,
        timeout=3000,
    )


def _capture_progress(app: AppHarness) -> dict[str, int]:
    """Return worklet progress and the samples still owned by the open turn."""
    return app.page.evaluate(
        """() => ({
            frames: window.__captureProbe.framesAfterDone,
            samples: capturedChunks.reduce((total, chunk) => total + chunk.length, 0),
        })""",
    )


def _wait_for_later_capture_frame(app: AppHarness, frames: int) -> None:
    """Wait until recording produces another frame after an observed stop."""
    app.page.wait_for_function(
        "(count) => window.__captureProbe.framesAfterDone > count",
        arg=frames,
        timeout=3000,
    )


def _wait_for_client_ready(app: AppHarness) -> None:
    """Wait until the current channel has completed logical client readiness."""
    app.page.wait_for_function(
        """() => (window.__rtc.channel()?.sent || []).some((raw) => {
          try { return JSON.parse(raw).type === "client_ready"; }
          catch { return false; }
        })""",
        timeout=5_000,
    )


def _remember_live_mic(app: AppHarness) -> None:
    """Capture the live audio microphone identity before a route transition."""
    app.page.wait_for_function(
        """() => micTrack !== null
            && micTrack.kind === "audio"
            && micTrack.readyState === "live"
        """,
        timeout=3_000,
    )
    app.page.evaluate(
        "() => { window.__expectedVoiceModeMicTrack = micTrack; }",
    )


def test_named_turn_progress_predicate_diagnostic(app: AppHarness) -> None:
    """Report the strict progress predicate without making it an admission gate."""
    _live(app)
    app.page.evaluate(
        """() => {
          const probe = { callbacks: 0, requested: true, id: null, stopped: false };
          const tick = () => {
            probe.callbacks += 1;
            if (!probe.stopped) probe.id = requestAnimationFrame(tick);
          };
          probe.id = requestAnimationFrame(tick);
          window.__voiceModeRafProbe = probe;
          window.__voiceModePollCalls = {
            default: { count: 0, first: null, last: null },
            numeric: { count: 0, first: null, last: null },
          };
          window.__recordVoiceModePoll = (name, turnId, samples, retained, result) => {
            const record = {
              turnIdType: typeof turnId,
              turnIdIsNull: turnId === null,
              samplesType: typeof samples,
              numericSampleValue: typeof samples === "number" ? samples : null,
              audioTurnIdType: typeof audioTurnId,
              audioTurnIdLength: typeof audioTurnId === "string"
                ? audioTurnId.length : 0,
              idMatch: turnId === null || audioTurnId === turnId,
              captureActive,
              captureStreamMode,
              retainedCount: retained,
              retainedGreater: retained > samples,
              computedResult: result,
            };
            const calls = window.__voiceModePollCalls[name];
            calls.count += 1;
            if (calls.first === null) calls.first = record;
            calls.last = record;
          };
        }"""
    )
    try:
        _begin_turn(app, "hands-free")
        _wait_for_phase(app, "begin")
        argument = {"turnId": None, "samples": 0}
        poll_observed = True
        try:
            app.page.wait_for_function(
                """({ turnId, samples }) => {
                  const retained = capturedChunks.reduce(
                    (total, chunk) => total + chunk.length, 0,
                  );
                  const result = typeof audioTurnId === "string"
                    && audioTurnId.length > 0
                    && (turnId === null || audioTurnId === turnId)
                    && captureActive === true
                    && captureStreamMode === "turn"
                    && retained > samples;
                  window.__recordVoiceModePoll(
                    "default", turnId, samples, retained, result,
                  );
                  return result;
                }""",
                arg=argument,
                timeout=5_000,
            )
        except PlaywrightTimeoutError:
            poll_observed = False
        numeric_poll_observed = True
        try:
            app.page.wait_for_function(
                """({ turnId, samples }) => {
                  const retained = capturedChunks.reduce(
                    (total, chunk) => total + chunk.length, 0,
                  );
                  const result = typeof audioTurnId === "string"
                    && audioTurnId.length > 0
                    && (turnId === null || audioTurnId === turnId)
                    && captureActive === true
                    && captureStreamMode === "turn"
                    && retained > samples;
                  window.__recordVoiceModePoll(
                    "numeric", turnId, samples, retained, result,
                  );
                  return result;
                }""",
                arg=argument,
                polling=50,
                timeout=5_000,
            )
        except PlaywrightTimeoutError:
            numeric_poll_observed = False
        raw = app.page.evaluate(
            """({ argument, pollObserved, numericPollObserved }) => {
              const retained = capturedChunks.reduce(
                (total, chunk) => total + chunk.length, 0,
              );
              const idMatch = argument.turnId === null
                || audioTurnId === argument.turnId;
              const modeTurn = captureStreamMode === "turn";
              return {
                pollObserved,
                numericPollObserved,
                rafCallbacks: window.__voiceModeRafProbe.callbacks,
                rafRequested: window.__voiceModeRafProbe.requested,
                rafRequestIdType: typeof window.__voiceModeRafProbe.id,
                defaultPollCalls: window.__voiceModePollCalls.default,
                numericPollCalls: window.__voiceModePollCalls.numeric,
                argumentTurnIdType: typeof argument.turnId,
                argumentTurnIdIsNull: argument.turnId === null,
                argumentSamplesType: typeof argument.samples,
                argumentSamples: argument.samples,
                audioTurnIdType: typeof audioTurnId,
                audioTurnIdLength: typeof audioTurnId === "string"
                  ? audioTurnId.length : 0,
                idMatch,
                captureActive,
                captureStreamMode,
                modeTurn,
                retainedSamples: retained,
                retainedGreater: retained > argument.samples,
                exactPredicateAtSnapshot: typeof audioTurnId === "string"
                  && audioTurnId.length > 0
                  && idMatch
                  && captureActive === true
                  && modeTurn
                  && retained > argument.samples,
                captureSourcePresent: captureSource !== null,
                captureNodePresent: captureGraph !== null,
                captureContextState: captureContext?.state ?? null,
                micTrackEnabled: micTrack?.enabled ?? null,
                senderTrackNull: micSenderRoute?.sender.track == null,
                desiredTrackNull: micSenderRoute?.desiredTrack == null,
                appliedRevision: micSenderRoute?.appliedRevision ?? null,
                revision: micSenderRoute?.revision ?? null,
                captureUnavailable,
                beginCount: (window.__rtc.channel()?.sent || [])
                  .map((item) => JSON.parse(item))
                  .filter((message) => message.type === "audio_turn"
                    && message.phase === "begin").length,
              };
            }""",
            {
                "argument": argument,
                "pollObserved": poll_observed,
                "numericPollObserved": numeric_poll_observed,
            },
        )
        assert isinstance(raw, dict)
        state = cast("dict[str, object]", raw)
        print(f"VOICE_MODE_PROGRESS_DIAGNOSTIC {state}", flush=True)
        assert set(state) == {
            "pollObserved",
            "numericPollObserved",
            "rafCallbacks",
            "rafRequested",
            "rafRequestIdType",
            "defaultPollCalls",
            "numericPollCalls",
            "argumentTurnIdType",
            "argumentTurnIdIsNull",
            "argumentSamplesType",
            "argumentSamples",
            "audioTurnIdType",
            "audioTurnIdLength",
            "idMatch",
            "captureActive",
            "captureStreamMode",
            "modeTurn",
            "retainedSamples",
            "retainedGreater",
            "exactPredicateAtSnapshot",
            "captureSourcePresent",
            "captureNodePresent",
            "captureContextState",
            "micTrackEnabled",
            "senderTrackNull",
            "desiredTrackNull",
            "appliedRevision",
            "revision",
            "captureUnavailable",
            "beginCount",
        }
        assert isinstance(state["beginCount"], int)
        assert state["beginCount"] > 0
        assert isinstance(state["retainedSamples"], int)
        assert isinstance(state["rafCallbacks"], int)
        assert not isinstance(state["rafCallbacks"], bool)
        assert state["rafRequested"] is True
        assert state["rafRequestIdType"] == "number"
        for key in ("defaultPollCalls", "numericPollCalls"):
            calls_raw = state[key]
            assert isinstance(calls_raw, dict)
            calls_mapping = cast("dict[object, object]", calls_raw)
            assert all(isinstance(name, str) for name in calls_mapping)
            calls = cast("dict[str, object]", calls_mapping)
            assert set(calls) == {"count", "first", "last"}
            assert isinstance(calls["count"], int)
            assert not isinstance(calls["count"], bool)
            assert calls["count"] > 0
            for boundary in ("first", "last"):
                record_raw = calls[boundary]
                assert isinstance(record_raw, dict)
                record_mapping = cast("dict[object, object]", record_raw)
                assert all(isinstance(name, str) for name in record_mapping)
                record = cast("dict[str, object]", record_mapping)
                assert set(record) == {
                    "turnIdType",
                    "turnIdIsNull",
                    "samplesType",
                    "numericSampleValue",
                    "audioTurnIdType",
                    "audioTurnIdLength",
                    "idMatch",
                    "captureActive",
                    "captureStreamMode",
                    "retainedCount",
                    "retainedGreater",
                    "computedResult",
                }
                for name in (
                    "turnIdType",
                    "samplesType",
                    "audioTurnIdType",
                    "captureStreamMode",
                ):
                    assert isinstance(record[name], str)
                for name in ("audioTurnIdLength", "retainedCount"):
                    assert isinstance(record[name], int)
                    assert not isinstance(record[name], bool)
                numeric_sample = record["numericSampleValue"]
                assert numeric_sample is None or isinstance(
                    numeric_sample, (int, float)
                )
                assert not isinstance(numeric_sample, bool)
                for name in (
                    "turnIdIsNull",
                    "idMatch",
                    "captureActive",
                    "retainedGreater",
                    "computedResult",
                ):
                    assert isinstance(record[name], bool)
        assert isinstance(state["captureStreamMode"], str)
        for key in ("argumentTurnIdType", "argumentSamplesType", "audioTurnIdType"):
            assert isinstance(state[key], str)
        for key in ("argumentSamples", "audioTurnIdLength"):
            assert isinstance(state[key], int)
            assert not isinstance(state[key], bool)
        assert isinstance(state["captureContextState"], (str, type(None)))
        assert isinstance(state["micTrackEnabled"], (bool, type(None)))
        for key in ("appliedRevision", "revision"):
            value = state[key]
            assert isinstance(value, (int, type(None)))
            assert not isinstance(value, bool)
        for key in (
            "pollObserved",
            "numericPollObserved",
            "rafRequested",
            "argumentTurnIdIsNull",
            "idMatch",
            "captureActive",
            "modeTurn",
            "retainedGreater",
            "exactPredicateAtSnapshot",
            "captureSourcePresent",
            "captureNodePresent",
            "senderTrackNull",
            "desiredTrackNull",
            "captureUnavailable",
        ):
            assert isinstance(state[key], bool)
    finally:
        try:
            app.page.evaluate(
                """() => {
                  const probe = window.__voiceModeRafProbe;
                  probe.stopped = true;
                  cancelAnimationFrame(probe.id);
                }"""
            )
        finally:
            _end_turn(app, cancelled=True)


def _assert_one_complete_turn(
    messages: list[dict[str, object]],
    *,
    owner_action: str,
) -> str:
    """Assert one complete, identified PCM turn and return its id."""
    phases = [message.get("phase") for message in messages]
    assert phases.count("begin") == 1, (
        f"{owner_action} did not open exactly one reliable turn (phases={phases})"
    )
    assert phases.count("end") == 1, (
        f"{owner_action} did not close exactly one reliable turn (phases={phases})"
    )
    assert any(
        message.get("phase") == "chunk" and message.get("pcm") for message in messages
    ), f"{owner_action} reached the channel without the owner's recorded words"
    turn_ids = {message.get("turn_id") for message in messages}
    assert len(turn_ids) == 1, (
        f"{owner_action} was split across ids the server cannot dedupe (ids={turn_ids})"
    )
    assert None not in turn_ids, (
        f"{owner_action} arrived without an id the server can acknowledge"
    )
    (turn_id,) = turn_ids
    assert isinstance(turn_id, str), (
        f"{owner_action} arrived without an id the server can acknowledge"
    )
    assert turn_id, f"{owner_action} arrived with an empty id the server cannot confirm"
    return turn_id


def _reconnect_mid_turn(app: AppHarness) -> None:
    """Replace the carrying peer without closing the turn being captured."""
    before = app.page.evaluate("() => window.__rtc.peers.length")
    app.close_channel()
    app.page.evaluate(
        "() => { startConversation().catch(observeConnectionRejection); }",
    )
    app.page.wait_for_function(
        "(count) => window.__rtc.peers.length > count",
        arg=before,
        timeout=8000,
    )
    app.await_connection_attempt()
    app.drive("connected")
    app.open_channel()


def test_a_hands_free_turn_is_delivered_as_one_buffered_turn(
    app: AppHarness,
) -> None:
    """The point: one hands-free utterance reaches the acked path whole."""
    _live(app)

    _begin_turn(app, "hands-free")
    _wait_for_phase(app, "begin")
    wait_for_capture_progress(app)
    _end_turn(app)
    _wait_for_phase(app, "end")

    _assert_one_complete_turn(
        _audio_turns(app),
        owner_action="the hands-free utterance",
    )


def test_a_latched_tap_turn_is_delivered_as_one_buffered_turn(
    app: AppHarness,
) -> None:
    """The point: one latched tap utterance reaches the acked path whole."""
    _live(app)

    _begin_turn(app, "tap")
    _wait_for_phase(app, "begin")
    wait_for_capture_progress(app)
    _end_turn(app)
    _wait_for_phase(app, "end")

    _assert_one_complete_turn(
        _audio_turns(app),
        owner_action="the latched tap utterance",
    )


@pytest.mark.parametrize("mode", ["tap", "hands-free"])
def test_buffered_voice_detaches_only_the_sender(
    app: AppHarness,
    mode: VoiceMode,
) -> None:
    """The point: the server gets no RTP twin while local detection stays alive."""
    open_ramp_microphone(app)
    if mode == "hands-free":
        observe_native_microphone_clones(app)
    _live(app)
    if mode == "hands-free":
        silence_hands_free_vad(app)
        wait_for_silent_native_read(app)
        _remember_live_mic(app)
        app.page.evaluate("() => Companion.onMicMode('open')")
        app.page.wait_for_function(
            """() => micTrack === window.__expectedVoiceModeMicTrack
                && micTrack !== null
                && micTrack.kind === "audio"
                && micTrack.readyState === "live"
                && micTrack.enabled === true
                && window.__rtc.latest().getSenders()[0]?.track
                  === (captureGraph?.ledger ? null : window.__expectedVoiceModeMicTrack)
                && micSenderRoute.desiredTrack
                  === (captureGraph?.ledger ? null : window.__expectedVoiceModeMicTrack)
                && micSenderRoute.appliedRevision === micSenderRoute.revision""",
            timeout=3_000,
        )
    else:
        assert app.page.evaluate(
            "() => window.__rtc.latest().getSenders()[0]?.track === null",
        ), "push-to-talk did not keep its idle sender trackless"

    _begin_turn(app, mode)
    _wait_for_phase(app, "begin")
    routing = app.page.evaluate(
        """() => ({
            senderDetached: window.__rtc.latest().getSenders()[0]?.track === null,
            localTrackAlive: micTrack?.enabled === true,
        })""",
    )

    assert routing["senderDetached"], (
        f"{mode} sent a lossy RTP copy beside the reliable buffered turn"
    )
    assert routing["localTrackAlive"], (
        f"{mode} silenced the local level that decides the owner's turn boundary"
    )

    play(app, 1_600, 0)
    _end_turn(app)
    _wait_for_phase(app, "end")
    if mode == "hands-free":
        app.page.wait_for_function(
            """() => micTrack === window.__expectedVoiceModeMicTrack
                && micTrack !== null
                && micTrack.kind === "audio"
                && micTrack.readyState === "live"
                && micTrack.enabled === true
                && window.__rtc.latest().getSenders()[0]?.track
                  === (captureGraph?.ledger ? null : window.__expectedVoiceModeMicTrack)
                && micSenderRoute.desiredTrack
                  === (captureGraph?.ledger ? null : window.__expectedVoiceModeMicTrack)
                && micSenderRoute.appliedRevision === micSenderRoute.revision""",
            timeout=3_000,
        )
        restore_hands_free_vad(app)
    else:
        app.page.wait_for_function(
            """() => window.__rtc.latest().getSenders()[0]?.track === null
                && micSenderRoute.desiredTrack === null
                && micSenderRoute.appliedRevision === micSenderRoute.revision""",
            timeout=3_000,
        )


@pytest.mark.parametrize("mode", ["tap", "hands-free"])
def test_a_buffered_voice_turn_survives_a_reconnect_under_its_original_id(
    app: AppHarness,
    mode: VoiceMode,
) -> None:
    """The point: a drop mid-utterance cannot cut off tap or hands-free words."""
    _live(app)
    _begin_turn(app, mode)
    _wait_for_phase(app, "begin")
    turn_id, before_reconnect = wait_for_capture_progress(app)
    original = _audio_turns(app)
    original_id = original[0].get("turn_id")
    assert isinstance(original_id, str), (
        f"{mode} began without the id its replacement channel must preserve"
    )
    assert original_id, (
        f"{mode} began with an empty id its replacement channel cannot preserve"
    )

    _reconnect_mid_turn(app)
    wait_for_capture_progress(
        app,
        turn_id=turn_id,
        more_than=before_reconnect,
    )
    _end_turn(app)
    _wait_for_phase(app, "end")

    resent_id = _assert_one_complete_turn(
        _audio_turns(app),
        owner_action=f"the {mode} utterance spoken across a reconnect",
    )
    assert resent_id == original_id, (
        f"{mode} changed id across the drop; the server could store it twice"
    )


@pytest.mark.parametrize("kind", CAPTURE_KIND_PARAMS)
@pytest.mark.parametrize("mode", ["tap", "hands-free"])
def test_a_cancelled_buffered_voice_turn_leaves_nothing_to_resend(
    app: AppHarness,
    mode: VoiceMode,
    kind: str,
) -> None:
    """The point: an abandoned tap or hands-free turn stays abandoned."""
    use_capture_kind(app, kind)
    _live(app)
    _watch_capture_port(app)
    _begin_turn(app, mode)
    _wait_for_phase(app, "begin")
    turn_id, before_reconnect = wait_for_capture_progress(app)
    _reconnect_mid_turn(app)
    wait_for_capture_progress(
        app,
        turn_id=turn_id,
        more_than=before_reconnect,
    )

    _end_turn(app, cancelled=True)
    _wait_for_capture_done(app, 1)
    app.page.wait_for_function(
        """(turnId) => captureActive === false
            && captureStreamMode === "idle"
            && !audioTurnOutbox.has(turnId)""",
        arg=turn_id,
        timeout=3_000,
    )
    _reconnect_mid_turn(app)
    _wait_for_client_ready(app)

    messages = _audio_turns(app)
    assert not messages, (
        f"the cancelled {mode} turn remained resendable after another reconnect "
        f"(messages={messages})"
    )


@pytest.mark.parametrize("mode", ["tap", "hands-free"])
def test_capture_unavailable_only_keeps_hands_free_live(
    app: AppHarness,
    mode: VoiceMode,
) -> None:
    """Only hands-free may degrade to RTP when reliable capture is unavailable."""
    if mode == "hands-free":
        observe_native_microphone_clones(app)
    _live(app)
    _wait_for_client_ready(app)
    ledger = app.page.evaluate("() => Boolean(captureGraph?.ledger)")
    if mode == "hands-free":
        silence_hands_free_vad(app)
        wait_for_silent_native_read(app)
        _remember_live_mic(app)
        app.page.evaluate("() => Companion.onMicMode('open')")
        app.page.wait_for_function(
            """() => micTrack === window.__expectedVoiceModeMicTrack
                && micTrack !== null
                && micTrack.kind === "audio"
                && micTrack.readyState === "live"
                && micTrack.enabled === true
                && window.__rtc.latest().getSenders()[0]?.track
                  === (captureGraph?.ledger ? null : window.__expectedVoiceModeMicTrack)
                && micSenderRoute.desiredTrack
                  === (captureGraph?.ledger ? null : window.__expectedVoiceModeMicTrack)
                && micSenderRoute.appliedRevision === micSenderRoute.revision""",
            timeout=3_000,
        )
    app.page.evaluate(
        "() => { captureUnavailable = true; teardownAudioCapture(); }",
    )

    _begin_turn(app, mode)
    if mode == "tap":
        app.page.wait_for_function(
            """() => captureUnavailable === true
                && bufferedTurnMode === null
                && captureActive === false
                && captureRequested === false
                && captureArmRequested === false
                && pushCaptureOwned === false
                && captureStreamMode === "idle"
                && window.__rtc.latest().getSenders()[0]?.track === null
                && micTrack?.enabled === false
                && micSenderRoute.desiredTrack === null
                && micSenderRoute.appliedRevision === micSenderRoute.revision""",
            timeout=3_000,
        )
        assert app.turn == {"state": "failed", "reason": "not_recorded"}
        assert _audio_turns(app) == []
        assert not any(message.get("type") == "turn_hold" for message in app.sent())
        assert app.turn == {"state": "failed", "reason": "not_recorded"}
        ownership = app.page.evaluate(
            """() => ({
              bufferedTurnMode,
              captureActive,
              captureRequested,
              captureArmRequested,
              pushCaptureOwned,
              desiredTrackNull: micSenderRoute.desiredTrack === null,
              routeSettled: micSenderRoute.appliedRevision === micSenderRoute.revision,
            })"""
        )
        assert ownership == {
            "bufferedTurnMode": None,
            "captureActive": False,
            "captureRequested": False,
            "captureArmRequested": False,
            "pushCaptureOwned": False,
            "desiredTrackNull": True,
            "routeSettled": True,
        }
        assert _audio_turns(app) == []
        assert not any(message.get("type") == "turn_hold" for message in app.sent())
        return

    app.page.wait_for_function(
        """() => captureUnavailable === true
            && bufferedTurnMode === null
            && captureActive === false
            && captureRequested === false
            && captureArmRequested === false
            && captureStreamMode === "idle"
            && micTrack !== null
            && micTrack.kind === "audio"
            && micTrack.readyState === "live"
            && micTrack.enabled === true
            && micTrack === window.__expectedVoiceModeMicTrack
            && window.__rtc.latest().getSenders()[0]?.track
              === window.__expectedVoiceModeMicTrack
            && micSenderRoute !== null
            && micSenderRoute.sender === window.__rtc.latest().getSenders()[0]
            && micSenderRoute.desiredTrack
              === window.__expectedVoiceModeMicTrack
            && micSenderRoute.appliedRevision === micSenderRoute.revision""",
        timeout=3_000,
    )

    assert _audio_turns(app) == [], (
        "hands-free claimed the unavailable buffered path instead of streaming live"
    )
    assert app.page.evaluate(
        """() => micTrack !== null
          && micTrack.kind === "audio"
          && micTrack.readyState === "live"
          && micTrack.enabled === true
          && micTrack === window.__expectedVoiceModeMicTrack
          && window.__rtc.latest().getSenders()[0]?.track
            === window.__expectedVoiceModeMicTrack""",
    ), "hands-free detached its only working audio path after capture failed"
    assert not any(message.get("type") == "turn_hold" for message in app.sent()), (
        "hands-free sent the hold-only endpoint suppression message"
    )
    _end_turn(app)
    if not ledger:
        return
    assert app.page.evaluate("() => captureGraph === null && Boolean(captureStandbyGraph?.ledger)")
    # The next press activates the prepared graph: hands-free is its again, off the live sender.
    app.page.evaluate("() => activatePreparedCaptureGraph()")
    app.page.wait_for_function(
        """() => Boolean(captureGraph?.ledger)
            && window.__rtc.latest().getSenders()[0]?.track === null
            && micSenderRoute.desiredTrack === null
            && micSenderRoute.appliedRevision === micSenderRoute.revision
            && micTrack?.enabled === true""",
        timeout=3_000,
    )


def test_rejected_gesture_cannot_suppress_the_next_real_release(
    app: AppHarness,
) -> None:
    """A dock-reset rejection cannot consume the next accepted gesture's release."""
    _live(app)
    native = app.page.evaluate("() => !!captureGraph.ledger")
    app.page.evaluate(
        """native => {
          if (native) {
            window.__restoreRejectedAdmission = admitNativeGesture;
            admitNativeGesture = async () => false;
          } else {
            captureUnavailable = true;
            teardownAudioCapture();
          }
          const mic = document.getElementById("mic");
          mic.dispatchEvent(new PointerEvent("pointerdown", {
            pointerId: 1, isPrimary: true, button: 0, buttons: 1,
            clientY: 200, bubbles: true,
          }));
        }""",
        native,
    )
    app.page.wait_for_function(
        """() => window.Turn.state === "failed"
            && window.Turn.reason === 'not_recorded'""",
        timeout=3_000,
    )
    app.page.evaluate(
        """() => document.getElementById("mic").dispatchEvent(
          new PointerEvent("pointerup", {
            pointerId: 1, isPrimary: true, button: 0, bubbles: true,
          }),
        )"""
    )

    app.page.evaluate(
        """native => {
          if (native) {
            admitNativeGesture = window.__restoreRejectedAdmission;
          } else {
            captureUnavailable = false;
            attachCaptureSource(new MediaStream([micTrack]));
            resumeAudioCaptureGraph();
          }
          const mic = document.getElementById("mic");
          mic.dispatchEvent(new PointerEvent("pointerdown", {
            pointerId: 2, isPrimary: true, button: 0, buttons: 1,
            clientY: 200, bubbles: true,
          }));
        }""",
        native,
    )
    _wait_for_phase(app, "begin")
    app.page.wait_for_function(
        """() => captureGraph?.ledger ? nativeRows.get(nativeGesture)?.policyAdmitted
          : captureActive === true""", timeout=5000,
    )
    wait_for_capture_progress(app, nonzero=True)
    app.page.evaluate(
        """() => document.getElementById("mic").dispatchEvent(
          new PointerEvent("pointerup", {
            pointerId: 2, isPrimary: true, button: 0, bubbles: true,
          }),
        )"""
    )
    _wait_for_phase(app, "end")
    app.page.wait_for_function(
        """() => captureGraph?.ledger ? nativeGesture===null && nativeRows.size===0
          : captureActive === false && captureStreamMode === 'idle'""",
        timeout=3_000,
    )
    _assert_one_complete_turn(
        _audio_turns(app),
        owner_action="the accepted hold after a rejected tap",
    )


@pytest.mark.parametrize("device_rate", [16_000, 44_100, 48_000])
@pytest.mark.parametrize("partial_window", [False, True], ids=["full-window", "partial-window"])
def test_hands_free_pre_roll_is_bounded_and_seeds_the_turn(
    app: AppHarness, device_rate: int, partial_window: bool,
) -> None:
    """The point: detected onset keeps its first syllable without an idle leak."""
    simulate_default_audio_rate(app, device_rate)
    use_capture_kind(app, "worklet")
    if app.page.evaluate("() => Boolean(captureGraph?.ledger)"):
        _assert_a_detected_onset_is_seeded_by_the_lookback(app, device_rate, partial_window)
        return
    _live(app)
    app.page.evaluate(
        """() => document.dispatchEvent(
            new CustomEvent("therapy:hands-free", {
                detail: { enabled: true },
            }),
        )""",
    )
    app.page.wait_for_function(
        "() => handsFreePreRollSamples === AUDIO_TURN_PRE_ROLL_SAMPLES",
        timeout=3000,
    )
    pre_roll = app.page.evaluate(
        """() => ({
            samples: handsFreePreRollSamples,
            limit: AUDIO_TURN_PRE_ROLL_SAMPLES,
        })""",
    )
    assert 0 < pre_roll["samples"] <= pre_roll["limit"], (
        "idle hands-free audio grew past its bounded pre-roll"
    )

    _begin_turn(app, "hands-free")
    _wait_for_phase(app, "begin")
    _end_turn(app)
    _wait_for_phase(app, "end")

    chunks: list[str] = []
    for message in _audio_turns(app):
        pcm = message.get("pcm")
        if message.get("phase") == "chunk" and isinstance(pcm, str):
            chunks.append(pcm)
    seeded_samples = sum(len(b64decode(chunk)) // 2 for chunk in chunks)
    assert seeded_samples >= pre_roll["limit"], (
        "the hands-free turn opened after onset but discarded the audio before it"
    )


# The ledger seeds a detector-opened turn with `AUTO_LOOKBACK_US` (400 ms) before its onset sample.
_LOOKBACK_SAMPLES = 6_400
# The voice meter evaluates non-overlapping 50 ms windows.
_DETECTOR_WINDOW_SAMPLES = 800


def _assert_a_detected_onset_is_seeded_by_the_lookback(
    app: AppHarness, rate: int, partial_window: bool,
) -> None:
    observe_capture_input(app)
    open_ramp_microphone(app)
    app.page.evaluate("""() => {
      const create=AudioContext.prototype.createMediaStreamSource;
      AudioContext.prototype.createMediaStreamSource=function(stream) {
        const track=stream.getAudioTracks()[0];
        if(!window.__captureLedger.clones.includes(track)) return Reflect.apply(create,this,[stream]);
        const node=this.createGain(),silence=this.createConstantSource();
        silence.offset.value=0;silence.connect(node);silence.start();
        window.__preRollInput={context:this,node,track};
        return node;
      };
    }""")
    _live(app)
    app.page.wait_for_function("() => captureGraph?.ledger && captureSource !== null", timeout=8_000)
    assert app.page.evaluate("() => __preRollInput.context === captureContext && captureContext.sampleRate") == rate
    app.page.click("#hands-free")
    app.page.wait_for_function("() => !pushToTalk && captureSource && !nativeGesture", timeout=3_000)
    app.page.wait_for_timeout(800)
    schedule=app.page.evaluate("""({partial,period,step}) => {
      const {context,node,track}=__preRollInput,rate=context.sampleRate;
      if(!track.enabled) throw Error('hands-free clone is disabled');
      const attach=__captureInputObservation.commands.findLast(command=>command.type==='attach');
      const origin=__captureInputObservation.raw.find(block=>block.sourceEpoch===attach.sourceEpoch).stamp;
      const windowFrames=Math.round(rate/20),ahead=Math.round(context.currentTime*rate)+512;
      const first=origin+Math.ceil((ahead-origin+32)/windowFrames)*windowFrames-(partial?32:0);
      const samples=rate,buffer=context.createBuffer(1,samples,rate),values=buffer.getChannelData(0);
      for(let i=0;i<samples;i++) values[i]=-((i%period)+1)*step/32768;
      const source=context.createBufferSource();source.buffer=buffer;source.connect(node);source.start(first/rate);
      return {first,end:first+samples,rate,source:attach.source,worker:attach.worker,sourceEpoch:attach.sourceEpoch,origin};
    }""", {"partial":partial_window,"period":DEVICE_RAMP_PERIOD,"step":DEVICE_RAMP_STEP})
    app.page.wait_for_function(
        """() => (window.__rtc.channel()?.sent || []).map(JSON.parse)
            .some(m=>m.type==='audio_turn' && m.phase==='end' && m.seq>1)""", timeout=12_000,
    )
    # A slow observation read can outlast the ACK deadline and cause a legitimate resend.
    transfer = _audio_turns(app)
    turn_id = _assert_one_complete_turn(transfer, owner_action="the hands-free pre-roll")
    assert transfer[0]["session_id"] == "test-session"
    assert transfer[0]["phase"] == "begin"
    assert transfer[-1]["phase"] == "end"
    assert [message["seq"] for message in transfer] == list(range(len(transfer)))
    pcm: list[int] = []
    for message in transfer[1:-1]:
        assert message["phase"] == "chunk"
        chunk = message["pcm"]
        assert isinstance(chunk, str)
        assert chunk
        raw = b64decode(chunk, validate=True)
        assert len(raw) % 2 == 0
        pcm.extend(int.from_bytes(raw[i:i + 2], "little", signed=True) for i in range(0, len(raw), 2))
    app.receive({"type": "audio_turn_ack", "turn_id": turn_id, "status": "accepted",
                 "acceptance": "durable_audio", "session_id": "test-session"})
    observation: dict[str, Any]=app.page.evaluate("() => __captureInputObservation")
    blocks=[row for row in observation["raw"] if row["sourceEpoch"]==schedule["sourceEpoch"]]
    positions: list[int]=[]
    actual: list[int]=[]
    present: list[bool]=[]
    previous: Any=None
    for block in blocks:
        first=block["stamp"] if previous is None else max(previous,block["stamp"])
        previous=first+block["length"]
        positions.extend(range(first,previous))
        present.extend([block["channel"] is not None]*block["length"])
        actual.extend(int(max(-1,min(1,sample))*(32768 if sample<0 else 32767))
                      for sample in (block["channel"] or [0]*block["length"]))
    expected_raw=[-((frame-schedule["first"])%DEVICE_RAMP_PERIOD+1)*DEVICE_RAMP_STEP
                  if schedule["first"]<=frame<schedule["end"] else 0 for frame in positions]
    assert actual==expected_raw, "the fixture input differs from its independent schedule"
    width=round(_DETECTOR_WINDOW_SAMPLES*rate/16000)
    levels=[math.sqrt(sum((sample/32768)**2 for sample in expected_raw[first:first+width])/width)
            for first in range(0,len(expected_raw)-width+1,width)]
    window=next(index for index,level in enumerate(levels) if level>=0.045)
    onset=(window+1)*width
    effects=[effect for effect in observation["effects"] if effect.get("source")==schedule["source"] and effect.get("worker")==schedule["worker"]]
    meter=next(effect for effect in effects if effect["type"]=="detector" and effect["edge"]=="onset")
    endpoint=next(effect for effect in effects if effect["type"]=="detector" and effect["edge"]=="endpoint")
    assert meter["sample"]==onset, (meter,onset,levels[window-1:window+1])
    first=onset-round(_LOOKBACK_SAMPLES*rate/16000)
    end: int=endpoint["sample"]
    assert 0<=first<end<=len(expected_raw)
    assert all(present[first:end])
    assert positions[first:end]==list(range(positions[first],positions[end-1]+1))
    assert positions[first]<=schedule["first"]<schedule["end"]<=positions[end-1]+1
    speech_first=positions.index(schedule["first"])
    if partial_window:
        assert onset-speech_first>width
        assert levels[window-1]<0.045<=levels[window]
    else:
        assert onset-speech_first==width
    expected=expected_wire_pcm(expected_raw[first:end],rate)
    assert len(pcm)==len(expected), (first,end,len(pcm),len(expected))
    assert np.max(np.abs(np.asarray(pcm,dtype=np.int32)-expected)) <= (0 if rate==16000 else 1)
    assert [m for m in app.sent_on_every_peer() if m.get("type") == "audio_turn"] == transfer
    assert app.page.evaluate("() => __preRollInput.track.enabled")
    print("PREROLL_INDEPENDENT_ONSET",rate,partial_window,onset,first,end,levels[window-1:window+1],flush=True)


@pytest.mark.parametrize("kind", CAPTURE_KIND_PARAMS)
def test_a_tap_after_disarming_hands_free_keeps_its_audio(
    app: AppHarness,
    kind: str,
) -> None:
    """The point: switching hands-free off cannot silence the tap that follows."""
    use_capture_kind(app, kind)
    observe_native_microphone_clones(app)
    _live(app)
    if app.page.evaluate("() => !!captureGraph.ledger"):
        silence_hands_free_vad(app)
        try:
            app.page.click("#hands-free")
            app.page.wait_for_function("""() => !pushToTalk && captureSource && !nativeGesture
              && (captureGraph.kind === 'worklet' || NativeCaptureClock.forPage().status==='ready')""",
                timeout=3000)
            app.page.evaluate("""() => {
              document.getElementById('hands-free').click();
              window.__restoreHandsFreeVadStimulus?.();
              document.dispatchEvent(new CustomEvent('therapy:voice-start',{detail:{mode:'tap'}}));
            }""")
        finally:
            restore_hands_free_vad(app)
        _wait_for_phase(app, "begin")
        turn_id, before = wait_for_capture_progress(app, nonzero=True)
        _, after = wait_for_capture_progress(app, turn_id=turn_id, more_than=before)
        assert after > before
        assert app.page.evaluate("() => pushToTalk && !window.__silentHandsFreeVadTurnOpened")
        _end_turn(app)
        _wait_for_phase(app, "end")
        _assert_one_complete_turn(_audio_turns(app), owner_action="the tap after switching hands-free off")
        return
    app.page.evaluate(
        """() => document.dispatchEvent(
            new CustomEvent("therapy:hands-free", {
                detail: { enabled: true },
            }),
        )""",
    )
    app.page.wait_for_function(
        """(kind) => captureStreamMode === "pre-roll"
            && (kind === "mstp" ? Number.isFinite(captureGraph?.clockWidthUs)
                : handsFreePreRollSamples > 0)""",
        arg=kind,
        timeout=3000,
    )
    _watch_capture_port(app)

    app.page.evaluate(
        """() => {
            document.dispatchEvent(
                new CustomEvent("therapy:hands-free", {
                    detail: { enabled: false },
                }),
            );
            document.dispatchEvent(
                new CustomEvent("therapy:voice-start", {
                    detail: { mode: "tap" },
                }),
            );
        }""",
    )
    _wait_for_phase(app, "begin")
    _wait_for_capture_done(app, 1)
    before = _capture_progress(app)
    _wait_for_later_capture_frame(app, before["frames"])
    after = _capture_progress(app)

    _end_turn(app)
    _wait_for_capture_done(app, 2)
    _wait_for_phase(app, "end")

    _assert_one_complete_turn(
        _audio_turns(app),
        owner_action="the tap opened while hands-free was switching off",
    )
    assert after["samples"] > before["samples"], (
        "the tap stopped retaining the owner's words when the earlier stop completed"
    )


@pytest.mark.parametrize("kind", CAPTURE_KIND_PARAMS)
def test_a_new_turn_preserves_the_turn_that_is_still_stopping(
    app: AppHarness,
    kind: str,
) -> None:
    """The point: a fast second tap cannot wipe the first tap before delivery."""
    use_capture_kind(app, kind)
    if kind == "worklet":
        simulate_default_audio_rate(app, 16_000)
    open_ramp_microphone(app, in_capture_context=kind == "worklet")
    app.page.evaluate("""kind => {
      if (kind !== 'mstp') return;
      const measure=NativeCaptureClock.Provider.prototype.measure;
      NativeCaptureClock.Provider.prototype.measure = async function(...args) {
        const bounds=await Reflect.apply(measure,this,args);
        const extra=(80000-bounds.upperUs+bounds.lowerUs)/2;
        if (extra<=0) return bounds;
        return {...bounds,lowerUs:bounds.lowerUs-extra,upperUs:bounds.upperUs+extra};
      };
    }""", kind)
    _live(app)
    _spy_on_retained_drafts(app)
    _begin_turn(app, "tap")
    _wait_for_phase(app, "begin")
    play(app, 4_000, 0)
    turn_a, _ = wait_for_capture_progress(app, nonzero=True)
    turn_b = app.page.evaluate("""() => {
      document.dispatchEvent(new CustomEvent('therapy:voice-end',{detail:{}}));
      document.dispatchEvent(new CustomEvent('therapy:voice-start',{detail:{mode:'tap'}}));
      return nativeGesture;
    }""")
    assert turn_b
    assert turn_b != turn_a
    play(app, 4_000, 12_000)
    wait_for_capture_progress(app, turn_id=turn_b, nonzero=True)
    _end_turn(app)
    wait_for_phase(app, "end", 1)
    # The second turn waits for the server to take the first.
    app.receive({"type": "audio_turn_ack", "turn_id": turn_a, "status": "accepted",
                 "acceptance": "durable_audio", "session_id": "test-session"})
    wait_for_phase(app, "end", 2)
    assert app.page.evaluate("() => __retained") == []
    assert wire_turn_order(app) == [turn_a, turn_b]
    turns = wire_turns(app)
    for turn, base in ((turn_a, 0), (turn_b, 12_000)):
        if kind == "worklet":
            # Whole-buffer inserts are reported, not failed (2026-10-13); anything else reds.
            # The second press cuts the first turn, so what the graph renders after it opens the second.
            pcm = turns[turn_a] + turns[turn_b]
            assert -(base + 1) in pcm, f"ramp {base} never reached the turn"
            located = locate_with_whole_buffer_inserts(
                pcm[pcm.index(-(base + 1)) :], [-(base + 1 + i) for i in range(4_000)]
            )
            assert located["mismatch"] is None, f"ramp {base} beyond the ruled bounds: {located}"
        else:
            assert_whole_ramp(turns[turn], base, 4_000)
