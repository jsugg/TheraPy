"""Recording has to begin at the touch, not once the gesture has been named.

Tapping is the default way to speak here. The dock cannot know whether a touch
is a tap or a press-and-hold until it has waited long enough to tell, and the
owner is already talking by then — so a turn that only starts recording once the
gesture resolves opens partway through its own first word. Nothing downstream
can recover that: the reliable outbox, the acknowledgement, the redelivery after
a reconnect all guard audio that was captured, and this audio never was.

Touching the button arms the microphone; the turn that follows is seeded with
what was heard while the gesture was still being read. A touch that never
becomes a turn stops the microphone again and keeps nothing.
"""

from __future__ import annotations

import json
from typing import cast

import pytest
from playwright.sync_api import TimeoutError as PlaywrightTimeoutError

from tests.suites.dom.capture_clock_diagnostics import capture_clock_observation
from tests.suites.dom.harness import CAPTURE_KIND_PARAMS, AppHarness, use_capture_kind
from tests.suites.dom.ramp_microphone import (
    assert_whole_ramp,
    open_ramp_microphone,
    play,
    wait_for_phase,
    wire_turns,
)
from tests.suites.dom.sender_stability import (
    assert_silent_hands_free_sender_is_stable,
    observe_native_microphone_clones,
    restore_hands_free_vad,
    silence_hands_free_vad,
    wait_for_silent_native_read,
)
from tests.suites.dom.voice_capture_observer import (
    observe_native_capture,
    wait_for_capture_progress,
)

pytestmark = pytest.mark.dom


def _live(app: AppHarness, kind: str = "mstp") -> None:
    """Take the current peer to an open channel that can carry a voice turn."""
    observe_native_microphone_clones(app)
    app.start_conversation()
    app.open_channel()
    app.drive("connected")
    app.page.wait_for_function(
        "(kind) => captureGraph?.kind === kind", arg=kind, timeout=8000
    )


def _arm(app: AppHarness) -> None:
    """Touch the button, as the dock reports the moment a finger lands."""
    app.page.evaluate(
        """() => document.dispatchEvent(new CustomEvent("therapy:voice-arm"))""",
    )


def _disarm(app: AppHarness) -> None:
    """Lift or slide away without ever opening a turn."""
    app.page.evaluate(
        """() => document.dispatchEvent(new CustomEvent("therapy:voice-disarm"))""",
    )


def _begin_tap_turn(app: AppHarness) -> None:
    """Open a tap turn through the event the voice dock emits."""
    app.page.evaluate(
        """() => document.dispatchEvent(
            new CustomEvent("therapy:voice-start", { detail: { mode: "tap" } }),
        )""",
    )


def _begin_hold_turn(app: AppHarness) -> None:
    """Resolve the armed gesture as a press-and-hold turn."""
    app.page.evaluate(
        """() => document.dispatchEvent(
            new CustomEvent("therapy:voice-start", { detail: { mode: "hold" } }),
        )""",
    )


def _cancel_turn(app: AppHarness) -> None:
    """End the controlled hold without delivering a content assertion."""
    app.page.evaluate(
        """() => document.dispatchEvent(
            new CustomEvent("therapy:voice-end", { detail: { cancelled: true } }),
        )""",
    )


def _track_state(app: AppHarness, *, remember: bool = False) -> dict[str, object]:
    """Read only bounded capture/track policy state for this gesture window."""
    raw = app.page.evaluate(
        """(remember) => {
          if (remember) window.__voiceArmPolicyTrack = micTrack;
          const native = captureGraph?.ledger ? nativeRows.get(nativeGesture) : null;
          const nativeCapture = !!native?.policyAdmitted && !native.ended;
          const nativeArm = !!native && !native.promoted && !native.ended;
          return {
            pushToTalk,
            voiceInputRequested,
            heldTurnActive: captureGraph?.ledger ? nativeCapture && native.mode === "hold" : heldTurnActive,
            captureActive: captureGraph?.ledger ? nativeCapture : captureActive,
            captureArmRequested: captureGraph?.ledger ? nativeArm : captureArmRequested,
            captureStreamMode: captureGraph?.ledger
              ? nativeCapture ? "turn" : nativeArm ? "pre-roll" : "idle"
              : captureStreamMode,
            captureNodePresent: captureGraph !== null,
            captureSourcePresent: captureSource !== null,
            trackPresent: micTrack !== null,
            trackEnabled: micTrack?.enabled ?? null,
            sameTrack: window.__voiceArmPolicyTrack
              ? micTrack === window.__voiceArmPolicyTrack : null,
            preRollSamples: handsFreePreRollSamples,
          };
        }""",
        remember,
    )
    assert isinstance(raw, dict)
    mapping = cast("dict[object, object]", raw)
    assert all(isinstance(key, str) for key in mapping)
    return cast("dict[str, object]", mapping)


def _print_state(phase: str, state: dict[str, object]) -> None:
    print(
        "VOICE_ARM_TRACK_STATE "
        + json.dumps({"phase": phase, **state}, sort_keys=True),
        flush=True,
    )


def _sender_route_timeout_state(app: AppHarness) -> dict[str, object]:
    """Capture bounded sender, worklet, and ownership diagnostics."""
    raw = app.page.evaluate(
        """() => {
          const route = micSenderRoute;
          return {
            pushToTalk,
            captureStreamMode,
            pushCaptureOwned,
            captureArmRequested,
            bufferedTurnMode,
            silentHandsFreeVadTurnOpened:
              window.__silentHandsFreeVadTurnOpened ?? false,
            worklet: {
              captureNodePresent: captureGraph !== null,
              captureContextState: captureContext?.state ?? null,
              captureNodeConnected,
              captureActive,
              captureRequested,
              captureSourcePresent: captureSource !== null,
              handsFreePreRollSamples,
              standbyPreparationPending,
            },
            micSenderRoute: route ? {
              micTrackPresent: micTrack !== null,
              micTrackKind: micTrack?.kind ?? null,
              micTrackReadyState: micTrack?.readyState ?? null,
              micTrackEnabled: micTrack?.enabled ?? null,
              revision: route.revision,
              appliedRevision: route.appliedRevision,
              pending: route.appliedRevision !== route.revision,
              desiredTrackIsMicTrack: micTrack !== null
                && micTrack.kind === "audio"
                && micTrack.readyState === "live"
                && micTrack.enabled === true
                && route.desiredTrack === micTrack,
              senderTrackIsMicTrack: micTrack !== null
                && micTrack.kind === "audio"
                && micTrack.readyState === "live"
                && micTrack.enabled === true
                && route.sender.track === micTrack,
              desiredTrackKind: route.desiredTrack?.kind ?? null,
              senderTrackKind: route.sender.track?.kind ?? null,
              tailIsPromise: route.tail instanceof Promise,
              controlledPendingReplacements:
                (window.__armPendingReplacements || [])
                  .filter((record) => !record.finished).length,
            } : null,
          };
        }"""
    )
    assert isinstance(raw, dict)
    mapping = cast("dict[object, object]", raw)
    assert all(isinstance(key, str) for key in mapping)
    return cast("dict[str, object]", mapping)


def _wait_for_sender_route(
    app: AppHarness,
    predicate: str,
    *,
    failure: str,
) -> None:
    """Wait for sender policy and attach its transition trace on timeout."""
    try:
        app.page.wait_for_function(predicate, timeout=3_000)
    except PlaywrightTimeoutError:
        state = _sender_route_timeout_state(app)
        raise AssertionError(
            f"{failure}: {json.dumps(state, sort_keys=True)}"
        ) from None


def _silence_hands_free_vad(app: AppHarness) -> None:
    """Feed the hands-free detector silence for the sender observation window."""
    silence_hands_free_vad(app)


def _restore_hands_free_vad(app: AppHarness) -> None:
    """Restore the real capture-meter stimulus after a controlled observation."""
    restore_hands_free_vad(app)


def _assert_silent_hands_free_sender_is_stable(
    app: AppHarness,
    *,
    failure: str,
) -> None:
    """Observe settled hands-free listening without permitting a VAD turn."""
    assert_silent_hands_free_sender_is_stable(app, failure=failure)


def _install_sender_delay(app: AppHarness) -> None:
    """Hold truthful fake-sender replacements without applying them early."""
    app.page.evaluate(
        """() => {
          const sender = window.__rtc.latest().getSenders()[0];
          const replaceTrack = sender.replaceTrack.bind(sender);
          window.__armSender = sender;
          window.__armOriginalReplaceTrack = replaceTrack;
          window.__armPendingReplacements = [];
          window.__armAppliedReplacements = [];
          sender.replaceTrack = (track) => new Promise((resolve, reject) => {
            const record = {
              kind: track?.kind || null,
              finished: false,
              finish: null,
              fail: null,
            };
            record.finish = () => {
              if (record.finished) return Promise.resolve();
              record.finished = true;
              return replaceTrack(track).then(() => {
                window.__armAppliedReplacements.push(record.kind);
                resolve();
              }, reject);
            };
            record.fail = () => {
              if (record.finished) return;
              record.finished = true;
              reject(new Error("controlled sender replacement failure"));
            };
            window.__armPendingReplacements.push(record);
          });
        }"""
    )


def _finish_sender_replacement(app: AppHarness, index: int) -> None:
    app.page.evaluate(
        """(index) => {
          const record = window.__armPendingReplacements[index];
          if (!record) throw new Error(`sender replacement ${index} is not pending`);
          return record.finish();
        }""",
        index,
    )


def _fail_sender_replacement(app: AppHarness, index: int) -> None:
    app.page.evaluate(
        """(index) => {
          const record = window.__armPendingReplacements[index];
          if (!record) throw new Error(`sender replacement ${index} is not pending`);
          record.fail();
        }""",
        index,
    )


def _sender_state(app: AppHarness) -> dict[str, object]:
    raw = app.page.evaluate(
        """() => {
          const sender = window.__armSender
            || window.__rtc.latest()?.getSenders?.()[0]
            || null;
          return {
            senderTrackSame: micTrack !== null
              && micTrack.kind === "audio"
              && micTrack.readyState === "live"
              && micTrack.enabled === true
              && sender?.track === micTrack,
            senderTrackNull: sender?.track == null,
            localTrackPresent: micTrack !== null,
            localTrackEnabled: micTrack?.enabled ?? null,
            requestedKinds: (window.__armPendingReplacements || [])
              .map((record) => record.kind),
            appliedKinds: [...(window.__armAppliedReplacements || [])],
            pendingCount: (window.__armPendingReplacements || [])
              .filter((record) => !record.finished).length,
            replacementKinds: (sender?.replacements || [])
              .map((track) => track?.kind || null),
          };
        }"""
    )
    assert isinstance(raw, dict)
    mapping = cast("dict[object, object]", raw)
    assert all(isinstance(key, str) for key in mapping)
    return cast("dict[str, object]", mapping)


def _print_sender_state(phase: str, state: dict[str, object]) -> None:
    print(
        "VOICE_ARM_SENDER_STATE "
        + json.dumps({"phase": phase, **state}, sort_keys=True),
        flush=True,
    )


def _restore_sender_delay(app: AppHarness) -> None:
    """Finish currently recorded FIFO work, then always restore the real method."""
    try:
        for _step in range(12):
            index = app.page.evaluate(
                """() => (window.__armPendingReplacements || [])
                  .findIndex((record) => !record.finished)"""
            )
            assert isinstance(index, int)
            if index < 0:
                return
            _finish_sender_replacement(app, index)
        raise AssertionError("sender cleanup exceeded 12 replacements")
    finally:
        app.page.evaluate(
            """() => {
              if (window.__armSender && window.__armOriginalReplaceTrack) {
                window.__armSender.replaceTrack = window.__armOriginalReplaceTrack;
              }
            }"""
        )


def _hold_genuine_microphone(app: AppHarness) -> None:
    """Delay returning a genuine fake-device stream without replacing it."""
    app.page.evaluate(
        """() => {
          const media = navigator.mediaDevices;
          const getUserMedia = media.getUserMedia.bind(media);
          window.__armOriginalGetUserMedia = getUserMedia;
          window.__armHeldStreams = [];
          window.__armHeldReleases = [];
          media.getUserMedia = async (...args) => {
            const stream = await getUserMedia(...args);
            const index = window.__armHeldStreams.length;
            window.__armHeldStreams.push(stream);
            return await new Promise((resolve) => {
              window.__armHeldReleases[index] = () => resolve(stream);
            });
          };
        }"""
    )


def _start_tracked_conversation(app: AppHarness) -> None:
    """Start the real app attempt while retaining only its fixed settlement state."""
    app.page.evaluate(
        """() => {
          const outcome = { state: "pending" };
          window.__armConnectionOutcome = outcome;
          void startConversation({ newSession: true }).then(
            () => { outcome.state = "resolved"; },
            () => { outcome.state = "rejected"; },
          );
        }"""
    )
    app.page.wait_for_function("() => window.__rtc.latest() !== null", timeout=8_000)


def _release_genuine_microphone(app: AppHarness, index: int = 0) -> None:
    app.page.evaluate(
        """(index) => {
          const release = window.__armHeldReleases[index];
          if (!release) throw new Error(`microphone ${index} is not waiting`);
          release();
        }""",
        index,
    )


def _release_all_genuine_microphones(app: AppHarness) -> None:
    app.page.evaluate(
        """() => {
          for (const release of window.__armHeldReleases || []) release?.();
        }"""
    )


def _restore_genuine_microphone(app: AppHarness) -> None:
    app.page.evaluate(
        """() => {
          if (window.__armOriginalGetUserMedia) {
            navigator.mediaDevices.getUserMedia = window.__armOriginalGetUserMedia;
          }
        }"""
    )


def test_the_words_i_begin_before_the_button_registers_still_reach_the_turn(
    app: AppHarness,
) -> None:
    """The point: I start talking as I press, and that much is already recording."""
    _live(app)

    if app.page.evaluate("() => !!captureGraph.ledger"):
        open_ramp_microphone(app)
        _live(app)
        observe_native_capture(app)
        _arm(app)
        play(app, 4_000, 0)
        app.page.wait_for_function("""() => nativeRows.get(nativeGesture)?.promoted === false
          && __ledgerCaptureProgress.armedSamples.get(nativeGesture) >= 4000""", timeout=5000)
        _begin_tap_turn(app)
        wait_for_phase(app, "begin", 1)
        app.page.evaluate("""() => document.dispatchEvent(
          new CustomEvent('therapy:voice-end',{detail:{cancelled:false}}))""")
        wait_for_phase(app, "end", 1)
        (pcm,) = wire_turns(app).values()
        assert_whole_ramp(pcm, 0, 4_000)
        return

    _arm(app)
    app.page.wait_for_function("() => captureStreamMode === 'pre-roll'", timeout=3000)
    app.page.wait_for_function("() => handsFreePreRollSamples > 0", timeout=5000)

    _begin_tap_turn(app)

    assert app.page.evaluate("() => capturedChunks.length") > 0, (
        "my turn began with nothing recorded, so the words I spoke while the "
        "button was still deciding what my finger meant were never in it"
    )


def test_a_touch_that_never_becomes_a_turn_records_nothing(
    app: AppHarness,
) -> None:
    """The point: brushing the button does not quietly leave a microphone on."""
    _live(app)

    if app.page.evaluate("() => !!captureGraph.ledger"):
        observe_native_capture(app)
        _arm(app)
        app.page.wait_for_function("""() => nativeRows.get(nativeGesture)?.promoted === false
          && __ledgerCaptureProgress.armedSamples.get(nativeGesture) > 0""", timeout=5000)
        turn_id = app.page.evaluate("() => nativeGesture")
        _disarm(app)
        app.page.wait_for_function("id => __ledgerCaptureProgress.settled.has(id)", arg=turn_id)
        assert app.page.evaluate("() => nativeGesture === null && !micTrack.enabled")
        assert app.page.evaluate("id => captureRecoveryStore.recoverCheckpoint(id)", turn_id) is None
        assert not any(m.get("turn_id") == turn_id for m in app.sent())
        return

    _arm(app)
    app.page.wait_for_function("() => captureStreamMode === 'pre-roll'", timeout=3000)
    # Witness: the touch really did record, so the zero below is a release.
    app.page.wait_for_function("() => handsFreePreRollSamples > 0", timeout=3000)
    _disarm(app)

    app.page.wait_for_function(
        "() => captureStreamMode !== 'pre-roll'",
        timeout=3000,
    )
    assert app.page.evaluate("() => handsFreePreRollSamples") == 0, (
        "I touched the button and thought better of it, and it went on holding "
        "what it had heard"
    )


def test_arming_keeps_the_shared_track_enabled_until_disarm(
    app: AppHarness,
) -> None:
    """Arm enables the same track before voice-start; disarm restores push policy.

    The observation window opens on the ready idle track, spans voice-arm while
    the worklet is in pre-roll, and closes after voice-disarm settles. It asks
    only who owns track enablement, not whether any captured content is correct.
    """
    with capture_clock_observation(
        app, "test_arming_keeps_the_shared_track_enabled_until_disarm"
    ):
        _live(app)
        app.page.wait_for_function(
            """() => micTrack !== null
                && captureGraph !== null
                && captureSource !== null""",
            timeout=8_000,
        )
        baseline = _track_state(app, remember=True)
        _print_state("baseline", baseline)
        assert baseline["pushToTalk"] is True, "baseline was not push-to-talk"
        assert baseline["heldTurnActive"] is False, "baseline already held a turn"
        assert baseline["captureNodePresent"] is True, "capture node was not ready"
        assert baseline["captureSourcePresent"] is True, (
            "capture source was not attached"
        )
        assert baseline["trackPresent"] is True, "microphone track was absent"
        assert baseline["trackEnabled"] is False, "idle push-to-talk track was enabled"

        armed = False
        try:
            _arm(app)
            armed = True
            native_id = app.page.evaluate("() => captureGraph?.ledger ? nativeGesture : null")
            app.page.wait_for_function(
                """() => captureGraph.ledger ? !nativeRows.get(nativeGesture)?.promoted
                    && nativeRows.has(nativeGesture) && micTrack?.enabled
                  : captureStreamMode === 'pre-roll'""",
                timeout=3_000,
            )
            during = _track_state(app)
            _print_state("armed", during)
            assert during["captureStreamMode"] == "pre-roll", (
                "arm did not start pre-roll"
            )
            assert during["captureSourcePresent"] is True, "arm lost the capture source"
            assert during["sameTrack"] is True, (
                "arm replaced the shared microphone track"
            )
            assert during["heldTurnActive"] is False, (
                "voice-start ran during arm-only state"
            )
            assert during["trackEnabled"] is True, (
                "voice-arm started the worklet while the shared track stayed disabled"
            )

            _disarm(app)
            armed = False
            app.page.wait_for_function(
                """id => captureGraph.ledger ? !nativeRows.has(id) && !micTrack.enabled
                  : captureStreamMode === 'idle' && captureArmRequested === false""",
                arg=native_id,
                timeout=3_000,
            )
            after = _track_state(app)
            _print_state("disarmed", after)
            assert after["sameTrack"] is True, "disarm replaced the shared track"
            assert after["heldTurnActive"] is False, "disarm left a held turn active"
            assert after["preRollSamples"] == 0, "disarm retained pre-roll samples"
            if native_id:
                assert app.page.evaluate("""id=>!captureRecoveryStore.items()
                  .some(({record})=>record.ids.includes(id))""", native_id)
            assert after["trackEnabled"] is False, (
                "disarm did not restore the idle push-to-talk track policy"
            )
        finally:
            if armed:
                _disarm(app)


def test_hold_reuses_the_armed_track_enabled_through_turn_then_restores_policy(
    app: AppHarness,
) -> None:
    """The armed track stays enabled through hold mode and is disabled on cancel.

    The window spans arm, the shipped voice-start hold event, and a controlled
    cancelled voice-end. It observes state continuity only—never PCM content.
    """
    _live(app)
    app.page.wait_for_function(
        """() => micTrack !== null
            && captureGraph !== null
            && captureSource !== null""",
        timeout=8_000,
    )
    baseline = _track_state(app, remember=True)
    _print_state("hold-baseline", baseline)
    assert baseline["trackEnabled"] is False, "hold baseline track was enabled"

    armed = False
    turn_started = False
    try:
        _arm(app)
        armed = True
        app.page.wait_for_function(
            """() => captureGraph.ledger ? nativeRows.get(nativeGesture)?.promoted === false
                && micTrack?.enabled : captureStreamMode === 'pre-roll'""",
            timeout=3_000,
        )
        armed_state = _track_state(app)
        _print_state("hold-armed", armed_state)
        assert armed_state["sameTrack"] is True, "arm replaced the hold track"
        assert armed_state["heldTurnActive"] is False, (
            "hold resolved before voice-start"
        )
        assert armed_state["trackEnabled"] is True, "armed hold track stayed disabled"

        _begin_hold_turn(app)
        turn_started = True
        app.page.wait_for_function(
            """() => captureGraph.ledger ? nativeRows.get(nativeGesture)?.policyAdmitted
                && nativeRows.get(nativeGesture).mode === 'hold'
                : heldTurnActive === true && captureStreamMode === 'turn'""",
            timeout=3_000,
        )
        during = _track_state(app)
        _print_state("hold-turn", during)
        assert during["sameTrack"] is True, "voice-start replaced the armed track"
        assert during["heldTurnActive"] is True, "hold flag was not active"
        assert during["captureActive"] is True, "hold did not own capture"
        assert during["captureStreamMode"] == "turn", "hold did not enter turn mode"
        assert during["trackEnabled"] is True, "hold disabled its buffered input track"

        _cancel_turn(app)
        turn_started = False
        armed = False
        app.page.wait_for_function(
            """() => (captureGraph.ledger ? !nativeGesture && nativeRows.size === 0
                : heldTurnActive === false && captureActive === false)
                && micTrack?.enabled === false""",
            timeout=3_000,
        )
        after = _track_state(app)
        _print_state("hold-cancelled", after)
        assert after["sameTrack"] is True, "hold end replaced the shared track"
        assert after["heldTurnActive"] is False, "hold end left held state active"
        assert after["captureActive"] is False, "hold end left capture active"
        assert after["trackEnabled"] is False, "hold end did not restore push policy"
    finally:
        if turn_started:
            _cancel_turn(app)
        elif armed:
            _disarm(app)


def test_direct_named_start_never_enables_an_attached_sender(
    app: AppHarness,
) -> None:
    """A named turn enables capture only while the push sender stays trackless."""
    _live(app)
    app.page.wait_for_function(
        """() => micTrack !== null
            && micTrack.enabled === false
            && window.__rtc.latest().getSenders()[0].track === null""",
        timeout=8_000,
    )
    app.page.evaluate(
        """() => {
          const track = micTrack;
          const sender = window.__rtc.latest().getSenders()[0];
          let owner = track;
          let descriptor = null;
          while (owner && !descriptor) {
            descriptor = Object.getOwnPropertyDescriptor(owner, "enabled") || null;
            owner = Object.getPrototypeOf(owner);
          }
          if (!descriptor?.get || !descriptor?.set) {
            throw new Error("MediaStreamTrack.enabled accessors unavailable");
          }
          window.__directStartTrack = track;
          window.__directStartPriorEnabledDescriptor =
            Object.getOwnPropertyDescriptor(track, "enabled") || null;
          window.__directStartEnabledAssignments = [];
          window.__directStartEnabledOverflow = 0;
          Object.defineProperty(track, "enabled", {
            configurable: true,
            enumerable: descriptor.enumerable,
            get: () => descriptor.get.call(track),
            set: (value) => {
              if (window.__directStartEnabledAssignments.length < 128) {
                window.__directStartEnabledAssignments.push({
                  value,
                  senderAttached: sender.track === track,
                });
              } else window.__directStartEnabledOverflow += 1;
              descriptor.set.call(track, value);
            },
          });
        }"""
    )

    turn_started = False
    try:
        _begin_hold_turn(app)
        turn_started = True
        app.page.wait_for_function(
            """() => window.__rtc.latest().getSenders()[0].track === null
                && micTrack?.enabled === true
                && (captureGraph?.ledger ? nativeRows.get(nativeGesture)?.policyAdmitted === true
                    : captureStreamMode === 'turn' && captureActive === true)""",
            timeout=3_000,
        )
        raw_snapshot = app.page.evaluate(
            """() => ({
              assignments: window.__directStartEnabledAssignments
                .map((entry) => ({ ...entry })),
              overflow: window.__directStartEnabledOverflow,
            })"""
        )
        assert isinstance(raw_snapshot, dict)
        snapshot = cast("dict[object, object]", raw_snapshot)
        overflow = snapshot.get("overflow")
        assert isinstance(overflow, int)
        assert not isinstance(overflow, bool)
        raw_trace = snapshot.get("assignments")
        assert isinstance(raw_trace, list)
        trace: list[dict[str, bool]] = []
        for raw_entry in cast("list[object]", raw_trace):
            assert isinstance(raw_entry, dict)
            entry = cast("dict[object, object]", raw_entry)
            value = entry.get("value")
            sender_attached = entry.get("senderAttached")
            assert isinstance(value, bool)
            assert isinstance(sender_attached, bool)
            trace.append({"value": value, "senderAttached": sender_attached})
        print(
            "VOICE_DIRECT_START_ENABLEMENT "
            + json.dumps({"assignments": trace, "overflow": overflow}, sort_keys=True),
            flush=True,
        )
        assert overflow == 0, "direct-start enablement observation overflowed"
        true_assignments = [entry for entry in trace if entry["value"]]
        assert true_assignments, "direct start never enabled its detached input track"
        assert all(entry["senderAttached"] is False for entry in true_assignments), (
            "direct start enabled the track while its sender was still attached"
        )
    finally:
        try:
            if turn_started:
                _cancel_turn(app)
        finally:
            app.page.evaluate(
                """() => {
                  const track = window.__directStartTrack;
                  const prior = window.__directStartPriorEnabledDescriptor;
                  if (!track) return;
                  if (prior) Object.defineProperty(track, "enabled", prior);
                  else delete track.enabled;
                }"""
            )


def test_late_track_attachment_applies_persistent_arm_policy(
    app: AppHarness,
) -> None:
    """A track arriving after arm inherits enabled policy from the pending gesture.

    This simulates only the synchronous policy boundary used after gUM resolves:
    the genuine ready MediaStreamTrack is temporarily removed, then that exact
    track is restored and the shipped ``applyMicMode`` callback is invoked. It
    does not simulate transport or replace getUserMedia.
    """
    _live(app)
    app.page.wait_for_function(
        """() => micTrack !== null
            && captureGraph !== null
            && captureSource !== null""",
        timeout=8_000,
    )
    baseline = _track_state(app, remember=True)
    _print_state("late-policy-baseline", baseline)
    assert baseline["trackEnabled"] is False, "late-policy baseline track was enabled"
    app.page.evaluate(
        """() => {
          window.__latePolicyTrack = micTrack;
          micTrack = null;
        }"""
    )

    armed = False
    restored = False
    try:
        _arm(app)
        armed = True
        app.page.wait_for_function(
            """() => captureGraph.ledger ? nativeRows.get(nativeGesture)?.promoted === false
                : captureStreamMode === 'pre-roll'""",
            timeout=3_000,
        )
        app.page.evaluate(
            """() => {
              micTrack = window.__latePolicyTrack;
              micTrack.enabled = false;
              applyMicMode();
            }"""
        )
        restored = True
        during = _track_state(app)
        _print_state("late-policy-restored", during)
        assert during["sameTrack"] is True, "late policy replaced the saved track"
        assert during["captureArmRequested"] is True, "arm intent was not retained"
        assert during["captureStreamMode"] == "pre-roll", "late policy lost pre-roll"
        assert during["heldTurnActive"] is False, "late policy opened a hold turn"
        assert during["trackEnabled"] is True, (
            "the restored track did not inherit the still-armed microphone policy"
        )

        _disarm(app)
        armed = False
        app.page.wait_for_function(
            """() => captureGraph.ledger ? !nativeGesture && nativeRows.size === 0 && !micTrack.enabled
                : captureStreamMode === 'idle' && captureArmRequested === false""",
            timeout=3_000,
        )
        after = _track_state(app)
        _print_state("late-policy-disarmed", after)
        assert after["sameTrack"] is True, "late disarm replaced the saved track"
        assert after["captureArmRequested"] is False, "late disarm retained arm intent"
        assert after["trackEnabled"] is False, "late disarm left the track enabled"
    finally:
        if not restored:
            app.page.evaluate(
                """() => {
                  micTrack = window.__latePolicyTrack;
                  applyMicMode();
                }"""
            )
        if armed:
            _disarm(app)


def test_arm_only_teardown_restores_disabled_policy_on_the_same_track(
    app: AppHarness,
) -> None:
    """Capture teardown clears arm state and disables the unchanged idle track."""
    _live(app)
    app.page.wait_for_function(
        """() => micTrack !== null
            && captureGraph !== null
            && captureSource !== null""",
        timeout=8_000,
    )
    baseline = _track_state(app, remember=True)
    _print_state("teardown-baseline", baseline)
    assert baseline["trackEnabled"] is False, "teardown baseline track was enabled"

    armed = False
    try:
        _arm(app)
        armed = True
        app.page.wait_for_function(
            """() => captureGraph.ledger ? nativeRows.get(nativeGesture)?.promoted === false
                : captureStreamMode === 'pre-roll'""",
            timeout=3_000,
        )
        armed_state = _track_state(app)
        _print_state("teardown-armed", armed_state)
        assert armed_state["sameTrack"] is True, "teardown arm replaced the track"
        assert armed_state["captureArmRequested"] is True, "teardown arm was not owned"

        app.page.evaluate("() => teardownAudioCapture()")
        armed = False
        app.page.wait_for_function(
            """() => micTrack?.enabled === false
                && window.__rtc.latest().getSenders()[0].track === null""",
            timeout=3_000,
        )
        after = _track_state(app)
        sender_after = _sender_state(app)
        _print_state("teardown-complete", after)
        _print_sender_state("teardown-complete", sender_after)
        assert after["sameTrack"] is True, "teardown replaced the microphone track"
        assert after["captureStreamMode"] == "idle", "teardown left capture streaming"
        assert after["captureArmRequested"] is False, "teardown retained arm intent"
        assert after["trackEnabled"] is False, "teardown left the idle track enabled"
        assert sender_after["senderTrackNull"] is True, (
            "teardown attached the push-to-talk microphone to the sender"
        )
    finally:
        if armed:
            app.page.evaluate("() => teardownAudioCapture()")


def test_mode_switch_back_to_push_disarms_and_restores_idle_track_policy(
    app: AppHarness,
) -> None:
    """Open-mode switching during arm returns to a clean disabled push state."""
    _live(app)
    app.page.wait_for_function(
        """() => micTrack !== null
            && captureGraph !== null
            && captureSource !== null
            && typeof Companion?.onMicMode === 'function'""",
        timeout=8_000,
    )
    baseline = _track_state(app, remember=True)
    _print_state("mode-switch-baseline", baseline)
    assert baseline["pushToTalk"] is True, "mode-switch baseline was not push mode"
    assert baseline["trackEnabled"] is False, "mode-switch baseline track was enabled"

    armed = False
    pushed = False
    try:
        _arm(app)
        armed = True
        app.page.wait_for_function(
            """() => captureGraph?.ledger ? nativeRows.get(nativeGesture)?.promoted === false
              : captureStreamMode === 'pre-roll'""",
            timeout=3_000,
        )
        app.page.evaluate("() => Companion.onMicMode('open')")
        opened = _track_state(app)
        _print_state("mode-switch-open", opened)
        assert opened["sameTrack"] is True, "open mode replaced the shared track"
        assert opened["pushToTalk"] is False, "open mode did not change mic policy"
        assert opened["trackEnabled"] is True, "open mode did not enable its track"

        app.page.evaluate("() => Companion.onMicMode('push')")
        pushed = True
        app.page.wait_for_function(
            """() => captureGraph?.ledger ? nativeGesture === null
              : captureStreamMode === 'idle'""",
            timeout=3_000,
        )
        after = _track_state(app)
        _print_state("mode-switch-push", after)
        assert after["sameTrack"] is True, "push mode replaced the shared track"
        assert after["pushToTalk"] is True, "push mode was not restored"
        assert after["captureArmRequested"] is False, "push mode retained arm intent"
        assert after["preRollSamples"] == 0, "push mode retained pre-roll samples"
        assert after["trackEnabled"] is False, "push mode left the idle track enabled"
        armed = False
    finally:
        if not pushed:
            app.page.evaluate("() => Companion.onMicMode('push')")
        if armed:
            _disarm(app)


def test_arm_detaches_sender_before_enabling_and_disarm_restores_disabled_track(
    app: AppHarness,
) -> None:
    """Push capture keeps the sender trackless while local input is enabled."""
    _live(app)
    app.page.wait_for_function(
        """() => micTrack !== null
            && captureSource !== null
            && micTrack.enabled === false
            && window.__rtc.latest().getSenders()[0].track === null""",
        timeout=8_000,
    )
    sender = app.page.evaluate(
        """() => {
          const current = window.__rtc.latest().getSenders()[0];
          window.__tracklessReplacementIndex = current.replacements.length;
          return current;
        }"""
    )
    assert sender is not None

    _arm(app)
    try:
        app.page.wait_for_function(
            """() => (captureGraph.ledger ? nativeRows.get(nativeGesture)?.promoted === false
                    : captureStreamMode === 'pre-roll')
                && micTrack?.enabled === true
                && window.__rtc.latest().getSenders()[0].track === null""",
            timeout=3_000,
        )
        _disarm(app)
        app.page.wait_for_function(
            """() => (captureGraph.ledger ? !nativeGesture && nativeRows.size === 0
                    : captureStreamMode === 'idle')
                && micTrack?.enabled === false
                && window.__rtc.latest().getSenders()[0].track === null""",
            timeout=3_000,
        )
        replacements = app.page.evaluate(
            """() => window.__rtc.latest().getSenders()[0].replacements
              .slice(window.__tracklessReplacementIndex)
              .map((track) => track?.kind || null)"""
        )
        assert replacements == [], (
            f"push arming changed a sender that should remain trackless: {replacements}"
        )
    finally:
        _disarm(app)


def test_rearming_waits_for_intermediate_sender_restore_before_enabling(
    app: AppHarness,
) -> None:
    """A newer push arm invalidates a queued hands-free attachment."""
    _live(app)
    app.page.wait_for_function(
        """() => micTrack !== null
            && captureSource !== null
            && typeof Companion?.onMicMode === 'function'
            && window.__rtc.latest().getSenders()[0].track === null""",
        timeout=8_000,
    )
    app.page.evaluate(
        """() => {
          const route = micSenderRoute;
          const sender = route.sender;
          window.__queuedAttachReplacementIndex = sender.replacements.length;
          route.tail = new Promise((resolve) => {
            window.__releaseSenderTail = resolve;
          });
          Companion.onMicMode("open");
          Companion.onMicMode("push");
          document.dispatchEvent(new CustomEvent("therapy:voice-arm"));
          window.__releaseSenderTail();
        }"""
    )
    try:
        app.page.wait_for_function(
            """() => (captureGraph?.ledger ? nativeRows.get(nativeGesture)?.promoted === false
                    : captureStreamMode === 'pre-roll' && captureArmRequested === true)
                && micTrack?.enabled === true
                && micSenderRoute.sender.track === null
                && micSenderRoute.desiredTrack === null
                && micSenderRoute.appliedRevision === micSenderRoute.revision""",
            timeout=3_000,
        )
        replacements = app.page.evaluate(
            """() => micSenderRoute.sender.replacements
              .slice(window.__queuedAttachReplacementIndex)
              .map((track) => track?.kind || null)"""
        )
        assert replacements == [], (
            "the obsolete hands-free attachment ran after push capture took ownership: "
            f"{replacements}"
        )
    finally:
        _disarm(app)


def test_ended_conversation_releases_pending_flush_sender_ownership(
    app: AppHarness,
) -> None:
    """Conversation teardown retires a pending post-flush sender restoration."""
    _live(app)
    observe_native_capture(app)
    _begin_hold_turn(app)
    app.page.wait_for_function(
        """() => captureGraph?.ledger ? nativeRows.get(nativeGesture)?.policyAdmitted
          : captureActive === true""",
        timeout=3_000,
    )
    turn_id, received = wait_for_capture_progress(app)
    transition = app.page.evaluate(
        """({id,received}) => {
          const native = Boolean(captureGraph?.ledger);
          document.dispatchEvent(new CustomEvent(
            "therapy:voice-end", { detail: {} },
          ));
          // The ended turn's audio and its reopen are its stopping record's now.
          const before = {
            liveReopenPending: native ? nativeRows.get(id)?.released === true : liveReopenPending(),
            captureStreamMode: native && nativeRows.get(id)?.released ? 'turn-stopping' : captureStreamMode,
            capturedSamples: native ? received : (stoppingTurns.at(-1)?.chunks ?? []).reduce(
              (sum, chunk) => sum + chunk.length,
              0,
            ),
          };
          disconnectConversation(false, { conversationEnded: true });
          return {
            before,
            after: {
              liveReopenPending: liveReopenPending(),
              captureStreamMode,
              captureContextPresent: captureContext !== null,
              captureNodePresent: captureGraph !== null,
              captureSourcePresent: captureSource !== null,
            },
          };
        }""",
        {"id": turn_id, "received": received},
    )
    assert isinstance(transition, dict)
    transition_mapping = cast("dict[object, object]", transition)
    assert all(isinstance(key, str) for key in transition_mapping)
    transition_state = cast("dict[str, object]", transition_mapping)
    print(
        "VOICE_ENDED_CONVERSATION_FLUSH "
        + json.dumps(transition_state, sort_keys=True),
        flush=True,
    )
    before = transition_state["before"]
    after = transition_state["after"]
    assert isinstance(before, dict)
    assert isinstance(after, dict)
    assert before["liveReopenPending"] is True
    assert before["captureStreamMode"] == "turn-stopping"
    assert isinstance(before["capturedSamples"], int)
    assert before["capturedSamples"] > 0
    assert after == {
        "liveReopenPending": False,
        "captureStreamMode": "idle",
        "captureContextPresent": False,
        "captureNodePresent": False,
        "captureSourcePresent": False,
    }

    _live(app)
    app.page.wait_for_function(
        """() => micTrack !== null
            && window.__rtc.latest().getSenders()[0].track === null
            && micTrack.enabled === false
            && captureStreamMode === 'idle'
            && liveReopenPending() === false
            && micSenderRoute !== null
            && micSenderRoute.sender === window.__rtc.latest().getSenders()[0]
            && micSenderRoute.desiredTrack === null
            && micSenderRoute.appliedRevision === micSenderRoute.revision""",
        timeout=8_000,
    )
    replacement = _sender_state(app)
    _print_sender_state("ended-conversation-replacement", replacement)
    assert replacement["senderTrackNull"] is True
    assert replacement["localTrackEnabled"] is False
    assert replacement["pendingCount"] == 0


def test_obsolete_sender_failure_does_not_abort_current_arm_routing(
    app: AppHarness,
) -> None:
    """A failed hands-free attachment yields to the newer push arm. A capture ledger requests no
    hands-free attachment at all, and the push arm after it routes as usual."""
    _live(app)
    app.page.wait_for_function(
        """() => micTrack !== null
            && typeof Companion?.onMicMode === 'function'
            && window.__rtc.latest().getSenders()[0].track === null""",
        timeout=8_000,
    )
    _install_sender_delay(app)
    armed = False
    try:
        app.page.evaluate("() => Companion.onMicMode('open')")
        if app.page.evaluate("() => Boolean(captureGraph?.ledger)"):
            app.page.wait_for_function(
                "() => !pushToTalk && micTrack.enabled === true && micInputPolicyReady()",
                timeout=3_000,
            )
            assert _sender_state(app)["requestedKinds"] == [], "hands-free requested the live sender"
            app.page.evaluate("() => Companion.onMicMode('push')")
            _arm(app)
            armed = True
            app.page.wait_for_function(
                """() => nativeRows.get(nativeGesture)?.promoted === false
                    && micTrack?.enabled === true
                    && micSenderRoute.sender.track === null
                    && micSenderRoute.desiredTrack === null
                    && micSenderRoute.appliedRevision === micSenderRoute.revision""",
                timeout=3_000,
            )
            assert "audio" not in cast("list[object]", _sender_state(app)["replacementKinds"])
            return
        app.page.wait_for_function(
            """() => window.__armPendingReplacements.length === 1
                && window.__armPendingReplacements[0].kind === 'audio'""",
            timeout=3_000,
        )
        app.page.evaluate("() => Companion.onMicMode('push')")
        _arm(app)
        armed = True
        before_failure = _sender_state(app)
        _print_sender_state("obsolete-audio-before-failure", before_failure)
        assert before_failure["requestedKinds"] == ["audio"]
        assert before_failure["appliedKinds"] == []
        assert before_failure["senderTrackNull"] is True
        assert before_failure["localTrackEnabled"] is False, (
            "push capture enabled before the obsolete attachment rejected"
        )
        _fail_sender_replacement(app, 0)
        app.page.wait_for_function(
            """() => (captureGraph.ledger ? nativeRows.get(nativeGesture)?.promoted === false
                    : captureStreamMode === 'pre-roll')
                && micTrack?.enabled === true
                && micSenderRoute.sender.track === null
                && micSenderRoute.desiredTrack === null
                && micSenderRoute.appliedRevision === micSenderRoute.revision""",
            timeout=3_000,
        )
        recovered = _sender_state(app)
        _print_sender_state("obsolete-audio-current-arm", recovered)
        assert recovered["appliedKinds"] == [], (
            "the obsolete non-null sender operation applied before recovery"
        )
        replacement_kinds = recovered["replacementKinds"]
        assert isinstance(replacement_kinds, list)
        assert "audio" not in cast("list[object]", replacement_kinds), (
            "a transient live attachment applied while push capture owned the mic"
        )
    finally:
        if armed:
            _disarm(app)
        _restore_sender_delay(app)


def test_obsolete_sender_failure_during_startup_does_not_abort_connection(
    app: AppHarness,
) -> None:
    """A superseded hands-free attach may reject while startup still settles."""
    _hold_genuine_microphone(app)
    sender_delayed = False
    armed = False
    microphone_released = False
    try:
        app.page.evaluate(
            """() => {
              document.getElementById('hands-free').click();
              const attempt = connectionAttempt;
              if (!attempt?.promise) throw new Error('hands-free did not connect');
              const outcome = { state: 'pending' };
              window.__armConnectionOutcome = outcome;
              void attempt.promise.then(
                () => { outcome.state = 'resolved'; },
                () => { outcome.state = 'rejected'; },
              );
            }"""
        )
        app.page.wait_for_function(
            "() => window.__rtc.latest() !== null", timeout=8_000
        )
        app.page.wait_for_function(
            "() => window.__armHeldStreams.length === 1",
            timeout=12_000,
        )
        _install_sender_delay(app)
        sender_delayed = True
        app.open_channel()
        app.drive("connected")
        _release_genuine_microphone(app)
        microphone_released = True
        ledger = app.page.evaluate("() => Boolean(captureGraph?.ledger)")
        if ledger:
            app.page.wait_for_function(
                "() => micTrack !== null && captureSource?.track === micTrack && micInputPolicyReady()",
                timeout=12_000,
            )
            assert _sender_state(app)["requestedKinds"] == [], "hands-free requested the live sender"
        else:
            app.page.wait_for_function(
                """() => micTrack !== null
                    && window.__armPendingReplacements.length === 1
                    && window.__armPendingReplacements[0].kind === 'audio'""",
                timeout=12_000,
            )

        app.page.evaluate("() => Companion.onMicMode('push')")
        _arm(app)
        armed = True
        if ledger:
            assert "audio" not in cast("list[object]", _sender_state(app)["replacementKinds"])
        else:
            app.page.wait_for_function(
                """() => micSenderRoute.revision >= 2
                    && micSenderRoute.desiredTrack === null""",
                timeout=3_000,
            )
            _fail_sender_replacement(app, 0)
        app.page.wait_for_function(
            "() => window.__armConnectionOutcome.state !== 'pending'",
            timeout=3_000,
        )
        assert (
            app.page.evaluate("() => window.__armConnectionOutcome.state") == "resolved"
        )
        app.page.wait_for_function(
            """() => (captureGraph?.ledger
                  ? nativeGesture !== null && nativeRows.get(nativeGesture)?.graph === captureGraph
                    && captureSource?.track === micTrack
                  : captureStreamMode === 'pre-roll')
                && micTrack?.enabled === true
                && micSenderRoute.sender.track === null
                && micSenderRoute.desiredTrack === null
                && micSenderRoute.appliedRevision === micSenderRoute.revision""",
            timeout=3_000,
        )
    finally:
        try:
            if armed:
                _disarm(app)
        finally:
            try:
                if not microphone_released:
                    _release_all_genuine_microphones(app)
            finally:
                try:
                    if sender_delayed:
                        _restore_sender_delay(app)
                finally:
                    _restore_genuine_microphone(app)


def test_late_genuine_microphone_is_suppressed_while_arm_owns_capture(
    app: AppHarness,
) -> None:
    """A genuine late gUM track joins capture but never the push sender."""
    _hold_genuine_microphone(app)
    armed = False
    microphone_released = False
    sender_observed = False
    try:
        _start_tracked_conversation(app)
        app.page.wait_for_function(
            "() => window.__armHeldStreams.length === 1",
            timeout=12_000,
        )
        app.open_channel()
        app.drive("connected")
        app.page.evaluate(
            """() => {
              const sender = window.__rtc.latest().getSenders()[0];
              const replaceTrack = sender.replaceTrack.bind(sender);
              window.__lateArmSender = sender;
              window.__lateArmOriginalReplaceTrack = replaceTrack;
              window.__lateArmRequested = [];
              window.__lateArmApplied = [];
              sender.replaceTrack = (track) => {
                const kind = track?.kind || null;
                window.__lateArmRequested.push(kind);
                return replaceTrack(track).then(() => {
                  window.__lateArmApplied.push(kind);
                });
              };
            }"""
        )
        sender_observed = True
        _arm(app)
        armed = True
        _release_genuine_microphone(app)
        microphone_released = True
        app.page.wait_for_function(
            """() => window.__armConnectionOutcome.state === 'resolved'
                && micTrack !== null
                && (captureGraph?.ledger ? captureSource && nativeRows.get(nativeGesture)?.promoted === false
                    : captureStreamMode === 'pre-roll')
                && micTrack.enabled === true
                && micSenderRoute.sender.track === null
                && micSenderRoute.desiredTrack === null
                && micSenderRoute.appliedRevision === micSenderRoute.revision""",
            timeout=12_000,
        )
        history = app.page.evaluate(
            """() => ({
              requested: [...window.__lateArmRequested],
              applied: [...window.__lateArmApplied],
            })"""
        )
        assert isinstance(history, dict)
        history_mapping = cast("dict[object, object]", history)
        assert all(isinstance(key, str) for key in history_mapping)
        typed_history = cast("dict[str, object]", history_mapping)
        requested = typed_history.get("requested")
        applied = typed_history.get("applied")
        assert isinstance(requested, list)
        assert isinstance(applied, list)
        requested_kinds = cast("list[object]", requested)
        applied_kinds = cast("list[object]", applied)
        assert all(kind is None for kind in requested_kinds), (
            f"late gUM requested transient live RTP under arm ownership: {history}"
        )
        assert all(kind is None for kind in applied_kinds), (
            f"late gUM applied transient live RTP under arm ownership: {history}"
        )
        _disarm(app)
        armed = False
        app.page.wait_for_function(
            """() => captureStreamMode === 'idle'
                && micTrack.enabled === false
                && micSenderRoute.sender.track === null""",
            timeout=3_000,
        )
    finally:
        if armed:
            _disarm(app)
        if not microphone_released:
            _release_all_genuine_microphones(app)
        if sender_observed:
            app.page.evaluate(
                """() => {
                  window.__lateArmSender.replaceTrack =
                    window.__lateArmOriginalReplaceTrack;
                }"""
            )
        _restore_genuine_microphone(app)


def test_hands_free_keeps_its_sender_policy_and_push_restores_disabled_policy(
    app: AppHarness,
) -> None:
    """Hands-free keeps the microphone enabled; a capture ledger records it, so its sender stays
    trackless, and only without one is the sender attached."""
    _live(app)
    app.page.wait_for_function(
        """() => micTrack !== null
            && window.__rtc.latest().getSenders()[0].track === null
            && typeof Companion?.onMicMode === 'function'""",
        timeout=8_000,
    )
    _track_state(app, remember=True)
    app.page.evaluate(
        """() => {
          const sender = window.__rtc.latest().getSenders()[0];
          window.__handsFreeReplacementIndex = sender.replacements.length;
        }"""
    )

    opened_mode = False
    _silence_hands_free_vad(app)
    try:
        app.page.evaluate("() => Companion.onMicMode('open')")
        opened_mode = True
        app.page.wait_for_function(
            """() => pushToTalk === false
                && micTrack !== null
                && micTrack.kind === 'audio'
                && micTrack.readyState === 'live'
                && micTrack.enabled === true
                && (captureGraph?.ledger ? captureSource && !nativeGesture : captureStreamMode === 'pre-roll')
                && micSenderRoute.sender.track === (captureGraph?.ledger ? null : micTrack)
                && micSenderRoute.desiredTrack === (captureGraph?.ledger ? null : micTrack)
                && micSenderRoute.appliedRevision === micSenderRoute.revision""",
            timeout=3_000,
        )
        opened = _sender_state(app)
        raw_replacements = app.page.evaluate(
            """() => window.__rtc.latest().getSenders()[0].replacements
              .slice(window.__handsFreeReplacementIndex)
              .map((track) => track?.kind || null)"""
        )
        assert isinstance(raw_replacements, list)
        new_replacements = cast("list[object]", raw_replacements)
        _print_sender_state("hands-free-open", opened)
        assert opened["localTrackEnabled"] is True, "hands-free left the track disabled"
        if app.page.evaluate("() => Boolean(captureGraph?.ledger)"):
            assert opened["senderTrackNull"] is True, "hands-free put the microphone on the live sender"
            assert [kind for kind in new_replacements if kind is not None] == [], (
                "hands-free requested the microphone on the live sender"
            )
        else:
            assert opened["senderTrackSame"] is True, "hands-free detached the live sender"
            assert None not in new_replacements, "hands-free requested a null sender track"

        app.page.evaluate("() => Companion.onMicMode('push')")
        opened_mode = False
        app.page.wait_for_function(
            """() => pushToTalk === true
                && captureStreamMode === 'idle'
                && micTrack?.enabled === false
                && micSenderRoute.sender.track === null
                && micSenderRoute.desiredTrack === null
                && micSenderRoute.appliedRevision === micSenderRoute.revision""",
            timeout=3_000,
        )
        restored = _sender_state(app)
        _print_sender_state("hands-free-push", restored)
        assert restored["senderTrackNull"] is True, (
            "push mode attached the microphone sender"
        )
        assert restored["localTrackEnabled"] is False, (
            "push mode left the track enabled"
        )
    finally:
        if opened_mode:
            app.page.evaluate("() => Companion.onMicMode('push')")
        _restore_hands_free_vad(app)


def test_hands_free_switch_during_push_stop_tail_releases_push_ownership(
    app: AppHarness,
) -> None:
    """A real mode switch during the stop tail restores the hands-free sender policy."""
    open_ramp_microphone(app)
    _live(app)
    _silence_hands_free_vad(app)
    wait_for_silent_native_read(app)
    app.page.evaluate(
        """() => document.getElementById("mic").dispatchEvent(
          new PointerEvent("pointerdown", {
            pointerId: 1, isPrimary: true, button: 0, buttons: 1,
            clientY: 200, bubbles: true,
          }),
        )"""
    )
    app.page.wait_for_function(
        """() => captureGraph?.ledger ? nativeRows.get(nativeGesture)?.policyAdmitted
          : captureActive === true && captureStreamMode === 'turn'""",
        timeout=3_000,
    )
    app.page.evaluate("() => window.__rampMic.play(1_600, 0)")
    opened_mode = False
    try:
        app.page.evaluate(
            """() => {
              document.getElementById("mic").dispatchEvent(
                new PointerEvent("pointerup", {
                  pointerId: 1, isPrimary: true, button: 0, bubbles: true,
                }),
              );
              document.getElementById("hands-free").click();
            }"""
        )
        opened_mode = True
        _wait_for_sender_route(
            app,
            """() => pushToTalk === false
                && pushCaptureOwned === false
                && (captureGraph?.ledger ? captureSource && !nativeGesture : captureStreamMode === 'pre-roll')
                && captureActive === false
                && bufferedTurnMode === null
                && micTrack !== null
                && micTrack.kind === 'audio'
                && micTrack.readyState === 'live'
                && micTrack.enabled === true
                && micSenderRoute.sender.track === (captureGraph?.ledger ? null : micTrack)
                && micSenderRoute.desiredTrack === (captureGraph?.ledger ? null : micTrack)
                && micSenderRoute.appliedRevision === micSenderRoute.revision
                && window.__silentHandsFreeVadTurnOpened === false""",
            failure="hands-free switch during push stop tail did not settle",
        )
        _assert_silent_hands_free_sender_is_stable(
            app,
            failure=(
                "hands-free switch during push stop tail detached while "
                "observing silent input"
            ),
        )
    finally:
        _restore_hands_free_vad(app)
        if opened_mode:
            app.page.click("#hands-free")


def test_hands_free_switch_during_pending_push_disarms_ownership(
    app: AppHarness,
) -> None:
    """A pending real pointer gesture cannot retain push ownership on switch."""
    _live(app)
    _silence_hands_free_vad(app)
    opened_mode = False
    try:
        app.page.evaluate(
            """() => {
              document.getElementById("mic").dispatchEvent(
                new PointerEvent("pointerdown", {
                  pointerId: 1, isPrimary: true, button: 0, buttons: 1,
                  clientY: 200, bubbles: true,
                }),
              );
              document.getElementById("hands-free").click();
            }"""
        )
        opened_mode = True
        _wait_for_sender_route(
            app,
            """() => pushToTalk === false
                && pushCaptureOwned === false
                && (captureGraph?.ledger ? captureSource && !nativeGesture : captureStreamMode === 'pre-roll')
                && captureActive === false
                && bufferedTurnMode === null
                && (captureGraph?.ledger ? nativeRows.size === 0 : captureArmRequested === true)
                && micTrack !== null
                && micTrack.kind === 'audio'
                && micTrack.readyState === 'live'
                && micTrack.enabled === true
                && micSenderRoute.sender.track === (captureGraph?.ledger ? null : micTrack)
                && micSenderRoute.desiredTrack === (captureGraph?.ledger ? null : micTrack)
                && micSenderRoute.appliedRevision === micSenderRoute.revision
                && window.__silentHandsFreeVadTurnOpened === false""",
            failure="hands-free switch during pending push did not settle",
        )
        _assert_silent_hands_free_sender_is_stable(
            app,
            failure=(
                "hands-free switch during pending push detached while "
                "observing silent input"
            ),
        )
    finally:
        _restore_hands_free_vad(app)
        if opened_mode:
            app.page.click("#hands-free")


@pytest.mark.parametrize("kind", CAPTURE_KIND_PARAMS)
def test_hands_free_turn_overtaking_push_done_releases_push_ownership(
    app: AppHarness,
    kind: str,
) -> None:
    """A new hands-free turn cannot strand ownership from the push stop."""
    use_capture_kind(app, kind)
    _live(app, kind)
    if app.page.evaluate("() => !!captureGraph.ledger"):
        observe_native_capture(app)
        app.page.evaluate("""() => document.getElementById('mic').dispatchEvent(
          new PointerEvent('pointerdown',{pointerId:1,isPrimary:true,button:0,buttons:1,clientY:200,bubbles:true}))""")
        app.page.wait_for_function("() => nativeRows.get(nativeGesture)?.policyAdmitted", timeout=3000)
        first, _ = wait_for_capture_progress(app, nonzero=True)
        _silence_hands_free_vad(app)
        app.page.evaluate("""id => {
          const stage=captureRecoveryStore.stagePublication.bind(captureRecoveryStore);
          const held=new Promise(resolve=>{window.__publishPushStop=resolve;});
          window.__pushStopStaged=false;
          captureRecoveryStore.stagePublication=async intent=>{
            if(intent.id===id){window.__pushStopStaged=true;await held;}
            return stage(intent);
          };
          captureGraph.worker.addEventListener('message', ({data})=>{
            if (data.type==='effect' && data.effect.type==='level') window.__pushLastRead=data.effect;
          });
          document.getElementById('mic').dispatchEvent(new PointerEvent('pointerup',{
            pointerId:1,isPrimary:true,button:0,clientY:200,bubbles:true}));
          document.getElementById('hands-free').click();
        }""", first)
        try:
            app.page.wait_for_function("""id => !pushToTalk && nativeRows.get(id)?.released
              && window.__pushStopStaged && !!window.__pushLastRead""", arg=first, timeout=5000)
            app.page.evaluate("""() => {
              const {source,readThroughUs:nativeUs}=window.__pushLastRead;
              captureGraph.worker.dispatchEvent(new MessageEvent('message',{data:{type:'effect',
                effect:{type:'detector',source,nativeUs,edge:'onset'}}}));
            }""")
            app.page.wait_for_function("""() => nativeRows.get(nativeGesture)?.policyAdmitted
              && nativeRows.get(nativeGesture)?.mode==='hands-free'""", timeout=3000)
            second = app.page.evaluate("() => nativeGesture")
            assert second != first
            app.page.evaluate("() => window.__publishPushStop()")
            wait_for_phase(app, "end", 1)
            app.page.wait_for_function("id => !nativeRows.has(id)", arg=first, timeout=3000)
            assert app.page.evaluate("""({first,second}) => !nativeRows.has(first)
              && nativeGesture===second && nativeRows.get(second)?.policyAdmitted
              && Turn.state==='capturing' && !pushCaptureOwned
              && micSenderRoute.sender.track===null""", {"first": first, "second": second})
        finally:
            app.page.evaluate("() => window.__publishPushStop?.()")
            _restore_hands_free_vad(app)
            app.page.click("#hands-free")
        return
    app.page.evaluate(
        """() => document.getElementById("mic").dispatchEvent(
          new PointerEvent("pointerdown", {
            pointerId: 1, isPrimary: true, button: 0, buttons: 1,
            clientY: 200, bubbles: true,
          }),
        )"""
    )
    app.page.wait_for_function(
        "() => captureActive === true && captureStreamMode === 'turn'",
        timeout=3_000,
    )
    app.page.evaluate(
        """() => {
          // Either producer's message target: the worklet port or the worker.
          const port = captureNode?.port ?? captureGraph.worker;
          window.__capturePortForTest = port;
          const onmessage = port.onmessage;
          window.__heldPushDone = [];
          window.__restorePushDone = () => {
            port.onmessage = onmessage;
            for (const event of window.__heldPushDone.splice(0)) {
              onmessage.call(port, event);
            }
          };
          port.onmessage = (event) => {
            if (event.data?.done) {
              window.__heldPushDone.push(event);
              return;
            }
            onmessage.call(port, event);
          };
        }"""
    )
    opened_mode = False
    vad_controlled = False
    try:
        _silence_hands_free_vad(app)
        vad_controlled = True
        app.page.evaluate(
            """() => {
              document.getElementById("mic").dispatchEvent(
                new PointerEvent("pointerup", {
                  pointerId: 1, isPrimary: true, button: 0, bubbles: true,
                }),
              );
              document.getElementById("hands-free").click();
            }"""
        )
        opened_mode = True
        try:
            # Hands-free listens at once; the push turn stays stopping on its record.
            app.page.wait_for_function(
                """() => stoppingTurns.length === 1
                    && stoppingTurns[0].kind === 'turn'
                    && window.__heldPushDone.length === 1""",
                timeout=12_000,
            )
        except PlaywrightTimeoutError:
            diagnostic = app.page.evaluate(
                """() => ({
                  pushCaptureOwned,
                  pushToTalk,
                  captureStreamMode,
                  stoppingKinds: stoppingTurns.map((record) => record.kind),
                  bufferedTurnMode,
                  captureActive,
                  heldEventCount: window.__heldPushDone?.length ?? null,
                  heldEvents: (window.__heldPushDone || []).map((event) => ({
                    done: event.data?.done === true,
                    dataType: event.data?.constructor?.name ?? typeof event.data,
                  })),
                  handsFreePressed: document.getElementById("hands-free")
                    ?.getAttribute("aria-pressed") ?? null,
                })"""
            )
            raise AssertionError(
                "push stop did not reach the held-done boundary: "
                f"{json.dumps(diagnostic, sort_keys=True)}"
            ) from None
        app.page.evaluate("() => VoiceDock.setMicLevel(1)")
        app.page.wait_for_function(
            """() => bufferedTurnMode === 'hands-free'
                && captureActive === true
                && captureStreamMode === 'turn'""",
            timeout=3_000,
        )
        app.page.evaluate(
            """() => {
              const event = window.__heldPushDone.shift();
              window.__capturePortForTest.onmessage(event);
            }"""
        )
        assert app.page.evaluate("() => pushCaptureOwned") is False
    finally:
        app.page.evaluate("() => window.__restorePushDone?.()")
        if vad_controlled:
            _restore_hands_free_vad(app)
        if opened_mode:
            app.page.click("#hands-free")


def test_named_turn_progress_structural_diagnostic(app: AppHarness) -> None:
    """Retain bounded structural state after a named turn emits its begin frame."""
    _live(app)
    turn_started = False
    try:
        app.page.evaluate(
            """() => document.dispatchEvent(new CustomEvent(
              "therapy:voice-start", { detail: { mode: "hands-free" } },
            ))"""
        )
        turn_started = True
        app.page.wait_for_function(
            """() => (window.__rtc.channel()?.sent || [])
              .map((raw) => JSON.parse(raw))
              .some((message) => message.type === "audio_turn"
                && message.phase === "begin")""",
            timeout=5_000,
        )
        batches_available = True
        try:
            app.page.wait_for_function(
                "() => capturedChunks.some((chunk) => chunk.length > 0)",
                timeout=5_000,
            )
        except PlaywrightTimeoutError:
            batches_available = False

        raw = app.page.evaluate(
            """(batchesAvailable) => {
              const sender = window.__rtc.latest()?.getSenders?.()[0] || null;
              const beginCount = (window.__rtc.channel()?.sent || [])
                .map((item) => JSON.parse(item))
                .filter((message) => message.type === "audio_turn"
                  && message.phase === "begin").length;
              return {
                audioTurnIdType: typeof audioTurnId,
                audioTurnIdLength: typeof audioTurnId === "string"
                  ? audioTurnId.length : 0,
                captureActive,
                captureStreamMode,
                capturedSamples: capturedChunks.reduce(
                  (sum, chunk) => sum + chunk.length,
                  0,
                ),
                captureArmRequested,
                captureRequested,
                bufferedTurnMode,
                captureSourcePresent: captureSource !== null,
                captureNodePresent: captureGraph !== null,
                captureContextState: captureContext?.state ?? null,
                micTrackEnabled: micTrack?.enabled ?? null,
                senderTrackNull: sender?.track == null,
                desiredTrackNull: micSenderRoute?.desiredTrack == null,
                appliedRevision: micSenderRoute?.appliedRevision ?? null,
                revision: micSenderRoute?.revision ?? null,
                captureUnavailable,
                batchesAvailable,
                beginCount,
              };
            }""",
            batches_available,
        )
        assert isinstance(raw, dict)
        state = cast("dict[str, object]", raw)
        print(
            "VOICE_NAMED_TURN_PROGRESS " + json.dumps(state, sort_keys=True),
            flush=True,
        )
        assert set(state) == {
            "audioTurnIdType",
            "audioTurnIdLength",
            "captureActive",
            "captureStreamMode",
            "capturedSamples",
            "captureArmRequested",
            "captureRequested",
            "bufferedTurnMode",
            "captureSourcePresent",
            "captureNodePresent",
            "captureContextState",
            "micTrackEnabled",
            "senderTrackNull",
            "desiredTrackNull",
            "appliedRevision",
            "revision",
            "captureUnavailable",
            "batchesAvailable",
            "beginCount",
        }
        assert isinstance(state["audioTurnIdType"], str)
        assert isinstance(state["audioTurnIdLength"], int)
        assert isinstance(state["captureStreamMode"], str)
        assert isinstance(state["capturedSamples"], int)
        assert isinstance(state["beginCount"], int)
        assert state["beginCount"] > 0
        assert state["bufferedTurnMode"] is None or isinstance(
            state["bufferedTurnMode"], str
        )
        assert state["captureContextState"] is None or isinstance(
            state["captureContextState"], str
        )
        assert state["micTrackEnabled"] is None or isinstance(
            state["micTrackEnabled"], bool
        )
        assert state["appliedRevision"] is None or isinstance(
            state["appliedRevision"], int
        )
        assert state["revision"] is None or isinstance(state["revision"], int)
        for key in (
            "captureActive",
            "captureArmRequested",
            "captureRequested",
            "captureSourcePresent",
            "captureNodePresent",
            "senderTrackNull",
            "desiredTrackNull",
            "captureUnavailable",
            "batchesAvailable",
        ):
            assert isinstance(state[key], bool)
    finally:
        if turn_started:
            _cancel_turn(app)


def test_a_hold_released_before_its_turn_opens_stops_pre_roll_and_honours_the_next_press(
    app: AppHarness,
) -> None:
    """Release before named capture opens retires only the first press."""
    _live(app)
    if app.page.evaluate("() => !!captureGraph.ledger"):
        observe_native_capture(app)
        _arm(app)
        app.page.evaluate("""() => {
          micSenderRoute.tail = new Promise(resolve=>{window.__releaseAdmissionRoute=resolve;});
        }""")
        try:
            _begin_hold_turn(app)
            pressed = app.page.evaluate("""() => {
              const prior=nativeGesture;
              const row=nativeRows.get(prior);
              const activeBefore=Boolean(row?.policyAdmitted);
              const heldBefore=row?.mode==='hold' && row.promoted;
              document.dispatchEvent(new CustomEvent('therapy:voice-end',{detail:{}}));
              const retired=nativeGesture===null && row.ended;
              document.dispatchEvent(new CustomEvent('therapy:voice-arm'));
              return {activeBefore,heldBefore,retired,prior,next:nativeGesture};
            }""")
            assert pressed["heldBefore"] is True, pressed
            assert pressed["activeBefore"] is False, pressed
            assert pressed["retired"] is True, pressed
            assert pressed["next"], pressed
            assert pressed["next"] != pressed["prior"], pressed
            app.page.evaluate("() => window.__releaseAdmissionRoute()")
            app.page.wait_for_function("""id => nativeGesture===id
              && nativeRows.get(id)?.promoted === false
              && __ledgerCaptureProgress.armedSamples.get(id) > 0""",
              arg=pressed["next"], timeout=5000)
        finally:
            app.page.evaluate("() => window.__releaseAdmissionRoute?.()")
            _disarm(app)
        return
    _arm(app)
    try:
        app.page.wait_for_function(
            "() => captureStreamMode === 'pre-roll'", timeout=3_000
        )
        app.page.evaluate(
            """() => {
              micSenderRoute.tail = new Promise((resolve) => {
                window.__releaseAdmissionRoute = resolve;
              });
            }"""
        )
        _begin_hold_turn(app)
        app.page.wait_for_function(
            """() => bufferedTurnMode === 'hold'
                && captureActive === false
                && captureStreamMode === 'pre-roll'""",
            timeout=3_000,
        )
        observed = cast(
            "dict[str, object]",
            app.page.evaluate(
                """() => {
                  const activeBefore = captureActive;
                  document.dispatchEvent(
                    new CustomEvent("therapy:voice-end", { detail: {} }),
                  );
                  const modeOnRelease = captureStreamMode;
                  document.dispatchEvent(new CustomEvent("therapy:voice-arm"));
                  window.__releaseAdmissionRoute();
                  return {
                    activeBefore,
                    modeOnRelease,
                    armAfterNextPress: captureArmRequested,
                  };
                }"""
            ),
        )
        app.page.wait_for_function(
            "() => captureStreamMode === 'pre-roll'",
            timeout=3_000,
        )
        assert observed["activeBefore"] is False, observed
        assert observed["modeOnRelease"] == "pre-roll-stopping", observed
        assert observed["armAfterNextPress"] is True, observed
    finally:
        app.page.evaluate("() => window.__releaseAdmissionRoute?.()")
        _disarm(app)


def test_a_re_arm_while_pre_roll_is_stopping_is_kept_and_resumed(
    app: AppHarness,
) -> None:
    """A finger that lands again while the last pre-roll is stopping still counts."""
    _live(app)
    if app.page.evaluate("() => !!captureGraph.ledger"):
        observe_native_capture(app)
        _arm(app)
        try:
            transitions = app.page.evaluate("""() => {
              const first=nativeGesture;
              const firstArmed=nativeRows.get(first)?.promoted===false;
              document.dispatchEvent(new CustomEvent('therapy:voice-disarm'));
              const retiredInTask=nativeGesture===null && nativeRows.get(first)?.ended===true;
              document.dispatchEvent(new CustomEvent('therapy:voice-arm'));
              return {first,firstArmed,retiredInTask,next:nativeGesture};
            }""")
            assert transitions["firstArmed"] is True, transitions
            assert transitions["retiredInTask"] is True, transitions
            assert transitions["next"], transitions
            assert transitions["next"] != transitions["first"], transitions
            app.page.wait_for_function("""({first,next}) =>
              __ledgerCaptureProgress.settled.has(first) && !nativeRows.has(first)
              && nativeGesture===next && nativeRows.get(next)?.promoted === false
              && __ledgerCaptureProgress.armedSamples.get(next)>0""",
              arg=transitions, timeout=5000)
        finally:
            _disarm(app)
        return
    _arm(app)
    try:
        app.page.wait_for_function(
            "() => captureStreamMode === 'pre-roll'", timeout=3_000
        )
        observed = cast(
            "dict[str, object]",
            app.page.evaluate(
                """() => {
                  document.dispatchEvent(new CustomEvent("therapy:voice-disarm"));
                  const modeAfterDisarm = captureStreamMode;
                  document.dispatchEvent(new CustomEvent("therapy:voice-arm"));
                  return { modeAfterDisarm, armAfterRearm: captureArmRequested };
                }"""
            ),
        )
        app.page.wait_for_function(
            "() => captureStreamMode === 'pre-roll'",
            timeout=3_000,
        )
        assert observed["modeAfterDisarm"] == "pre-roll-stopping", observed
        assert observed["armAfterRearm"] is True, observed
    finally:
        _disarm(app)
