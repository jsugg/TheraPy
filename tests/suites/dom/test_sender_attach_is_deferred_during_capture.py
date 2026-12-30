"""A microphone never attaches to RTP while push capture owns it."""

from __future__ import annotations

import json
from collections.abc import Callable
from typing import Any, Final, cast

import pytest
from playwright.sync_api import TimeoutError as PlaywrightTimeoutError

from tests.suites.dom.harness import (
    CAPTURE_KIND_PARAMS,
    AppHarness,
    use_capture_kind,
)
from tests.suites.dom.ledger_diag import install_ledger_diag
from tests.suites.dom.ramp_microphone import (
    ledger_reasons,
    observe_ledger_reasons,
    open_ramp_microphone,
    wire_turns,
)
from tests.suites.dom.sender_stability import (
    assert_silent_hands_free_sender_is_stable,
    observe_native_microphone_clones,
    restore_hands_free_vad,
    silence_hands_free_vad,
)
from tests.suites.dom.voice_capture_observer import (
    capture_progress,
    observe_native_capture,
    wait_for_capture_progress,
)

WaitUntil = Callable[[Callable[[], bool], float], None]


@pytest.fixture(autouse=True)
def sender_probe_clones(app: AppHarness) -> None:
    observe_native_microphone_clones(app)


def _observe_sender_attachments(app: AppHarness) -> None:
    app.page.evaluate(
        """() => {
          window.__senderReplacementLedger = [];
          const record = (operation, track) => {
            const row = captureGraph?.ledger ? nativeRows.get(nativeGesture) : null;
            window.__senderReplacementLedger.push({
              operation,
              trackKind: track?.kind ?? null,
              captureActive: row ? Boolean(row.policyAdmitted) : captureActive,
              captureStreamMode: row ? (row.promoted ? "turn" : "pre-roll") : captureStreamMode,
              heldTurnActive,
              bufferedTurnMode,
              pushToTalk,
              pushCaptureOwned,
              at: performance.now(),
            });
          };
          const replaceTrack = RTCRtpSender.prototype.replaceTrack;
          RTCRtpSender.prototype.replaceTrack = function (track) {
            record("replaceTrack", track);
            return replaceTrack.call(this, track);
          };
          const addTrack = RTCPeerConnection.prototype.addTrack;
          RTCPeerConnection.prototype.addTrack = function (track, ...rest) {
            record("addTrack", track);
            return addTrack.call(this, track, ...rest);
          };
          const addTransceiver = RTCPeerConnection.prototype.addTransceiver;
          RTCPeerConnection.prototype.addTransceiver = function (
            trackOrKind, ...rest
          ) {
            record(
              "addTransceiver",
              typeof trackOrKind === "string" ? null : trackOrKind,
            );
            return addTransceiver.call(this, trackOrKind, ...rest);
          };
        }"""
    )


def _install_sender_route_barrier(app: AppHarness) -> None:
    """Pause the fake RTC route queue before its next sender operation."""
    app.page.evaluate(
        """() => {
          let release;
          const barrier = new Promise((resolve) => { release = resolve; });
          window.__releaseSenderRouteBarrier = release;
          micSenderRoute.tail = micSenderRoute.tail.then(() => barrier);
        }"""
    )


def _release_sender_route_barrier(app: AppHarness) -> None:
    app.page.evaluate("() => window.__releaseSenderRouteBarrier()")


def _begin_hold(app: AppHarness) -> None:
    observe_native_capture(app)
    app.page.evaluate(
        """() => document.dispatchEvent(new CustomEvent(
          "therapy:voice-start",
          { detail: { mode: "hold" } },
        ))"""
    )
    app.page.wait_for_function(
        """() => captureGraph?.ledger
      ? nativeRows.get(nativeGesture)?.policyAdmitted : captureActive""",
        timeout=7000,
    )
    wait_for_capture_progress(app, nonzero=True)


def _cancel_hold(app: AppHarness) -> None:
    app.page.evaluate(
        """() => document.dispatchEvent(new CustomEvent(
          "therapy:voice-end",
          { detail: { cancelled: true } },
        ))"""
    )


def _replacement_evidence(app: AppHarness) -> list[dict[str, Any]]:
    return app.page.evaluate("() => window.__senderReplacementLedger")


def _assert_no_attachment_during_capture(app: AppHarness) -> None:
    evidence = _replacement_evidence(app)
    during_capture = [
        entry
        for entry in evidence
        if (entry["captureActive"] or entry["captureStreamMode"] != "idle")
        and (entry["operation"] == "replaceTrack" or entry["trackKind"] is not None)
    ]
    assert not during_capture, (
        f"a sender mutation ran while push capture owned the worklet: {during_capture}"
    )


def _sender_route_timeout_state(app: AppHarness) -> dict[str, object]:
    """Capture bounded sender, worklet, and ownership diagnostics."""
    raw = app.page.evaluate(
        """() => {
          const route = micSenderRoute;
          return {
            pushToTalk,
            captureStreamMode,
            nativeGesture: typeof nativeGesture === "undefined" ? null : nativeGesture,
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
              controlledPendingReplacements: 0,
            } : null,
          };
        }"""
    )
    assert isinstance(raw, dict)
    mapping = cast("dict[object, object]", raw)
    assert all(isinstance(key, str) for key in mapping)
    return cast("dict[str, object]", mapping)


def _silence_hands_free_vad(app: AppHarness) -> None:
    """Feed the hands-free detector silence for the sender observation window."""
    silence_hands_free_vad(app)


def _restore_hands_free_vad(app: AppHarness) -> None:
    """Restore the real capture-meter stimulus after a controlled observation."""
    restore_hands_free_vad(app)


def _pointer_down_with_hold_naming_paused(app: AppHarness) -> None:
    """Arm through the real pointer path without letting its 200 ms timer win."""
    app.page.evaluate(
        """() => {
          const setTimeout = window.setTimeout;
          window.setTimeout = (callback, delay, ...args) => {
            if (delay === 200) {
              window.__pausedPointerHold = () => callback(...args);
              return -1;
            }
            return setTimeout(callback, delay, ...args);
          };
          try {
            window.__pauseNativePointerHold = true;
            document.getElementById("mic").dispatchEvent(
              new PointerEvent("pointerdown", {
                pointerId: 1, isPrimary: true, button: 0, buttons: 1,
                clientY: 200, bubbles: true,
              }),
            );
          } finally {
            window.__pauseNativePointerHold = false;
            window.setTimeout = setTimeout;
          }
        }"""
    )


def _open_with_paused_native_hold_control(app: AppHarness) -> None:
    app.page.add_init_script("""(() => {
      const schedule = window.setTimeout.bind(window);
      window.setTimeout = (callback, delay, ...args) => {
        if (window.__pauseNativePointerHold && delay === 200) {
          window.__pausedPointerHold = () => callback(...args);
          return -1;
        }
        return schedule(callback, delay, ...args);
      };
    })()""")
    app.reopen()


def _cancel_then_certify_hands_free(app: AppHarness) -> None:
    """Release push ownership, then prove the observer sees a legal attach."""
    _cancel_hold(app)
    app.page.wait_for_function(
        """() => captureStreamMode === 'idle'
            && pushCaptureOwned === false""",
        timeout=3_000,
    )
    _assert_no_attachment_during_capture(app)
    _silence_hands_free_vad(app)
    try:
        app.page.click("#hands-free")
        app.page.wait_for_function(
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
                && (captureGraph?.ledger || (window.__senderReplacementLedger || []).some(
                  (entry) => entry.trackKind === 'audio'
                    && entry.pushToTalk === false
                ))""",
            timeout=8_000,
        )
        assert_silent_hands_free_sender_is_stable(
            app,
            failure="silent hands-free listening detached during the observation window",
        )
    except PlaywrightTimeoutError:
        state = _sender_route_timeout_state(app)
        raise AssertionError(
            f"hands-free attach did not settle: {json.dumps(state, sort_keys=True)}"
        ) from None
    finally:
        _restore_hands_free_vad(app)
    assert app.page.evaluate("() => window.__silentHandsFreeVadTurnOpened") is False, (
        "silent hands-free input opened a VAD turn"
    )
    legal_attachments = [
        entry
        for entry in _replacement_evidence(app)
        if entry["trackKind"] == "audio" and entry["pushToTalk"] is False
    ]
    if app.page.evaluate("() => Boolean(captureGraph?.ledger)"):
        assert not legal_attachments, f"hands-free put the microphone on the live sender: {legal_attachments}"
    else:
        assert legal_attachments, "the sender observer missed a legal hands-free attach"


@pytest.mark.parametrize(
    ("controlled_stimulus", "expected_path"),
    [
        (
            """() => {
              const sender = micSenderRoute.sender;
              const settled = sender.track;
              sender.replaceTrack(settled ? null : micTrack);
              sender.replaceTrack(settled);
            }""",
            "sender",
        ),
        (
            """() => {
              const sender = micSenderRoute.sender;
              const settled = sender.track;
              RTCRtpSender.prototype.replaceTrack.call(sender, settled ? null : micTrack);
              RTCRtpSender.prototype.replaceTrack.call(sender, settled);
            }""",
            "prototype",
        ),
    ],
    ids=("sender-method", "prototype-call"),
)
def test_sender_stability_rejects_same_task_detach_reattach(
    app: AppHarness,
    controlled_stimulus: str,
    expected_path: str,
) -> None:
    """Both replaceTrack invocation paths expose a transient change of the settled sender."""
    app.start_conversation()
    app.open_channel()
    app.drive("connected")
    _silence_hands_free_vad(app)
    try:
        app.page.click("#hands-free")
        app.page.wait_for_function(
            """() => pushToTalk === false
                && (captureGraph?.ledger ? captureSource && !nativeGesture : captureStreamMode === 'pre-roll')
                && micTrack !== null
                && micTrack.kind === 'audio'
                && micTrack.readyState === 'live'
                && micTrack.enabled === true
                && micSenderRoute.sender.track === (captureGraph?.ledger ? null : micTrack)
                && micSenderRoute.desiredTrack === (captureGraph?.ledger ? null : micTrack)
                && micSenderRoute.appliedRevision === micSenderRoute.revision""",
            timeout=8_000,
        )
        app.page.evaluate(
            """() => {
              window.__previousSenderRouteTransitions = { sentinel: true };
              window.__micSenderRouteTransitions =
                window.__previousSenderRouteTransitions;
            }"""
        )
        with pytest.raises(
            AssertionError,
            match=r'"unexpectedReplacements": \[\{',
        ) as caught:
            assert_silent_hands_free_sender_is_stable(
                app,
                failure="same-task sender detach escaped the stability ledger",
                controlled_stimulus=controlled_stimulus,
            )
        payload = str(caught.value).split(": ", 1)[1]
        violations = cast("dict[str, Any]", json.loads(payload))
        replacements = cast("list[dict[str, Any]]", violations["replacements"])
        assert len(replacements) == 2, violations
        assert {record["invocationPath"] for record in replacements} == {
            expected_path
        }, violations
        assert (
            app.page.evaluate(
                """() => window.__micSenderRouteTransitions
              === window.__previousSenderRouteTransitions"""
            )
            is True
        )
    finally:
        _restore_hands_free_vad(app)


def test_sender_stability_rejects_a_route_queue_during_observation(
    app: AppHarness,
) -> None:
    """Test-side route instrumentation replaces the removed production hook."""
    app.start_conversation()
    app.open_channel()
    app.drive("connected")
    _silence_hands_free_vad(app)
    try:
        app.page.click("#hands-free")
        app.page.wait_for_function(
            """() => pushToTalk === false
                && (captureGraph?.ledger ? captureSource && !nativeGesture : captureStreamMode === 'pre-roll')
                && micTrack !== null
                && micTrack.kind === 'audio'
                && micTrack.readyState === 'live'
                && micTrack.enabled === true
                && micSenderRoute.sender.track === (captureGraph?.ledger ? null : micTrack)
                && micSenderRoute.desiredTrack === (captureGraph?.ledger ? null : micTrack)
                && micSenderRoute.appliedRevision === micSenderRoute.revision""",
            timeout=8_000,
        )
        with pytest.raises(AssertionError, match="queueMicSenderTrack"):
            assert_silent_hands_free_sender_is_stable(
                app,
                failure="sender route queue escaped the test-side observer",
                controlled_stimulus=(
                    "() => { void queueMicSenderTrack(micSenderRoute, micTrack); }"
                ),
            )
    finally:
        _restore_hands_free_vad(app)


def test_sender_stability_rejects_preroll_restart_between_samples(
    app: AppHarness,
) -> None:
    """A stop and restart cannot hide between two stable analyser samples."""
    use_capture_kind(app, "worklet")
    app.start_conversation()
    app.open_channel()
    app.drive("connected")
    _silence_hands_free_vad(app)
    try:
        app.page.click("#hands-free")
        app.page.wait_for_function(
            """() => pushToTalk === false
                && (captureGraph?.ledger ? captureSource && !nativeGesture : captureStreamMode === 'pre-roll')
                && micTrack !== null
                && micTrack.kind === 'audio'
                && micTrack.readyState === 'live'
                && micTrack.enabled === true
                && micSenderRoute.sender.track === (captureGraph?.ledger ? null : micTrack)
                && micSenderRoute.desiredTrack === (captureGraph?.ledger ? null : micTrack)
                && micSenderRoute.appliedRevision === micSenderRoute.revision""",
            timeout=8_000,
        )
        ledger = app.page.evaluate("() => Boolean(captureGraph?.ledger)")
        with pytest.raises(
            AssertionError,
            match="capture-source-detach" if ledger else "capture-stop-requested",
        ):
            assert_silent_hands_free_sender_is_stable(
                app,
                failure="pre-roll restart escaped the transition ledger",
                controlled_stimulus="""() => {
                  if (captureGraph?.ledger) {
                    captureGraph.detach();
                    captureGraph.attach(new MediaStream([micTrack]));
                    return;
                  }
                  const reconcile = reconcileMicInputPolicy;
                  reconcileMicInputPolicy = () => Promise.resolve("ready");
                  try {
                    stopHandsFreePreRoll();
                    handleCaptureMessage({ data: { done: true } });
                  } finally {
                    reconcileMicInputPolicy = reconcile;
                  }
                }""",
            )
    finally:
        _restore_hands_free_vad(app)


def test_press_before_warm_defers_sender_changes_until_capture_is_idle(
    app: AppHarness,
    wait_until: WaitUntil,
) -> None:
    _observe_sender_attachments(app)
    app.hang("/api/offer")
    app.page.evaluate(
        """() => {
          window.__coldConnectionState = "pending";
          void startConversation({ newSession: true }).then(
            () => { window.__coldConnectionState = "resolved"; },
            (error) => {
              window.__coldConnectionState = `${error?.name}: ${error?.message}`;
            },
          );
        }"""
    )
    wait_until(lambda: app.page.evaluate("() => true") and len(app.held.get("/api/offer", [])) == 1, 12.0)
    _begin_hold(app)
    wait_until(lambda: app.microphone_requests == 1, 3.0)
    turn_id, samples_before = capture_progress(app)

    app.answer_held("/api/offer", app.api["/api/offer"])
    app.open_channel()
    app.drive("connected")
    app.page.wait_for_function(
        """() => window.__coldConnectionState === 'resolved'
            && (window.__rtc.channel()?.sent || [])
              .map((raw) => JSON.parse(raw))
              .some((message) => message.type === 'client_ready')""",
        timeout=7000,
    )

    wait_for_capture_progress(app, turn_id=turn_id, more_than=samples_before)
    _assert_no_attachment_during_capture(app)
    _cancel_then_certify_hands_free(app)


def test_hands_free_attach_waits_for_overlapping_push_capture_to_finish(
    app: AppHarness,
    request: pytest.FixtureRequest,
) -> None:
    """A queued hands-free attach cannot enter an overlapping push capture."""
    open_ramp_microphone(app)
    app.start_conversation()
    app.open_channel()
    app.drive("connected")
    _observe_sender_attachments(app)
    _silence_hands_free_vad(app)
    request.addfinalizer(lambda: _restore_hands_free_vad(app))
    _install_sender_route_barrier(app)

    app.page.evaluate("() => Companion.onMicMode('open')")
    app.page.wait_for_function(
        """() => pushToTalk === false
            && micSenderRoute.desiredTrack === (captureGraph?.ledger ? null : micTrack)
            && micSenderRoute.sender.track === null
            && (captureGraph?.ledger || micSenderRoute.appliedRevision !== micSenderRoute.revision)""",
        timeout=3_000,
    )
    app.page.evaluate("() => Companion.onMicMode('push')")
    app.page.evaluate(
        """() => document.dispatchEvent(new CustomEvent(
          "therapy:voice-arm",
        ))"""
    )
    app.page.wait_for_function(
        """() => pushToTalk === true
            && (captureGraph?.ledger ? nativeRows.get(nativeGesture)?.promoted === false
                : pushCaptureOwned === true && captureStreamMode === 'pre-roll')
            && micSenderRoute.sender.track === null""",
        timeout=3_000,
    )

    app.page.evaluate("() => Companion.onMicMode('open')")
    _release_sender_route_barrier(app)
    app.page.wait_for_function(
        """() => pushToTalk === false
            && (captureGraph?.ledger ? nativeRows.get(nativeGesture)?.promoted === false
                : pushCaptureOwned === true && captureStreamMode === 'pre-roll')
            && micSenderRoute.sender.track === null
            && micSenderRoute.desiredTrack === null
            && micSenderRoute.appliedRevision === micSenderRoute.revision""",
        timeout=3_000,
    )
    _assert_no_attachment_during_capture(app)

    app.page.evaluate(
        """() => document.dispatchEvent(new CustomEvent(
          "therapy:voice-start",
          { detail: { mode: "hands-free" } },
        ))"""
    )
    app.page.wait_for_function(
        """() => pushToTalk === false
            && pushCaptureOwned === false
            && (captureGraph?.ledger ? nativeRows.get(nativeGesture)?.policyAdmitted === true
                : captureActive === true && captureStreamMode === 'turn')
            && micSenderRoute.sender.track === null""",
        timeout=3_000,
    )
    app.page.evaluate("() => window.__rampMic.play(1_600, 0)")
    app.page.evaluate(
        """() => document.dispatchEvent(new CustomEvent(
          "therapy:voice-end", { detail: {} },
        ))"""
    )
    try:
        app.page.wait_for_function(
            """() => pushCaptureOwned === false
                && captureActive === false
                && bufferedTurnMode === null
                && micSenderRoute.sender.track === (captureGraph?.ledger ? null : micTrack)
                && micSenderRoute.desiredTrack === (captureGraph?.ledger ? null : micTrack)
                && micSenderRoute.appliedRevision === micSenderRoute.revision""",
            timeout=3_000,
        )
    except PlaywrightTimeoutError:
        raise AssertionError(
            "deferred hands-free attach did not settle after capture: "
            + json.dumps(_sender_route_timeout_state(app), sort_keys=True)
        ) from None

    evidence = _replacement_evidence(app)
    non_null = [entry for entry in evidence if entry["trackKind"] is not None]
    if app.page.evaluate("() => Boolean(captureGraph?.ledger)"):
        assert not non_null, f"hands-free put the microphone on the live sender: {non_null}"
        return
    assert non_null, "the deferred hands-free attachment was never applied"
    assert all(
        not entry["pushCaptureOwned"]
        and not entry["captureActive"]
        and entry["bufferedTurnMode"] is None
        for entry in non_null
    ), f"a non-null sender track was applied during capture: {non_null}"


@pytest.mark.parametrize("kind", CAPTURE_KIND_PARAMS)
def test_reconnect_during_a_held_turn_defers_sender_changes(
    app: AppHarness,
    kind: str,
) -> None:
    use_capture_kind(app, kind)
    _observe_sender_attachments(app)
    app.start_conversation()
    app.open_channel()
    app.drive("connected")
    _begin_hold(app)
    turn_id, samples_before = capture_progress(app)
    app.page.evaluate("() => { window.__senderReplacementLedger = []; }")

    before = app.page.evaluate("() => window.__rtc.peers.length")
    app.close_channel()
    app.page.evaluate(
        "() => { void startConversation().catch(observeConnectionRejection); }"
    )
    app.page.evaluate("() => window.Reconnect.stop()")
    app.page.wait_for_function(
        "(count) => window.__rtc.peers.length > count",
        arg=before,
        timeout=8_000,
    )
    app.open_channel()
    app.drive("connected")
    app.await_connection_attempt()
    app.page.wait_for_function(
        """() => pc === window.__rtc.latest()
            && pc.connectionState === 'connected'
            && channel === window.__rtc.channel()
            && channel.readyState === 'open'""",
        timeout=5000,
    )
    wait_for_capture_progress(app, turn_id=turn_id, more_than=samples_before)

    _assert_no_attachment_during_capture(app)
    _cancel_then_certify_hands_free(app)


def test_real_pointer_arm_waits_for_late_capture_source_before_pre_roll(
    app: AppHarness,
    wait_until: WaitUntil,
) -> None:
    """A prepared source-free graph cannot consume the real pointer arm."""
    _open_with_paused_native_hold_control(app)
    _observe_sender_attachments(app)
    app.page.evaluate(
        """() => {
          const getUserMedia = navigator.mediaDevices.getUserMedia.bind(
            navigator.mediaDevices,
          );
          window.__releaseSourceAfterArm = null;
          navigator.mediaDevices.getUserMedia = async (...args) => {
            const stream = await getUserMedia(...args);
            return await new Promise((resolve) => {
              window.__releaseSourceAfterArm = () => resolve(stream);
            });
          };
        }"""
    )
    app.page.wait_for_function(
        "() => captureStandbyGraph !== null",
        timeout=8_000,
    )
    app.begin_conversation()
    _pointer_down_with_hold_naming_paused(app)
    wait_until(
        lambda: app.page.evaluate(
            "() => typeof window.__releaseSourceAfterArm === 'function'"
        ),
        12.0,
    )
    try:
        app.page.wait_for_function(
            """() => captureGraph?.ledger
              ? captureGraph.ledger.waitingForMicrophone && nativeRows.size === 0
              : captureArmRequested === true && captureGraph !== null""",
            timeout=3_000,
        )
        state = _sender_route_timeout_state(app)
        assert app.page.evaluate("() => captureSource === null"), state
        assert state["captureStreamMode"] == "idle", (
            "the source-free graph consumed the pointer arm before the late "
            f"microphone could attach: {json.dumps(state, sort_keys=True)}"
        )
    finally:
        app.page.evaluate(
            """() => {
              document.getElementById("mic").dispatchEvent(
                new PointerEvent("pointercancel", {
                  pointerId: 1, isPrimary: true, button: 0, bubbles: true,
                }),
              );
              window.__releaseSourceAfterArm?.();
            }"""
        )


# Every processor reads its track's own frames stamped back to back from its first frame, so a
# hole in the fake capture device's timestamps is not passed on (the gap-free input, Q8).
_RESTAMPED_PROCESSOR: Final = """(() => {
  const state = window.__gapFreeInput = {frames: 0, holes: 0};
  const NativeProcessor = window.MediaStreamTrackProcessor;
  if (!NativeProcessor) return;
  window.MediaStreamTrackProcessor = function (init) {
    const real = new NativeProcessor(init);
    if (init?.track?.kind !== "audio") return real;
    const reader = real.readable.getReader();
    let anchor = null;
    let count = 0;
    let lastEnd = null;
    const readable = new ReadableStream({
      async pull(controller) {
        const {done, value: frame} = await reader.read();
        if (done) { controller.close(); return; }
        const {sampleRate: rate, numberOfFrames: size, numberOfChannels: channels, timestamp} = frame;
        const data = new Float32Array(size * channels);
        for (let c = 0; c < channels; c += 1) {
          frame.copyTo(data.subarray(c * size, (c + 1) * size), {planeIndex: c, format: "f32-planar"});
        }
        frame.close();
        anchor ??= timestamp;
        if (lastEnd !== null && timestamp - lastEnd > 1e6 * 1.5 * size / rate) state.holes += 1;
        lastEnd = timestamp + size * 1e6 / rate;
        controller.enqueue(new AudioData({format: "f32-planar", sampleRate: rate, numberOfFrames: size,
          numberOfChannels: channels, timestamp: Math.round(anchor + count * 1e6 / rate), data}));
        state.frames += 1;
        count += size;
      },
      cancel: (reason) => reader.cancel(reason),
    }, {highWaterMark: 0});
    return {readable, get discardedFrames() { return real.discardedFrames === undefined ? undefined : 0; }};
  };
})();"""


def test_named_turn_waiting_for_a_delayed_source_is_eventually_fulfilled(
    app: AppHarness,
    wait_until: WaitUntil,
) -> None:
    """A hold waits for a late microphone, then sends whole what it delivers from there."""
    install_ledger_diag(app)
    app.page.add_init_script(_RESTAMPED_PROCESSOR)
    app.reopen()
    _observe_sender_attachments(app)
    app.page.evaluate(
        """() => {
          const getUserMedia = navigator.mediaDevices.getUserMedia.bind(
            navigator.mediaDevices,
          );
          window.__releaseNamedTurnSource = null;
          navigator.mediaDevices.getUserMedia = async (...args) => {
            const stream = await getUserMedia(...args);
            return await new Promise((resolve) => {
              window.__releaseNamedTurnSource = () => resolve(stream);
            });
          };
        }"""
    )
    app.begin_conversation()
    app.page.wait_for_function("() => captureGraph?.ledger", timeout=8_000)
    observe_native_capture(app)
    observe_ledger_reasons(app)
    app.page.evaluate("""() => {
      window.__sentRanges = {};
      captureGraph.worker.addEventListener('message', ({data}) => {
        const effect = data.effect;
        if (effect?.type === 'publication') {
          window.__sentRanges[effect.id] = {
            source: effect.source,
            first: effect.first,
            end: effect.end,
            coldPrefixSamples: effect.coldPrefixSamples ?? 0,
          };
        }
      });
    }""")
    app.page.evaluate(
        """() => document.dispatchEvent(new CustomEvent(
          "therapy:voice-start", { detail: { mode: "hold" } },
        ))"""
    )
    wait_until(
        lambda: app.page.evaluate(
            "() => typeof window.__releaseNamedTurnSource === 'function'"
        ),
        12.0,
    )
    app.page.wait_for_function(
        """() => captureGraph.ledger.waitingForMicrophone && captureSource === null
            && nativeRows.size === 0""",
        timeout=3_000,
    )

    app.page.evaluate("() => window.__releaseNamedTurnSource()")
    app.open_channel()
    app.drive("connected")
    app.page.wait_for_function(
        """() => (captureGraph?.ledger ? nativeRows.get(nativeGesture)?.policyAdmitted === true
              : captureActive === true && captureStreamMode === 'turn')
            && micTrack !== null
            && micTrack.kind === 'audio'
            && micTrack.readyState === 'live'
            && micTrack.enabled === true
            && micSenderRoute.sender.track === null
            && micSenderRoute.desiredTrack === null
            && micSenderRoute.appliedRevision === micSenderRoute.revision""",
        timeout=7000,
    )
    turn_id, _ = wait_for_capture_progress(app, nonzero=True)
    _assert_no_attachment_during_capture(app)
    app.page.evaluate(
        """() => document.dispatchEvent(new CustomEvent(
          "therapy:voice-end", { detail: {} },
        ))"""
    )
    app.page.wait_for_function(
        """() => (window.__rtc.channel()?.sent || [])
          .map((raw) => JSON.parse(raw))
          .some((message) => message.type === 'audio_turn'
            && message.phase === 'end')""",
        timeout=3_000,
    )
    feed = app.page.evaluate("() => window.__gapFreeInput")
    if app.page.evaluate("() => window.__therapyCaptureKind") == "mstp":
        assert feed["frames"] > 0, (
            "precondition: the processor read no restamped frame",
            feed,
        )
    audio_turns = [
        message for message in app.sent() if message.get("type") == "audio_turn"
    ]
    phases = [message.get("phase") for message in audio_turns]
    assert phases.count("begin") == 1, audio_turns
    assert phases.count("end") == 1, audio_turns
    assert {message["turn_id"] for message in audio_turns} == {turn_id}, audio_turns
    turns = wire_turns(app)
    assert list(turns) == [turn_id], (audio_turns, ledger_reasons(app))
    sent = turns[turn_id]
    captured = app.page.evaluate("""async id => {
      const {source, first, end, coldPrefixSamples} = window.__sentRanges[id];
      const reads = window.__ledgerDiag.reads.filter(read => read.source === source);
      const input = new Int16Array(Math.max(...reads.map(read => read.first + read.n)));
      for (const read of reads) for (const [offset, value, count, step] of read.runs) {
        for (let i = 0; i < count; i++) input[read.first + offset + i] = value + i * step;
      }
      let body = input.slice(first, end);
      if (coldPrefixSamples > 0) {
        if (first !== 0) {
          throw new Error(`coldPrefixSamples=${coldPrefixSamples} requires first=0, got ${first}`);
        }
        const firstBlock = reads[0]?.frameBlocks?.[0];
        if (!firstBlock || !(firstBlock.sourceGap >= coldPrefixSamples)) {
          throw new Error(`coldPrefixSamples=${coldPrefixSamples} exceeds block 0 sourceGap=${firstBlock?.sourceGap}`);
        }
        const parts = reads.flatMap(read => read.recovered ?? []).filter(part => part.at === 0);
        const total = parts.reduce((sum, part) => sum + part.n, 0);
        if (total < coldPrefixSamples) {
          throw new Error(`coldPrefixSamples=${coldPrefixSamples} exceeds recovered=${total}`);
        }
        const recovered = new Int16Array(total);
        let pos = 0;
        for (const part of parts) {
          for (const [offset, value, count, step] of part.runs) {
            for (let i = 0; i < count; i++) recovered[pos + offset + i] = value + i * step;
          }
          pos += part.n;
        }
        const prefix = recovered.slice(total - coldPrefixSamples);
        const combined = new Int16Array(prefix.length + body.length);
        combined.set(prefix, 0);
        combined.set(body, prefix.length);
        body = combined;
      }
      const {normalizePcm} = await import('/capture-v62/capture-pcm.js');
      return Array.from(normalizePcm(body, reads[0].rate));
    }""", turn_id)
    assert any(sent), ledger_reasons(app)
    assert sent == captured, (len(sent), len(captured), ledger_reasons(app))


def test_late_microphone_after_real_pointer_arm_never_attaches_to_push_rtp(
    app: AppHarness,
    wait_until: WaitUntil,
) -> None:
    _open_with_paused_native_hold_control(app)
    _observe_sender_attachments(app)
    app.page.evaluate(
        """() => {
          const getUserMedia = navigator.mediaDevices.getUserMedia.bind(
            navigator.mediaDevices,
          );
          window.__latePointerMic = null;
          window.__releaseLatePointerMic = null;
          navigator.mediaDevices.getUserMedia = async (...args) => {
            const stream = await getUserMedia(...args);
            window.__latePointerMic = stream;
            return await new Promise((resolve) => {
              window.__releaseLatePointerMic = () => resolve(stream);
            });
          };
        }"""
    )
    app.begin_conversation()
    _pointer_down_with_hold_naming_paused(app)
    wait_until(
        lambda: app.page.evaluate(
            "() => typeof window.__releaseLatePointerMic === 'function'"
        ),
        12.0,
    )
    assert (
        app.page.evaluate("""() => captureGraph?.ledger
      ? captureGraph.ledger.waitingForMicrophone && nativeRows.size === 0 : captureArmRequested""")
        is True
    )
    observe_native_capture(app)
    app.page.evaluate("() => window.__releaseLatePointerMic()")
    app.open_channel()
    app.drive("connected")
    try:
        app.page.wait_for_function(
            """() => (captureGraph?.ledger
                  ? nativeRows.get(nativeGesture)?.promoted === false
                    && window.__ledgerCaptureProgress?.armedSamples.get(nativeGesture) > 0
                  : captureStreamMode === 'pre-roll' && handsFreePreRollSamples > 0)
                && micTrack !== null
                && micTrack.enabled === true
                && micSenderRoute.sender.track === null
                && micSenderRoute.desiredTrack === null
                && micSenderRoute.appliedRevision === micSenderRoute.revision""",
            timeout=12_000,
        )
    except PlaywrightTimeoutError:
        state = _sender_route_timeout_state(app)
        raise AssertionError(
            "late pointer microphone did not reach push pre-roll: "
            f"{json.dumps(state, sort_keys=True)}"
        ) from None
    _assert_no_attachment_during_capture(app)
    app.page.evaluate(
        """() => document.getElementById("mic").dispatchEvent(
          new PointerEvent("pointercancel", {
            pointerId: 1, isPrimary: true, button: 0, bubbles: true,
          }),
        )"""
    )
    app.page.wait_for_function(
        "() => captureStreamMode === 'idle' && pushCaptureOwned === false",
        timeout=3_000,
    )
