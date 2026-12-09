"""Non-binding AC-1 diagnostic: record RTC-startup capture outcomes, never gate them.

The assertions cover only the experiment's plumbing. Source delivery and track
liveness qualify native-overlap evidence; app-capture exactness remains a
separate campaign outcome.
"""

from __future__ import annotations

import json
from typing import Literal, cast

import pytest

from tests.suites.dom.capture_boundary_observer import DOM_CAPTURE_BOUNDARY_PROBE
from tests.suites.dom.harness import AppHarness
from tests.suites.e2e.test_press_at_t0_delivers_exact_audio import AC1_PROBE
from tests.utils.ramp_clips import decode_pcm, ramp_wav, startup_oracle

type Arm = Literal[
    "none",
    "ctor_during_a",
    "audio_during_a",
    "audio_during_a_prewarmed",
    "offer_during_a",
    "attach_during_a",
    "app_route_attach_spans_a_start",
    "audio_after_b",
]

pytestmark = pytest.mark.ac1_native_rtc

_WAIT_MS = 15_000
_MONITOR_AGE_SAMPLES = 16_000
_RAMP_A_SAMPLES = 16_000
_RAMP_B_OFFSET = 20_000
_RAMP_B_SAMPLES = 8_064

_RTC_DISCRIMINATOR_PROBE = r"""
(() => {
  const RATE = 16000;
  const A_SAMPLES = 16000;
  const GAP_SAMPLES = 1600;
  const B_SAMPLES = 8064;
  const AFTER_B_DELAY_MS = ((A_SAMPLES + GAP_SAMPLES + B_SAMPLES) / RATE) * 1000 + 250;
  const FALLBACK_RELEASE_MS = ((A_SAMPLES + GAP_SAMPLES + B_SAMPLES) / RATE) * 1000 + 1000;
  const nativeBufferStart = AudioBufferSourceNode.prototype.start;
  let preparedSourceStarts = 0;
  const state = {
    arm: null,
    callbackAtMs: null,
    aStartMs: null,
    aStartContextTime: null,
    aStartObservedAtMs: null,
    aEndMs: null,
    bStartMs: null,
    bEndMs: null,
    replaceTrackStartedAtMs: null,
    replaceTrackCompletedAtMs: null,
    nativeCompletedAtMs: null,
    appVisibleSettledAtMs: null,
    done: false,
    error: null,
    stream: null,
    loopbackTrack: null,
    peers: [],
    prewarm: { done: false, completedAtMs: null },
    prepared: { done: false, completedAtMs: null },
    preparedSender: null,
    appRoute: {
      installed: false,
      senderInjected: false,
      invoked: false,
      routeSenderSame: false,
      requestedMicTrack: false,
      requestedNonNull: false,
      handsFreeAtInvocation: false,
      switchedToPush: false,
      pushOwnedAfterPointerDown: false,
      pushOwnedAtAStart: false,
      pushModeAtAStart: false,
      captureModeAtAStart: null,
      captureTrack: null,
      captureTrackReadyStateAtAStart: null,
      captureTrackReadyStateAtAEnd: null,
      mediaRequestsBeforeConnection: null,
      mediaTracksIndependent: false,
      issuedCaptureTracks: [],
      aStartedAtInvocation: null,
      originalAddTransceiver: null,
      originalGetUserMedia: null,
      originalNativeReplaceTrack: null,
    },
    work: {
      callback: false,
      constructor: false,
      dataChannel: false,
      transceiver: false,
      offer: false,
      localDescription: false,
      replaceTrack: false,
    },
  };

  AudioBufferSourceNode.prototype.start = function (when = 0, ...rest) {
    const result = Reflect.apply(nativeBufferStart, this, [when, ...rest]);
    // The probe plays A, the gap and B from one node, so one start is both.
    if (preparedSourceStarts >= 1) return result;
    preparedSourceStarts += 1;
    const scheduledContextTime = Math.max(when, this.context.currentTime);
    const outputTimestamp = this.context.getOutputTimestamp();
    const measuredStartMs = outputTimestamp.performanceTime
      + (scheduledContextTime - outputTimestamp.contextTime) * 1000;
    state.aStartMs ??= measuredStartMs;
    state.bStartMs ??= measuredStartMs + ((A_SAMPLES + GAP_SAMPLES) / RATE) * 1000;
    if (state.appRoute.invoked && micTrack) state.appRoute.captureTrack = micTrack;
    state.aStartContextTime ??= scheduledContextTime;
    state.appRoute.pushOwnedAtAStart = pushCaptureOwned === true;
    state.appRoute.pushModeAtAStart = pushToTalk === true;
    state.appRoute.captureModeAtAStart = captureStreamMode;
    const delay = Math.max(0, (scheduledContextTime - this.context.currentTime) * 1000);
    setTimeout(() => {
      state.aStartObservedAtMs ??= performance.now();
      state.appRoute.captureTrackReadyStateAtAStart =
        state.appRoute.captureTrack?.readyState ?? null;
    }, delay);
    setTimeout(() => {
      state.aEndMs ??= performance.now();
      state.appRoute.captureTrackReadyStateAtAEnd =
        state.appRoute.captureTrack?.readyState ?? null;
    }, delay + (A_SAMPLES / RATE) * 1000);
    this.addEventListener("ended", () => {
      state.bEndMs ??= performance.now();
    }, { once: true });
    return result;
  };

  window.__ac1RtcPrepareLoopback = async () => {
    if (typeof window.__AC1_NATIVE_RTC !== "function") {
      throw new Error("native RTCPeerConnection opt-in was not installed");
    }
    state.stream = await navigator.mediaDevices.getUserMedia({ audio: true });
    state.loopbackTrack = state.stream.getAudioTracks()[0] ?? null;
    if (!state.loopbackTrack) throw new Error("prepared source stream has no audio track");
  };

  window.__ac1RtcPrewarm = async () => {
    const peer = new window.__AC1_NATIVE_RTC({});
    state.peers.push(peer);
    const transceiver = peer.addTransceiver("audio", { direction: "sendrecv" });
    const offer = await peer.createOffer();
    await peer.setLocalDescription(offer);
    await transceiver.sender.replaceTrack(state.loopbackTrack);
    state.prewarm.completedAtMs = performance.now();
    state.prewarm.done = true;
  };

  window.__ac1RtcPrepareAttachment = async () => {
    const peer = new window.__AC1_NATIVE_RTC({});
    state.peers.push(peer);
    peer.createDataChannel("x", { ordered: true });
    const transceiver = peer.addTransceiver("audio", { direction: "sendrecv" });
    state.preparedSender = transceiver.sender;
    const offer = await peer.createOffer();
    await peer.setLocalDescription(offer);
    state.prepared.completedAtMs = performance.now();
    state.prepared.done = true;
  };

  window.__ac1RtcPrepareAppRouteAttachment = () => {
    if (!state.prepared.done || !state.preparedSender) {
      throw new Error("native RTC attachment was not prepared");
    }
    const fakePeerPrototype = RTCPeerConnection.prototype;
    const nativeSenderPrototype = window.__AC1_NATIVE_RTP_SENDER.prototype;
    const addTransceiver = fakePeerPrototype.addTransceiver;
    const getUserMedia = navigator.mediaDevices.getUserMedia;
    const nativeReplaceTrack = nativeSenderPrototype.replaceTrack;
    state.appRoute.mediaRequestsBeforeConnection =
      window.__ac1Probe.capture.mediaRequests;
    state.appRoute.originalAddTransceiver = addTransceiver;
    state.appRoute.originalGetUserMedia = getUserMedia;
    state.appRoute.originalNativeReplaceTrack = nativeReplaceTrack;
    navigator.mediaDevices.getUserMedia = async function (...args) {
      const sharedStream = await Reflect.apply(getUserMedia, this, args);
      const sharedTrack = sharedStream.getAudioTracks()[0];
      if (!sharedTrack) throw new Error("campaign source stream has no audio track");
      const isolatedTrack = sharedTrack.clone();
      state.appRoute.issuedCaptureTracks.push(isolatedTrack);
      return new MediaStream([isolatedTrack]);
    };
    state.appRoute.mediaTracksIndependent = true;
    fakePeerPrototype.addTransceiver = function (...args) {
      const transceiver = Reflect.apply(addTransceiver, this, args);
      const kind = typeof args[0] === "string" ? args[0] : args[0]?.kind;
      if (kind !== "audio" || state.appRoute.senderInjected) return transceiver;
      const fakeSender = transceiver.sender;
      const senderIndex = this.senders.indexOf(fakeSender);
      if (senderIndex < 0) throw new Error("fake peer did not retain its audio sender");
      this.senders[senderIndex] = state.preparedSender;
      transceiver.sender = state.preparedSender;
      state.appRoute.senderInjected = true;
      return transceiver;
    };
    nativeSenderPrototype.replaceTrack = function (track) {
      if (this !== state.preparedSender || track === null) {
        return Reflect.apply(nativeReplaceTrack, this, [track]);
      }
      state.callbackAtMs = performance.now();
      state.replaceTrackStartedAtMs = state.callbackAtMs;
      state.work.callback = true;
      state.appRoute.invoked = true;
      state.appRoute.routeSenderSame = micSenderRoute?.sender === this;
      state.appRoute.requestedMicTrack = track === micTrack;
      state.appRoute.requestedNonNull = track !== null;
      state.appRoute.captureTrack = track;
      state.appRoute.handsFreeAtInvocation = pushToTalk === false;
      state.appRoute.aStartedAtInvocation = state.aStartMs !== null;
      const replacement = Reflect.apply(nativeReplaceTrack, this, [track]);
      document.getElementById("hands-free").click();
      state.appRoute.switchedToPush = pushToTalk === true;
      window.__ac1CaptureBoundaryPointerDown();
      state.appRoute.pushOwnedAfterPointerDown = pushCaptureOwned === true;
      const pushCaptureDeadline = performance.now() + 3000;
      const startWhenPushCaptureOwnsSource = () => {
        if (
          pushToTalk
          && pushCaptureOwned
          && captureStreamMode === "pre-roll"
          && state.appRoute.captureTrack?.enabled === true
        ) {
          window.__ac1StartSourceReleaseContract();
          return;
        }
        if (performance.now() >= pushCaptureDeadline) {
          state.error = "push capture did not own the source before its deadline";
          window.__ac1StartSourceReleaseContract();
          return;
        }
        requestAnimationFrame(startWhenPushCaptureOwnsSource);
      };
      requestAnimationFrame(startWhenPushCaptureOwnsSource);
      const nativeObserved = Promise.resolve(replacement).then(
        (result) => {
          state.nativeCompletedAtMs = performance.now();
          state.work.replaceTrack = true;
          return result;
        },
        (error) => {
          state.error = `${error?.name || "Error"}: ${error?.message || error}`;
          throw error;
        },
      );
      queueMicrotask(() => {
        const appRouteTail = micSenderRoute?.tail;
        Promise.resolve(appRouteTail).then(
          () => {
            state.appVisibleSettledAtMs = performance.now();
            state.replaceTrackCompletedAtMs = state.appVisibleSettledAtMs;
            state.done = true;
          },
          (error) => {
            state.error ||= `${error?.name || "Error"}: ${error?.message || error}`;
            state.done = true;
          },
        );
      });
      return nativeObserved;
    };
    state.appRoute.installed = true;
  };

  const runAudioStartup = async (peer, attachTrack = true) => {
    peer.createDataChannel("x", { ordered: true });
    state.work.dataChannel = true;
    const transceiver = peer.addTransceiver("audio", { direction: "sendrecv" });
    state.work.transceiver = true;
    const offer = await peer.createOffer();
    state.work.offer = true;
    await peer.setLocalDescription(offer);
    state.work.localDescription = true;
    if (!attachTrack) return;
    await transceiver.sender.replaceTrack(state.loopbackTrack);
    state.work.replaceTrack = true;
  };

  window.__ac1RtcSchedule = (arm) => {
    state.arm = arm;
    const delay = arm === "audio_after_b" ? AFTER_B_DELAY_MS : 250;
    setTimeout(() => {
      state.callbackAtMs = performance.now();
      state.work.callback = true;
      void (async () => {
        if (arm === "none") return;
        if (arm === "attach_during_a") {
          if (!state.prepared.done || !state.preparedSender) {
            throw new Error("native RTC attachment was not prepared");
          }
          state.replaceTrackStartedAtMs = performance.now();
          await state.preparedSender.replaceTrack(state.loopbackTrack);
          state.replaceTrackCompletedAtMs = performance.now();
          state.work.replaceTrack = true;
          return;
        }
        const peer = new window.__AC1_NATIVE_RTC({});
        state.peers.push(peer);
        state.work.constructor = true;
        if (arm === "offer_during_a") await runAudioStartup(peer, false);
        else if (arm !== "ctor_during_a") await runAudioStartup(peer);
      })().catch((error) => {
        state.error = `${error?.name || "Error"}: ${error?.message || error}`;
      }).finally(() => {
        state.done = true;
      });
    }, delay);
  };

  window.__ac1RtcArmFallbackRelease = () => {
    setTimeout(() => {
      if (window.__ac1Probe.scenario.pointerReleased) return;
      const target = document.createElement("button");
      target.hidden = true;
      target.addEventListener("pointerup", () => {
        window.__ac1Probe.sourceReleasePointerUps += 1;
      }, { once: true });
      document.body.appendChild(target);
      target.dispatchEvent(new PointerEvent("pointerup", {
        bubbles: true,
        cancelable: true,
        pointerId: 71,
        pointerType: "mouse",
        isPrimary: true,
        button: 0,
        buttons: 0,
      }));
      window.__ac1Probe.scenario.releaseBoundary = "diagnostic_deadline";
      window.__ac1Probe.scenario.pointerReleased = true;
      window.__ac1Probe.window.pointerReleasedAt = performance.now();
      target.remove();
    }, FALLBACK_RELEASE_MS);
  };

  window.__ac1RtcDiscriminatorSnapshot = () => ({
    arm: state.arm,
    callbackAtMs: state.callbackAtMs,
    aStartMs: state.aStartMs,
    aStartContextTime: state.aStartContextTime,
    aStartObservedAtMs: state.aStartObservedAtMs,
    aEndMs: state.aEndMs,
    bStartMs: state.bStartMs,
    bEndMs: state.bEndMs,
    replaceTrackStartedAtMs: state.replaceTrackStartedAtMs,
    replaceTrackCompletedAtMs: state.replaceTrackCompletedAtMs,
    nativeCompletedAtMs: state.nativeCompletedAtMs,
    appVisibleSettledAtMs: state.appVisibleSettledAtMs,
    done: state.done,
    error: state.error,
    prewarm: { ...state.prewarm },
    prepared: { ...state.prepared },
    appRoute: {
      installed: state.appRoute.installed,
      senderInjected: state.appRoute.senderInjected,
      invoked: state.appRoute.invoked,
      routeSenderSame: state.appRoute.routeSenderSame,
      requestedMicTrack: state.appRoute.requestedMicTrack,
      requestedNonNull: state.appRoute.requestedNonNull,
      handsFreeAtInvocation: state.appRoute.handsFreeAtInvocation,
      switchedToPush: state.appRoute.switchedToPush,
      pushOwnedAfterPointerDown: state.appRoute.pushOwnedAfterPointerDown,
      pushOwnedAtAStart: state.appRoute.pushOwnedAtAStart,
      pushModeAtAStart: state.appRoute.pushModeAtAStart,
      captureModeAtAStart: state.appRoute.captureModeAtAStart,
      captureTrackReadyStateAtAStart:
        state.appRoute.captureTrackReadyStateAtAStart,
      captureTrackReadyStateAtAEnd:
        state.appRoute.captureTrackReadyStateAtAEnd,
      connectionMediaRequests:
        state.appRoute.mediaRequestsBeforeConnection === null
          ? null
          : window.__ac1Probe.capture.mediaRequests
            - state.appRoute.mediaRequestsBeforeConnection,
      mediaTracksIndependent: state.appRoute.mediaTracksIndependent,
      aStartedAtInvocation: state.appRoute.aStartedAtInvocation,
    },
    work: { ...state.work },
  });
  window.__ac1RtcDiscriminatorCleanup = () => {
    const errors = [];
    try {
      if (state.appRoute.originalAddTransceiver) {
        RTCPeerConnection.prototype.addTransceiver =
          state.appRoute.originalAddTransceiver;
      }
      if (state.appRoute.originalGetUserMedia) {
        navigator.mediaDevices.getUserMedia = state.appRoute.originalGetUserMedia;
      }
      if (state.appRoute.originalNativeReplaceTrack) {
        window.__AC1_NATIVE_RTP_SENDER.prototype.replaceTrack =
          state.appRoute.originalNativeReplaceTrack;
      }
    } catch (error) {
      errors.push(`${error?.name || "Error"}: ${error?.message || error}`);
    }
    for (const peer of state.peers) {
      try { peer.close(); }
      catch (error) { errors.push(`${error?.name || "Error"}: ${error?.message || error}`); }
    }
    for (const track of state.stream?.getTracks() || []) {
      try { track.stop(); }
      catch (error) { errors.push(`${error?.name || "Error"}: ${error?.message || error}`); }
    }
    for (const track of state.appRoute.issuedCaptureTracks) {
      try { track.stop(); }
      catch (error) { errors.push(`${error?.name || "Error"}: ${error?.message || error}`); }
    }
    return errors;
  };
})();
"""


def _error_record(error: BaseException) -> str:
    return f"{type(error).__name__}: {error}"


def _mapping(value: object, label: str) -> dict[str, object]:
    assert isinstance(value, dict), f"{label} is not an object"
    raw = cast("dict[object, object]", value)
    assert all(isinstance(key, str) for key in raw), f"{label} has a non-string key"
    return cast("dict[str, object]", raw)


def _prepare_source(app: AppHarness) -> None:
    clips = [
        ramp_wav(_RAMP_A_SAMPLES, 0),
        ramp_wav(_RAMP_B_SAMPLES, _RAMP_B_OFFSET),
    ]
    app.page.evaluate("clips => window.__ac1BeginPrepare(clips)", clips)
    app.page.wait_for_function(
        "() => window.__ac1Probe.preparation.done", timeout=_WAIT_MS
    )
    preparation = _mapping(
        app.page.evaluate("() => window.__ac1Probe.preparation"),
        "source preparation",
    )
    assert preparation.get("error") is None, preparation
    app.page.evaluate("() => window.__ac1ReleaseOffers()")


def _selected_capture(boundary: dict[str, object]) -> dict[str, object] | None:
    release = boundary.get("pointerReleaseOrdinal")
    runs = boundary.get("runs")
    if not isinstance(release, int) or isinstance(release, bool):
        return None
    if not isinstance(runs, list):
        return None
    candidates: list[dict[str, object]] = []
    for raw_run in cast("list[object]", runs):
        run = _mapping(raw_run, "capture run")
        start = run.get("startOrdinal")
        stop = run.get("stopOrdinal")
        if (
            run.get("done") is True
            and isinstance(start, int)
            and not isinstance(start, bool)
            and isinstance(stop, int)
            and not isinstance(stop, bool)
            and start <= release <= stop
        ):
            candidates.append(run)
    return candidates[0] if len(candidates) == 1 else None


def _run_press_task(app: AppHarness, arm: Arm) -> None:
    if arm == "app_route_attach_spans_a_start":
        app.page.evaluate(
            """(arm) => {
              window.__ac1CaptureBoundaryOpen(arm);
              document.getElementById("hands-free").click();
              window.__ac1TrackBoundaryConnection(
                connectionAttempt?.promise
                  ?? Promise.reject(new Error("no connection attempt after hands-free")),
              );
              window.__ac1RtcArmFallbackRelease();
            }""",
            arm,
        )
        return
    app.page.evaluate(
        """(arm) => {
          window.__ac1CaptureBoundaryOpen(arm);
          const control = document.getElementById("session-new");
          if (!control) throw new Error("the shipped conversation-new control is missing");
          control.click();
          window.__ac1TrackBoundaryConnection(
            connectionAttempt?.promise
              ?? Promise.reject(new Error("no connection attempt after session-new")),
          );
          window.__ac1CaptureBoundaryPointerDown();
          window.__ac1RtcSchedule(arm);
          window.__ac1StartSourceReleaseContract();
          window.__ac1RtcArmFallbackRelease();
        }""",
        arm,
    )


@pytest.mark.parametrize(
    "arm",
    [
        "none",
        "ctor_during_a",
        "audio_during_a",
        "audio_during_a_prewarmed",
        "offer_during_a",
        "attach_during_a",
        pytest.param(
            "app_route_attach_spans_a_start",
            marks=pytest.mark.ac1_native_campaign,
        ),
        "audio_after_b",
    ],
)
def test_rtc_startup_capture_discriminator(app: AppHarness, arm: Arm) -> None:
    """Record capture evidence while independently starting native RTC machinery."""
    failure: BaseException | None = None
    boundary: dict[str, object] = {}
    source: dict[str, object] = {}
    rtc: dict[str, object] = {}
    reading: dict[str, object] = {
        "passed": None,
        "prefix_lost": None,
        "bad_inserts": None,
    }
    cleanup_errors: list[object] = []

    try:
        app.page.add_init_script(
            _RTC_DISCRIMINATOR_PROBE + "\n" + AC1_PROBE + "\n" + DOM_CAPTURE_BOUNDARY_PROBE
        )
        app.reopen()
        if arm != "app_route_attach_spans_a_start":
            app.hang("/api/offer")
        else:
            app.api["/api/voice/disconnect"] = {}
        _prepare_source(app)
        monitor_samples = app.page.evaluate("() => window.__ac1Probe.monitor.samples")
        assert isinstance(monitor_samples, int)
        assert not isinstance(monitor_samples, bool)
        app.page.wait_for_function(
            "([samples, age]) => window.__ac1Probe.monitor.samples >= samples + age",
            arg=[monitor_samples, _MONITOR_AGE_SAMPLES],
            timeout=_WAIT_MS,
        )
        app.page.evaluate("() => window.__ac1RtcPrepareLoopback()")
        if arm == "audio_during_a_prewarmed":
            app.page.evaluate("() => window.__ac1RtcPrewarm()")
        elif arm in {"attach_during_a", "app_route_attach_spans_a_start"}:
            app.page.evaluate("() => window.__ac1RtcPrepareAttachment()")
        if arm == "app_route_attach_spans_a_start":
            app.page.evaluate("() => window.__ac1RtcPrepareAppRouteAttachment()")
        _run_press_task(app, arm)
        app.page.wait_for_function(
            """() => (
              window.__ac1RtcDiscriminatorSnapshot().done
              && window.__ac1CaptureBoundaryComplete()
              && window.__ac1RtcDiscriminatorSnapshot().bEndMs !== null
            )""",
            timeout=_WAIT_MS,
        )
        boundary = _mapping(
            app.page.evaluate("() => window.__ac1CaptureBoundarySnapshot()"),
            "capture-boundary snapshot",
        )
        source = _mapping(
            app.page.evaluate("() => window.__ac1CaptureBoundarySourceSnapshot()"),
            "source snapshot",
        )
        rtc = _mapping(
            app.page.evaluate("() => window.__ac1RtcDiscriminatorSnapshot()"),
            "RTC discriminator snapshot",
        )
        selected = _selected_capture(boundary)
        assert selected is not None, "the app capture run was not uniquely observable"
        encoded = selected.get("pcm")
        assert isinstance(encoded, str), "the app capture run has no PCM"
        reading = startup_oracle(
            decode_pcm(encoded),
            _RAMP_A_SAMPLES,
            _RAMP_B_OFFSET,
            _RAMP_B_SAMPLES,
        )
    except BaseException as exc:
        failure = exc
    finally:
        if not rtc:
            try:
                rtc = _mapping(
                    app.page.evaluate(
                        "() => window.__ac1RtcDiscriminatorSnapshot?.() ?? {}"
                    ),
                    "RTC discriminator snapshot",
                )
            except Exception:
                pass
        if not source:
            try:
                source = _mapping(
                    app.page.evaluate(
                        "() => window.__ac1CaptureBoundarySourceSnapshot?.() ?? {}"
                    ),
                    "source snapshot",
                )
            except Exception:
                pass
        try:
            app.page.evaluate("() => disconnectVoice()")
        except Exception as exc:
            cleanup_errors.append(_error_record(exc))
        try:
            raw_cleanup = app.page.evaluate(
                "() => window.__ac1RtcDiscriminatorCleanup?.() ?? []"
            )
            if isinstance(raw_cleanup, list):
                cleanup_errors.extend(
                    str(item) for item in cast("list[object]", raw_cleanup)
                )
        except Exception as exc:
            cleanup_errors.append(_error_record(exc))

    scenario = _mapping(source.get("scenario", {}), "source scenario")
    monitor = _mapping(source.get("monitor", {}), "source monitor")
    work = _mapping(rtc.get("work", {}), "RTC work")
    prewarm = _mapping(rtc.get("prewarm", {}), "RTC prewarm")
    prepared = _mapping(rtc.get("prepared", {}), "RTC prepared attachment")
    app_route = _mapping(rtc.get("appRoute", {}), "production app sender route")
    callback_at = rtc.get("callbackAtMs")
    replace_track_started_at = rtc.get("replaceTrackStartedAtMs")
    replace_track_completed_at = rtc.get("replaceTrackCompletedAtMs")
    native_completed_at = rtc.get("nativeCompletedAtMs")
    app_visible_settled_at = rtc.get("appVisibleSettledAtMs")
    a_start = rtc.get("aStartMs")
    a_start_context_time = rtc.get("aStartContextTime")
    a_start_observed_at = rtc.get("aStartObservedAtMs")
    a_end = rtc.get("aEndMs")
    b_end = rtc.get("bEndMs")
    callback_inside_a = (
        isinstance(callback_at, int | float)
        and not isinstance(callback_at, bool)
        and isinstance(a_start, int | float)
        and not isinstance(a_start, bool)
        and isinstance(a_end, int | float)
        and not isinstance(a_end, bool)
        and a_start <= callback_at <= a_end
    )
    reported_error = (
        _error_record(failure)
        if failure is not None
        else rtc.get("error") or scenario.get("error") or cleanup_errors or None
    )
    source_delivery_witness = monitor.get("fullMatchAt") is not None
    validity_reasons: list[str] = []
    if arm == "app_route_attach_spans_a_start":
        track_states = (
            app_route.get("captureTrackReadyStateAtAStart"),
            app_route.get("captureTrackReadyStateAtAEnd"),
        )
        if "ended" in track_states:
            validity_reasons.append("source track ended")
        elif track_states != ("live", "live"):
            validity_reasons.append("source track liveness unavailable")
        if not source_delivery_witness:
            validity_reasons.append("source delivery not witnessed")
        if (
            app_route.get("connectionMediaRequests") != 1
            and app_route.get("mediaTracksIndependent") is not True
        ):
            validity_reasons.append("expected exactly one connection media request")
        if reported_error is not None:
            validity_reasons.append("experiment reported an error")
        if not all(
            app_route.get(field) is True
            for field in (
                "handsFreeAtInvocation",
                "switchedToPush",
                "pushOwnedAfterPointerDown",
                "pushOwnedAtAStart",
                "pushModeAtAStart",
            )
        ) or app_route.get("captureModeAtAStart") not in {"pre-roll", "turn"}:
            validity_reasons.append("push capture did not own A")
        if not (
            all(
                isinstance(value, int | float) and not isinstance(value, bool)
                for value in (replace_track_started_at, a_start, native_completed_at)
            )
            and cast("float", replace_track_started_at)
            < cast("float", a_start)
            < cast("float", native_completed_at)
        ):
            validity_reasons.append("native attachment did not span A start")
    app_route_overlap_valid = not validity_reasons
    summary = {
        "arm": arm,
        "verdict": "VALID" if app_route_overlap_valid else "INVALID",
        "validity_reason": validity_reasons[0] if validity_reasons else None,
        "validity_reasons": validity_reasons,
        "callback_at_ms": callback_at,
        "a_start_ms": a_start,
        "a_start_context_time": a_start_context_time,
        "a_start_observed_at_ms": a_start_observed_at,
        "a_end_ms": a_end,
        "b_end_ms": b_end,
        "callback_inside_a": callback_inside_a,
        "replace_track_started_at_ms": replace_track_started_at,
        "replace_track_completed_at_ms": replace_track_completed_at,
        "native_completed_at_ms": native_completed_at,
        "app_visible_settled_at_ms": app_visible_settled_at,
        "capture_track_ready_state_at_a_start": app_route.get(
            "captureTrackReadyStateAtAStart"
        ),
        "capture_track_ready_state_at_a_end": app_route.get(
            "captureTrackReadyStateAtAEnd"
        ),
        "source_delivery_witness": source_delivery_witness,
        "monitor_full_match": source_delivery_witness,
        "app_startup_oracle": {
            "passed": reading.get("passed"),
            "prefix_lost": reading.get("prefix_lost"),
            "bad_inserts": reading.get("bad_inserts"),
        },
        "probe_finished": rtc.get("done") is True,
        "prewarm": {
            "done": prewarm.get("done") is True,
            "completed_at_ms": prewarm.get("completedAtMs"),
        },
        "prepared": {
            "done": prepared.get("done") is True,
            "completed_at_ms": prepared.get("completedAtMs"),
        },
        "app_route": app_route,
        "work": work,
        "error": reported_error,
    }
    print(
        f"\nAC1_RTC_DISCRIMINATOR {json.dumps(summary, sort_keys=True)}",
        flush=True,
    )

    assert failure is None, summary
    assert reported_error is None, summary
    assert rtc.get("done") is True, summary
    assert all(
        isinstance(value, int | float) and not isinstance(value, bool)
        for value in (callback_at, a_start, a_end, b_end)
    ), summary
    assert work.get("callback") is True, summary
    if arm == "audio_during_a_prewarmed":
        assert prewarm.get("done") is True, summary
        completed_at = prewarm.get("completedAtMs")
        assert isinstance(completed_at, int | float), summary
        assert not isinstance(completed_at, bool), summary
        assert completed_at < cast("float", a_start), summary
    if arm == "attach_during_a":
        assert prepared.get("done") is True, summary
        prepared_at = prepared.get("completedAtMs")
        assert isinstance(prepared_at, int | float), summary
        assert not isinstance(prepared_at, bool), summary
        assert prepared_at < cast("float", a_start), summary
        assert all(
            isinstance(value, int | float) and not isinstance(value, bool)
            for value in (replace_track_started_at, replace_track_completed_at)
        ), summary
        assert (
            cast("float", a_start)
            <= cast("float", replace_track_started_at)
            <= cast("float", replace_track_completed_at)
            <= cast("float", a_end)
        ), summary
    if arm == "app_route_attach_spans_a_start":
        assert prepared.get("done") is True, summary
        assert all(
            app_route.get(field) is True
            for field in (
                "installed",
                "senderInjected",
                "invoked",
                "routeSenderSame",
                "requestedMicTrack",
                "requestedNonNull",
                "handsFreeAtInvocation",
                "switchedToPush",
                "pushOwnedAfterPointerDown",
            )
        ), summary
        assert app_route.get("aStartedAtInvocation") is False, summary
        assert all(
            isinstance(value, int | float) and not isinstance(value, bool)
            for value in (
                replace_track_started_at,
                replace_track_completed_at,
                native_completed_at,
                app_visible_settled_at,
                a_start_context_time,
                a_start_observed_at,
            )
        ), summary
        assert (
            cast("float", native_completed_at)
            <= cast("float", app_visible_settled_at)
            == cast("float", replace_track_completed_at)
        ), summary
    if arm == "none":
        assert work.get("constructor") is False, summary
    elif arm == "ctor_during_a":
        assert work.get("constructor") is True, summary
        assert work.get("dataChannel") is False, summary
    elif arm in {"attach_during_a", "app_route_attach_spans_a_start"}:
        assert work == {
            "callback": True,
            "constructor": False,
            "dataChannel": False,
            "transceiver": False,
            "offer": False,
            "localDescription": False,
            "replaceTrack": True,
        }, summary
    else:
        assert all(
            work.get(field) is (arm != "offer_during_a" or field != "replaceTrack")
            for field in (
                "constructor",
                "dataChannel",
                "transceiver",
                "offer",
                "localDescription",
                "replaceTrack",
            )
        ), summary
