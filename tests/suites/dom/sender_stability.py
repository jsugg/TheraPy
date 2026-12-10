"""Continuous sender-route assertions for silent hands-free DOM tests."""

from __future__ import annotations

import json
from typing import Any, cast

from playwright.sync_api import TimeoutError as PlaywrightTimeoutError

from tests.suites.dom.harness import AppHarness


def observe_native_microphone_clones(app: AppHarness) -> None:
    """Identify the processor's clone so silence leaves the actual RTP track live."""
    install = """() => {
      if (window.__senderProbeClones) return;
      const clones = window.__senderProbeClones = new WeakMap();
      const clone = MediaStreamTrack.prototype.clone;
      MediaStreamTrack.prototype.clone = function (...args) {
        const copy = Reflect.apply(clone,this,args);
        const copies = clones.get(this) ?? [];
        copies.push(copy);
        clones.set(this,copies);
        return copy;
      };
    }"""
    app.page.add_init_script(f"({install})()")
    app.page.evaluate(install)


def silence_hands_free_vad(app: AppHarness) -> None:
    """Feed silence to VAD while retaining every observation-window transition.

    The meter reads the legacy worklet's analyser, or the `level` of a track-processor
    or ledger graph; both reads are silenced and sampled the same way.
    """
    app.page.evaluate(
        """() => {
          if (window.__restoreHandsFreeVadStimulus) {
            throw new Error("hands-free VAD stimulus is already controlled");
          }
          const getFloatTimeDomainData =
            AnalyserNode.prototype.getFloatTimeDomainData;
          const observeTurn = (event) => {
            if (event.detail?.mode !== "hands-free") return;
            window.__silentHandsFreeVadTurnOpened = true;
            window.__handsFreeSenderStability?.vadTurns.push({
              at: performance.now(),
              mode: event.detail.mode,
            });
          };
          const meteredGraph = captureGraph?.kind === "mstp" || captureGraph?.ledger ? captureGraph : null;
          const muted = captureGraph?.ledger
            ? (window.__senderProbeClones?.get(micTrack) ?? []).filter(t=>t.readyState==='live')
              .map(track=>({track,enabled:track.enabled}))
            : [];
          if (captureGraph?.ledger && window.__senderProbeClones && muted.length !== 1) {
            throw Error('expected the one active native microphone clone');
          }
          // The page enables the clone when it changes modes, so the mute holds the clone off and
          // keeps what the page asked for, to give back at the restore.
          const enabledSetter = Object.getOwnPropertyDescriptor(MediaStreamTrack.prototype, "enabled").set;
          for (const entry of muted) {
            enabledSetter.call(entry.track, false);
            Object.defineProperty(entry.track, "enabled", {configurable: true,
              get: () => entry.enabled, set: (value) => { entry.enabled = value; }});
          }
          window.__silentHandsFreeVadTurnOpened = false;
          window.__restoreHandsFreeVadStimulus = () => {
            AnalyserNode.prototype.getFloatTimeDomainData =
              getFloatTimeDomainData;
            if (meteredGraph) {
              delete meteredGraph.level;
              meteredGraph.level = 0;
            }
            for (const {track,enabled} of muted) {
              delete track.enabled;
              track.enabled = enabled;
            }
            document.removeEventListener("therapy:voice-start", observeTurn);
            window.__restoreHandsFreeVadStimulus = null;
          };
          document.addEventListener("therapy:voice-start", observeTurn);
          AnalyserNode.prototype.getFloatTimeDomainData = (samples) => {
            samples.fill(0);
            window.__recordHandsFreeSenderStabilitySample?.();
          };
          if (meteredGraph) {
            Object.defineProperty(meteredGraph, "level", {
              configurable: true,
              get() {
                window.__recordHandsFreeSenderStabilitySample?.();
                return 0;
              },
              set(_level) {},
            });
          }
          VoiceDock.setMicLevel(0);
        }"""
    )


def restore_hands_free_vad(app: AppHarness) -> None:
    """Restore the real capture-meter stimulus after a controlled observation."""
    app.page.evaluate("() => window.__restoreHandsFreeVadStimulus?.()")


def wait_for_silent_native_read(app: AppHarness) -> None:
    """Drain detector events preceding the first silent native read."""
    native = app.page.evaluate("""() => {
        if (!captureGraph?.ledger) return false;
        window.__observedSilentRead = false;
        const worker = captureGraph.worker;
        const silent = ({data}) => {
            if (data.type !== 'effect' || data.effect.type !== 'level' || data.effect.level !== 0) return;
            worker.removeEventListener('message', silent);
            window.__observedSilentRead = true;
        };
        worker.addEventListener('message', silent);
        return true;
    }""")
    if native:
        app.page.wait_for_function("() => window.__observedSilentRead", timeout=3000)


def _arm_sender_stability_ledger(app: AppHarness) -> None:
    """Install an untrimmed transition ledger after sender settlement."""
    app.page.evaluate(
        """() => {
          const route = micSenderRoute;
          const track = micTrack;
          // A capture ledger records hands-free speech itself: its sender stays trackless.
          const expectedSenderTrack = captureGraph?.ledger ? null : track;
          if (
            !route
            || track === null
            || track.kind !== "audio"
            || track.readyState !== "live"
            || track.enabled !== true
            || route.sender.track !== expectedSenderTrack
            || route.desiredTrack !== expectedSenderTrack
            || route.appliedRevision !== route.revision
          ) {
            throw new Error("hands-free sender was not strictly settled");
          }

          const sender = route.sender;
          const hadOwnReplaceTrack = Object.hasOwn(sender, "replaceTrack");
          const ownReplaceTrackDescriptor = Object.getOwnPropertyDescriptor(
            sender,
            "replaceTrack",
          );
          const prototype = RTCRtpSender.prototype;
          const prototypeReplaceTrackDescriptor = Object.getOwnPropertyDescriptor(
            prototype,
            "replaceTrack",
          );
          if (typeof prototypeReplaceTrackDescriptor?.value !== "function") {
            throw new Error("RTCRtpSender.prototype.replaceTrack is not callable");
          }
          const originalReplaceTrack = sender.replaceTrack;
          const originalPrototypeReplaceTrack =
            prototypeReplaceTrackDescriptor.value;
          const hadOwnRouteTransitions = Object.hasOwn(
            window,
            "__micSenderRouteTransitions",
          );
          const previousRouteTransitions = window.__micSenderRouteTransitions;
          const originalQueueMicSenderTrack = queueMicSenderTrack;
          const originalBeginPreRoll = beginPreRoll;
          const originalStopHandsFreePreRoll = stopHandsFreePreRoll;
          const originalStartAudioTurnCapture = startAudioTurnCapture;
          const originalFinishAudioTurnCapture = finishAudioTurnCapture;
          const originalArmAudioTurnPreRoll = armAudioTurnPreRoll;
          const originalReleasePushCaptureOwnershipIfIdle =
            releasePushCaptureOwnershipIfIdle;
          const originalHandleCaptureMessage = handleCaptureMessage;
          const originalCompanionOnMicMode = window.Companion?.onMicMode;
          const capturePort = captureNode?.port ?? null;
          const hadOwnPortPostMessage = capturePort
            ? Object.hasOwn(capturePort, "postMessage")
            : false;
          const portPostMessageDescriptor = capturePort
            ? Object.getOwnPropertyDescriptor(capturePort, "postMessage")
            : undefined;
          const originalPortPostMessage = capturePort?.postMessage;
          const originalPortOnMessage = capturePort?.onmessage ?? null;
          // The track-processor producer has no port: its commands go through `post`.
          const captureProducer = capturePort ? null : (captureGraph ?? null);
          const originalProducerPost = captureProducer?.post;
          const routeTrace = [];
          const ledger = {
            expectedTrack: track,
            expectedSenderIsNull: expectedSenderTrack === null,
            expectedRoute: route,
            expectedSender: sender,
            startedAt: performance.now(),
            startRevision: route.revision,
            samples: [],
            replacements: [],
            routeTrace,
            vadTurns: [],
          };
          const trackLabel = (candidate) => {
            if (candidate === null) return null;
            if (candidate === track) return "expectedTrack";
            return candidate?.kind ?? "other";
          };
          const routeState = (candidate = micSenderRoute) => candidate ? ({
            same: candidate === route,
            revision: candidate.revision,
            appliedRevision: candidate.appliedRevision,
            pending: candidate.appliedRevision !== candidate.revision,
            desiredTrack: trackLabel(candidate.desiredTrack),
            senderTrack: trackLabel(candidate.sender.track),
          }) : null;
          const recordTransition = (event, detail = {}) => {
            routeTrace.push({
              at: performance.now(),
              event,
              pushToTalk,
              captureStreamMode,
              captureActive,
              captureArmRequested,
              pushCaptureOwned,
              bufferedTurnMode,
              route: routeState(),
              ...detail,
            });
          };
          const recordOwnershipChange = (source, before) => {
            if (before === pushCaptureOwned) return;
            recordTransition(
              pushCaptureOwned
                ? "push-ownership-acquired"
                : "push-ownership-released",
              { source },
            );
          };
          let observedRoute = route;
          let observedPushCaptureOwned = pushCaptureOwned;
          let observedPushToTalk = pushToTalk;
          const observeStateChanges = (source) => {
            if (micSenderRoute !== observedRoute) {
              recordTransition("sender-route-created", {
                source,
                previousRouteSame: observedRoute === route,
              });
              observedRoute = micSenderRoute;
            }
            if (pushCaptureOwned !== observedPushCaptureOwned) {
              recordTransition(
                pushCaptureOwned
                  ? "push-ownership-acquired"
                  : "push-ownership-released",
                { source },
              );
              observedPushCaptureOwned = pushCaptureOwned;
            }
            if (pushToTalk !== observedPushToTalk) {
              recordTransition("mic-mode-changed", {
                source,
                mode: pushToTalk ? "push" : "hands-free",
              });
              observedPushToTalk = pushToTalk;
            }
          };
          const observeVoiceBoundary = (event) => {
            observeStateChanges(event.type);
          };
          const snapshot = (event) => ({
            at: performance.now(),
            event,
            micTrackPresent: micTrack !== null,
            micTrackSame: micTrack === track,
            micTrackKind: micTrack?.kind ?? null,
            micTrackReadyState: micTrack?.readyState ?? null,
            micTrackEnabled: micTrack?.enabled ?? null,
            routeSame: micSenderRoute === route,
            senderSame: micSenderRoute?.sender === sender,
            senderTrackSame: sender.track === expectedSenderTrack,
            desiredTrackSame: route.desiredTrack === expectedSenderTrack,
            revisionUnchanged: route.revision === ledger.startRevision,
            pending: route.appliedRevision !== route.revision,
            captureStreamMode: captureGraph?.ledger
              ? (!pushToTalk && captureSource && !nativeGesture ? 'pre-roll' : 'non-idle')
              : captureStreamMode,
            captureActive: captureGraph?.ledger ? Boolean(nativeGesture) : captureActive,
            bufferedTurnMode: captureGraph?.ledger ? (nativeRows.get(nativeGesture)?.mode ?? null) : bufferedTurnMode,
            pushCaptureOwned,
          });
          let recordingReplacement = false;
          const invokeReplaceTrack = (path, implementation, receiver, nextTrack) => {
            if (receiver !== sender || recordingReplacement) {
              return implementation.call(receiver, nextTrack);
            }
            const record = {
              invocationPath: path,
              requestedAt: performance.now(),
              requestedTrackIsNull: nextTrack === null,
              requestedExpectedTrack: nextTrack === track,
              completed: false,
              appliedTrackIsNull: null,
              appliedExpectedTrack: null,
            };
            ledger.replacements.push(record);
            recordingReplacement = true;
            let replacement;
            try {
              replacement = implementation.call(receiver, nextTrack);
            } finally {
              recordingReplacement = false;
            }
            return Promise.resolve(replacement).then(
              (result) => {
                record.completed = true;
                record.appliedTrackIsNull = sender.track === null;
                record.appliedExpectedTrack = sender.track === track;
                ledger.samples.push(snapshot("replacement-resolved"));
                return result;
              },
              (error) => {
                record.completed = true;
                ledger.samples.push(snapshot("replacement-rejected"));
                throw error;
              },
            );
          };
          const ownReplaceTrack = function (nextTrack) {
            return invokeReplaceTrack(
              "sender",
              originalReplaceTrack,
              this,
              nextTrack,
            );
          };
          const prototypeReplaceTrack = function (nextTrack) {
            return invokeReplaceTrack(
              "prototype",
              originalPrototypeReplaceTrack,
              this,
              nextTrack,
            );
          };
          sender.replaceTrack = ownReplaceTrack;
          Object.defineProperty(prototype, "replaceTrack", {
            ...prototypeReplaceTrackDescriptor,
            value: prototypeReplaceTrack,
          });
          queueMicSenderTrack = function (...args) {
            const queuedRoute = args[0];
            const requestedTrack = args[1];
            const previousTail = queuedRoute.tail;
            const senderTrackBefore = queuedRoute.sender.track;
            const replacement = originalQueueMicSenderTrack.apply(this, args);
            const revision = queuedRoute.revision;
            recordTransition("queueMicSenderTrack", {
              outcome: "queued",
              revision,
              requestedTrack: trackLabel(requestedTrack),
              requestedTrackIsNull: requestedTrack === null,
              requestedExpectedTrack: requestedTrack === track,
              queuedRoute: routeState(queuedRoute),
            });
            void Promise.resolve(previousTail).catch(() => {}).then(() => {
              recordTransition("sender-route-running", {
                revision,
                requestedTrack: trackLabel(requestedTrack),
                queuedRoute: routeState(queuedRoute),
              });
            });
            void Promise.resolve(replacement).then(
              () => {
                let outcome = "sender-route-applied";
                if (micSenderRoute !== queuedRoute) {
                  outcome = "sender-route-superseded";
                } else if (
                  revision !== queuedRoute.revision
                  || queuedRoute.desiredTrack !== requestedTrack
                ) {
                  outcome = "sender-route-obsolete";
                } else if (requestedTrack && liveInputSuppressed()) {
                  outcome = "sender-route-attach-deferred";
                } else if (senderTrackBefore === requestedTrack) {
                  outcome = "sender-route-already-applied";
                }
                recordTransition(outcome, {
                  revision,
                  requestedTrack: trackLabel(requestedTrack),
                  queuedRoute: routeState(queuedRoute),
                });
              },
              (error) => {
                recordTransition("sender-route-failed", {
                  revision,
                  error: `${error?.name || "Error"}: ${error?.message || error}`,
                  queuedRoute: routeState(queuedRoute),
                });
              },
            );
            return replacement;
          };
          beginPreRoll = function (...args) {
            const beforeMode = captureStreamMode;
            const beforeArmRequested = captureArmRequested;
            const result = originalBeginPreRoll.apply(this, args);
            if (
              captureStreamMode !== beforeMode
              || captureArmRequested !== beforeArmRequested
            ) {
              recordTransition("capture-start-requested", { source: "pre-roll" });
            }
            return result;
          };
          stopHandsFreePreRoll = function (...args) {
            const beforeMode = captureStreamMode;
            const result = originalStopHandsFreePreRoll.apply(this, args);
            if (beforeMode === "pre-roll") {
              recordTransition("capture-stop-requested", { stoppedMode: "pre-roll" });
            }
            return result;
          };
          startAudioTurnCapture = function (...args) {
            recordTransition("capture-start-requested", {
              source: "turn",
              requestedMode: args[0] ?? null,
            });
            return originalStartAudioTurnCapture.apply(this, args);
          };
          finishAudioTurnCapture = function (...args) {
            const wasActive = captureActive;
            const result = originalFinishAudioTurnCapture.apply(this, args);
            if (wasActive) {
              recordTransition("capture-stop-requested", { stoppedMode: "turn" });
            }
            return result;
          };
          armAudioTurnPreRoll = function (...args) {
            const before = pushCaptureOwned;
            const result = originalArmAudioTurnPreRoll.apply(this, args);
            recordOwnershipChange("arm", before);
            return result;
          };
          releasePushCaptureOwnershipIfIdle = function (...args) {
            const before = pushCaptureOwned;
            const result = originalReleasePushCaptureOwnershipIfIdle.apply(
              this,
              args,
            );
            recordOwnershipChange("capture-idle", before);
            return result;
          };
          const observedHandleCaptureMessage = function (event) {
            const done = event?.data?.done === true;
            const stoppedMode = captureStreamMode;
            if (done) {
              recordTransition("worklet-done", { stoppedMode });
              if (
                stoppedMode === "turn-stopping"
                || stoppedMode === "pre-roll-stopping"
              ) {
                recordTransition("capture-idle", {
                  stoppedMode,
                  nextMode: "idle",
                });
              }
            }
            return originalHandleCaptureMessage.call(this, event);
          };
          handleCaptureMessage = observedHandleCaptureMessage;
          if (capturePort && typeof originalPortPostMessage === "function") {
            capturePort.postMessage = function (command, ...args) {
              recordTransition("worklet-command", { command });
              return Reflect.apply(originalPortPostMessage, this, [command, ...args]);
            };
            capturePort.onmessage = observedHandleCaptureMessage;
          }
          if (captureProducer && typeof originalProducerPost === "function") {
            captureProducer.post = function (command, ...args) {
              recordTransition("worklet-command", { command: command?.cmd ?? null });
              return Reflect.apply(originalProducerPost, this, [command, ...args]);
            };
          }
          if (window.Companion && typeof originalCompanionOnMicMode === "function") {
            window.Companion.onMicMode = function (mode, ...args) {
              const before = pushToTalk;
              const result = originalCompanionOnMicMode.call(this, mode, ...args);
              if (before !== pushToTalk) {
                recordTransition("mic-mode-changed", { mode });
              }
              return result;
            };
          }
          // A ledger graph listens without pre-roll: its listening restarts only through its source.
          const ledgerGraph = captureGraph?.ledger ? captureGraph : null;
          const ledgerGraphMethods = ledgerGraph
            ? { attach: ledgerGraph.attach, detach: ledgerGraph.detach, park: ledgerGraph.park }
            : null;
          for (const [name, method] of Object.entries(ledgerGraphMethods ?? {})) {
            ledgerGraph[name] = function (...args) {
              recordTransition(`capture-source-${name}`);
              return method.apply(this, args);
            };
          }
          document.addEventListener("therapy:voice-start", observeVoiceBoundary);
          document.addEventListener("therapy:voice-end", observeVoiceBoundary);
          window.__micSenderRouteTransitions = routeTrace;
          window.__handsFreeSenderStability = ledger;
          window.__recordHandsFreeSenderStabilitySample = () => {
            observeStateChanges("analyser-sample");
            ledger.samples.push(snapshot("analyser-sample"));
          };
          window.__restoreHandsFreeSenderStability = () => {
            if (hadOwnReplaceTrack) {
              Object.defineProperty(sender, "replaceTrack", ownReplaceTrackDescriptor);
            } else {
              delete sender.replaceTrack;
            }
            Object.defineProperty(
              prototype,
              "replaceTrack",
              prototypeReplaceTrackDescriptor,
            );
            queueMicSenderTrack = originalQueueMicSenderTrack;
            beginPreRoll = originalBeginPreRoll;
            stopHandsFreePreRoll = originalStopHandsFreePreRoll;
            startAudioTurnCapture = originalStartAudioTurnCapture;
            finishAudioTurnCapture = originalFinishAudioTurnCapture;
            armAudioTurnPreRoll = originalArmAudioTurnPreRoll;
            releasePushCaptureOwnershipIfIdle =
              originalReleasePushCaptureOwnershipIfIdle;
            handleCaptureMessage = originalHandleCaptureMessage;
            if (capturePort && typeof originalPortPostMessage === "function") {
              if (hadOwnPortPostMessage) {
                Object.defineProperty(
                  capturePort,
                  "postMessage",
                  portPostMessageDescriptor,
                );
              } else {
                delete capturePort.postMessage;
              }
              capturePort.onmessage = originalPortOnMessage;
            }
            if (captureProducer && typeof originalProducerPost === "function") {
              captureProducer.post = originalProducerPost;
            }
            if (window.Companion && typeof originalCompanionOnMicMode === "function") {
              window.Companion.onMicMode = originalCompanionOnMicMode;
            }
            if (ledgerGraph) Object.assign(ledgerGraph, ledgerGraphMethods);
            document.removeEventListener("therapy:voice-start", observeVoiceBoundary);
            document.removeEventListener("therapy:voice-end", observeVoiceBoundary);
            if (hadOwnRouteTransitions) {
              window.__micSenderRouteTransitions = previousRouteTransitions;
            } else {
              delete window.__micSenderRouteTransitions;
            }
            window.__recordHandsFreeSenderStabilitySample = null;
            window.__restoreHandsFreeSenderStability = null;
          };
          ledger.samples.push(snapshot("armed"));
        }"""
    )


def _sender_stability_report(app: AppHarness) -> dict[str, Any]:
    raw = app.page.evaluate(
        """() => {
          const ledger = window.__handsFreeSenderStability;
          window.__recordHandsFreeSenderStabilitySample?.();
          return {
            startedAt: ledger.startedAt,
            expectedSenderIsNull: ledger.expectedSenderIsNull,
            samples: ledger.samples,
            replacements: ledger.replacements,
            routeTrace: ledger.routeTrace,
            vadTurns: ledger.vadTurns,
          };
        }"""
    )
    assert isinstance(raw, dict)
    mapping = cast("dict[object, object]", raw)
    assert all(isinstance(key, str) for key in mapping)
    return cast("dict[str, Any]", mapping)


def assert_silent_hands_free_sender_is_stable(
    app: AppHarness,
    *,
    failure: str,
    controlled_stimulus: str | None = None,
) -> None:
    """Assert every transition for at least 250 ms of analyser progress."""
    _arm_sender_stability_ledger(app)
    try:
        if controlled_stimulus is not None:
            app.page.evaluate(controlled_stimulus)
        app.page.wait_for_function(
            """() => {
              const ledger = window.__handsFreeSenderStability;
              const samples = ledger.samples.filter(
                (entry) => entry.event === "analyser-sample",
              );
              return samples.length >= 3
                && samples.at(-1).at - ledger.startedAt >= 250;
            }""",
            timeout=3_000,
        )
        report = _sender_stability_report(app)
    except PlaywrightTimeoutError:
        report = _sender_stability_report(app)
        raise AssertionError(
            f"{failure}: analyser observation did not advance: "
            f"{json.dumps(report, sort_keys=True)}"
        ) from None
    finally:
        app.page.evaluate("() => window.__restoreHandsFreeSenderStability?.()")

    samples = cast("list[dict[str, Any]]", report["samples"])
    analyser_samples = [
        sample for sample in samples if sample["event"] == "analyser-sample"
    ]
    started_at = report["startedAt"]
    assert isinstance(started_at, int | float)
    assert len(analyser_samples) >= 3
    assert analyser_samples[-1]["at"] - started_at >= 250
    invalid_samples = [
        sample
        for sample in samples
        if not (
            sample["micTrackPresent"] is True
            and sample["micTrackSame"] is True
            and sample["micTrackKind"] == "audio"
            and sample["micTrackReadyState"] == "live"
            and sample["micTrackEnabled"] is True
            and sample["routeSame"] is True
            and sample["senderSame"] is True
            and sample["senderTrackSame"] is True
            and sample["desiredTrackSame"] is True
            and sample["revisionUnchanged"] is True
            and sample["pending"] is False
            and sample["captureStreamMode"] == "pre-roll"
            and sample["captureActive"] is False
            and sample["bufferedTurnMode"] is None
            and sample["pushCaptureOwned"] is False
        )
    ]
    replacements = cast("list[dict[str, Any]]", report["replacements"])
    expected_null = report["expectedSenderIsNull"] is True
    unexpected_replacements = [
        replacement
        for replacement in replacements
        if replacement["requestedTrackIsNull"] is not expected_null
        or replacement["appliedTrackIsNull"] is not expected_null
    ]
    violations = {
        "invalidSamples": invalid_samples,
        "unexpectedReplacements": unexpected_replacements,
        "replacements": replacements,
        "routeTrace": report["routeTrace"],
        "vadTurns": report["vadTurns"],
    }
    assert not invalid_samples, f"{failure}: {json.dumps(violations, sort_keys=True)}"
    assert not unexpected_replacements, (
        f"{failure}: {json.dumps(violations, sort_keys=True)}"
    )
    assert not replacements, f"{failure}: {json.dumps(violations, sort_keys=True)}"
    assert not report["routeTrace"], (
        f"{failure}: {json.dumps(violations, sort_keys=True)}"
    )
    assert not report["vadTurns"], (
        f"{failure}: {json.dumps(violations, sort_keys=True)}"
    )
