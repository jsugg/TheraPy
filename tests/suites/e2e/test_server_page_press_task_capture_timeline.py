"""AC-1 carrier: the press-task capture timeline on the real page.

The binding carrier's fixtures lead with 8,000 zeros, which hides any prefix the
app loses between the press task and its capture sink's first pull. This runs the
carrier's exact page sequence (shipped conversation-new click, press and source
start in one task, offer held) against the real server with never-zero ramp clips
and retains the capture-boundary timestamps. Binding: capture is judged from
the first delivered sample (`startup_oracle`, spec Decisions 2026-10-09 and
2026-11-02) and the producer must be exact.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Final, cast
from uuid import uuid4

import pytest
from playwright.sync_api import Page, Route

from tests.suites.e2e.test_press_at_t0_delivers_exact_audio import (
    AC1_PROBE,
    report_source_delivery,
)
from tests.utils.ac1_release import (
    MONITOR_UNMATCHED,
    print_release_witness,
    release_witness,
)
from tests.utils.capture_attribution import attribute_capture_loss
from tests.utils.capture_boundary_ledger import LEDGER_CAPTURE_BOUNDARY_PROBE
from tests.utils.gate_marker import GateMarker
from tests.utils.ramp_clips import (
    MstpStartupExtension,
    decode_pcm,
    mstp_startup_extension,
    producer_exactness,
    ramp_wav,
    read_ramp,
    startup_oracle,
)
from tests.utils.source_delivery_witness import (
    SourceDeliveryVerdict,
    declare_void_stimulus,
)

pytestmark = pytest.mark.e2e

_ARTIFACT_ROOT: Final = Path(__file__).parents[3] / ".e2e-tmp"
_CEILING_MS: Final = 120_000
_A_SAMPLES: Final = 16_000
_B_OFFSET: Final = 20_000
_B_SAMPLES: Final = 8_064
_VOID_STIMULUS_DIR = _ARTIFACT_ROOT / "void-stimulus"
# An upstream loss explains the oracle failing (spec ruling 2026-11-08 (1)), and
# nothing else the carrier gates.
_UPSTREAM_LOSS_EXPLAINS: Final = {
    "startup_oracle_passed": (
        "upstream_loss: the app and the independent monitor broke and resumed "
        "together, so the ramp the oracle judges was never delivered whole"
    ),
}

# Composes after the existing probes, before app scripts; never logs SDP or PCM.
_RTC_CALL_LEDGER: Final = r"""
(() => {
  const events = [];
  const sourceTiming = {};
  const peerIds = new WeakMap();
  const senderPeers = new WeakMap();
  const remoteTracks = new WeakMap();
  const captureTracks = new WeakSet();
  const remoteNodes = new WeakMap();
  const connections = new WeakMap();
  const remoteContexts = new WeakMap();
  const playbackObserved = new WeakSet();
  let peerSequence = 0;
  let dropped = 0;
  let firstRemotePlayback = null;
  const record = (operation, details = {}) => {
    const entry = { t: performance.now(), operation, ...details };
    if (events.length < 4096) events.push(entry);
    else dropped += 1;
    return entry;
  };
  const trackInfo = (track) => track ? {
    kind: track.kind, id: track.id, readyState: track.readyState,
    enabled: track.enabled,
  } : null;
  const remoteInfo = (stream) => stream instanceof MediaStream
    ? stream.getAudioTracks().filter((track) => remoteTracks.has(track))
      .map((track) => ({ peer: remoteTracks.get(track), track: trackInfo(track) }))
    : [];
  const observePlayback = (owner, via, tracks) => {
    if (!tracks.length || playbackObserved.has(owner)) return;
    playbackObserved.add(owner);
    const entry = record("remote-audio-playing", { via, tracks });
    firstRemotePlayback ??= entry;
  };
  const observeResult = (result, operation, details) => {
    if (result && typeof result.then === "function") {
      result.then(
        () => record(operation, { ...details, phase: "resolved" }),
        (error) => record(operation, {
          ...details, phase: "rejected", error: error?.name ?? "Error",
        }),
      );
    }
    return result;
  };
  const NativePeerConnection = window.RTCPeerConnection;
  window.RTCPeerConnection = new Proxy(NativePeerConnection, {
    construct(target, args) {
      const t = performance.now();
      const peer = Reflect.construct(target, args, target);
      const id = ++peerSequence;
      peerIds.set(peer, id);
      record("RTCPeerConnection", { t, peer: id });
      const states = () => ({
        connectionState: peer.connectionState,
        iceConnectionState: peer.iceConnectionState,
        iceGatheringState: peer.iceGatheringState,
      });
      record("peer-state", { peer: id, ...states() });
      for (const name of [
        "connectionstatechange", "iceconnectionstatechange", "icegatheringstatechange",
      ]) {
        peer.addEventListener(name, () => record(name, { peer: id, ...states() }));
      }
      peer.addEventListener("track", (event) => {
        remoteTracks.set(event.track, id);
        record("track", { peer: id, track: trackInfo(event.track) });
      });
      return peer;
    },
  });
  for (const [name, describe] of [
    ["createDataChannel", (args) => ({ label: args[0] })],
    ["addTransceiver", (args) => ({
      kind: typeof args[0] === "string" ? args[0] : args[0]?.kind,
      direction: args[1]?.direction ?? "sendrecv",
      track: typeof args[0] === "string" ? null : trackInfo(args[0]),
    })],
    ["addTrack", (args) => ({ track: trackInfo(args[0]) })],
    ["setLocalDescription", (args) => ({ type: args[0]?.type ?? null })],
    ["setRemoteDescription", (args) => ({ type: args[0]?.type ?? null })],
  ]) {
    const original = NativePeerConnection.prototype[name];
    NativePeerConnection.prototype[name] = function (...args) {
      const details = { peer: peerIds.get(this) ?? null, ...describe(args) };
      record(name, { ...details, phase: "call" });
      const result = Reflect.apply(original, this, args);
      if (name === "addTransceiver") senderPeers.set(result.sender, details.peer);
      if (name === "addTrack") senderPeers.set(result, details.peer);
      return observeResult(result, name, details);
    };
  }
  const replaceTrack = RTCRtpSender.prototype.replaceTrack;
  RTCRtpSender.prototype.replaceTrack = function (track) {
    const details = {
      peer: senderPeers.get(this) ?? null,
      attachment: track == null ? "null" : "non-null",
      track: trackInfo(track), previousTrack: trackInfo(this.track),
    };
    record("replaceTrack", { ...details, phase: "call" });
    return observeResult(Reflect.apply(replaceTrack, this, [track]), "replaceTrack", details);
  };
  const enabled = Object.getOwnPropertyDescriptor(MediaStreamTrack.prototype, "enabled");
  if (enabled?.get && enabled?.set) {
    Object.defineProperty(MediaStreamTrack.prototype, "enabled", {
      ...enabled,
      set(value) {
        const t = performance.now();
        const before = enabled.get.call(this);
        enabled.set.call(this, value);
        const after = enabled.get.call(this);
        if (before !== after && captureTracks.has(this)) {
          record("capture-track-enabled", { t, before, after, track: trackInfo(this) });
        }
      },
    });
  } else record("instrumentation-missing", { api: "MediaStreamTrack.enabled" });

  const mediaDetails = (element) => ({
    element: element.tagName, id: element.id, remoteTracks: remoteInfo(element.srcObject),
  });
  const watchedMedia = new WeakSet();
  const watchMedia = (element) => {
    if (watchedMedia.has(element)) return;
    watchedMedia.add(element);
    element.addEventListener("playing", () => {
      const details = mediaDetails(element);
      if (element.tagName === "AUDIO" || details.remoteTracks.length) {
        record("playing", details);
        observePlayback(element, "HTMLMediaElement.playing", details.remoteTracks);
      }
    });
  };
  const srcObject = Object.getOwnPropertyDescriptor(HTMLMediaElement.prototype, "srcObject");
  if (srcObject?.set) {
    Object.defineProperty(HTMLMediaElement.prototype, "srcObject", {
      ...srcObject,
      set(stream) {
        const t = performance.now();
        watchMedia(this);
        srcObject.set.call(this, stream);
        if (this.tagName === "AUDIO" || remoteInfo(stream).length) {
          record("srcObject", { t, ...mediaDetails(this), assignedNull: stream == null });
        }
      },
    });
  } else record("instrumentation-missing", { api: "HTMLMediaElement.srcObject" });
  const play = HTMLMediaElement.prototype.play;
  HTMLMediaElement.prototype.play = function (...args) {
    watchMedia(this);
    const details = mediaDetails(this);
    const observed = this.tagName === "AUDIO" || details.remoteTracks.length;
    if (observed) record("play", { ...details, phase: "call" });
    const result = Reflect.apply(play, this, args);
    return observed ? observeResult(result, "play", details) : result;
  };
  const AudioContextClass = window.AudioContext || window.webkitAudioContext;
  const propagateRemote = (node, tracks, seen = new Set()) => {
    if (seen.has(node)) return;
    seen.add(node);
    remoteNodes.set(node, tracks);
    const context = node.context;
    if (node === context.destination) {
      remoteContexts.set(context, tracks);
      if (context.state === "running") observePlayback(context, "AudioContext.destination", tracks);
    }
    for (const target of connections.get(node) || []) propagateRemote(target, tracks, seen);
  };
  const connect = AudioNode.prototype.connect;
  AudioNode.prototype.connect = function (target, ...args) {
    const result = Reflect.apply(connect, this, [target, ...args]);
    if (target instanceof AudioNode) {
      const targets = connections.get(this) || new Set();
      targets.add(target);
      connections.set(this, targets);
      const tracks = remoteNodes.get(this);
      if (tracks) propagateRemote(target, tracks);
    }
    return result;
  };
  for (const name of ["createMediaStreamSource", "createMediaStreamTrackSource"]) {
    const original = AudioContextClass.prototype[name];
    if (typeof original !== "function") continue;
    AudioContextClass.prototype[name] = function (input) {
      const source = Reflect.apply(original, this, [input]);
      const tracks = input instanceof MediaStream ? input.getAudioTracks() : [input];
      for (const track of tracks) {
        if (!remoteTracks.has(track)) captureTracks.add(track);
      }
      const remote = tracks.filter((track) => remoteTracks.has(track))
        .map((track) => ({ peer: remoteTracks.get(track), track: trackInfo(track) }));
      if (remote.length) {
        remoteNodes.set(source, remote);
        record(name, { remoteTracks: remote, contextState: this.state });
        this.addEventListener("statechange", () => {
          record("remote-audio-context-state", { state: this.state, remoteTracks: remote });
          if (this.state === "running") {
            observePlayback(this, "AudioContext.statechange", remoteContexts.get(this) || []);
          }
        });
      }
      return source;
    };
  }
  const resume = AudioContextClass.prototype.resume;
  AudioContextClass.prototype.resume = function (...args) {
    const remote = remoteContexts.get(this) || [];
    if (remote.length) record("remote-audio-context-resume", { remoteTracks: remote });
    const result = Reflect.apply(resume, this, args);
    if (remote.length) result.then(
      () => {
        if (this.state === "running") {
          observePlayback(this, "AudioContext.resume", remoteContexts.get(this) || []);
        }
      },
      (error) => record("remote-audio-context-resume-rejected", { error: error?.name }),
    );
    return result;
  };
  const sourceStart = AudioBufferSourceNode.prototype.start;
  AudioBufferSourceNode.prototype.start = function (when = 0, ...args) {
    const t = performance.now();
    const contextTime = this.context.currentTime;
    const result = Reflect.apply(sourceStart, this, [when, ...args]);
    // The probe starts A then B synchronously; sourceAAt/sourceBAt are ordinals.
    if (window.__ac1Probe?.scenario.started && Object.keys(sourceTiming).length < 2) {
      const label = Object.keys(sourceTiming).length === 0 ? "a" : "b";
      const timing = {
        call_ms: t, start_ms: t + Math.max(0, when - contextTime) * 1000,
        scheduled_context_time: when, context_time: contextTime,
        samples: this.buffer?.length ?? null, rate: this.buffer?.sampleRate ?? null,
        ended_ms: null,
      };
      sourceTiming[label] = timing;
      this.addEventListener("ended", () => { timing.ended_ms = performance.now(); }, { once: true });
    }
    return result;
  };
  window.__ac1RtcLedgerSnapshot = () => ({
    events, source_timing: sourceTiming, dropped, first_remote_playback: firstRemotePlayback,
  });
})();
"""

# Reassigns the app's classic-script globals so bare internal calls hit the
# wrappers; records each call against the standby/active graph state it saw.
_CALL_LOG: Final = """() => {
  const names = [
    "prepareStandbyCaptureGraph", "createCaptureGraph",
    "activatePreparedCaptureGraph", "resumeAudioCaptureGraph", "beginPreRoll",
    "setupAudioCapture", "attachCaptureSource", "teardownAudioCapture",
    "releaseVoiceCaptureForEndedConversation", "startConversation",
    "switchConversation", "reconcileMicInputPolicy",
  ];
  const state = () => ({
    standby: captureStandbyGraph !== null,
    standbyKind: captureStandbyGraph?.kind ?? null,
    standbyContext: captureStandbyGraph?.context?.state ?? null,
    graphPromise: captureGraphPromise !== null,
    kind: captureGraph?.kind ?? null,
    context: captureContext?.state ?? null,
    node: captureNode !== null,
    source: captureSource !== null,
    armRequested: captureArmRequested,
    streamMode: captureStreamMode,
    micTrack: micTrack?.readyState ?? null,
    attempt: connectionAttempt?.target ?? null,
    generation: captureGraphGeneration,
  });
  const log = [];
  window.__ac1CallLog = log;
  window.__ac1CallState = state;
  let sequence = 0;
  for (const name of names) {
    const original = window[name];
    if (typeof original !== "function") {
      log.push({ fn: name, phase: "missing", t: performance.now() });
      continue;
    }
    window[name] = function (...args) {
      const call = ++sequence;
      log.push({ fn: name, call, phase: "enter", t: performance.now(), state: state() });
      let result;
      try {
        result = original.apply(this, args);
      } catch (error) {
        log.push({ fn: name, call, phase: "throw", t: performance.now(), error: String(error) });
        throw error;
      }
      log.push({ fn: name, call, phase: "exit", t: performance.now(), state: state() });
      if (result && typeof result.then === "function") {
        result.then(
          (value) => log.push({
            fn: name, call, phase: "settle", t: performance.now(),
            value: value === undefined || value === null || typeof value === "string"
              ? (value ?? null) : typeof value,
            state: state(),
          }),
          (error) => log.push({
            fn: name, call, phase: "reject", t: performance.now(),
            error: String(error), state: state(),
          }),
        );
      }
      return result;
    };
  }
  return state();
}"""


def _dict(value: object, label: str) -> dict[str, object]:
    assert isinstance(value, dict), f"{label} is not an object"
    return cast("dict[str, object]", value)


def _wait(page: Page, predicate: str, failure: str) -> None:
    page.wait_for_function(predicate, timeout=_CEILING_MS)
    del failure


def _event_time(
    events: list[dict[str, object]], kind: str, **match: object
) -> float | None:
    for event in events:
        if event.get("kind") != kind:
            continue
        if all(event.get(key) == value for key, value in match.items()):
            now = event.get("performanceNow")
            return float(now) if isinstance(now, (int, float)) else None
    return None


def _selected_run(boundary: dict[str, object]) -> dict[str, object] | None:
    release = boundary.get("pointerReleaseOrdinal")
    runs = [
        _dict(run, "run") for run in cast("list[object]", boundary.get("runs") or [])
    ]
    if isinstance(release, int):
        spanning = [
            run
            for run in runs
            if run.get("done") is True
            and isinstance(run.get("stopOrdinal"), int)
            and cast("int", run["startOrdinal"])
            <= release
            <= cast("int", run["stopOrdinal"])
        ]
        if len(spanning) == 1:
            return spanning[0]
    return None


def _insert_rtc_context(
    oracle: dict[str, object], rtc_ledger: dict[str, object]
) -> list[dict[str, object]]:
    """Estimate each bad insert's page time and report RTC events within 100 ms."""
    timing = _dict(rtc_ledger["source_timing"], "source timing")
    a_start = _dict(timing.get("a", {}), "A timing").get("start_ms")
    raw_events = rtc_ledger["events"]
    if not isinstance(raw_events, list):
        raise TypeError("RTC events are not a list")
    events = [_dict(event, "RTC event") for event in cast("list[object]", raw_events)]
    raw_inserts = oracle["bad_inserts"]
    if not isinstance(raw_inserts, list):
        raise TypeError("bad inserts are not a list")
    contexts: list[dict[str, object]] = []
    for insert in cast("list[object]", raw_inserts):
        if not isinstance(insert, str):
            raise TypeError("bad insert is not a string")
        length, index = (int(value) for value in insert.split("@"))
        page_ms = (
            float(a_start) + index / 16_000 * 1000
            if isinstance(a_start, (int, float))
            else None
        )
        nearby: list[dict[str, object]] = []
        if page_ms is not None:
            for event in events:
                moment = event.get("t")
                if isinstance(moment, (int, float)) and abs(moment - page_ms) <= 100:
                    nearby.append({**event, "delta_ms": moment - page_ms})
        contexts.append(
            {
                "insert": insert,
                "length_samples": length,
                "source_index": index,
                "estimated_page_ms": page_ms,
                "timing_basis": "A scheduled start + source index / 16000",
                "rtc_events_within_100_ms": nearby,
                "timing_error": "A start unavailable" if page_ms is None else None,
            }
        )
    return contexts


_HOLE_SNAPSHOTS: Final = {
    "boundary": "() => window.__ac1CaptureBoundarySnapshot()",
    "source": "() => window.__ac1CaptureBoundarySourceSnapshot()",
    "probe": "() => window.__ac1Snapshot()",
    "call_log": "() => window.__ac1CallLog",
    "rtc_ledger": "() => window.__ac1RtcLedgerSnapshot()",
    "final_state": "() => window.__ac1CallState()",
}


def _node_id() -> str:
    return os.environ.get("PYTEST_CURRENT_TEST", "unknown-e2e-node").rsplit(" (", 1)[0]


def _released_witness(page: Page) -> dict[str, object]:
    """Print and return this run's release path, margin and monitor positions."""
    probe = _dict(
        page.evaluate(
            "() => ({ scenario: window.__ac1Probe.scenario,"
            " monitor: window.__ac1Probe.monitor })"
        ),
        "probe release state",
    )
    monitor = _dict(probe["monitor"], "monitor")
    expected_samples = monitor["expectedSamples"]
    assert isinstance(expected_samples, int), monitor
    witness = release_witness(
        _dict(probe["scenario"], "scenario"), monitor, expected_samples
    )
    print_release_witness(_node_id(), witness)
    return witness


def _persist_hole(page: Page, click_ms: object, installed_state: object) -> None:
    """Retain whatever the page still holds when a wait dies before the window closes."""
    captured: dict[str, object] = {
        "click": click_ms,
        "installed_state": installed_state,
    }
    for key, script in _HOLE_SNAPSHOTS.items():
        try:
            captured[key] = page.evaluate(script)
        except Exception as error:  # noqa: BLE001 - every snapshot is best-effort here
            captured[key] = {"snapshot_error": str(error)}
    _ARTIFACT_ROOT.mkdir(exist_ok=True)
    artifact = _ARTIFACT_ROOT / f"ac1-server-click-ramp-hole-{uuid4().hex}.json"
    artifact.write_text(json.dumps(captured, sort_keys=True), encoding="utf-8")
    print(f"AC1_SERVER_CLICK_RAMP_HOLE artifact={artifact}", flush=True)
    calls = captured.get("call_log")
    for entry in cast("list[object]", calls) if isinstance(calls, list) else []:
        print("AC1_CALL " + json.dumps(entry, sort_keys=True), flush=True)


@pytest.mark.parametrize("arm", ["unheld", "ice_held"])
def test_server_page_press_task_capture_timeline(
    webrtc_page: Page, exact_audio_server: str, arm: str
) -> None:
    """Measure what the shipped page loses between the press task and its sink."""
    page = webrtc_page
    page.add_init_script(
        AC1_PROBE + "\n" + LEDGER_CAPTURE_BOUNDARY_PROBE + "\n" + _RTC_CALL_LEDGER
    )
    held: list[Route] = []
    if arm == "ice_held":
        # Holds peer-connection construction (it waits on the ICE config) until
        # A has been captured: separates a capture glitch caused by bringing the
        # peer's audio machinery up from one caused by anything else. Installed
        # before load, because the page prefetches the config at boot.
        page.route("**/api/ice-config*", lambda route: held.append(route))
    page.goto(f"{exact_audio_server}/")
    installed_state = page.evaluate(_CALL_LOG)
    page.evaluate(
        "clips => window.__ac1BeginPrepare(clips)",
        [ramp_wav(_A_SAMPLES, 0), ramp_wav(_B_SAMPLES, _B_OFFSET)],
    )
    _wait(page, "() => window.__ac1Probe.preparation.done", "preparation")
    preparation = _dict(
        page.evaluate("() => window.__ac1Probe.preparation"), "preparation"
    )
    assert preparation.get("error") is None, preparation
    page.evaluate("() => window.__ac1BeginObserverCalibration()")
    _wait(page, "() => window.__ac1Probe.observerCalibration !== null", "calibration")

    # Window: opens here, in the same task as the shipped click, press and source
    # start; closes at the count-drain pointer release plus the spanning run's done.
    # The boundary probe binds its release ordinal to a hidden source-release
    # target and bridges that pointer-up to the mic, so the carrier's internal
    # mic-direct release cannot be used; the same three steps run in one task.
    click_ms = page.evaluate(
        """() => {
          window.__ac1CaptureBoundaryOpen("server_click_ramp");
          const control = document.getElementById("session-new");
          if (!control) throw new Error("the shipped conversation-new control is missing");
          const preClick = window.__ac1CallState();
          const before = performance.now();
          control.click();
          const after = performance.now();
          window.__ac1CaptureBoundaryPointerDown();
          const captureKindAtPress = window.__therapyCaptureKind ?? null;
          window.__ac1StartSourceReleaseContract();
          return {
            before, after, sourcesStarted: performance.now(), preClick, captureKindAtPress,
          };
        }"""
    )
    try:
        page.wait_for_function(
            "() => window.__ac1Probe.scenario.pointerReleased"
            " || window.__ac1Probe.scenario.error !== null"
            " || window.__ac1AnyOverflow()",
            timeout=_CEILING_MS,
        )
        release = _released_witness(page)
        if release["error"] == MONITOR_UNMATCHED:
            raise AssertionError(f"{MONITOR_UNMATCHED}: {release!r}")
        for route in held:
            route.continue_()
        if arm == "ice_held":
            assert held, "the ICE config was never requested, so nothing was held"
            page.unroute("**/api/ice-config*")
        page.wait_for_function(
            "() => window.__ac1CaptureBoundaryComplete() || window.__ac1AnyOverflow()",
            timeout=_CEILING_MS,
        )
    except Exception:
        _persist_hole(page, click_ms, installed_state)
        report_source_delivery(page)
        raise
    boundary = _dict(
        page.evaluate("() => window.__ac1CaptureBoundarySnapshot()"), "boundary"
    )
    exact = _dict(page.evaluate("() => window.__ac1ExactAudio()"), "exact audio")
    source = _dict(
        page.evaluate("() => window.__ac1CaptureBoundarySourceSnapshot()"), "source"
    )
    probe = _dict(page.evaluate("() => window.__ac1Snapshot()"), "probe")
    call_log = cast("list[object]", page.evaluate("() => window.__ac1CallLog"))
    rtc_ledger = _dict(
        page.evaluate("() => window.__ac1RtcLedgerSnapshot()"), "RTC ledger"
    )
    page.evaluate("() => window.__ac1ReleaseOffers()")

    _ARTIFACT_ROOT.mkdir(exist_ok=True)
    artifact = _ARTIFACT_ROOT / f"ac1-server-click-ramp-{uuid4().hex}.json"
    artifact_payload: dict[str, object] = {
        "boundary": boundary,
        "exact_audio": exact,
        "source": source,
        "probe": probe,
        "call_log": call_log,
        "rtc_ledger": rtc_ledger,
        "installed_state": installed_state,
    }
    artifact.write_text(
        json.dumps(artifact_payload, sort_keys=True),
        encoding="utf-8",
    )

    run = _selected_run(boundary)
    assert run is not None, boundary.get("runs")
    pcm = decode_pcm(cast("str", run["pcm"]))
    expected_pcm = decode_pcm(cast("str", exact["expected"]))
    raw_monitor_pcm = page.evaluate("() => window.__ac1MonitorPcm()")
    monitor_pcm = (
        decode_pcm(raw_monitor_pcm) if isinstance(raw_monitor_pcm, str) else None
    )
    reading = read_ramp(pcm, _A_SAMPLES, _B_OFFSET, _B_SAMPLES)
    events = [
        _dict(event, "event") for event in cast("list[object]", boundary["events"])
    ]
    press = _event_time(events, "mic-pointerdown-dispatched")
    start = _event_time(events, "worklet-command", ordinal=run["startOrdinal"])
    attach = next(
        (
            float(cast("float", event["performanceNow"]))
            for event in events
            if event.get("kind") == "node-connect" and event.get("targetNodeId")
        ),
        None,
    )
    first_pcm = _event_time(events, "worklet-pcm", runId=run["id"])
    capture_kind = _dict(click_ms, "click").get("captureKindAtPress")
    startup_extension: MstpStartupExtension
    if capture_kind == "mstp":
        startup_extension = mstp_startup_extension(events, run)
    else:
        startup_extension = {
            "samples": 0,
            "construction_ms": None,
            "source_id": None,
            "reason": "capture_kind_is_not_mstp",
        }
    print(
        "AC1_STARTUP_EXTENSION " + json.dumps(startup_extension, sort_keys=True),
        flush=True,
    )
    oracle = startup_oracle(
        pcm,
        _A_SAMPLES,
        _B_OFFSET,
        _B_SAMPLES,
        startup_extension_samples=startup_extension["samples"],
    )
    capture_attribution = None
    if oracle["passed"] is not True:
        attribution = attribute_capture_loss(expected_pcm, pcm, monitor_pcm)
        capture_attribution = {
            "kind": attribution.kind,
            "evidence": attribution.evidence,
        }
        node_id = _node_id()
        print(
            "CAPTURE_ATTRIBUTION "
            + json.dumps(
                {"node": node_id, **capture_attribution},
                sort_keys=True,
                separators=(",", ":"),
            ),
            flush=True,
        )
        if attribution.kind == "upstream_loss":
            source_verdict = report_source_delivery(page)
            void_evidence: dict[str, object] = {
                "capture_attribution": attribution.evidence,
                "source_witness": None,
            }
            if source_verdict is not None:
                void_evidence["source_witness"] = {
                    "void": source_verdict.void,
                    "reason": source_verdict.reason,
                    "evidence": source_verdict.evidence,
                }
            declare_void_stimulus(
                node_id,
                SourceDeliveryVerdict(True, "upstream_loss", void_evidence),
                _VOID_STIMULUS_DIR,
                pending={
                    "press_recorded_by_the_track_processor": capture_kind == "mstp",
                    "startup_oracle_passed": oracle["passed"] is True,
                },
                explains=_UPSTREAM_LOSS_EXPLAINS,
            )
    insert_rtc_context = _insert_rtc_context(oracle, rtc_ledger)
    compact = {
        "artifact": str(artifact.relative_to(Path(__file__).parents[3])),
        "run_id": run.get("id"),
        "turn_id": run.get("turnId"),
        "run_samples": len(pcm),
        "prefix_lost": reading["prefix_lost"],
        "a_kept": reading["a_kept"],
        "a_stalls": reading["a_stalls"],
        "b_intact": reading["b_intact"],
        "segments": reading["segments"],
        "click_ms": click_ms,
        "press_ms": press,
        "worklet_start_ms": start,
        "sink_attach_ms": attach,
        "first_pcm_ms": first_pcm,
        "window": probe.get("window"),
        "monitor_full_match_at": _dict(source.get("monitor"), "monitor").get(
            "fullMatchAt"
        ),
        "monitor_anchor_at": _dict(source.get("monitor"), "monitor").get("anchorAt"),
        "release_boundary": _dict(source.get("scenario"), "scenario").get(
            "releaseBoundary"
        ),
        "monitor_samples_at_release": _dict(source.get("scenario"), "scenario").get(
            "monitorSamplesAtRelease"
        ),
        "release_witness": release,
        "overflow": boundary.get("overflow"),
        "rtc_ledger": rtc_ledger,
        "startup_extension": startup_extension,
        "startup_oracle": oracle,
        "capture_attribution": capture_attribution,
        "bad_insert_rtc_context": insert_rtc_context,
    }
    artifact_payload["diagnostic"] = compact
    artifact.write_text(json.dumps(artifact_payload, sort_keys=True), encoding="utf-8")
    print("AC1_SERVER_CLICK_RAMP " + json.dumps(compact, sort_keys=True), flush=True)
    for context in insert_rtc_context:
        print(
            "AC1_INSERT_RTC_CONTEXT " + json.dumps(context, sort_keys=True), flush=True
        )
    click_before = float(cast("float", _dict(click_ms, "click")["before"]))
    attach_bound = attach if attach is not None else float("inf")
    for entry in call_log:
        record = _dict(entry, "call")
        moment = record.get("t")
        if (
            isinstance(moment, (int, float))
            and click_before - 1 <= moment <= attach_bound + 1
        ):
            print("AC1_CALL " + json.dumps(record, sort_keys=True), flush=True)

    # Judged from the first delivered sample (spec Decisions 2026-10-09, AC-1).
    # The ruled inserts and single drop are the worklet sink's; on the track
    # processor any reported one is a loss (spec Decisions 2026-10-30).
    # The producer that recorded is the one current at the press.
    capture_kind_at_end = page.evaluate("() => window.__therapyCaptureKind")
    exactness = producer_exactness(
        capture_kind,
        capture_kind_at_end=capture_kind_at_end,
        reported_inserts=len(cast("list[object]", oracle["reported_inserts"])),
        reported_drops=len(cast("list[object]", oracle["reported_drops"])),
    )
    print("AC1_STARTUP_ORACLE " + json.dumps(oracle, sort_keys=True), flush=True)
    print(
        "AC1_PRODUCER_EXACTNESS "
        + json.dumps(
            {
                "capture_kind": capture_kind,
                "capture_kind_at_end": capture_kind_at_end,
                "checks": exactness,
            },
            sort_keys=True,
        ),
        flush=True,
    )
    gate = GateMarker(
        "AC-1",
        "a-press-in-the-click-task-loses-no-capture-on-the-track-processor",
        start="the one task that clicks new-conversation, presses and starts A and B",
        end="the count-drain pointer release plus the spanning capture run's done",
        arm=arm,
        run_id=run.get("id"),
        artifact=artifact.name,
    )
    gate.measured.update(
        capture_kind=capture_kind,
        capture_kind_at_end=capture_kind_at_end,
        prefix_lost=reading["prefix_lost"],
        a_stalls=reading["a_stalls"],
        b_intact=reading["b_intact"],
        reported_inserts=oracle["reported_inserts"],
        reported_drops=oracle["reported_drops"],
        exactness=exactness,
    )
    gate.record({"press_recorded_by_the_track_processor": capture_kind == "mstp"})
    assert capture_kind == "mstp"
    gate.record({"startup_oracle_passed": oracle["passed"] is True})
    assert oracle["passed"] is True, oracle
    gate.record({"producer_exact": all(exactness.values())})
    assert all(exactness.values()), {"capture_kind": capture_kind, "checks": exactness}
    gate.emit()
