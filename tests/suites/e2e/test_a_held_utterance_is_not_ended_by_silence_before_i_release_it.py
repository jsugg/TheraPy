"""AC-2: silence cannot end a press-and-hold voice turn.

The browser feeds a tracked spoken WAV through a real MediaStream, with the same
speech on each side of a scheduled 1s, 3s, or 8s silent interval. The shipped
gesture, capture worklet, WebRTC data channel, real server, and real speech
pipeline remain in the path. The probe only observes the microphone track,
button state, gesture events, and messages that cross the real data channel.
"""

from __future__ import annotations

from collections.abc import Callable, Iterator, Mapping
from pathlib import Path
from typing import cast

import pytest
from playwright.sync_api import Page, Playwright, expect
from playwright.sync_api import TimeoutError as PlaywrightTimeoutError

from tests.suites.e2e.voice_helpers import (
    V62_CAPTURE_PROBE,
    assert_v62_capture_probe_clean,
)
from tests.utils.gate_marker import GateMarker
from tests.utils.mic_keep_alive import MIC_KEEP_ALIVE_JS, assert_mic_keep_alive_is_exact

pytestmark = pytest.mark.e2e

SILENCE_SECONDS = (1, 3, 8)
CONNECT_CEILING_MS = 60_000
AUDIO_EVENT_CEILING_MS = 15_000
TURN_CEILING_MS = 120_000
AUDIO_RATE = 16_000
SAMPLE_TOLERANCE = AUDIO_RATE
# Two resample stages sit between the injected buffer and the wire — the clip is
# decoded into the page's own context and the app captures in a 16kHz one — and
# neither is shown to carry a zero through bit-exact. So silence is DETECTED at
# 2 LSB of int16 rather than at `== 0`: one stray least-significant bit would
# otherwise split a run and red the test for a reason the app had no part in.
#
# This is a detection threshold and nothing else. It was also asserted as the
# bound on the peak inside the run it selects, which cannot fail for any input at
# all, and that clause is retracted. A predicate is never tested against a set
# that predicate chose.
SILENT_SAMPLE_CEILING = 2
# The residue bound, stated before the residue was ever measured and derived from
# speech rather than from any observed value. The interval must hold nothing that
# could be an utterance: a whisper sits roughly 40dB under conversational speech,
# so 60dB — a factor of 1000 — is a further 20dB below the quietest thing a person
# does and still cannot be mistaken for one. At the flank peaks this fixture
# produces, ~26k, the assertion reds on any residue above ~26.
RESIDUE_RATIO_TO_FLANK = 1000
# Slack on the demanded run, in seconds: two 2048-sample frames at either edge,
# which also absorbs the resamplers' ringing where the quiet meets the speech.
SILENCE_SLACK_SECONDS = 0.25
SILENCE_SLACK_SAMPLES = int(SILENCE_SLACK_SECONDS * AUDIO_RATE)
# Speech flanking the run has to be unmistakably speech. An eighth of the clip's
# own measured peak is four orders of magnitude above the silence ceiling, and
# self-calibrating, so replacing the fixture cannot quietly weaken it.
FLANK_PEAK_FRACTION = 8
# Turn ids each param left on the shared server, in the order the params ran.
_TURN_IDS_BY_PARAM: list[tuple[int, list[str]]] = []
SPOKEN_SENTENCE_WAV = (
    Path(__file__).resolve().parents[2] / "data" / "audio" / "one_sentence_16k.wav"
)

_HOLD_PROBE = """
(() => {
  const AudioContextClass = window.AudioContext || window.webkitAudioContext;
  if (!AudioContextClass) throw new Error("Web Audio is unavailable");

  const inputContext = new AudioContextClass();
  const destination = inputContext.createMediaStreamDestination();
  window.__keepMicAlive(inputContext, destination);
  const inputTrack = destination.stream.getAudioTracks()[0];
  const probe = {
    inputContext,
    destination,
    inputTrack,
    gumCalls: 0,
    events: [],
    sent: [],
    received: [],
    violations: [],
    holding: false,
    audio: null,
    diagnostics: [],
  };
  window.__holdProbe = probe;

  /* Whatever the app says about itself, captured in the page.
   *
   * Read through the Playwright console event an Error argument arrives as
   * `JSHandle@error` with its message gone, and the one run that opened a
   * conversation with a message already on screen could not be explained because
   * nothing had recorded what the app reported while it was doing it.
   *
   * Deliberately allocation-light and bounded. The first version of this
   * serialized every object argument with
   * JSON.stringify and let the array grow without limit. Measured against a
   * control arm at the same commit minus this block, that build crashed the page
   * at navigation in 3 of 10 runs against 0 of 10 without it. The mechanism was
   * never pinned down, so the response is to remove the unbounded parts rather
   * than to argue they were innocent: no deep serialization, a capped buffer, and
   * a capped string.
   */
  const DIAGNOSTIC_LIMIT = 64;
  const TEXT_LIMIT = 300;
  const describeArgument = (value) => {
    if (value instanceof Error) return `${value.name}: ${value.message}`;
    if (typeof value === "string") return value;
    if (typeof value === "object" && value !== null) {
      return Object.prototype.toString.call(value);
    }
    return String(value);
  };
  const note = (kind, parts) => {
    if (probe.diagnostics.length >= DIAGNOSTIC_LIMIT) return;
    probe.diagnostics.push({
      kind,
      at: performance.now(),
      text: parts.map(describeArgument).join(" ").slice(0, TEXT_LIMIT),
    });
  };
  for (const level of ["warn", "error"]) {
    const original = console[level].bind(console);
    console[level] = (...parts) => {
      note(level, parts);
      original(...parts);
    };
  }
  window.addEventListener("error", (event) => {
    note("uncaught", [event.error || event.message]);
  });
  window.addEventListener("unhandledrejection", (event) => {
    note("rejection", [event.reason]);
  });

  const noteViolation = (message) => {
    if (probe.holding && !probe.violations.includes(message)) {
      probe.violations.push(message);
    }
  };
  const inspectHeldState = () => {
    if (probe.holding) {
      if (!inputTrack.enabled) noteViolation("the microphone track became disabled");
      if (inputTrack.muted) noteViolation("the microphone track became muted");
      if (inputTrack.readyState !== "live") {
        noteViolation(`the microphone track became ${inputTrack.readyState}`);
      }
      const mic = document.getElementById("mic");
      if (mic && mic.getAttribute("aria-pressed") !== "true") {
        noteViolation("the microphone button toggled off");
      }
      if (mic && !mic.classList.contains("armed")) {
        noteViolation("the microphone button lost its held styling");
      }
    }
    requestAnimationFrame(inspectHeldState);
  };
  requestAnimationFrame(inspectHeldState);

  for (const name of ["mute", "ended"]) {
    inputTrack.addEventListener(name, () => {
      noteViolation(`the microphone track emitted ${name}`);
    });
  }

  const originalGetUserMedia = navigator.mediaDevices.getUserMedia.bind(
    navigator.mediaDevices
  );
  navigator.mediaDevices.getUserMedia = async (constraints) => {
    if (constraints && constraints.audio) {
      probe.gumCalls += 1;
      return destination.stream;
    }
    return originalGetUserMedia(constraints);
  };

  document.addEventListener("therapy:voice-start", (event) => {
    probe.events.push({
      name: "start",
      mode: event.detail && event.detail.mode,
      at: performance.now(),
    });
    // The app's listener runs in this same dispatch and enables its mic track.
    queueMicrotask(() => { probe.holding = true; });
  });
  document.addEventListener("therapy:voice-end", (event) => {
    probe.holding = false;
    probe.events.push({
      name: "end",
      cancelled: Boolean(event.detail && event.detail.cancelled),
      at: performance.now(),
    });
  });
  // capture-v62 dispatches neither: its gestures as its capture worker receives them.
  (window.__v62CaptureListeners ||= []).push((record) => {
    if (record.kind === "start") {
      probe.events.push({name: "start", mode: record.mode, at: record.at});
      probe.holding = true;
    } else if (record.kind === "end") {
      probe.holding = false;
      probe.events.push({name: "end", cancelled: record.cancelled, at: record.at});
    }
  });

  const createDataChannel = RTCPeerConnection.prototype.createDataChannel;
  RTCPeerConnection.prototype.createDataChannel = function (...args) {
    const channel = createDataChannel.apply(this, args);
    const send = channel.send.bind(channel);
    channel.send = (data) => {
      try {
        const message = JSON.parse(data);
        if (message && message.type === "audio_turn") probe.sent.push(message);
      } catch {}
      return send(data);
    };
    channel.addEventListener("message", (event) => {
      try {
        const message = JSON.parse(event.data);
        if (message && (
          message.type === "audio_turn_received"
          || message.type === "audio_turn_ack"
        )) probe.received.push(message);
      } catch {}
    });
    return channel;
  };

  window.__scheduleHeldUtterance = async (url, pauseSeconds) => {
    const response = await fetch(url);
    if (!response.ok) throw new Error(`audio fixture returned ${response.status}`);
    const buffer = await inputContext.decodeAudioData(await response.arrayBuffer());
    await inputContext.resume();

    const first = inputContext.createBufferSource();
    const second = inputContext.createBufferSource();
    first.buffer = buffer;
    second.buffer = buffer;
    first.connect(destination);
    second.connect(destination);

    // Measure the clip the way the capture worklet will quantize it, so the
    // assertions downstream are calibrated against the fixture that is actually
    // playing rather than against a remembered figure. The trail matters most:
    // it is the silence one clip supplies unaided, and a demanded run that does
    // not clear it cannot tell a surviving hold from a hold that stopped.
    const samples = buffer.getChannelData(0);
    const quantize = (value) => {
      const clamped = Math.max(-1, Math.min(1, value));
      return Math.trunc(clamped < 0 ? clamped * 0x8000 : clamped * 0x7fff);
    };
    const CEILING = 2;
    let audible = 0;
    let peak = 0;
    let lead = -1;
    let trail = -1;
    for (let i = 0; i < samples.length; i += 1) {
      const magnitude = Math.abs(quantize(samples[i]));
      if (magnitude > peak) peak = magnitude;
      if (magnitude > CEILING) {
        audible += 1;
        if (lead < 0) lead = i;
        trail = i;
      }
    }
    const leadSamples = lead < 0 ? samples.length : lead;
    const trailSamples = trail < 0 ? samples.length : samples.length - 1 - trail;

    const firstStartAt = inputContext.currentTime + 0.05;
    const firstEndAt = firstStartAt + buffer.duration;
    const secondStartAt = firstEndAt + pauseSeconds;
    const secondEndAt = secondStartAt + buffer.duration;
    probe.audio = {
      clipDuration: buffer.duration,
      audibleSeconds: audible / buffer.sampleRate,
      leadSeconds: leadSamples / buffer.sampleRate,
      trailSeconds: trailSamples / buffer.sampleRate,
      clipPeak: peak,
      pauseSeconds,
      firstStartAt,
      firstEndAt,
      secondStartAt,
      secondEndAt,
      silenceStarted: false,
      secondFinished: false,
    };
    first.addEventListener("ended", () => {
      probe.audio.silenceStarted = true;
    });
    second.addEventListener("ended", () => {
      probe.audio.secondFinished = true;
    });
    first.start(firstStartAt);
    second.start(secondStartAt);
    return {
      clipDuration: buffer.duration,
      audibleSeconds: audible / buffer.sampleRate,
      leadSeconds: leadSamples / buffer.sampleRate,
      trailSeconds: trailSamples / buffer.sampleRate,
      clipPeak: peak,
      contextState: inputContext.state,
    };
  };
})();
"""


def _dispatch_event(
    locator: object, event_type: str, event_init: Mapping[str, object]
) -> None:
    """Dispatch a typed pointer event through Playwright's partial stub."""
    dispatch = getattr(locator, "dispatch_event", None)
    assert callable(dispatch)
    cast(Callable[[str, dict[str, object]], None], dispatch)(
        event_type, dict(event_init)
    )


@pytest.fixture
def held_silence_page(playwright: Playwright) -> Iterator[Page]:
    """Yield an isolated browser with controllable real PCM microphone input."""
    assert SPOKEN_SENTENCE_WAV.is_file(), (
        f"the spoken fixture is missing: {SPOKEN_SENTENCE_WAV}"
    )
    browser = playwright.chromium.launch(
        headless=True,
        args=[
            "--autoplay-policy=no-user-gesture-required",
            "--disable-dev-shm-usage",
            # Never the host's real speaker (test-harness.md trap 6b).
            "--disable-audio-output",
            # One network path, as a phone has (test-harness.md trap 6f).
            "--force-webrtc-ip-handling-policy=default_public_interface_only",
        ],
    )
    context = browser.new_context(
        permissions=["microphone"],
        service_workers="block",
    )
    page = context.new_page()
    page.add_init_script(MIC_KEEP_ALIVE_JS + _HOLD_PROBE + V62_CAPTURE_PROBE)
    page.route(
        "**/test-audio/held-sentence.wav",
        lambda route: route.fulfill(
            path=str(SPOKEN_SENTENCE_WAV), content_type="audio/wav"
        ),
    )
    try:
        yield page
        assert_mic_keep_alive_is_exact(page)
    finally:
        context.close()
        browser.close()


def _wait_for_observable(
    page: Page,
    expression: str,
    *,
    timeout_ms: int,
    failure: str,
) -> None:
    """Wait once for product state, replacing a generic timeout with evidence."""
    try:
        page.wait_for_function(expression, timeout=timeout_ms)
    except PlaywrightTimeoutError:
        raise AssertionError(f"{failure}; observed {_snapshot(page)}") from None


def _snapshot(page: Page) -> dict[str, object]:
    """Return bounded hold state without copying PCM payloads into pytest output."""
    assert_v62_capture_probe_clean(page)
    value = page.evaluate(
        """() => {
          const probe = window.__holdProbe || {};
          const mic = document.getElementById("mic");
          const track = probe.inputTrack;
          return {
            events: probe.events || [],
            violations: probe.violations || [],
            buttonPressed: mic && mic.getAttribute("aria-pressed"),
            buttonArmed: Boolean(mic && mic.classList.contains("armed")),
            track: track ? {
              enabled: track.enabled,
              muted: track.muted,
              readyState: track.readyState,
            } : null,
            sentPhases: (probe.sent || []).map((message) => message.phase),
            received: (probe.received || []).map((message) => ({
              type: message.type,
              status: message.status,
              reason: message.reason,
              turn_id: message.turn_id,
            })),
            audio: probe.audio,
          };
        }"""
    )
    return cast("dict[str, object]", value)


def _transcript_provenance(page: Page) -> dict[str, object]:
    """Return where each on-screen message came from, and the app's own account.

    A message count says a conversation is not blank but not what put anything in
    it, and the candidates leave different traces: history rendered from the
    server carries no marker, a queued typed message carries `data-queued`, a
    preserved recording carries `data-voice-unsent`, and a turn awaiting delivery
    carries `data-voice-pending`. The app's own state for each of those is read
    beside them, so an occurrence names its cause rather than reopening the list.

    Every read is guarded: these are `app.js` top-level bindings rather than
    properties of `window`, and one rename would otherwise throw away the whole
    report at the only moment it is ever collected.
    """
    value = page.evaluate(
        """() => {
          const messages = [...document.querySelectorAll(".msg")].map((element) => ({
            className: element.className,
            dataset: { ...element.dataset },
            text: (element.textContent || "").slice(0, 160),
          }));
          const probe = window.__holdProbe || {};
          return {
            messageCount: messages.length,
            messages,
            queuedMessages:
              typeof queuedMessages === "undefined" ? "unavailable" : [...queuedMessages],
            unsentDraftIds:
              typeof unsentAudioTurnDrafts === "undefined"
                ? "unavailable"
                : [...unsentAudioTurnDrafts.keys()],
            outboxIds:
              typeof audioTurnOutbox === "undefined"
                ? "unavailable"
                : [...audioTurnOutbox.keys()],
            openSessionId:
              typeof openSessionId === "undefined" ? "unavailable" : openSessionId,
            resumableSessionId:
              typeof resumableSessionId === "undefined"
                ? "unavailable"
                : resumableSessionId,
            freshConversationWanted:
              typeof freshConversationWanted === "undefined"
                ? "unavailable"
                : freshConversationWanted,
            historyLoaded:
              typeof historyLoaded === "undefined" ? "unavailable" : historyLoaded,
            sessionTitle: document.getElementById("session-title")?.textContent || "",
            status: document.getElementById("status")?.textContent || "",
            diagnostics: (probe.diagnostics || []).slice(-24),
          };
        }"""
    )
    return cast("dict[str, object]", value)


def _start_new_conversation(page: Page, server: str) -> None:
    """Open a blank real conversation and wait for its data channel."""
    page.goto(f"{server}/")
    history = page.locator("#history")
    if history.is_visible():
        history.click()
    page.locator("#session-new").click()
    expect(page.locator("#status")).to_have_text(
        "listening", timeout=CONNECT_CEILING_MS
    )
    # The count stands exactly as it was; only what a failure can tell us grows.
    # A blank conversation that is not blank has been seen once and explained by
    # nothing, and re-running until it recurs is worth nothing without this.
    try:
        expect(page.locator(".msg")).to_have_count(0, timeout=CONNECT_CEILING_MS)
    except AssertionError:
        raise AssertionError(
            "a new conversation opened with messages already on screen; "
            f"provenance {_transcript_provenance(page)}; "
            f"turns left on the shared server by earlier params {_TURN_IDS_BY_PARAM}"
        ) from None


def _press_and_hold(page: Page) -> None:
    """Press the shipped halo until it emits its hold-start event."""
    mic = page.locator("#mic")
    mic.scroll_into_view_if_needed()
    box = mic.bounding_box()
    assert box is not None, "the microphone button was not on screen to press"
    _dispatch_event(
        mic,
        "pointerdown",
        {
            "pointerId": 1,
            "isPrimary": True,
            "button": 0,
            "buttons": 1,
            "clientX": box["x"] + box["width"] / 2,
            "clientY": box["y"] + box["height"] / 2,
        },
    )
    _wait_for_observable(
        page,
        "() => window.__holdProbe && window.__holdProbe.gumCalls > 0",
        timeout_ms=5_000,
        failure="the shipped app never requested microphone audio",
    )
    _wait_for_observable(
        page,
        """() => (window.__holdProbe.events || []).some(
          (event) => event.name === "start" && event.mode === "hold"
        )""",
        timeout_ms=5_000,
        failure="holding the shipped microphone button did not start a held turn",
    )
    _wait_for_observable(
        page,
        """() => window.__v62CaptureProbe?.workers > 0
          ? window.__v62CaptureProbe.held().length === 1
          : (window.__holdProbe.sent || []).some(
            (message) => message.type === "audio_turn" && message.phase === "begin"
          )""",
        timeout_ms=5_000,
        failure="the held gesture never opened a captured audio turn",
    )


def _release(page: Page) -> None:
    """Release the same primary pointer that began the shipped hold."""
    mic = page.locator("#mic")
    box = mic.bounding_box()
    assert box is not None, "the microphone button vanished before release"
    _dispatch_event(
        mic,
        "pointerup",
        {
            "pointerId": 1,
            "isPrimary": True,
            "button": 0,
            "buttons": 0,
            "clientX": box["x"] + box["width"] / 2,
            "clientY": box["y"] + box["height"] / 2,
        },
    )


class _HoldGate(GateMarker):
    # Names the hold check about to run, which runs once per checkpoint.
    stage: str = ""


# The running param's gate, last; the hold check records into it by position.
_HOLD_GATES: list[_HoldGate] = []


def _assert_hold_is_still_active(snapshot: dict[str, object], silence: int) -> None:
    """Assert the literal capture, mute, and button clauses of AC-2."""
    gate = _HOLD_GATES[-1]
    stage = gate.stage
    events = cast("list[dict[str, object]]", snapshot["events"])
    event_names = [event.get("name") for event in events]
    gate.measured[stage] = {
        "events": event_names,
        "track": snapshot["track"],
        "violations": snapshot["violations"],
        "sent_phases": snapshot["sentPhases"],
    }
    gate.record({f"{stage}.one_capture_open": event_names.count("start") == 1})
    assert event_names.count("start") == 1, (
        f"the held gesture did not keep exactly one capture open: {snapshot}"
    )
    gate.record({f"{stage}.capture_not_ended": "end" not in event_names})
    assert "end" not in event_names, (
        f"a {silence}s intra-utterance silence ended capture before release: {snapshot}"
    )
    gate.record({f"{stage}.button_still_pressed": snapshot["buttonPressed"] == "true"})
    assert snapshot["buttonPressed"] == "true", (
        f"a {silence}s intra-utterance silence toggled the held button off: {snapshot}"
    )
    gate.record({f"{stage}.button_still_armed": snapshot["buttonArmed"] is True})
    assert snapshot["buttonArmed"] is True, (
        f"a {silence}s intra-utterance silence removed the held button state: {snapshot}"
    )
    track = snapshot["track"]
    assert isinstance(track, dict)
    gate.record(
        {
            f"{stage}.track_live_enabled_unmuted": track
            == {"enabled": True, "muted": False, "readyState": "live"}
        }
    )
    assert track == {"enabled": True, "muted": False, "readyState": "live"}, (
        f"a {silence}s intra-utterance silence muted or ended the microphone: {snapshot}"
    )
    gate.record({f"{stage}.no_hold_violations": snapshot["violations"] == []})
    assert snapshot["violations"] == [], (
        f"the hold stopped being active during a {silence}s silence: {snapshot}"
    )
    sent_phases = cast("list[str]", snapshot["sentPhases"])
    gate.record({f"{stage}.wire_turn_still_open": "end" not in sent_phases})
    assert "end" not in sent_phases, (
        f"a {silence}s intra-utterance silence closed the wire turn before release: "
        f"{snapshot}"
    )


def _silence_inside_the_recording(page: Page, flank_peak: int) -> dict[str, object]:
    """Measure the longest silence the delivered recording carries *between speech*.

    A held turn is deliberately not streamed: the worklet buffers it and the
    whole turn goes out in one burst on release, so *when* a frame was sent says
    nothing about whether capture survived the pause. The recording itself does.

    The run has to be flanked by speech on both sides, and that is the load-bearing
    part rather than a refinement. The unflanked form is gameable in two ways that
    no threshold closes: a recording of nothing at all -- a dead node, a stream
    that never carried the clips, zero gain -- maximises the silent run while the
    mic heard nothing, and every other assertion in this test passes on it; and
    the quiet a single clip supplies unaided is silence too, so a hold that
    stopped when the speaking did still offers a run. Requiring speech before AND
    after leaves only one way to satisfy it: capture was alive on both sides of a
    pause it recorded in full.
    """
    value = page.evaluate(
        """({ flankPeak, slackSamples }) => {
          const probe = window.__holdProbe;
          const seen = new Set();
          const frames = probe.sent
            .filter((message) => message.phase === "chunk")
            // A resend of the same frame would repeat its samples and could pad a
            // run of zeros that the mic never heard, so count each frame once.
            .filter((message) => {
              const key = `${message.turn_id}:${message.seq}`;
              if (seen.has(key)) return false;
              seen.add(key);
              return true;
            })
            .sort((left, right) => left.seq - right.seq);
          // Rebuild the whole delivered turn as one sample sequence. The window is
          // the entire turn, first chunk to last, which is the only honest one for
          // a burst that is atomic at release.
          const CEILING = 2;
          const pcm = [];
          for (const message of frames) {
            const bytes = atob(message.pcm);
            for (let i = 0; i + 1 < bytes.length; i += 2) {
              // Little-endian signed 16-bit, as the worklet wrote them.
              const raw = bytes.charCodeAt(i) | (bytes.charCodeAt(i + 1) << 8);
              pcm.push(raw >= 0x8000 ? raw - 0x10000 : raw);
            }
          }

          const magnitudes = pcm.map((sample) => Math.abs(sample));
          const total = magnitudes.length;
          let audible = 0;
          for (const magnitude of magnitudes) if (magnitude > CEILING) audible += 1;

          // Running peak to the left of each index, and to the right, so a run's
          // flanks are answerable in one pass each rather than rescanned per run.
          const peakBefore = new Array(total + 1).fill(0);
          for (let i = 0; i < total; i += 1) {
            peakBefore[i + 1] = Math.max(peakBefore[i], magnitudes[i]);
          }
          const peakAfter = new Array(total + 1).fill(0);
          for (let i = total - 1; i >= 0; i -= 1) {
            peakAfter[i] = Math.max(peakAfter[i + 1], magnitudes[i]);
          }

          let longestAnywhere = 0;
          let best = null;
          let start = -1;
          for (let i = 0; i <= total; i += 1) {
            const silent = i < total && magnitudes[i] <= CEILING;
            if (silent) {
              if (start < 0) start = i;
              continue;
            }
            if (start < 0) continue;
            const length = i - start;
            if (length > longestAnywhere) longestAnywhere = length;
            // Speech on both sides, or this run proves nothing about a pause.
            const before = peakBefore[start];
            const after = peakAfter[i];
            if (before >= flankPeak && after >= flankPeak) {
              if (!best || length > best.length) {
                let inside = 0;
                for (let j = start; j < i; j += 1) {
                  if (magnitudes[j] > inside) inside = magnitudes[j];
                }
                best = { length, start, end: i, before, after, inside };
              }
            }
            start = -1;
          }

          /* The residue, measured over an interval the silence threshold played
           * no part in choosing.
           *
           * The run above is selected as the maximal span of samples <= CEILING,
           * so the peak inside it is <= CEILING by construction and asserting
           * that proves nothing (G-8). The pause is located here by the SPEECH
           * around it instead: the two consecutive speech landmarks with the
           * widest separation. That interval is free to hold any value up to the
           * flank peak, which is what makes the number worth reporting and the
           * bound on it worth asserting.
           */
          let lastSpeechBefore = -1;
          let firstSpeechAfter = -1;
          let widestGap = 0;
          let previousSpeech = -1;
          for (let i = 0; i < total; i += 1) {
            if (magnitudes[i] < flankPeak) continue;
            if (previousSpeech >= 0 && i - previousSpeech > widestGap) {
              widestGap = i - previousSpeech;
              lastSpeechBefore = previousSpeech;
              firstSpeechAfter = i;
            }
            previousSpeech = i;
          }
          // Slack excluded at each edge: the resamplers ring where the quiet
          // meets the speech, and that ringing is a property of the fixture's
          // edges rather than of the pause.
          const residueStart = lastSpeechBefore + 1 + slackSamples;
          const residueEnd = firstSpeechAfter - slackSamples;
          let speechBoundedResidue = -1;
          if (lastSpeechBefore >= 0 && residueEnd > residueStart) {
            speechBoundedResidue = 0;
            for (let j = residueStart; j < residueEnd; j += 1) {
              if (magnitudes[j] > speechBoundedResidue) {
                speechBoundedResidue = magnitudes[j];
              }
            }
          }

          return {
            flankedSilentRun: best ? best.length : 0,
            runStart: best ? best.start : -1,
            runEnd: best ? best.end : -1,
            peakBeforeRun: best ? best.before : peakBefore[total],
            peakAfterRun: best ? best.after : 0,
            peakInsideRun: best ? best.inside : -1,
            speechBoundedResidue,
            speechBoundedSamples: Math.max(0, residueEnd - residueStart),
            lastSpeechBefore,
            firstSpeechAfter,
            slackSamples,
            longestRunAnywhere: longestAnywhere,
            audibleSamples: audible,
            totalSamples: total,
            flankPeakRequired: flankPeak,
          };
        }""",
        {"flankPeak": flank_peak, "slackSamples": SILENCE_SLACK_SAMPLES},
    )
    return cast("dict[str, object]", value)


def _completed_turn(page: Page) -> dict[str, object]:
    """Summarize the unique turn frames delivered across the real data channel."""
    value = page.evaluate(
        """() => {
          const probe = window.__holdProbe;
          const unique = [];
          const seen = new Set();
          for (const message of probe.sent) {
            const key = `${message.turn_id}:${message.seq}:${message.phase}`;
            if (seen.has(key)) continue;
            seen.add(key);
            unique.push(message);
          }
          const turnIds = [...new Set(unique.map((message) => message.turn_id))];
          const turnId = turnIds[0];
          const frames = unique
            .filter((message) => message.turn_id === turnId)
            .sort((left, right) => left.seq - right.seq);
          const pcmSamples = frames
            .filter((message) => message.phase === "chunk")
            .reduce((total, message) => total + atob(message.pcm).length / 2, 0);
          return {
            turnIds,
            phases: frames.map((message) => message.phase),
            pcmSamples,
            acceptedTurnIds: [...new Set(
              probe.received
                .filter((message) => (
                  message.type === "audio_turn_ack" && message.status === "accepted"
                ))
                .map((message) => message.turn_id)
            )],
          };
        }"""
    )
    return cast("dict[str, object]", value)


@pytest.mark.parametrize(
    "silence_seconds",
    SILENCE_SECONDS,
    ids=("one-second-silence", "three-second-silence", "eight-second-silence"),
)
def test_a_held_utterance_is_not_ended_by_silence_before_i_release_it(
    held_silence_page: Page,
    real_voice_server: str,
    silence_seconds: int,
) -> None:
    """Speak, pause while still holding, speak again, then release exactly once."""
    page = held_silence_page
    gate = _HoldGate(
        "AC-2",
        "intra-utterance-silence-does-not-end-a-held-turn-before-release",
        start="the held gesture opens a captured turn",
        end="the release-terminated turn is accepted and its delivered PCM is read",
        silence_seconds=silence_seconds,
    )
    _HOLD_GATES.append(gate)
    _start_new_conversation(page, real_voice_server)
    _press_and_hold(page)

    audio = cast(
        "dict[str, object]",
        page.evaluate(
            "(seconds) => window.__scheduleHeldUtterance("
            "'/test-audio/held-sentence.wav', seconds)",
            silence_seconds,
        ),
    )
    assert audio["contextState"] == "running", (
        f"the real PCM input graph did not start: {audio}"
    )
    clip_duration = float(cast("float", audio["clipDuration"]))
    audible_seconds = float(cast("float", audio["audibleSeconds"]))
    lead_seconds = float(cast("float", audio["leadSeconds"]))
    trail_seconds = float(cast("float", audio["trailSeconds"]))
    clip_peak = int(cast("int", audio["clipPeak"]))

    _wait_for_observable(
        page,
        "() => Boolean(window.__holdProbe.audio?.silenceStarted)",
        timeout_ms=AUDIO_EVENT_CEILING_MS,
        failure="the first spoken half never reached its scheduled silent interval",
    )
    _wait_for_observable(
        page,
        """() => {
          const probe = window.__holdProbe;
          return Boolean(
            probe.audio
            && probe.inputContext.currentTime >= probe.audio.secondStartAt
          );
        }""",
        timeout_ms=(silence_seconds + 5) * 1_000,
        failure=f"the real audio clock never completed the {silence_seconds}s silence",
    )
    gate.stage = "after_silence"
    _assert_hold_is_still_active(_snapshot(page), silence_seconds)

    _wait_for_observable(
        page,
        "() => Boolean(window.__holdProbe.audio?.secondFinished)",
        timeout_ms=AUDIO_EVENT_CEILING_MS,
        failure="speech after the silent interval never finished playing into the mic",
    )
    gate.stage = "after_second_half"
    _assert_hold_is_still_active(_snapshot(page), silence_seconds)

    _release(page)
    _wait_for_observable(
        page,
        """() => (window.__holdProbe.events || []).some(
          (event) => event.name === "end" && event.cancelled === false
        )""",
        timeout_ms=5_000,
        failure="releasing the held button did not end capture",
    )
    _wait_for_observable(
        page,
        """() => (window.__holdProbe.sent || []).some(
          (message) => message.type === "audio_turn" && message.phase === "end"
        )""",
        timeout_ms=5_000,
        failure="release did not close the captured turn on the real data channel",
    )
    _wait_for_observable(
        page,
        """() => (window.__holdProbe.received || []).some(
          (message) => (
            message.type === "audio_turn_ack" && message.status === "accepted"
          )
        )""",
        timeout_ms=TURN_CEILING_MS,
        failure="the real backend did not accept the release-terminated utterance",
    )

    completed = _completed_turn(page)
    # Every param gets a fresh browser, but they all share one server, so a
    # message left over in a conversation this suite has just created is most
    # cheaply explained by the turn a previous param left on that server. Keeping
    # the ids means the next occurrence can say so or rule it out, instead of the
    # question being reopened from scratch.
    _TURN_IDS_BY_PARAM.append(
        (silence_seconds, list(cast("list[str]", completed["turnIds"])))
    )
    final_snapshot = _snapshot(page)
    final_events = cast("list[dict[str, object]]", final_snapshot["events"])
    gate.witness["turn_ids"] = completed["turnIds"]
    gate.measured.update(
        final_events=[event["name"] for event in final_events],
        phases=completed["phases"],
        pcm_samples=completed["pcmSamples"],
        accepted_turn_ids=completed["acceptedTurnIds"],
    )
    gate.record(
        {
            "hold_began_once_and_ended_on_release": [
                event["name"] for event in final_events
            ]
            == ["start", "end"]
        }
    )
    assert [event["name"] for event in final_events] == ["start", "end"], (
        f"the hold did not begin once and end once on release: {final_snapshot}"
    )
    gate.record(
        {"one_gesture_one_turn": len(cast("list[object]", completed["turnIds"])) == 1}
    )
    assert len(cast("list[object]", completed["turnIds"])) == 1, (
        f"one held gesture did not remain one captured turn: {completed}"
    )
    phases = cast("list[str]", completed["phases"])
    gate.record({"turn_begins_once": phases.count("begin") == 1})
    assert phases.count("begin") == 1, (
        f"the captured turn did not begin once on release: {completed}"
    )
    gate.record({"turn_ends_once": phases.count("end") == 1})
    assert phases.count("end") == 1, (
        f"the captured turn did not end once on release: {completed}"
    )
    gate.record({"turn_opens_at_its_first_frame": phases[0] == "begin"})
    assert phases[0] == "begin", (
        f"the captured turn did not begin at its first frame: {completed}"
    )
    gate.record({"release_closes_turn_at_its_last_frame": phases[-1] == "end"})
    assert phases[-1] == "end", (
        f"release did not close the captured turn at its last frame: {completed}"
    )
    # The content assertions come before the cumulative count deliberately. The
    # count is the weaker of the two — a recording that adds up can still be the
    # wrong audio — and when both are wrong the message worth reading first is the
    # one about what the mic actually recorded.
    #
    # What the hold must have recorded, between the two spoken halves: the gap the
    # graph scheduled plus the clip's own trailing quiet, since the second clip
    # opens on speech. The demand is set from the fixture as measured in-page, so
    # a different clip recalibrates it instead of silently invalidating it.
    flank_peak = int(clip_peak / FLANK_PEAK_FRACTION)
    silence = _silence_inside_the_recording(page, flank_peak)
    # Printed so a PASS records the measured numbers, not just its own verdict.
    # The silence ceiling is a threshold the resamplers push against rather than
    # a property the app either has or lacks, so the margin it passed by is the
    # evidence, and pytest keeps nothing from a green run.
    # G-8 (r13): the ceiling the assertion actually uses is computed ONCE, here,
    # and both printed and asserted from this binding. Stating a bound in prose and
    # computing it in code is what shipped a ceiling 8x tighter than designed, and a
    # human reading two documents is not a control. One binding, one number.
    speech_peak = min(
        int(cast("int", silence["peakBeforeRun"])),
        int(cast("int", silence["peakAfterRun"])),
    )
    residue_ceiling = speech_peak // RESIDUE_RATIO_TO_FLANK
    print(
        f"[silence-measurement] param={silence_seconds}s "
        # The residue over the speech-bounded interval: the first figure here that
        # is a measurement rather than a restatement of the detection threshold.
        f"speechBoundedResidue={silence['speechBoundedResidue']} "
        f"residueCeiling={residue_ceiling} "
        f"speechPeak={speech_peak} "
        f"speechBoundedSamples={silence['speechBoundedSamples']} "
        f"flankPeak={flank_peak} "
        # Retained for continuity with earlier runs, and no longer asserted: the
        # run selects samples <= ceiling, so this can never exceed it.
        f"peakInsideRun={silence['peakInsideRun']} "
        f"ceiling={SILENT_SAMPLE_CEILING} "
        f"peakBeforeRun={silence['peakBeforeRun']} "
        f"peakAfterRun={silence['peakAfterRun']} "
        f"flankedSilentRun={silence['flankedSilentRun']} "
        f"totalSamples={silence['totalSamples']}"
    )
    quiet_seconds = silence_seconds + trail_seconds + lead_seconds
    minimum_silent_run = int((quiet_seconds - SILENCE_SLACK_SECONDS) * AUDIO_RATE)
    # The margin is what makes the demand discriminating: a hold that stopped when
    # the speaking did can still offer the clip's own trail, so a demand below that
    # is vacuous however large it looks. Signed, so a negative one is visible.
    unaided_run = int((trail_seconds + lead_seconds) * AUDIO_RATE)
    margin = minimum_silent_run - unaided_run
    assert margin > 0, (
        f"the {silence_seconds}s param demands {minimum_silent_run} silent samples but "
        f"one clip supplies {unaided_run} unaided, margin {margin:+d}: this assertion "
        f"cannot tell a surviving hold from one that ended, so it is vacuous, not tight"
    )
    gate.measured.update(
        silence=silence,
        minimum_silent_run=minimum_silent_run,
        margin=margin,
        flank_peak=flank_peak,
        speech_peak=speech_peak,
        residue_ceiling=residue_ceiling,
    )
    gate.record(
        {
            "pause_recorded_between_speech": int(
                cast("int", silence["flankedSilentRun"])
            )
            >= minimum_silent_run
        }
    )
    assert int(cast("int", silence["flankedSilentRun"])) >= minimum_silent_run, (
        f"the delivered turn holds no {quiet_seconds:.2f}s of silence with speech on "
        f"both sides, so the pause is not what the mic recorded; expected at least "
        f"{minimum_silent_run} consecutive silent samples (margin {margin:+d} over the "
        f"{unaided_run} one clip supplies unaided): {silence}"
    )
    gate.record(
        {
            "speech_precedes_the_pause": int(cast("int", silence["peakBeforeRun"]))
            >= flank_peak
        }
    )
    assert int(cast("int", silence["peakBeforeRun"])) >= flank_peak, (
        f"nothing loud enough to be speech precedes the silence, so the recording is "
        f"not two spoken halves around a pause; needed a peak of {flank_peak}: {silence}"
    )
    gate.record(
        {
            "speech_follows_the_pause": int(cast("int", silence["peakAfterRun"]))
            >= flank_peak
        }
    )
    assert int(cast("int", silence["peakAfterRun"])) >= flank_peak, (
        f"nothing loud enough to be speech follows the silence, so capture did not "
        f"survive it; needed a peak of {flank_peak}: {silence}"
    )
    # The residue, over the speech-bounded interval. The interval has to exist
    # before anything can be claimed about it: with no two speech landmarks around
    # a gap there is nothing to measure, and a silently skipped measurement would
    # read as a pass.
    residue_samples = int(cast("int", silence["speechBoundedSamples"]))
    assert residue_samples > 0, (
        f"no interval bounded by speech on both sides exists in the delivered turn, "
        f"so the residue was never measured: {silence}"
    )
    residue = int(cast("int", silence["speechBoundedResidue"]))
    assert residue >= 0, f"the speech-bounded residue was not measured: {silence}"
    # The gated claim is the RATIO to the flank peak. The absolute residue is
    # recorded above and deliberately NOT gated: it is the subject of an open
    # investigation, and a ceiling on a number that investigation is expected to
    # move would be a bound derived from an observation rather than from anything.
    # Denominator is the MEASURED speech on either side of the pause, not
    # `flank_peak`. `flank_peak` is `clip_peak / FLANK_PEAK_FRACTION`, a DETECTION
    # THRESHOLD for "is there speech here at all", and using it as the asserted
    # bound shipped a ceiling eight times tighter than the design: 78 dB below
    # speech where 60 dB was specified. The ratio was stated before any data and
    # is unchanged; only the quantity it is a ratio OF is corrected. `residue_ceiling`
    # is the same binding that was printed above, so the record cannot disagree
    # with the gate.
    gate.record({"pause_residue_within_ceiling": residue <= residue_ceiling})
    assert residue <= residue_ceiling, (
        f"the pause between the two spoken halves carries {residue} LSB, above the "
        f"{residue_ceiling} that is {RESIDUE_RATIO_TO_FLANK}x below the {speech_peak} "
        f"quieter flanking speech peak, so what the mic recorded through the pause is "
        f"loud enough to be an utterance rather than silence: {silence}"
    )
    # The run must be part of the recording, not the whole of it: a turn that is
    # silence end to end maximises every figure above while the mic heard nothing.
    total_samples = int(cast("int", silence["totalSamples"]))
    assert total_samples > 0, f"the hold delivered no audio at all: {silence}"
    silent_share = int(cast("int", silence["flankedSilentRun"])) / total_samples
    gate.measured.update(silent_share=silent_share)
    gate.record({"turn_is_not_one_silent_run": silent_share < 0.9})
    assert silent_share < 0.9, (
        f"the delivered turn is {silent_share:.1%} one silent run, so it is closer to "
        f"a recording of nothing than to two spoken halves: {silence}"
    )
    minimum_audible = int(audible_seconds * 2 * AUDIO_RATE * 0.5)
    gate.measured.update(minimum_audible=minimum_audible)
    gate.record(
        {
            "turn_carries_both_spoken_halves": int(
                cast("int", silence["audibleSamples"])
            )
            >= minimum_audible
        }
    )
    assert int(cast("int", silence["audibleSamples"])) >= minimum_audible, (
        f"the delivered turn is too quiet to be the two spoken halves; expected at "
        f"least {minimum_audible} samples carrying sound: {silence}"
    )
    minimum_samples = (
        int((clip_duration * 2 + silence_seconds) * AUDIO_RATE) - SAMPLE_TOLERANCE
    )
    gate.measured.update(minimum_samples=minimum_samples)
    gate.record(
        {
            "audio_after_the_pause_captured": int(cast("int", completed["pcmSamples"]))
            >= minimum_samples
        }
    )
    assert int(cast("int", completed["pcmSamples"])) >= minimum_samples, (
        f"audio after the {silence_seconds}s silence was not captured; expected at "
        f"least {minimum_samples} PCM samples across both spoken halves and the pause: "
        f"{completed}"
    )
    gate.record(
        {
            "backend_accepted_the_held_turn": completed["acceptedTurnIds"]
            == completed["turnIds"]
        }
    )
    assert completed["acceptedTurnIds"] == completed["turnIds"], (
        f"the real backend did not accept the same turn the hold captured: {completed}"
    )
    gate.emit()
    expect(page.locator(".msg.user")).to_have_count(1, timeout=TURN_CEILING_MS)
