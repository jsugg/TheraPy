"""The server receives exactly what was spoken when microphone delivery stalls."""

from __future__ import annotations

import base64
import hashlib
import io
import json
import os
import wave
from collections.abc import Callable
from pathlib import Path
from typing import Final, Protocol, cast

import pytest
from playwright.sync_api import Page, expect

from tests.suites.e2e.voice_helpers import warm_mic_for_gesture
from tests.utils import container_files
from tests.utils.gate_marker import GateMarker
from tests.utils.ramp_clips import (
    SOURCE_BUFFER_SAMPLES,
    STARTUP_WINDOW_SAMPLES,
    decode_pcm,
    locate_with_whole_buffer_inserts,
    ramp_wav,
    read_ramp,
)
from tests.utils.source_delivery_witness import (
    SourceDeliveryVerdict,
    declare_void_stimulus,
)

pytestmark = pytest.mark.e2e

_RATE: Final = 16_000
_RAMP_SAMPLES: Final = 32_000
_CONNECT_CEILING_MS: Final = 120_000
_DUMP_CEILING_SECONDS: Final = 120.0
_MAX_REPORTED_INSERT_SAMPLES: Final = 2 * SOURCE_BUFFER_SAMPLES
_VOID_STIMULUS_DIR: Final = Path(__file__).parents[3] / ".e2e-tmp" / "void-stimulus"


class _WaitUntil(Protocol):
    def __call__(self, predicate: Callable[[], bool], timeout: float = 3.0) -> None: ...


_STALL_PROBE: Final = r"""
(() => {
  const RATE = 16000;
  const SOURCE_SAMPLES = 32000;
  const WITNESS_CAPACITY = 96000;
  const BLOCK_SAMPLES = RATE / 100;
  const STALL_AT_SAMPLE = 70 * BLOCK_SAMPLES;
  const context = new OfflineAudioContext(1, 1, RATE);
  const track = new MediaStreamTrackGenerator({kind: "audio"});
  const writer = track.writable.getWriter();
  const stream = new MediaStream([track]);
  const witnessPcm = new Int16Array(WITNESS_CAPACITY);
  const witness = {
    totalSamples: 0,
    writeAt: 0,
    frames: 0,
    formats: [],
    sampleRates: [],
    rampMatched: 0,
    mismatch: null,
    error: null,
    rampFirstTimestampUs: null,
    rampFirstReadEpochMs: null,
  };
  const probe = {
    gumCalls: 0,
    prepared: false,
    sourceSamples: SOURCE_SAMPLES,
    sent: [],
    run: null,
    witness,
    captureRuns: [],
  };
  window.__stallProbe = probe;
  probe.terminals = [];
  const NativeWorker = window.Worker;
  window.Worker = new Proxy(NativeWorker, {
    construct(target, args) {
      const worker = Reflect.construct(target, args, target);
      if (String(args[0]).includes("/capture-v62/mic-capture-worker.js")) {
        worker.addEventListener("message", ({data}) => {
          const effect = data?.effect;
          if (["draft", "not-recorded", "refused", "discarded", "publication"].includes(effect?.type)) {
            const {id, type, reason, rate, first, end, continuity} = effect;
            probe.terminals.push({id, type, reason, rate, first, end, continuity});
          }
        });
      }
      return worker;
    },
  });
  // The app's own report of where each run started; read, never judged.
  window.addEventListener("therapy:capture-run", (event) => {
    if (probe.captureRuns.length < 16) probe.captureRuns.push(event.detail);
  });

  const remember = (values, value, limit = 8) => {
    if (!values.includes(value) && values.length < limit) values.push(value);
  };
  const quantize = (sample) => {
    const value = Math.max(-1, Math.min(1, sample));
    const pcm = new Int16Array(1);
    pcm[0] = value < 0 ? value * 0x8000 : value * 0x7fff;
    return pcm[0];
  };
  const keepWitnessSample = (sample, timestampUs) => {
    witnessPcm[witness.writeAt] = sample;
    witness.writeAt = (witness.writeAt + 1) % WITNESS_CAPACITY;
    witness.totalSamples += 1;
    if (witness.mismatch !== null || witness.rampMatched === SOURCE_SAMPLES) return;
    if (witness.rampMatched === 0 && sample !== -1) return;
    if (witness.rampMatched === 0) {
      // Where the ramp's first sample sits on the track's own clock, and when
      // this page read it: a stimulus stamped before the press shows here.
      witness.rampFirstTimestampUs = timestampUs;
      witness.rampFirstReadEpochMs = performance.timeOrigin + performance.now();
    }
    const expected = -(1 + witness.rampMatched);
    if (sample === expected) witness.rampMatched += 1;
    else witness.mismatch = {
      sourceIndex: witness.rampMatched,
      expected,
      observed: sample,
    };
  };

  const processor = new MediaStreamTrackProcessor({ track, maxBufferSize: 1000 });
  const reader = processor.readable.getReader();
  void (async () => {
    try {
      while (true) {
        const { value: frame, done } = await reader.read();
        if (done) break;
        try {
          remember(witness.formats, frame.format || null);
          remember(witness.sampleRates, frame.sampleRate || null);
          witness.frames += 1;
          const channel = new Float32Array(frame.numberOfFrames);
          frame.copyTo(channel, { planeIndex: 0, format: "f32-planar" });
          for (let index = 0; index < channel.length; index += 1) {
            keepWitnessSample(
              quantize(channel[index]),
              frame.timestamp + (index * 1e6) / (frame.sampleRate || RATE),
            );
          }
        } finally {
          frame.close();
        }
      }
    } catch (error) {
      witness.error = `${error?.name || "Error"}: ${error?.message || error}`;
    }
  })();

  navigator.mediaDevices.getUserMedia = async () => {
    probe.gumCalls += 1;
    return stream;
  };

  const nativeSend = RTCDataChannel.prototype.send;
  RTCDataChannel.prototype.send = function (data) {
    try {
      const message = typeof data === "string" ? JSON.parse(data) : null;
      if (message?.type === "audio_turn" && probe.sent.length < 256) {
        probe.sent.push({
          phase: String(message.phase || "").slice(0, 16),
          turnId: typeof message.turn_id === "string"
            ? message.turn_id.slice(0, 256)
            : null,
        });
      }
    } catch {}
    return Reflect.apply(nativeSend, this, [data]);
  };

  const pointer = (target, type, buttons) => {
    const box = target.getBoundingClientRect();
    target.dispatchEvent(new PointerEvent(type, {
      bubbles: true,
      cancelable: true,
      pointerId: 71,
      pointerType: "mouse",
      isPrimary: true,
      button: 0,
      buttons,
      clientX: box.left + box.width / 2,
      clientY: box.top + box.height / 2,
    }));
  };
  const delay = (milliseconds) => new Promise(
    (resolve) => setTimeout(resolve, milliseconds),
  );

  let source = null;
  let startRamp = null;
  window.__stallPrepare = async (encodedWav) => {
    const bytes = Uint8Array.from(atob(encodedWav), (value) => value.charCodeAt(0));
    const decoded = await context.decodeAudioData(bytes.buffer);
    if (decoded.sampleRate !== RATE || decoded.numberOfChannels !== 1
        || decoded.length !== SOURCE_SAMPLES) {
      throw new Error(
        `unexpected ramp format ${decoded.sampleRate}/${decoded.numberOfChannels}/${decoded.length}`,
      );
    }
    source = decoded.getChannelData(0);
    probe.prepared = true;
    return {
      contextState: context.state,
      rate: decoded.sampleRate,
      samples: decoded.length,
      trackState: track.readyState,
    };
  };

  window.__stallResumeInput = () => {
    const silence = new Float32Array(BLOCK_SAMPLES);
    let timestamp = Math.round(performance.now() * 1000);
    let sourceIndex = null;
    let writeAt = performance.now();
    void (async () => {
      while (track.readyState === "live") {
        const request = startRamp;
        const run = probe.run;
        if (request && sourceIndex === null && run) {
          sourceIndex = 0;
          run.sourceStartWallMs = performance.now();
          run.sourceStartContextTime = timestamp / 1e6;
        }
        if (request && sourceIndex === STALL_AT_SAMPLE && run) {
          run.suspendRequestedAtMs = performance.now();
          run.suspendedAtMs = run.suspendRequestedAtMs;
          run.stallSourceIndex = sourceIndex;
          // Withhold delivery while the source sample clock stays contiguous.
          await delay(200);
          run.resumedAtMs = performance.now();
          writeAt = run.resumedAtMs;
        }
        const data = request && sourceIndex < SOURCE_SAMPLES
          ? source.subarray(sourceIndex, sourceIndex + BLOCK_SAMPLES) : silence;
        const frame = new AudioData({
          format: "f32-planar", sampleRate: RATE, numberOfFrames: BLOCK_SAMPLES,
          numberOfChannels: 1, timestamp, data,
        });
        try {
          await writer.write(frame);
        } finally {
          frame.close();
        }
        timestamp += 10_000;
        if (request && sourceIndex < SOURCE_SAMPLES) {
          sourceIndex += BLOCK_SAMPLES;
          if (sourceIndex === SOURCE_SAMPLES) request.resolve();
        }
        writeAt += 10;
        await delay(Math.max(0, writeAt - performance.now()));
      }
    })().catch(error => { witness.error = String(error); startRamp?.reject(error); });
  };

  window.__stallRun = async () => {
    if (!probe.prepared || !source) throw new Error("stall source was not prepared");
    const mic = document.getElementById("mic");
    if (!mic) throw new Error("the shipped microphone control is missing");
    const run = {
      sentStart: probe.sent.length,
      sourceStartWallMs: null,
      sourceStartContextTime: null,
      suspendRequestedAtMs: null,
      suspendedAtMs: null,
      resumedAtMs: null,
      stallSourceIndex: null,
      pointerUpAtMs: null,
      complete: false,
    };
    probe.run = run;
    run.pressEpochMs = performance.timeOrigin + performance.now();
    run.captureSourcePresentAtPress = typeof captureSource !== "undefined"
      && captureSource !== null;
    pointer(mic, "pointerdown", 1);
    run.captureKindAtPress = window.__therapyCaptureKind ?? null;

    await new Promise((resolve, reject) => { startRamp = {resolve, reject}; });
    await delay(300);
    pointer(mic, "pointerup", 0);
    run.pointerUpAtMs = performance.now();
    run.complete = true;
    return { ...run };
  };

  window.__stallSnapshot = () => {
    const keptSamples = Math.min(witness.totalSamples, WITNESS_CAPACITY);
    const discardedSamples = witness.totalSamples - keptSamples;
    const start = witness.totalSamples <= WITNESS_CAPACITY ? 0 : witness.writeAt;
    const pcm = Array.from(
      { length: keptSamples },
      (_, index) => witnessPcm[(start + index) % WITNESS_CAPACITY],
    );
    const sent = probe.run ? probe.sent.slice(probe.run.sentStart) : [];
    return {
      gumCalls: probe.gumCalls,
      run: probe.run ? { ...probe.run } : null,
      sent,
      turnIds: [...new Set(sent.map((message) => message.turnId).filter(Boolean))],
      witness: {
        pcm,
        totalSamples: witness.totalSamples,
        keptSamples,
        discardedSamples,
        frames: witness.frames,
        formats: [...witness.formats],
        sampleRates: [...witness.sampleRates],
        rampMatched: witness.rampMatched,
        mismatch: witness.mismatch,
        error: witness.error,
        trackState: track.readyState,
        rampFirstTimestampUs: witness.rampFirstTimestampUs,
        rampFirstReadEpochMs: witness.rampFirstReadEpochMs,
      },
    };
  };
})();
"""


def _json_line(prefix: str, payload: dict[str, object]) -> None:
    print(
        prefix + json.dumps(payload, sort_keys=True, separators=(",", ":")),
        flush=True,
    )


def _read_wav(path: Path) -> tuple[tuple[int, int, int], list[int]]:
    """Return the WAV format and PCM16 samples."""
    with wave.open(io.BytesIO(container_files.read_bytes(path)), "rb") as source:
        wav_format = (
            source.getnchannels(),
            source.getsampwidth(),
            source.getframerate(),
        )
        frames = source.readframes(source.getnframes())
    encoded = base64.b64encode(frames).decode("ascii")
    return wav_format, decode_pcm(encoded)


def _ramp_pcm(encoded_wav: str) -> list[int]:
    """Decode the exact WAV supplied to the page into PCM16 samples."""
    with wave.open(io.BytesIO(base64.b64decode(encoded_wav)), "rb") as source:
        frames = source.readframes(source.getnframes())
    return decode_pcm(base64.b64encode(frames).decode("ascii"))


@pytest.mark.browser_process_isolated
def test_a_stalled_microphone_delivery_loses_nothing(
    webrtc_page: Page,
    exact_audio_server: str,
    exact_audio_server_held_turn_dump_dir: Path,
    wait_until: _WaitUntil,
) -> None:
    """Observation window: pointerdown through the held turn's durable dump.

    Native capture must store the entire ramp without inserting silence
    during the 200 ms delivery stall.
    """
    page = webrtc_page
    encoded_ramp = ramp_wav(_RAMP_SAMPLES, 0)
    expected_pcm = _ramp_pcm(encoded_ramp)
    page.add_init_script(_STALL_PROBE)
    page.goto(f"{exact_audio_server}/")
    prepared = cast(
        "dict[str, object]",
        page.evaluate("wav => window.__stallPrepare(wav)", encoded_ramp),
    )
    assert prepared.get("contextState") in {"running", "suspended"}
    assert prepared.get("rate") == _RATE
    assert prepared.get("samples") == _RAMP_SAMPLES
    assert prepared.get("trackState") == "live"

    history = page.locator("#history")
    if history.is_visible():
        history.click()
    page.locator("#session-new").click()
    expect(page.locator("#status")).to_have_text(
        "listening", timeout=_CONNECT_CEILING_MS
    )
    page.evaluate("() => window.__stallResumeInput()")
    warm_mic_for_gesture(page)
    page.wait_for_function(
        """() => window.__stallProbe.gumCalls > 0
          && !document.getElementById("mic")?.disabled""",
        timeout=_CONNECT_CEILING_MS,
    )

    # The carrier's subject is a press on a microphone already being read: the
    # app's processor must exist before the press, as the DOM lane reads it.
    page.wait_for_function(
        """() => typeof captureGraph !== "undefined"
          && captureGraph?.kind === "mstp" && captureSource !== null""",
        timeout=_CONNECT_CEILING_MS,
    )

    page.evaluate("() => window.__stallRun()")
    snapshot = cast(
        "dict[str, object]", page.evaluate("() => window.__stallSnapshot()")
    )
    # The 2026-10-30 ruling keeps the drop and insert tolerances for the
    # AudioWorklet fallback only; on Chromium the track processor must be exact.
    # Read at the press, which names the producer that recorded, and at the end.
    capture_kind = cast("dict[str, object]", snapshot["run"]).get("captureKindAtPress")
    capture_kind_at_end = page.evaluate("() => window.__therapyCaptureKind")
    witness = cast("dict[str, object]", snapshot["witness"])
    witness_pcm = cast("list[int]", witness["pcm"])
    witness_reading = read_ramp(witness_pcm, _RAMP_SAMPLES, _RAMP_SAMPLES, 0)
    witness_segments = witness_reading["segments"]
    full_ramp_segments = [
        segment
        for segment in witness_segments
        if segment["kind"] == "ramp"
        and segment["source_index"] == 0
        and segment["length"] == _RAMP_SAMPLES
    ]
    witness_passed = (
        len(full_ramp_segments) == 1
        and witness.get("rampMatched") == _RAMP_SAMPLES
        and witness.get("mismatch") is None
        and witness.get("error") is None
        and witness.get("trackState") == "live"
        and witness.get("formats") == ["f32-planar"]
        and witness.get("sampleRates") == [_RATE]
    )
    witness_payload: dict[str, object] = {
        "discarded_samples": witness.get("discardedSamples"),
        "formats": witness.get("formats"),
        "frames": witness.get("frames"),
        "full_ramp_segments": full_ramp_segments,
        "kept_samples": witness.get("keptSamples"),
        "mismatch": witness.get("mismatch"),
        "passed": witness_passed,
        "ramp_matched": witness.get("rampMatched"),
        "sample_rates": witness.get("sampleRates"),
        "segments": witness_segments,
        "total_samples": witness.get("totalSamples"),
        "track_state": witness.get("trackState"),
        "witness_error": witness.get("error"),
    }
    _json_line("STALL_WITNESS ", witness_payload)
    if not witness_passed:
        node_id = os.environ.get("PYTEST_CURRENT_TEST", "unknown-e2e-node").rsplit(
            " (", 1
        )[0]
        declare_void_stimulus(
            node_id,
            SourceDeliveryVerdict(True, "stalled_ramp_not_delivered", witness_payload),
            _VOID_STIMULUS_DIR,
            pending={},
            explains={},
        )

    run = cast("dict[str, object]", snapshot["run"])
    source_start_ms = cast("float", run["sourceStartWallMs"])
    suspend_requested_ms = cast("float", run["suspendRequestedAtMs"])
    suspended_ms = cast("float", run["suspendedAtMs"])
    resumed_ms = cast("float", run["resumedAtMs"])
    stall_source_index = cast("int", run["stallSourceIndex"])
    suspended_for_ms = resumed_ms - suspended_ms
    mechanism_passed = (
        suspended_for_ms >= 150
        and 4_000 <= stall_source_index <= 28_000
        and run.get("complete") is True
    )
    mechanism_payload: dict[str, object] = {
        "passed": mechanism_passed,
        "resume_at_ms": resumed_ms,
        "source_start_context_time": run.get("sourceStartContextTime"),
        "source_start_ms": source_start_ms,
        "stall_requested_after_start_ms": suspend_requested_ms - source_start_ms,
        "stall_source_index": stall_source_index,
        "suspend_requested_at_ms": suspend_requested_ms,
        "suspended_at_ms": suspended_ms,
        "suspended_for_ms": suspended_for_ms,
    }
    _json_line("STALL_MECHANISM ", mechanism_payload)
    assert mechanism_passed, (
        f"the delivery stall was not exercised: {mechanism_payload}"
    )

    turn_ids = cast("list[str]", snapshot["turnIds"])
    assert len(turn_ids) == 1, f"expected one outgoing held turn, got {turn_ids!r}"
    turn_id = turn_ids[0]
    page.wait_for_function(
        "(id) => window.__stallProbe.terminals.some(effect => effect.id === id)",
        arg=turn_id,
        timeout=20_000,
    )
    terminals = page.evaluate("() => window.__stallProbe.terminals")
    frame_marks = page.evaluate(
        "() => performance.getEntriesByName('capture.frame_mapping').map(mark => mark.detail)"
    )
    assert any(
        terminal["id"] == turn_id and terminal["type"] == "publication"
        for terminal in terminals
    ), f"the held turn never published its PCM: {terminals!r}, frame marks {frame_marks!r}"
    dump_token = hashlib.sha256(turn_id.encode("utf-8")).hexdigest()
    pattern = f"held-{dump_token}-*.wav"
    wait_until(
        lambda: any(exact_audio_server_held_turn_dump_dir.glob(pattern)),
        _DUMP_CEILING_SECONDS,
    )
    dump_paths = sorted(exact_audio_server_held_turn_dump_dir.glob(pattern))
    assert len(dump_paths) == 1, (
        f"expected one durable dump for {turn_id!r}, got {dump_paths!r}"
    )
    _json_line(
        "STALL_CAPTURE_RUN ",
        {
            "capture_runs": page.evaluate("() => window.__stallProbe.captureRuns"),
            "capture_source_present_at_press": run.get("captureSourcePresentAtPress"),
            "press_epoch_ms": run.get("pressEpochMs"),
            "witness_ramp_first_read_epoch_ms": witness.get("rampFirstReadEpochMs"),
            "witness_ramp_first_timestamp_us": witness.get("rampFirstTimestampUs"),
        },
    )
    wav_format, server_pcm = _read_wav(dump_paths[0])
    server_reading = read_ramp(server_pcm, _RAMP_SAMPLES, _RAMP_SAMPLES, 0)
    prefix_lost = server_reading["prefix_lost"]
    judged_source = (
        expected_pcm[prefix_lost:]
        if isinstance(prefix_lost, int) and not isinstance(prefix_lost, bool)
        else expected_pcm
    )
    location = locate_with_whole_buffer_inserts(server_pcm, judged_source)
    drops_after_startup = all(
        int(drop.rsplit("@", 1)[1]) > STARTUP_WINDOW_SAMPLES
        for drop in location["drops"]
    )
    zero_runs_over_bound = [
        stall
        for stall in server_reading["a_stalls"]
        if int(stall.split("@", 1)[0]) > _MAX_REPORTED_INSERT_SAMPLES
    ]
    server_passed = (
        capture_kind == "mstp"
        and capture_kind_at_end == capture_kind
        and wav_format == (1, 2, _RATE)
        and prefix_lost == 0
        and not isinstance(prefix_lost, bool)
        and location["location"] >= 0
        and location["mismatch"] is None
        and not location["drops"]
        and not location["inserts"]
        and not server_reading["a_stalls"]
    )
    server_payload: dict[str, object] = {
        "capture_kind": capture_kind,
        "capture_kind_at_end": capture_kind_at_end,
        "drops": location["drops"],
        "dump": dump_paths[0].name,
        "format": {
            "channels": wav_format[0],
            "rate": wav_format[2],
            "sample_width": wav_format[1],
        },
        "inserts": location["inserts"],
        "matcher_location": location["location"],
        "matcher_mismatch": location["mismatch"],
        "passed": server_passed,
        "prefix_lost": prefix_lost,
        "reddening": {
            "capture_kind_required": "mstp",
            "drops_allowed": 0,
            "inserts_allowed": 0,
            "interior_zero_runs": server_reading["a_stalls"],
            "prefix_lost_allowed": 0,
            "worklet_era_drop_bound_samples": SOURCE_BUFFER_SAMPLES,
            "worklet_era_drops_after_startup": drops_after_startup,
            "worklet_era_zero_run_bound_samples": _MAX_REPORTED_INSERT_SAMPLES,
            "worklet_era_zero_runs_over_bound": zero_runs_over_bound,
        },
        "samples": len(server_pcm),
        "segments": server_reading["segments"],
    }
    _json_line("STALL_SERVER_PCM ", server_payload)
    gate = GateMarker(
        "AC-1",
        "a-stalled-microphone-delivery-loses-nothing",
        start="pointerdown on the shipped microphone control",
        end="the held turn's durable dump is read back",
        turn_id=turn_id,
        dump=dump_paths[0].name,
    )
    gate.measured.update(
        capture_kind=capture_kind,
        capture_kind_at_end=capture_kind_at_end,
        format=wav_format,
        prefix_lost=prefix_lost,
        drops=location["drops"],
        inserts=location["inserts"],
        interior_zero_runs=server_reading["a_stalls"],
        matcher_mismatch=location["mismatch"],
        stall_source_index=stall_source_index,
        suspended_for_ms=suspended_for_ms,
    )
    gate.record({"server_received_exactly_what_was_spoken": server_passed})
    assert server_passed, (
        "the server did not receive exactly what was spoken across the stall: "
        f"{server_payload}"
    )
    gate.emit()
