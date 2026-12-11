"""Browser contract: toggling ``track.enabled`` on a connected source keeps time.

AC-1 RCA diagnostic, not a binding oracle. The shipped worklet records whatever a
``MediaStreamAudioSourceNode`` renders; if a disabled→enabled transition renders a
timeline discontinuity instead of time-preserving silence, a mid-capture toggle
loses samples. One capture context renders the toggled track and an always-enabled
clone side by side, so every render frame has a same-clock reference.
"""

from __future__ import annotations

import base64
import json
from collections.abc import Callable
from pathlib import Path
from typing import Final, Literal, cast

import pytest
from playwright.sync_api import Page, Route

from tests.utils.track_toggle_timeline import (
    MAX_INSERTED_BUFFERS,
    TimelineSummary,
    infer_intentional_mute_span,
    source_sequence,
    summarize_track_toggle_timeline,
)

pytestmark = pytest.mark.dom

Arm = Literal["control", "toggle_after_attach", "disabled_at_attach"]

_ARTIFACT_ROOT: Final = Path(__file__).parents[3] / ".e2e-tmp"
_SOURCE_SAMPLES: Final = 48_000
_SOURCE: Final = source_sequence(_SOURCE_SAMPLES)
_WAIT_MS: Final = 15_000

_PROBE: Final = r"""
(() => {
  const RATE = 16000;
  const SOURCE_SAMPLES = 48000;
  const START_AFTER_QUANTA = 8;
  const DISABLE_AFTER_REF = 8000;
  const DISABLED_REF = 3200;
  const DRAIN_QUANTA = 64;
  const WORKLET = `
    class DualRecorder extends AudioWorkletProcessor {
      process(inputs) {
        const a = inputs[0]?.[0];
        const b = inputs[1]?.[0];
        const n = (a || b)?.length || 128;
        const pa = new Int16Array(n);
        const pb = new Int16Array(n);
        // Same float->int16 rule as the shipped MicCaptureProcessor.
        const put = (src, dst) => {
          if (!src) return;
          for (let i = 0; i < n; i += 1) {
            const s = Math.max(-1, Math.min(1, src[i]));
            dst[i] = s < 0 ? s * 0x8000 : s * 0x7fff;
          }
        };
        put(a, pa);
        put(b, pb);
        this.port.postMessage(
          { frame: currentFrame, hasA: Boolean(a), hasB: Boolean(b), a: pa, b: pb },
          [pa.buffer, pb.buffer],
        );
        return true;
      }
    }
    registerProcessor("dual-recorder", DualRecorder);
  `;
  const probe = { done: false, error: null, events: [], result: null };
  window.__trackToggleProbe = probe;

  const encode = (chunks, total) => {
    const all = new Int16Array(total);
    let offset = 0;
    for (const chunk of chunks) { all.set(chunk, offset); offset += chunk.length; }
    const bytes = new Uint8Array(all.buffer);
    let text = "";
    for (let i = 0; i < bytes.length; i += 0x8000) {
      text += String.fromCharCode(...bytes.subarray(i, i + 0x8000));
    }
    return btoa(text);
  };

  window.__runTrackToggleProbe = async (arm) => {
    const source = new AudioContext({ sampleRate: RATE });
    const capture = new AudioContext({ sampleRate: RATE });
    await source.resume();
    await capture.resume();
    const destination = source.createMediaStreamDestination();
    const buffer = source.createBuffer(1, SOURCE_SAMPLES, RATE);
    const data = buffer.getChannelData(0);
    // Every Int16 value is nonzero and unique, so each sample identifies its position.
    for (let i = 0; i < SOURCE_SAMPLES; i += 1) {
      const value = i < 0x8000 ? -(i + 1) : i - 0x7fff;
      data[i] = value < 0 ? value / 0x8000 : (value + 0.25) / 0x7fff;
    }
    const player = source.createBufferSource();
    player.buffer = buffer;
    player.connect(destination);
    // Keep the destination rendering after the clip ends so both sinks drain.
    const keepalive = source.createConstantSource();
    const mute = source.createGain();
    mute.gain.value = 0;
    keepalive.connect(mute).connect(destination);
    keepalive.start();
    const track = destination.stream.getAudioTracks()[0];
    const reference = track.clone();
    const url = URL.createObjectURL(new Blob([WORKLET], { type: "application/javascript" }));
    await capture.audioWorklet.addModule(url);
    const node = new AudioWorkletNode(capture, "dual-recorder", {
      numberOfInputs: 2, numberOfOutputs: 1, outputChannelCount: [1],
    });
    const mark = (kind, frame) => probe.events.push({ kind, frame, enabled: track.enabled });
    if (arm === "disabled_at_attach") { track.enabled = false; mark("disable", null); }
    const toggled = capture.createMediaStreamSource(new MediaStream([track]));
    const always = capture.createMediaStreamSource(new MediaStream([reference]));
    toggled.connect(node, 0, 0);
    always.connect(node, 0, 1);
    node.connect(capture.destination);

    const a = [];
    const b = [];
    const frames = [];
    let total = 0;
    let quanta = 0;
    // Counted only once the source plays: before that no source sample exists,
    // and graph start-up can deliver an input-less quantum (frame 128, 2026-11-02).
    let missingA = 0;
    let missingB = 0;
    let missingABeforeSource = 0;
    let missingBBeforeSource = 0;
    let refNonzero = 0;
    let started = false;
    let disabled = arm === "disabled_at_attach";
    let reenabled = false;
    let ended = false;
    let drained = 0;
    player.onended = () => { ended = true; mark("source_end", null); };
    node.port.onmessage = (event) => {
      if (probe.done) return;
      const m = event.data;
      a.push(m.a); b.push(m.b); frames.push(m.frame);
      total += m.a.length; quanta += 1;
      if (!m.hasA) { if (started) missingA += 1; else missingABeforeSource += 1; }
      if (!m.hasB) { if (started) missingB += 1; else missingBBeforeSource += 1; }
      for (const v of m.b) if (v !== 0) refNonzero += 1;
      if (!started && quanta >= START_AFTER_QUANTA) {
        started = true; player.start(); mark("source_start", m.frame);
      }
      if (arm === "toggle_after_attach" && !disabled && refNonzero >= DISABLE_AFTER_REF) {
        disabled = true; track.enabled = false; mark("disable", m.frame);
      }
      const reenableAt = arm === "toggle_after_attach"
        ? DISABLE_AFTER_REF + DISABLED_REF : DISABLED_REF;
      if (arm !== "control" && disabled && !reenabled && refNonzero >= reenableAt) {
        reenabled = true; track.enabled = true; mark("enable", m.frame);
      }
      if (ended) drained += 1;
      if (drained < DRAIN_QUANTA) return;
      probe.result = {
        arm, rate: capture.sampleRate, total, quanta, missingA, missingB,
        missingABeforeSource, missingBBeforeSource,
        frames, a: encode(a, total), b: encode(b, total),
      };
      probe.done = true;
      node.port.onmessage = null;
      void source.close();
      void capture.close();
    };
  };
})();
"""


class _Summary(TimelineSummary):
    arm: str
    rate: int
    total: int
    frame_gap_detail: list[list[int]]
    span_frame_gaps: int
    missing_a_quanta: int
    missing_b_quanta: int
    missing_a_quanta_before_source: int
    missing_b_quanta_before_source: int
    events: list[dict[str, object]]


def _pcm(encoded: object) -> list[int]:
    if not isinstance(encoded, str):
        raise AssertionError("probe PCM is not base64 text")
    raw = base64.b64decode(encoded)
    return [
        int.from_bytes(raw[i : i + 2], "little", signed=True)
        for i in range(0, len(raw), 2)
    ]


def _summarize(result: dict[str, object], events: list[dict[str, object]]) -> _Summary:
    a = _pcm(result["a"])
    b = _pcm(result["b"])
    assert len(a) == len(b), (len(a), len(b))
    frames = cast("list[int]", result["frames"])
    gaps = [
        [128 * (k + 1), cur - prev]
        for k, (prev, cur) in enumerate(zip(frames, frames[1:], strict=False))
        if cur - prev != 128
    ]
    arm = str(result["arm"])
    timeline = summarize_track_toggle_timeline(
        a=a,
        b=b,
        source=_SOURCE,
        arm=arm,
        intentional_mute_span=infer_intentional_mute_span(a=a, source=_SOURCE, arm=arm),
    )
    return {
        **timeline,
        "arm": arm,
        "rate": cast("int", result["rate"]),
        "total": len(a),
        "frame_gap_detail": gaps[:8],
        "span_frame_gaps": sum(
            1 for position, _ in gaps if position > timeline["ref_onset"]
        ),
        "missing_a_quanta": cast("int", result["missingA"]),
        "missing_b_quanta": cast("int", result["missingB"]),
        "missing_a_quanta_before_source": cast("int", result["missingABeforeSource"]),
        "missing_b_quanta_before_source": cast("int", result["missingBBeforeSource"]),
        "events": events,
    }


def _trusted_page(load_ui: Callable[..., Page]) -> Page:
    page = load_ui()

    def serve(route: Route) -> None:
        route.fulfill(
            status=200, content_type="text/html", body="<!doctype html><title>t</title>"
        )

    page.route("http://localhost/**", serve)
    page.add_init_script(_PROBE)
    page.goto("http://localhost/")
    assert page.evaluate("() => window.isSecureContext") is True
    return page


@pytest.mark.parametrize(
    "arm", ["control", "toggle_after_attach", "disabled_at_attach"]
)
def test_track_enable_preserves_capture_timeline(
    load_ui: Callable[..., Page],
    arm: Arm,
) -> None:
    """A toggled track renders time-preserving silence, never a source-index jump."""
    page = _trusted_page(load_ui)
    page.evaluate("(arm) => window.__runTrackToggleProbe(arm)", arm)
    page.wait_for_function("() => window.__trackToggleProbe.done", timeout=_WAIT_MS)
    probe = cast("dict[str, object]", page.evaluate("() => window.__trackToggleProbe"))
    # Raw PCM before any assertion: an intermittent red must leave its full sequences.
    _ARTIFACT_ROOT.mkdir(exist_ok=True)
    (_ARTIFACT_ROOT / f"track-toggle-raw-{arm}.json").write_text(
        json.dumps(probe), encoding="utf-8"
    )
    assert probe["error"] is None, probe["error"]
    result = cast("dict[str, object]", probe["result"])
    summary = _summarize(result, cast("list[dict[str, object]]", probe["events"]))
    (_ARTIFACT_ROOT / f"track-toggle-timeline-{arm}.json").write_text(
        json.dumps(summary, indent=2),
        encoding="utf-8",
    )
    print("TRACK_TOGGLE_TIMELINE " + json.dumps(summary, separators=(",", ":")))

    assert summary["rate"] == 16_000, summary
    assert summary["span_frame_gaps"] == 0, summary
    assert summary["missing_a_quanta"] == 0, summary
    assert summary["missing_b_quanta"] == 0, summary
    assert summary["reference_exact_after_ruled_underruns"], summary
    assert summary["a_has_no_unclassified_breaks"], summary
    assert not summary["ambiguous_reference_during_toggle"], summary
    assert summary["sink_underrun_buffers"] <= MAX_INSERTED_BUFFERS, summary
