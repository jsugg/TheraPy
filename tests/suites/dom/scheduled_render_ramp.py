from __future__ import annotations

import json
import math
from itertools import pairwise
from typing import TypedDict, cast

import numpy as np

from tests.suites.dom.harness import AppHarness
from tests.suites.dom.ramp_microphone import RAMP_IN_THE_CAPTURE_CONTEXT, RATE
from tests.suites.dom.render_relay import RENDER_RELAY, render_sources

DEVICE_RATES = (RATE, 44_100, 48_000)
RAMP_PERIOD = 32_000
DEVICE_RAMP_PERIOD = 64
DEVICE_RAMP_STEP = 256

_DEVICE_RATE = """(() => {
  const Platform = AudioContext;
  window.AudioContext = class extends Platform {
    constructor(options) { super({sampleRate: DEVICE_RATE, ...options}); }
  };
})();"""

_RENDER_CONTEXTS = """const captureContexts = new WeakSet();
const Worklet = AudioWorkletNode;
window.AudioWorkletNode = class extends Worklet {
  constructor(context, name, options) {
    super(context, name, options);
    if (name === 'capture-render') captureContexts.add(context);
  }
};"""


class InputAudibility(TypedDict):
    first: int
    through: int
    edges: list[tuple[int, bool]]
    requested: list[tuple[int, bool]]
    gaps: list[tuple[int, int]]
    staleStamps: int


_INPUT_AUDIBILITY_PROCESSOR = """
class FixtureAudibility extends AudioWorkletProcessor {
  first = null;
  through = null;
  audible = false;
  edges = [];
  gaps = [];
  staleStamps = 0;
  quanta = 0;

  report() {
    this.port.postMessage({first: this.first, through: this.through, edges: this.edges,
      gaps: this.gaps, staleStamps: this.staleStamps});
    this.edges = [];
    this.gaps = [];
    this.quanta = 0;
  }

  process(inputs, outputs) {
    const pcm = outputs[0][0];
    const input = inputs[0]?.[0];
    if (input) pcm.set(input);
    const stamp = currentFrame;
    let first = this.through ?? stamp;
    if (stamp < first) this.staleStamps++;
    if (stamp > first) {
      this.gaps.push([first, stamp]);
      first = stamp;
    }
    this.first ??= first;
    for (let i = 0; i < pcm.length; i++) {
      const audible = pcm[i] !== 0;
      if (audible !== this.audible) {
        this.edges.push([first + i, audible]);
        this.audible = audible;
      }
    }
    this.through = first + pcm.length;
    if (++this.quanta === 16 || this.edges.length) this.report();
    return true;
  }
}
registerProcessor("fixture-capture-audibility", FixtureAudibility);
"""

_INSTALL_INPUT_AUDIBILITY = """(() => {
  const add = AudioWorklet.prototype.addModule;
  const loaded = new WeakMap();
  AudioWorklet.prototype.addModule = function (...args) {
    let ready = loaded.get(this);
    if (!ready) {
      const url = URL.createObjectURL(new Blob([PROCESSOR], {type: "text/javascript"}));
      ready = Reflect.apply(add, this, [url]).finally(() => URL.revokeObjectURL(url));
      loaded.set(this, ready);
    }
    return Promise.all([Reflect.apply(add, this, args), ready]).then(([result]) => result);
  };
})();""".replace("PROCESSOR", json.dumps(_INPUT_AUDIBILITY_PROCESSOR))

_TAP_INPUT_GAIN = """const tap = new AudioWorkletNode(this, "fixture-capture-audibility", {
      numberOfInputs: 1, numberOfOutputs: 1, outputChannelCount: [1],
    });
    const witness = input.audibility = {first: null, through: null, edges: [],
      requested: [], gaps: [], staleStamps: 0};
    tap.port.onmessage = ({data}) => {
      witness.first = data.first;
      witness.through = data.through;
      witness.edges.push(...data.edges);
      witness.gaps.push(...data.gaps);
      witness.staleStamps = data.staleStamps;
    };
    node.connect(tap);
"""


def simulate_default_audio_rate(app: AppHarness, device_rate: int) -> None:
    app.page.add_init_script(_DEVICE_RATE.replace("DEVICE_RATE", str(device_rate)))


def observe_scheduled_render(
    app: AppHarness, device_rate: int, *, direct_mic: bool = False, tap_input: bool = False,
) -> None:
    simulate_default_audio_rate(app, device_rate)
    app.page.add_init_script(RENDER_RELAY)
    if not direct_mic:
        return
    source = RAMP_IN_THE_CAPTURE_CONTEXT
    changes = (
        ("this.sampleRate !== RATE", "!captureContexts.has(this)"),
        (
            "const buffer = context.createBuffer(1, samples, RATE);",
            """const rate = context.sampleRate;
    samples = Math.round(samples * rate / RATE);
    offset = Math.round(offset * rate / RATE);
    const buffer = context.createBuffer(1, samples, rate);""",
        ),
        (
            "-(base + 1 + i) / 32768",
            f"-((base + i) % {DEVICE_RAMP_PERIOD} + 1) * {DEVICE_RAMP_STEP} / 32768",
        ),
        (
            "source.start(0, offset / RATE);\n    input.startedAt = context.currentTime - offset / RATE;",
            """const start = Math.round(context.currentTime * rate) + 512;
    source.start(start / rate, offset / rate);
    input.scheduledRamp = {first: start - offset, end: start - offset + samples, base, rate};
    input.rampSource = source;
    input.startedAt = (start - offset) / rate;""",
        ),
    )
    if tap_input:
        app.page.add_init_script(_INSTALL_INPUT_AUDIBILITY)
        changes += (
            ("const gate = () => {", _TAP_INPUT_GAIN + "    const gate = () => {"),
            ("    return node;\n  };", "    return tap;\n  };"),
            (
                "node.gain.setValueAtTime(on ? 1 : 0, this.currentTime);",
                """const at = this.currentTime;
      node.gain.setValueAtTime(on ? 1 : 0, at);
      input.audibility.requested.push([Math.round(at * this.sampleRate), on]);""",
            ),
        )
    for old, new in changes:
        assert source.count(old) == 1, old
        source = source.replace(old, new)
    app.page.add_init_script(f"(() => {{\n{_RENDER_CONTEXTS}\n{source}\n}})();")


def input_audibility(app: AppHarness, first: int, end: int) -> InputAudibility:
    """The fixture's gain output, observed on its own render clock."""
    witness = cast("InputAudibility", app.page.wait_for_function(
        """end => {
          const witness = window.__rampMic.input?.audibility;
          return witness && witness.through >= end ? witness : null;
        }""",
        arg=end, timeout=8_000,
    ).json_value())
    assert witness["first"] <= first < end <= witness["through"], (first, end, witness)
    assert all(high <= first or end <= low for low, high in witness["gaps"]), (first, end, witness)
    return witness


def expected_wire_pcm(raw: list[int], rate: int) -> np.ndarray:
    if rate == RATE:
        return np.asarray(raw, dtype=np.int16)
    # Direct Blackman-windowed sinc convolution with unity DC gain and zero-padded edges.
    cutoff = 0.9 * (RATE / rate)
    radius = math.ceil(160 * rate / (9 * RATE))
    size = (len(raw) * RATE + rate // 2) // rate
    centers, phases = np.divmod(np.arange(size, dtype=np.int64) * rate, RATE)
    offsets = np.arange(1 - radius, radius + 1, dtype=np.int64)
    distances = offsets[None, :] - phases[:, None] / RATE
    angle = math.pi * (1 + distances / radius)
    kernel = cutoff * np.sinc(cutoff * distances) * (0.42 - 0.5 * np.cos(angle) + 0.08 * np.cos(2 * angle))
    kernel /= kernel.sum(axis=1)[:, None]
    padded = np.pad(np.asarray(raw, dtype=np.int16), radius)
    filtered = (padded[centers[:, None] + offsets[None, :] + radius] * kernel).sum(axis=1)
    return np.clip(np.floor(filtered + 0.5), -32768, 32767).astype(np.int16)


def assert_scheduled_render_pcm(
    app: AppHarness, pcm: list[int], cut: dict[str, int], schedule: dict[str, int],
    *, pool_dropped_frames: list[int] | None = None,
    following: tuple[dict[str, int], ...] = (),
    audibility: InputAudibility | None = None,
) -> tuple[int, int]:
    [source] = [stream for stream in render_sources(app) if stream["source"] == cut["source"]]
    first, end, rate = cut["first"], cut["end"], schedule["rate"]
    frames = cast("list[int]", source["frames"])
    lengths = cast("list[int]", source["lengths"])
    present = cast("list[int]", source["present"])
    raw = cast("list[int]", source["pcm"])
    assert len(raw) == sum(lengths)
    assert 0 <= first < end <= len(raw), (first, end, len(raw))
    positions = [
        frame + offset
        for frame, length in zip(frames, lengths, strict=True)
        for offset in range(length)
    ][first:end]
    present_samples = [
        value for value, length in zip(present, lengths, strict=True) for _ in range(length)
    ][first:end]
    start, stop = positions[0], positions[-1] + 1
    assert all(present_samples), cut
    missing = set(pool_dropped_frames or ())
    assert not any(schedule["first"] <= frame < schedule["end"] for frame in missing), schedule
    assert positions == [frame for frame in range(start, stop) if frame not in missing], (start, stop, cut)
    period, step = (RAMP_PERIOD, 1) if rate == RATE else (DEVICE_RAMP_PERIOD, DEVICE_RAMP_STEP)
    expected_raw = [0] * (stop - start)
    schedules = (schedule, *following)
    for previous, current in pairwise(schedules):
        assert previous["end"] <= current["first"], schedules
    for clip in schedules:
        assert clip["rate"] == rate, clip
        assert not any(clip["first"] <= frame < clip["end"] for frame in missing), clip
        low, high = max(start, clip["first"]), min(stop, clip["end"])
        if high > low:
            expected_raw[low - start : high - start] = [
                -((clip["base"] + frame - clip["first"]) % period + 1) * step
                for frame in range(low, high)
            ]
    if audibility is not None:
        assert audibility["first"] <= start < stop <= audibility["through"], audibility
        edges = [(audibility["first"], False), *audibility["edges"]]
        edges.append((audibility["through"], False))
        for (onset, audible), (endpoint, _) in pairwise(edges):
            low, high = max(start, onset), min(stop, endpoint)
            if not audible and high > low:
                expected_raw[low - start : high - start] = [0] * (high - low)
    expected_raw = [expected_raw[frame - start] for frame in positions]
    mismatch = next((i for i, (got, want) in enumerate(zip(raw[first:end], expected_raw, strict=True))
                     if got != want), None)
    assert mismatch is None, (
        "render input differs from its schedule", mismatch, start, stop, schedules, audibility,
        (raw[first + mismatch], expected_raw[mismatch]),
    )
    expected = expected_wire_pcm(expected_raw, rate)
    assert len(pcm) == len(expected), ("wire sample count", len(pcm), len(expected), start, stop, rate)
    error = np.abs(np.asarray(pcm, dtype=np.int32) - expected)
    worst = int(error.argmax())
    # One LSB allows floating-point summation and PCM rounding differences. Identity is exact.
    assert error[worst] <= (0 if rate == RATE else 1), (
        "wire PCM differs from scheduled input", worst, pcm[worst], int(expected[worst]), rate,
    )
    print("SCHEDULED_RENDER_PCM", rate, start, stop, len(pcm), int(error[worst]), flush=True)
    return start, stop
