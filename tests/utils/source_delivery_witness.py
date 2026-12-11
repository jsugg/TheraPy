"""Independent evidence that an in-page synthetic source rendered on schedule."""

from __future__ import annotations

import json
import math
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Final, Never, cast

# Re-exported: the shard runner's pin and this module's tests read it here.
from tests.utils.gate_void import VOID_STIMULUS_MARKER, declare_void

# Two tolerated 10 ms source buffers are not a source-delivery stall.
STALL_MS: Final[float] = 20.0
# A source stall within 100 ms of the monitor break can explain that break.
COLOCATION_FRAMES: Final[int] = 1_600

# This installer records source-context render time without touching app probes.
SOURCE_DELIVERY_WITNESS_JS: Final[str] = r"""
function installSourceDeliveryWitness(
  sourceContext, keepAliveInput, NativeAudioWorkletNode,
) {
  const processorCode = `
    const CAPACITY = 65536;
    class SourceDeliveryWitness extends AudioWorkletProcessor {
      constructor() {
        super();
        this.frames = new Float64Array(CAPACITY);
        this.wallMs = new Float64Array(CAPACITY);
        this.length = 0;
        this.overflow = false;
        this.port.onmessage = (event) => {
          if (event.data !== "snapshot") return;
          this.port.postMessage({
            frames: Array.from(this.frames.subarray(0, this.length)),
            wallMs: Array.from(this.wallMs.subarray(0, this.length)),
            overflow: this.overflow,
            quantum: 128,
          });
        };
      }

      process() {
        if (this.length < CAPACITY) {
          this.frames[this.length] = currentFrame;
          this.wallMs[this.length] = Date.now();
          this.length += 1;
        } else {
          this.overflow = true;
        }
        return true;
      }
    }
    registerProcessor("source-delivery-witness", SourceDeliveryWitness);
  `;
  let node = null;
  let sinkGain = null;
  const ready = (async () => {
    const moduleUrl = URL.createObjectURL(
      new Blob([processorCode], { type: "text/javascript" }),
    );
    try {
      await sourceContext.audioWorklet.addModule(moduleUrl);
    } finally {
      URL.revokeObjectURL(moduleUrl);
    }
    node = new NativeAudioWorkletNode(
      sourceContext,
      "source-delivery-witness",
      { numberOfInputs: 1, numberOfOutputs: 1, outputChannelCount: [1] },
    );
    sinkGain = sourceContext.createGain();
    sinkGain.gain.value = 0;
    keepAliveInput.connect(node);
    node.connect(sinkGain).connect(sourceContext.destination);
    node.port.start();
  })();
  return {
    ready,
    snapshot: async () => {
      await ready;
      return new Promise((resolve) => {
        node.port.addEventListener("message", (event) => resolve(event.data), {
          once: true,
        });
        node.port.postMessage("snapshot");
      });
    },
  };
}
window.installSourceDeliveryWitness = installSourceDeliveryWitness;
"""


@dataclass(frozen=True)
class SourceDeliveryVerdict:
    """Classification and bounded evidence from one source-delivery witness."""

    void: bool
    reason: str
    evidence: dict[str, object]


def _invalid_evidence(
    snapshot: Mapping[str, object], break_frame: int | None
) -> dict[str, object]:
    frames = snapshot.get("frames")
    overflow = snapshot.get("overflow")
    quanta_recorded = (
        len(cast("list[object]", frames)) if isinstance(frames, list) else 0
    )
    return {
        "break_frame": break_frame,
        "quanta_recorded": quanta_recorded,
        "overflow": overflow if isinstance(overflow, bool) else False,
        "nearest_stall": None,
        "stall_count": 0,
        "largest_late_ms": 0.0,
    }


def _numbers(value: object) -> list[int | float] | None:
    if not isinstance(value, list):
        return None
    values = cast("list[object]", value)
    if not all(
        isinstance(item, (int, float))
        and not isinstance(item, bool)
        and math.isfinite(item)
        for item in values
    ):
        return None
    return cast("list[int | float]", values)


def judge_source_delivery(
    snapshot: Mapping[str, object], *, rate: int, break_frame: int | None
) -> SourceDeliveryVerdict:
    """Judge whether a recorded source stall is colocated with a monitor break.

    Args:
        snapshot: Bounded worklet snapshot from the independent witness.
        rate: Source-context sample rate in frames per second.
        break_frame: Source frame corresponding to the monitor's break index.

    Returns:
        A non-raising verdict with bounded evidence, including invalid input.
    """
    frames = _numbers(snapshot.get("frames"))
    wall_ms = _numbers(snapshot.get("wallMs"))
    overflow = snapshot.get("overflow")
    quantum = snapshot.get("quantum")
    invalid = (
        frames is None
        or wall_ms is None
        or len(frames) != len(wall_ms)
        or not isinstance(overflow, bool)
        or not isinstance(quantum, int)
        or isinstance(quantum, bool)
        or quantum <= 0
        or isinstance(rate, bool)
        or rate <= 0
        or any(left > right for left, right in zip(frames, frames[1:], strict=False))
    )
    if invalid:
        return SourceDeliveryVerdict(
            void=False,
            reason="witness_invalid",
            evidence=_invalid_evidence(snapshot, break_frame),
        )
    assert frames is not None
    assert wall_ms is not None
    assert isinstance(overflow, bool)
    assert isinstance(quantum, int)
    assert not isinstance(quantum, bool)

    expected_gap_ms = quantum * 1_000 / rate
    stalls: list[dict[str, int | float]] = []
    for index in range(1, len(frames)):
        frame_delta = frames[index] - frames[index - 1]
        gap_ms = wall_ms[index] - wall_ms[index - 1]
        rendered_gap_ms = expected_gap_ms * (frame_delta / quantum)
        late_ms = gap_ms - rendered_gap_ms
        if gap_ms > rendered_gap_ms + STALL_MS:
            stalls.append(
                {
                    "at_frame": frames[index],
                    "gap_ms": gap_ms,
                    "late_ms": late_ms,
                }
            )

    nearest = (
        min(stalls, key=lambda stall: abs(stall["at_frame"] - break_frame))
        if stalls and break_frame is not None
        else None
    )
    evidence: dict[str, object] = {
        "break_frame": break_frame,
        "quanta_recorded": len(frames),
        "overflow": overflow,
        "nearest_stall": nearest,
        "stall_count": len(stalls),
        "largest_late_ms": max(
            (float(stall["late_ms"]) for stall in stalls), default=0.0
        ),
    }
    if break_frame is None:
        return SourceDeliveryVerdict(False, "no_break", evidence)
    if overflow and (not frames or frames[-1] < break_frame):
        return SourceDeliveryVerdict(False, "witness_overflow", evidence)
    if (
        nearest is not None
        and abs(nearest["at_frame"] - break_frame) <= COLOCATION_FRAMES
    ):
        return SourceDeliveryVerdict(True, "source_stalled_at_break", evidence)
    return SourceDeliveryVerdict(False, "no_stall_at_break", evidence)


def declare_void_stimulus(
    node_id: str,
    verdict: SourceDeliveryVerdict,
    out_dir: Path,
    *,
    pending: Mapping[str, bool],
    explains: Mapping[str, str],
) -> Never:
    """Persist a source-delivery void and fail with its machine-readable marker.

    Args:
        node_id: Pytest node whose synthetic source failed delivery.
        verdict: Void source-delivery verdict and bounded evidence.
        out_dir: Private directory for the durable JSON record.
        pending: Every gated conjunct the carrier computed before this void.
        explains: For each false one, how the undelivered stimulus made it false.

    Raises:
        AssertionError: A false conjunct is not explained (ruling 1): a RED.
        pytest.fail.Exception: Otherwise, after the record is durable.
    """
    __tracebackhide__ = True
    evidence = json.dumps(verdict.evidence, sort_keys=True, separators=(",", ":"))
    declare_void(
        "stimulus",
        verdict.reason,
        verdict.evidence,
        pending=pending,
        explains=explains,
        node=node_id,
        record_dir=out_dir,
        message=f"{VOID_STIMULUS_MARKER} {node_id}: {evidence}",
        pytrace=True,
    )
