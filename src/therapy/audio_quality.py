"""Detect suspicious gaps and joins in mono PCM16 WAV recordings.

A fill needs a flat near-zero core (84% within 1 LSB of a level up to ±4 LSB)
and active flanks beyond the measured 1 ms sinc rims. Only packet-sized fills count.
Raw steps are diagnostic. Grid evidence needs at least three on one 10 ms phase.
"""

from __future__ import annotations

import wave
from dataclasses import dataclass
from pathlib import Path
from typing import BinaryIO

import numpy as np
from numpy.typing import NDArray

_MIN_GAP_MS = 5
_RIM_LSB = 8
_CORE_LSB = 1
_CORE_PERCENT = 84
_MAX_OFFSET_LSB = 4
_MAX_EXCURSION_LSB = 20
_RIM_MS = 1
_PACKET_MS = 10
_MAX_FILL_MS = 45
_EDGE_RMS_LSB = 64
_MIN_STEP_LSB = 256
_STEP_RATIO = 3.5

type Samples = NDArray[np.int32]


@dataclass(frozen=True, slots=True)
class SilenceSpan:
    start_ms: float
    duration_ms: float


@dataclass(frozen=True, slots=True)
class AudioQuality:
    duration_ms: float
    inserted_silence: tuple[SilenceSpan, ...]
    splice_positions_ms: tuple[float, ...]
    grid_step_positions_ms: tuple[float, ...]
    flat_pauses: tuple[SilenceSpan, ...]

    @property
    def silence_count(self) -> int:
        return len(self.inserted_silence)

    @property
    def splice_count(self) -> int:
        return len(self.splice_positions_ms)

    @property
    def grid_step_count(self) -> int:
        return len(self.grid_step_positions_ms)

    @property
    def flat_pause_count(self) -> int:
        return len(self.flat_pauses)

    def summary(self) -> dict[str, float | int]:
        return {
            "duration_ms": self.duration_ms,
            "silence_count": self.silence_count,
            "splice_count": self.splice_count,
            "grid_step_count": self.grid_step_count,
            "flat_pause_count": self.flat_pause_count,
        }


def _active(left: Samples, right: Samples) -> bool:
    return all(
        np.mean(np.square(side, dtype=np.float64)) >= _EDGE_RMS_LSB**2
        for side in (left, right)
    )


def _silence(samples: Samples, rate: int, rim: int) -> list[tuple[int, int]]:
    activity = max(1, round(rate * 0.002))
    margin = activity + rim
    edges = np.flatnonzero(
        np.diff(np.abs(samples) <= _RIM_LSB, prepend=False, append=False)
    ).reshape(-1, 2)
    # Bridge a short overshoot inside the core, never a long noisy section.
    excursion = max(1, round(rate * 0.00075))
    shoulder = max(1, round(rate * 0.001))
    runs: list[tuple[int, int]] = []
    for first, last in edges:
        start, stop = int(first), int(last)
        if runs:
            previous_start, previous_stop = runs[-1]
            if (
                start - previous_stop <= excursion
                and previous_stop - previous_start >= shoulder
                and stop - start >= shoulder
                and np.max(np.abs(samples[previous_stop:start])) <= _MAX_EXCURSION_LSB
            ):
                runs[-1] = (previous_start, stop)
                continue
        runs.append((start, stop))

    gaps: list[tuple[int, int]] = []
    for start, stop in runs:
        length = stop - start
        if (
            length * 1000 < _MIN_GAP_MS * rate
            or start < margin
            or stop + margin > len(samples)
        ):
            continue
        segment = samples[start:stop]
        level = np.median(segment)
        if abs(level) > _MAX_OFFSET_LSB:
            continue
        near_level = np.count_nonzero(np.abs(segment - level) <= _CORE_LSB)
        if near_level * 100 < length * _CORE_PERCENT:
            continue
        if _active(
            samples[start - margin : start - rim], samples[stop + rim : stop + margin]
        ):
            gaps.append((start, stop))
    return gaps


def _grid_members(positions: list[int], rate: int, tolerance: int) -> set[int]:
    if len(positions) < 3:
        return set()
    # Sample positions multiplied by 100 give an integral phase even at
    # sample rates where a 10 ms period spans a fractional number of samples.
    phases = (np.asarray(positions, dtype=np.int64) * 100) % rate
    order = np.argsort(phases)
    ordered = phases[order]
    wrapped = np.concatenate((ordered, ordered + rate))
    width = min(rate - 1, tolerance * 200)
    starts = np.arange(len(positions))
    stops = np.searchsorted(wrapped, ordered + width, side="right")
    valid = stops - starts >= 3
    markers = np.zeros(len(wrapped) + 1, dtype=np.int32)
    markers[starts[valid]] = 1
    np.add.at(markers, stops[valid], -1)
    covered = np.cumsum(markers[:-1]) > 0
    members = covered[: len(positions)] | covered[len(positions) :]
    return {positions[int(index)] for index in order[members]}


def _classify_flat_spans(
    spans: list[tuple[int, int]],
    rate: int,
) -> tuple[list[tuple[int, int]], list[tuple[int, int]]]:
    packet_sized: list[tuple[int, int]] = []
    pauses: list[tuple[int, int]] = []
    for start, stop in spans:
        duration_ms = 1000 * (stop - start) / rate
        blocks = round(duration_ms / _PACKET_MS)
        if (
            blocks
            and duration_ms <= _MAX_FILL_MS
            and abs(duration_ms - blocks * _PACKET_MS) <= 2
        ):
            packet_sized.append((start, stop))
        elif duration_ms >= 35:
            pauses.append((start, stop))

    # A lone 40 ms gate and four missing packets look the same in PCM.
    # Keep that length ambiguous unless other fills share its packet phase.
    aligned = _grid_members(
        [start for start, _ in packet_sized], rate, max(1, round(rate * 0.00075))
    )
    confirmed: list[tuple[int, int]] = []
    for start, stop in packet_sized:
        if 1000 * (stop - start) < 35 * rate or start in aligned:
            confirmed.append((start, stop))
        else:
            pauses.append((start, stop))
    return confirmed, sorted(pauses)


def _joins(
    samples: Samples, rate: int, rim: int, gaps: list[tuple[int, int]]
) -> list[int]:
    derivative = np.abs(np.diff(samples))
    context = max(1, round(rate * 0.003))
    # A resampled step can peak a few samples away from its original cut.
    guard = max(1, round(rate * 0.0004))
    margin = context + guard
    joins: list[int] = []
    gap_index = 0
    for offset in range(margin, len(derivative) - margin, rate):
        stop = min(offset + rate, len(derivative) - margin)
        candidates = offset + np.flatnonzero(derivative[offset:stop] >= _MIN_STEP_LSB)
        for distance in (guard, -guard, margin, -margin):
            candidates = candidates[
                derivative[candidates]
                >= _STEP_RATIO * derivative[candidates + distance]
            ]
        for index in candidates:
            i = int(index)
            left = derivative[i - margin : i - guard + 1]
            right = derivative[i + guard : i + margin + 1]
            if derivative[i] < _STEP_RATIO * max(left.max(), right.max()):
                continue
            if not _active(
                samples[i - margin : i - guard + 1], samples[i + guard : i + margin + 1]
            ):
                continue
            cut = i + 1
            while gap_index < len(gaps) and gaps[gap_index][1] + rim < cut:
                gap_index += 1
            if gap_index < len(gaps) and gaps[gap_index][0] - rim <= cut:
                continue
            if joins and cut - joins[-1] <= rim:
                if derivative[i] > derivative[joins[-1] - 1]:
                    joins[-1] = cut
            else:
                joins.append(cut)
    return joins


def analyze_wav(
    source: Path | BinaryIO, *, max_frames: int | None = None
) -> AudioQuality:
    """Read PCM16 mono WAV frames and locate candidate defects in milliseconds."""
    with wave.open(str(source) if isinstance(source, Path) else source, "rb") as wav:
        if (
            wav.getnchannels() != 1
            or wav.getsampwidth() != 2
            or wav.getcomptype() != "NONE"
        ):
            raise ValueError("expected a mono PCM16 WAV")
        rate = wav.getframerate()
        if rate <= 0:
            raise ValueError("expected a positive WAV sample rate")
        frame_count = wav.getnframes()
        if max_frames is not None and frame_count > max_frames:
            raise ValueError("WAV exceeds the analysis frame budget")
        pcm = wav.readframes(frame_count)
    if len(pcm) != frame_count * 2:
        raise ValueError("truncated WAV")
    samples = np.frombuffer(pcm, dtype="<i2").astype(np.int32)
    rim = round(rate * _RIM_MS / 1000)
    spans = _silence(samples, rate, rim)
    gaps, pauses = _classify_flat_spans(spans, rate)
    joins = _joins(samples, rate, rim, spans)
    corroborated = _grid_members(joins, rate, max(1, round(rate * 0.000125)))
    return AudioQuality(
        duration_ms=1000 * len(samples) / rate,
        inserted_silence=tuple(
            SilenceSpan(1000 * start / rate, 1000 * (stop - start) / rate)
            for start, stop in gaps
        ),
        splice_positions_ms=tuple(1000 * cut / rate for cut in joins),
        grid_step_positions_ms=tuple(
            1000 * cut / rate for cut in joins if cut in corroborated
        ),
        flat_pauses=tuple(
            SilenceSpan(1000 * start / rate, 1000 * (stop - start) / rate)
            for start, stop in pauses
        ),
    )
