"""Controls for lossy joins, flat fills, and read-only archive scans."""

from __future__ import annotations

import io
import json
import random
import struct
import subprocess
import sys
import wave
from pathlib import Path

import pytest

from therapy.audio_quality import analyze_wav


def _wav(samples: tuple[int, ...]) -> io.BytesIO:
    stream = io.BytesIO()
    with wave.open(stream, "wb") as wav:
        wav.setparams((1, 2, 16000, 0, "NONE", ""))
        wav.writeframes(struct.pack(f"<{len(samples)}h", *samples))
    stream.seek(0)
    return stream


@pytest.mark.parametrize(
    "core",
    [
        (2,) * 160,
        (0,) * 76 + (12,) * 8 + (0,) * 76,
        (0,) * 70 + (3,) * 6 + (12,) * 8 + (3,) * 6 + (0,) * 70,
    ],
    ids=["two-lsb-offset", "twelve-lsb-island", "twelve-lsb-with-ringing"],
)
def test_near_zero_fill_survives_small_bias_and_a_sparse_excursion(
    core: tuple[int, ...],
) -> None:
    result = analyze_wav(_wav((800,) * 320 + core + (-800,) * 320))
    assert result.silence_count == 1


def test_two_lsb_room_noise_stays_clean() -> None:
    rng = random.Random(186919)
    for span in (160, 640, 12800):
        pause = tuple(round(rng.gauss(0, 2)) for _ in range(span))
        result = analyze_wav(_wav((800,) * 320 + pause + (-800,) * 320))
        assert result.silence_count == 0
        assert result.flat_pause_count == 0


@pytest.mark.parametrize("duration_ms", [40, 800])
def test_an_isolated_hard_gate_is_an_ambiguous_flat_pause(duration_ms: int) -> None:
    result = analyze_wav(_wav((800,) * 320 + (0,) * (16 * duration_ms) + (-800,) * 320))
    assert result.silence_count == 0
    assert result.flat_pause_count == 1


def test_the_measured_rim_keeps_quiet_speech_flanks_active() -> None:
    samples = (70,) * 320 + (12,) * 16 + (0,) * 160 + (-12,) * 16 + (-70,) * 320
    result = analyze_wav(_wav(samples))
    assert result.silence_count == 1


@pytest.mark.parametrize(
    ("cuts", "grid"),
    [
        ((321,), 0),
        ((321, 641), 0),
        ((321, 653, 977), 0),
        ((321, 642, 960), 3),
        ((318, 638, 962), 3),
    ],
    ids=["one", "two-aligned", "three-unrelated", "three-aligned", "across-phase-zero"],
)
def test_only_a_repeated_ten_ms_phase_is_grid_step_evidence(
    cuts: tuple[int, ...],
    grid: int,
) -> None:
    edges = (0, *cuts, cuts[-1] + 320)
    samples = tuple(
        sample
        for index, (start, stop) in enumerate(zip(edges[:-1], edges[1:], strict=True))
        for sample in (800 if index % 2 else -800,) * (stop - start)
    )
    result = analyze_wav(_wav(samples))
    assert result.splice_count == len(cuts)
    assert result.grid_step_count == grid
    assert result.silence_count == 0


def test_scanner_keeps_archive_files_and_bytes_intact(tmp_path: Path) -> None:
    original = tmp_path / "turn.wav"
    original.write_bytes(_wav((800,) * 320 + (0,) * 160 + (-800,) * 320).getvalue())
    before = (
        original.read_bytes(),
        original.stat().st_mtime_ns,
        original.stat().st_mode,
    )
    run = subprocess.run(
        [sys.executable, "-m", "therapy.audio_quality_scan", str(tmp_path)],
        capture_output=True,
        text=True,
        check=False,
        timeout=10,
    )
    assert run.returncode == 0, run.stderr
    assert sorted(tmp_path.iterdir()) == [original]
    assert (
        original.read_bytes(),
        original.stat().st_mtime_ns,
        original.stat().st_mode,
    ) == before
    row, summary = (json.loads(line) for line in run.stdout.splitlines())
    assert row["grid_step_count"] == 0
    assert summary["flat_pause_count"] == 0
