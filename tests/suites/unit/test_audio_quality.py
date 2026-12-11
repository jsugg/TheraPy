"""Stored PCM defects through the capture resampler, without a browser."""

from __future__ import annotations

import io
import json
import struct
import subprocess
import sys
import wave
from importlib.util import find_spec
from pathlib import Path

import pytest
from playwright._impl._driver import compute_driver_executable

_RESAMPLER = "./src/therapy/server/static/capture-v61/mic-capture-pcm.js"
_SAMPLES = """
const rate = 48000;
let seed = 37;
const pcm = Int16Array.from({length: rate}, (_, i) => {
  seed = (Math.imul(seed, 1664525) + 1013904223) >>> 0;
  const t = i / rate;
  const p = 2 * Math.PI * (127 * t + 7 * t * t);
  const envelope = 0.22 + 0.78 * Math.sin(2 * Math.PI * 3.1 * t) ** 2;
  return envelope * (10000 * Math.sin(p) + 2900 * Math.sin(3 * p + 0.4)
    + 1300 * Math.sin(7 * p)) + (seed / 2 ** 32 - 0.5) * 130;
});
const kind = process.argv[1];
const start = 24000;
const block = 480;
let input = pcm;
if (kind === "insert") pcm.fill(0, start, start + block);
if (kind === "drop" || kind === "repeat") {
  input = new Int16Array(pcm.length + (kind === "drop" ? -block : block));
  input.set(pcm.subarray(0, start));
  input.set(pcm.subarray(kind === "drop" ? start + block : start - block), start);
}
if (kind === "pause") {
  for (let i = 0; i < 9600; i++) {
    const at = start - 4800 + i;
    const gain = Math.min(1, Math.max(0, 1 - Math.min(i, 9600 - i) / 480));
    seed = (Math.imul(seed, 1664525) + 1013904223) >>> 0;
    pcm[at] = gain * pcm[at] + (seed / 2 ** 32 - 0.5) * 110;
  }
}
if (kind === "edges" || kind === "lead" || kind === "tail") {
  if (kind !== "tail") pcm.fill(0, 0, start);
  if (kind !== "lead") pcm.fill(0, 36000);
}
const converter = new PcmResampler(rate);
for (const chunk of [converter.push(input), converter.flush()]) {
  process.stdout.write(Buffer.from(chunk.buffer, chunk.byteOffset, chunk.byteLength));
}
"""


@pytest.fixture(scope="module")
def captured_wav() -> dict[str, bytes]:
    node, _ = compute_driver_executable()
    variants = ("insert", "drop", "repeat", "pause", "edges", "lead", "tail", "clean")
    result: dict[str, bytes] = {}
    for variant in variants:
        pcm = subprocess.run(
            [
                node,
                "--input-type=module",
                "-e",
                f'import {{ PcmResampler }} from "{_RESAMPLER}";\n{_SAMPLES}',
                variant,
            ],
            cwd=Path(__file__).resolve().parents[3],
            capture_output=True,
            check=True,
            timeout=10,
        ).stdout
        result[variant] = _wav_bytes(pcm)
    return result


def _wav_bytes(pcm: bytes) -> bytes:
    output = io.BytesIO()
    with wave.open(output, "wb") as wav:
        wav.setparams((1, 2, 16000, 0, "NONE", ""))
        wav.writeframes(pcm)
    return output.getvalue()


def test_inserted_10_ms_block_with_sinc_rims(captured_wav: dict[str, bytes]) -> None:
    assert find_spec("therapy.audio_quality"), "Stored audio has no quality analyzer"
    from therapy.audio_quality import analyze_wav

    result = analyze_wav(io.BytesIO(captured_wav["insert"]))
    assert result.silence_count == 1
    assert result.inserted_silence[0].start_ms == pytest.approx(500.5, abs=0.35)  # pyright: ignore[reportUnknownMemberType]
    assert result.inserted_silence[0].duration_ms >= 8.8


@pytest.mark.parametrize(("variant", "duration"), [("drop", 990), ("repeat", 1010)])
def test_detects_audible_join(
    captured_wav: dict[str, bytes],
    variant: str,
    duration: int,
) -> None:
    assert find_spec("therapy.audio_quality"), "Stored audio has no quality analyzer"
    from therapy.audio_quality import analyze_wav

    result = analyze_wav(io.BytesIO(captured_wav[variant]))
    assert result.duration_ms == duration
    assert result.silence_count == 0
    assert result.splice_positions_ms == pytest.approx((500,), abs=0.25)  # pyright: ignore[reportUnknownMemberType]


@pytest.mark.parametrize("variant", ["pause", "edges", "lead", "tail", "clean"])
def test_preserves_clean_audio_and_real_pauses(
    captured_wav: dict[str, bytes],
    variant: str,
) -> None:
    assert find_spec("therapy.audio_quality"), "Stored audio has no quality analyzer"
    from therapy.audio_quality import analyze_wav

    result = analyze_wav(io.BytesIO(captured_wav[variant]))
    assert result.duration_ms == 1000
    assert result.silence_count == 0
    assert result.splice_count == 0


@pytest.mark.parametrize(
    "samples",
    [
        (400,) * 320 + (0,) * 72 + (400,) * 320,
        (400,) * 320 + (5, 0, -5) * 64 + (400,) * 320,
        (32,) * 320 + (0,) * 160 + (32,) * 320,
        (100,) * 320 + (-100,) * 320,
    ],
    ids=["sub-5-ms", "near-zero-noise", "quiet-flanks", "small-step"],
)
def test_quality_thresholds_exclude_short_or_quiet_features(
    samples: tuple[int, ...],
) -> None:
    assert find_spec("therapy.audio_quality"), "Stored audio has no quality analyzer"
    from therapy.audio_quality import analyze_wav

    pcm = struct.pack(f"<{len(samples)}h", *samples)
    result = analyze_wav(io.BytesIO(_wav_bytes(pcm)))
    assert result.silence_count == 0
    assert result.splice_count == 0


def test_archive_scan_reports_files_and_totals(
    tmp_path: Path,
    captured_wav: dict[str, bytes],
) -> None:
    session = tmp_path / "session"
    session.mkdir()
    (session / "7.wav").write_bytes(captured_wav["insert"])
    (session / "8.wav").write_bytes(captured_wav["clean"])
    result = subprocess.run(
        [sys.executable, "-m", "therapy.audio_quality_scan", str(tmp_path)],
        capture_output=True,
        text=True,
        check=False,
        timeout=10,
    )
    assert result.returncode == 0, result.stderr
    affected, clean, summary = (json.loads(line) for line in result.stdout.splitlines())
    assert affected["file"] == "session/7.wav"
    assert affected["silence_count"] == 1
    assert clean["splice_count"] == clean["silence_count"] == 0
    assert summary["recordings"] == 2
    assert summary["affected_recordings"] == 1
    assert summary["duration_ms"] == 2000
