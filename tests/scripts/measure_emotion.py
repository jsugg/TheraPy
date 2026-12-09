"""Measure the app's SER adapter on local audio without opening product storage."""

from __future__ import annotations

import argparse
import csv
import hashlib
import os
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import wave
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
import psutil

from therapy.perception.ser_adapter import (
    Analyser,
    AnalyserUnavailable,
    _status,  # pyright: ignore[reportPrivateUsage]
    analyser_from_environment,
)

_ENCODED = {
    ".webm",
    ".opus",
    ".m4a",
    ".mp4",
    ".aac",
    ".flac",
    ".ogg",
    ".mp3",
    ".aiff",
    ".aif",
}


class UnsupportedAudio(ValueError):
    pass


def _wav(path: Path) -> tuple[np.ndarray[Any, np.dtype[np.float32]], int]:
    with path.open("rb") as source:
        header = source.read(12)
        if (
            header[:4] == b"RIFF"
            and int.from_bytes(header[4:8], "little") + 8 > path.stat().st_size
        ):
            raise ValueError("truncated WAV")
    with wave.open(str(path), "rb") as audio:
        if audio.getsampwidth() != 2:
            raise UnsupportedAudio("WAV requires PCM 16-bit samples")
        frames, channels, rate = (
            audio.getnframes(),
            audio.getnchannels(),
            audio.getframerate(),
        )
        payload = audio.readframes(frames)
        if not frames or len(payload) != frames * channels * 2:
            raise ValueError("empty or truncated WAV payload")
        samples = np.frombuffer(payload, dtype="<i2").astype(np.float32)
        return samples.reshape(-1, channels) / np.float32(32768), rate


def _audio(path: Path) -> tuple[np.ndarray[Any, np.dtype[np.float32]], int]:
    if path.suffix.lower() in {".wav", ".wave"}:
        return _wav(path)
    if path.suffix.lower() not in _ENCODED:
        raise UnsupportedAudio("unsupported extension: " + path.suffix)
    decoder = shutil.which("ffmpeg")
    if decoder is None:
        raise UnsupportedAudio("FFmpeg unavailable for " + path.suffix)
    with tempfile.TemporaryDirectory(prefix="emotion-decode-") as temporary:
        decoded = Path(temporary) / "decoded.wav"
        subprocess.run(
            [
                decoder,
                "-nostdin",
                "-v",
                "error",
                "-protocol_whitelist",
                "file,pipe",
                "-i",
                str(path.resolve()),
                "-map",
                "0:a:0",
                "-vn",
                "-threads",
                "1",
                "-c:a",
                "pcm_s16le",
                str(decoded),
            ],
            check=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            timeout=120,
        )
        return _wav(decoded)


def measure(args: argparse.Namespace) -> int:
    metadata: dict[str, dict[str, str]] = {}
    if args.expected:
        with args.expected.open(newline="") as source:
            metadata = {row["file"]: row for row in csv.DictReader(source)}
    env = dict(os.environ)
    # Configuration is explicit, and never reads or creates a product database.
    env.update(
        THERAPY_SER_PYTHON=args.python,
        THERAPY_SER_MODEL_PATH=str(args.model),
        THERAPY_SER_LANGUAGE=args.language,
        THERAPY_SER_MAX_THREADS=str(args.threads),
        THERAPY_SER_CACHE_DIR=str(args.cache),
    )
    if args.model.is_file():
        env["THERAPY_SER_MODEL_SHA256"] = hashlib.sha256(
            args.model.read_bytes()
        ).hexdigest()
    analysers: dict[str, Analyser] = {}
    first_calls: dict[str, float] = {}
    fields = [
        "file",
        "duration_s",
        "language",
        "outcome",
        "label",
        "confidence",
        "processing_s",
        "first_call_s",
        "expected_label",
        "input_sample_rate_hz",
        "channels",
        "reason",
    ]
    rows: list[dict[str, object]] = []
    ratios: list[float] = []
    timings: list[float] = []
    confusion: dict[tuple[str, str], int] = {}
    stopped = threading.Event()
    peak_bytes = 0
    process = psutil.Process()

    def sample_memory() -> None:
        nonlocal peak_bytes
        while not stopped.is_set():
            resident = 0
            for child in [process, *process.children(recursive=True)]:
                try:
                    resident += child.memory_info().rss
                except psutil.Error:
                    pass
            peak_bytes = max(peak_bytes, resident)
            stopped.wait(0.01)

    sampler = threading.Thread(target=sample_memory, daemon=True)
    sampler.start()
    analysed = 0
    excluded = {args.output.resolve(), args.output.with_suffix(".txt").resolve()}
    if args.expected:
        excluded.add(args.expected.resolve())
    try:
        files = sorted(
            p
            for p in args.folder.rglob("*")
            if p.is_file() and p.resolve() not in excluded
        )
        for path in files:
            name = path.relative_to(args.folder).as_posix()
            entry = metadata.get(name, {})
            language = (entry.get("language") or "").strip().lower() or args.language
            wanted = entry.get("label") or ""
            duration = 0.0
            record: dict[str, object] = {}
            elapsed: float | str = ""
            first_call: float | str = ""
            rate = channels = 0
            reason = ""
            outcome = "unreadable"
            try:
                samples, rate = _audio(path)
                channels = samples.shape[1]
                mono = samples.mean(axis=1)
                duration = len(mono) / rate
                pcm = (
                    np.rint(np.clip(mono, -1, 32767 / 32768) * 32768)
                    .astype("<i2")
                    .tobytes()
                )
            except UnsupportedAudio as error:
                outcome, reason = "unsupported_format", str(error)
            except (
                EOFError,
                OSError,
                RuntimeError,
                ValueError,
                wave.Error,
                subprocess.SubprocessError,
            ):
                reason = "cannot decode complete audio"
            else:
                if language not in {"en", "es", "pt"}:
                    outcome, reason = (
                        "language_unproven",
                        "language hint must be en, es or pt",
                    )
                else:
                    first = language not in analysers
                    startup = 0.0
                    if first:
                        start = time.monotonic()
                        analysers[language] = analyser_from_environment(
                            {**env, "THERAPY_SER_LANGUAGE": language}
                        )
                        warm = getattr(analysers[language], "warm_up", None)
                        if callable(warm):
                            warm()
                        startup = time.monotonic() - start
                    start = time.monotonic()
                    analysed += 1
                    try:
                        record = analysers[language].analyze(pcm, rate)
                        outcome = _status(record)
                    except AnalyserUnavailable:
                        outcome = "unavailable"
                    elapsed = time.monotonic() - start
                    if first:
                        first_call = startup + elapsed
                        first_calls[language] = first_call
                    else:
                        timings.append(elapsed)
                        if duration:
                            ratios.append(elapsed / duration)
            label = str(record.get("top_label") or "") if outcome == "ok" else ""
            verdict = "reading" if outcome == "ok" else outcome
            if wanted:
                pair = (wanted, label or verdict)
                confusion[pair] = confusion.get(pair, 0) + 1
            rows.append(
                dict(
                    zip(
                        fields,
                        [
                            name,
                            duration,
                            language,
                            verdict,
                            label,
                            record.get("confidence") if outcome == "ok" else "",
                            elapsed,
                            first_call,
                            wanted,
                            rate or "",
                            channels or "",
                            reason,
                        ],
                        strict=True,
                    )
                )
            )
    finally:
        for analyser in analysers.values():
            analyser.close()
        stopped.set()
        sampler.join(1)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", newline="") as target:
        writer = csv.DictWriter(target, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)

    def percentiles(values: list[float]) -> str:
        return (
            f"p50 {np.percentile(values, 50):.6f}, p95 {np.percentile(values, 95):.6f}"
            if values
            else "p50 n/a, p95 n/a"
        )

    summary = [
        f"Files: {len(rows)}",
        f"Readings at the reply's confidence floor: {sum(r['outcome'] == 'reading' for r in rows)}",
        f"Analysed: {analysed} files submitted to the adapter",
        f"Refused: {sum(r['outcome'] != 'reading' for r in rows)} files without a reading",
        *(
            f"  {reason}: {count}"
            for reason, count in sorted(
                Counter(
                    str(r["outcome"]) for r in rows if r["outcome"] != "reading"
                ).items()
            )
        ),
        "First call including model load, per language: "
        + (
            ", ".join(
                f"{language} {seconds:.6f} s"
                for language, seconds in first_calls.items()
            )
            or "n/a"
        ),
        f"Warm analyser calls: {len(timings)}",
        f"Warm processing seconds: {percentiles(timings)}",
        f"Warm processing / audio length: {percentiles(ratios)}",
        f"Peak memory, sampled process tree RSS every 10 ms: {peak_bytes / 1024**2:.2f} MiB",
        "WAV: PCM 16-bit, any positive native rate including 16000, 44100 and 48000 Hz.",
        "Channels: mono unchanged; stereo and other multichannel inputs averaged to mono, then quantized to PCM16.",
        "Rates: the tool preserves the input rate; SER resamples to 16000 Hz. Decode time is excluded from processing figures.",
        "Warm figures exclude the first adapter call for each language and every decode/format refusal.",
        (
            "FFmpeg available: WebM/Opus, M4A/AAC, MP4, Ogg/Opus, MP3, FLAC and AIFF decoded to PCM16 at native rate/channel count; codec failures are unreadable."
            if shutil.which("ffmpeg")
            else "FFmpeg unavailable: WebM/Opus, M4A/AAC, MP4, Ogg/Opus, MP3, FLAC and AIFF are unsupported_format."
        ),
        "All input files remain visible; unknown extensions are unsupported_format. Metadata and output files are excluded.",
    ]
    if confusion:
        labels = sorted({a for a, _ in confusion})
        predictions = sorted({b for _, b in confusion})
        summary += [
            "Confusion table, expected rows / predicted columns:",
            "expected," + ",".join(predictions),
        ]
        summary += [
            label
            + ","
            + ",".join(str(confusion.get((label, guess), 0)) for guess in predictions)
            for label in labels
        ]
    text = "\n".join(summary) + "\n"
    args.output.with_suffix(".txt").write_text(text)
    print(text, end="")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument(
        "--language",
        required=True,
        choices=("en", "es", "pt"),
        help="default hint; CSV language overrides it per file; SER is proven for en only",
    )
    parser.add_argument("--python", default=sys.executable)
    parser.add_argument(
        "--expected",
        "--manifest",
        type=Path,
        help="CSV with file and optional label/language columns; file relative to folder",
    )
    parser.add_argument("--output", type=Path, default=Path("emotion-measurements.csv"))
    parser.add_argument(
        "--cache",
        type=Path,
        default=Path(os.environ.get("XDG_CACHE_HOME", str(Path.home() / ".cache")))
        / "therapy"
        / "ser",
    )
    parser.add_argument("--threads", type=int, default=2)
    return measure(parser.parse_args())


if __name__ == "__main__":
    raise SystemExit(main())
