"""The waveform peaks a voice turn is stored with are the sample loop's, byte for byte."""

from __future__ import annotations

import base64
import random
import struct
import sys
import time
from array import array
from collections.abc import Callable

import pytest

from therapy.memory.store import _peaks_from_pcm  # pyright: ignore[reportPrivateUsage]


def _sample_loop_peaks(audio: bytes, buckets: int = 40) -> str:
    """The per-sample implementation the stored peaks were first written by."""
    samples: array[int] = array("h")
    samples.frombytes(audio[: len(audio) - len(audio) % 2])
    if sys.byteorder == "big":
        samples.byteswap()

    sample_count = len(samples)
    if sample_count == 0:
        return base64.b64encode(bytes(buckets)).decode("ascii")

    peak_bytes = bytearray(buckets)
    for bucket in range(buckets):
        start = bucket * sample_count // buckets
        end = (bucket + 1) * sample_count // buckets
        value = min(
            max((abs(samples[index]) for index in range(start, end)), default=0),
            32767,
        )
        scaled = min(max(value * 255 // 32767, 0), 255)
        peak_bytes[bucket] = scaled
    return base64.b64encode(peak_bytes).decode("ascii")


def _pcm(*samples: int) -> bytes:
    return struct.pack(f"<{len(samples)}h", *samples)


def _noise(sample_count: int, seed: int) -> bytes:
    rng = random.Random(seed)
    return _pcm(*(rng.randint(-32768, 32767) for _ in range(sample_count)))


def test_the_most_negative_sample_is_a_full_peak() -> None:
    """`abs(-32768)` does not fit in int16; the peak is still 255, not a wrapped 0."""
    audio = _pcm(-32768)
    assert base64.b64decode(_peaks_from_pcm(audio, 1)) == b"\xff"
    assert _peaks_from_pcm(audio) == _sample_loop_peaks(audio)
    everywhere = _pcm(*([-32768] * 400))
    assert base64.b64decode(_peaks_from_pcm(everywhere)) == b"\xff" * 40
    among_quiet = _pcm(*([3] * 199 + [-32768] + [3] * 200))
    assert _peaks_from_pcm(among_quiet) == _sample_loop_peaks(among_quiet)


@pytest.mark.parametrize(
    "audio",
    [
        b"",
        b"\x01",
        _pcm(1),
        _pcm(-1),
        _pcm(32767),
        _pcm(-32767),
        _pcm(0, 0, 0),
        _pcm(128, -129, 32767, -32768),
        _pcm(5, -7, 9) + b"\x7f",
        _pcm(*range(-20, 19)),
        _pcm(*range(40)),
        _pcm(*range(41)),
    ],
    ids=[
        "empty", "one-byte", "one-sample", "minus-one", "int16-max", "minus-int16-max", "silence",
        "extremes", "odd-length", "one-under-the-buckets", "exactly-the-buckets", "one-over-the-buckets",
    ],
)
@pytest.mark.parametrize("buckets", [0, 1, 2, 3, 7, 40, 41, 64, 257])
def test_edge_clips_give_the_sample_loops_peaks(audio: bytes, buckets: int) -> None:
    assert _peaks_from_pcm(audio, buckets) == _sample_loop_peaks(audio, buckets)


def test_default_bucket_count_is_forty() -> None:
    audio = _noise(1_000, seed=4)
    assert _peaks_from_pcm(audio) == _sample_loop_peaks(audio, 40)
    assert len(base64.b64decode(_peaks_from_pcm(audio))) == 40


def test_every_length_and_bucket_count_gives_the_sample_loops_peaks() -> None:
    """Lengths around and far from each bucket count, divisible or not, odd byte tails included."""
    rng = random.Random(20261227)
    for sample_count in (*range(0, 130), 159, 160, 161, 799, 1_000, 4_001):
        audio = _noise(sample_count, seed=sample_count)
        for buckets in (1, 2, 5, 39, 40, 41, 100, rng.randint(1, 300)):
            for tail in (b"", b"\x80"):
                assert _peaks_from_pcm(audio + tail, buckets) == _sample_loop_peaks(
                    audio + tail, buckets
                ), f"{sample_count} samples, {buckets} buckets, tail {tail!r}"


def test_bytes_like_audio_is_read_like_bytes() -> None:
    audio = _noise(321, seed=9)
    expected = _sample_loop_peaks(audio)
    assert _peaks_from_pcm(bytearray(audio)) == expected  # pyright: ignore[reportArgumentType]
    assert _peaks_from_pcm(memoryview(audio)) == expected  # pyright: ignore[reportArgumentType]


def test_a_negative_bucket_count_is_still_refused() -> None:
    with pytest.raises(ValueError, match="negative count"):
        _sample_loop_peaks(_pcm(1, 2), -1)
    with pytest.raises(ValueError, match="negative count"):
        _peaks_from_pcm(_pcm(1, 2), -1)
    with pytest.raises(ValueError, match="negative count"):
        _peaks_from_pcm(b"", -1)


def test_a_sixteen_second_turn_is_summarized_without_walking_its_samples() -> None:
    """256,000 samples (16 s at 16 kHz): the same peaks, at a fraction of the loop's cost."""
    audio = _noise(256_000, seed=16)

    def best_of(runs: int, summarize: Callable[[bytes], str]) -> tuple[float, str]:
        fastest, result = float("inf"), ""
        for _ in range(runs):
            started = time.perf_counter()
            result = summarize(audio)
            fastest = min(fastest, time.perf_counter() - started)
        return fastest, result

    loop_s, loop_peaks = best_of(3, _sample_loop_peaks)
    stored_s, stored_peaks = best_of(7, _peaks_from_pcm)
    print(
        f"256000 samples: sample loop {loop_s * 1e3:.2f} ms, "
        f"_peaks_from_pcm {stored_s * 1e3:.3f} ms, {loop_s / stored_s:.0f}x"
    )
    assert stored_peaks == loop_peaks
    assert stored_s * 10 < loop_s, (
        f"_peaks_from_pcm took {stored_s * 1e3:.2f} ms against the sample loop's "
        f"{loop_s * 1e3:.2f} ms: it is still walking the samples one by one"
    )
