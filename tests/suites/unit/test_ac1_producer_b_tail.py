"""AC-1's B-tail judgement reads the producer's PCM with the ruled matcher, as the offline verdict
does. Run 6 of the v62 worklet arm (2026-11-26): its PCM held two 160-sample inserts and one
160-sample drop; the ruled matcher accepted it and the carrier's in-page matcher, having spent its
single drop on B's opening silence, rejected it."""

from __future__ import annotations

import wave
from pathlib import Path

from tests.suites.e2e.test_press_at_t0_delivers_exact_audio import (
    producer_observed_b_tail,
)

_AUDIO = Path(__file__).resolve().parents[2] / "data" / "audio"
_FRAME, _GAP, _STARTUP = 160, 1_600, 800


def _clip(name: str) -> list[int]:
    """The carrier's quantized clip: decoded v/32768, scaled by 0x7fff above zero, truncated."""
    with wave.open(str(_AUDIO / name)) as clip:
        raw = clip.readframes(clip.getnframes())
    ints = [
        int.from_bytes(raw[i : i + 2], "little", signed=True)
        for i in range(0, len(raw), 2)
    ]
    pcm = [value if value < 0 else int(value / 32768 * 0x7FFF) for value in ints]
    return pcm + [0] * (-(-len(pcm) // _FRAME) * _FRAME - len(pcm))


def _run_six(*, altered: bool = False) -> tuple[list[int], list[int]]:
    a, b = _clip("como-estas.wav"), _clip("dia-largo.wav")
    producer = (a + [0] * _GAP + b)[_STARTUP:]
    if altered:
        # One sample of B's speech changed: an alteration, which no ruled allowance covers.
        at = next(
            i
            for i in range(len(a) + _GAP + 30_000, len(producer))
            if producer[i] > 1_000
        )
        producer[at] += 1
    del producer[69_184 : 69_184 + 160]
    producer[62_624:62_624] = [0] * 160
    producer[49_120:49_120] = [0] * 160
    return [0] * 1_056 + producer, b


def test_run_six_producer_pcm_holds_b_under_the_ruled_matcher() -> None:
    producer, b = _run_six()
    assert producer_observed_b_tail(producer, b)


def test_an_altered_sample_in_b_is_not_b() -> None:
    producer, b = _run_six(altered=True)
    assert not producer_observed_b_tail(producer, b)
