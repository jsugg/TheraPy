"""Measure how the recogniser's answer moves when the segment boundary moves.

Two runs of the same test handed faster-whisper the same recording cut at
slightly different places -- 61104 samples and 63024 samples -- and got a
correct transcript from one and 'i have it, thinking about it.' from the
other. faster-whisper is deterministic for a fixed input and a fixed
configuration, so the recording did not change its mind: the difference has
to be the 1920 samples of boundary, or the configuration that reads them.

Two settings sit directly on that: beam_size=1 (pipeline.py) and
compute_type=int8 (pipeline.py). Both were justified in their own comments by
a measurement on one recording. This decodes one recording at a family of
boundaries under all four combinations of the two, so the claim being tested
is about the population of boundaries the VAD actually produces, not about
one of them.

Nothing here touches product code. It reads the fixture and reports.
"""

from __future__ import annotations

import itertools
import json
import sys
import time
import wave
from typing import cast

import numpy as np
from faster_whisper import WhisperModel

FIXTURE = "/app/tests/data/audio/one_sentence_16k.wav"
EXPECTED = "i had a long day and i would like to talk about it"
SAMPLE_RATE = 16_000

# The margins the VAD leaves either side of the sentence. The two observed
# segments differed by 1920 samples (120 ms), so the step is finer than the
# difference that flipped the answer, and the range brackets both of them.
MARGINS_MS = (0, 60, 120, 180, 240, 360)
BEAMS = (1, 5)
COMPUTES = ("int8", "float32")


def load_fixture() -> np.ndarray:
    with wave.open(FIXTURE, "rb") as source:
        assert source.getframerate() == SAMPLE_RATE, source.getframerate()
        assert source.getnchannels() == 1, source.getnchannels()
        assert source.getsampwidth() == 2, source.getsampwidth()
        raw = source.readframes(source.getnframes())
    return np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0


def normalize(text: str) -> str:
    return "".join(c for c in text.lower() if c.isalnum() or c.isspace()).strip()


def main() -> int:
    speech = load_fixture()
    print(f"fixture: {speech.size} samples ({speech.size / SAMPLE_RATE:.2f}s)")

    results: list[dict[str, object]] = []
    for compute in COMPUTES:
        loaded_at = time.monotonic()
        model = WhisperModel("small", device="cpu", compute_type=compute)
        print(
            f"\n=== compute_type={compute} (loaded in {time.monotonic() - loaded_at:.1f}s)"
        )
        for beam, lead_ms, tail_ms in itertools.product(BEAMS, MARGINS_MS, MARGINS_MS):
            lead = np.zeros(int(lead_ms * SAMPLE_RATE / 1000), dtype=np.float32)
            tail = np.zeros(int(tail_ms * SAMPLE_RATE / 1000), dtype=np.float32)
            audio = np.concatenate([lead, speech, tail])
            started = time.monotonic()
            segments, _info = model.transcribe(
                audio,
                language="en",
                condition_on_previous_text=False,
                beam_size=beam,
            )
            collected = list(segments)
            elapsed = time.monotonic() - started
            text = " ".join(s.text.strip() for s in collected).strip()
            correct = normalize(text) == EXPECTED
            record: dict[str, object] = {
                "compute": compute,
                "beam": beam,
                "lead_ms": lead_ms,
                "tail_ms": tail_ms,
                "samples": int(audio.size),
                "seconds": round(audio.size / SAMPLE_RATE, 3),
                "decode_s": round(elapsed, 3),
                "correct": correct,
                "text": text,
                "avg_logprob": [round(s.avg_logprob, 4) for s in collected],
                "no_speech_prob": [round(s.no_speech_prob, 4) for s in collected],
                "compression_ratio": [round(s.compression_ratio, 4) for s in collected],
            }
            results.append(record)
            flag = "OK " if correct else "BAD"
            print(
                f"{flag} beam={beam} lead={lead_ms:>3}ms tail={tail_ms:>3}ms "
                f"{audio.size:>6}smp {elapsed:>6.2f}s  {text!r}"
            )
            sys.stdout.flush()

    print("\n=== tally")
    for compute, beam in itertools.product(COMPUTES, BEAMS):
        subset = [r for r in results if r["compute"] == compute and r["beam"] == beam]
        wrong = [r for r in subset if not r["correct"]]
        total_s = sum(cast(float, r["decode_s"]) for r in subset)
        print(
            f"compute={compute} beam={beam}: {len(subset) - len(wrong)}/{len(subset)} correct, "
            f"mean decode {total_s / len(subset):.2f}s"
        )

    with open("/tmp/decode_boundary_probe.json", "w") as sink:
        json.dump(results, sink, indent=2)
    print("\nwrote decode_boundary_probe.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
