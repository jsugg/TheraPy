"""What the e2e lane says out loud, and the recording it says it with.

Beside the lane's conftest rather than in it: a test module asserts on the words,
and importing a name out of a conftest would load the file a second time under a
second name.
"""

from __future__ import annotations

from pathlib import Path

__all__ = ["SPOKEN_SENTENCE", "SPOKEN_SENTENCE_WAV"]

#: A sentence spoken aloud, 16 kHz mono 16-bit — what the capture path speaks
#: and what Chromium's fake microphone will play without resampling it first.
SPOKEN_SENTENCE_WAV = (
    Path(__file__).resolve().parents[2] / "data" / "audio" / "one_sentence_16k.wav"
)
#: What is said in it. Asserting on the words is the whole point of this lane.
SPOKEN_SENTENCE = "I had a long day and I would like to talk about it."
