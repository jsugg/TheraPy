"""Position-coded reply audio for the served playback tests."""

from __future__ import annotations

import io
import math
import struct
import wave
from functools import cache

RATE = 16_000
SEGMENT_SAMPLES = 1_600
BASE = 0.1
STEP = 0.02
CARRIER = 0.025
FREQUENCY = 500


@cache
def reply_wav() -> bytes:
    frames = bytearray()
    for index in range(RATE * 4):
        left = BASE + STEP * (index // SEGMENT_SAMPLES)
        left += CARRIER * math.sin(2 * math.pi * FREQUENCY * index / RATE)
        frames.extend(struct.pack("<hh", int(32_767 * left), 16_383))
    output = io.BytesIO()
    with wave.open(output, "wb") as audio:
        audio.setparams((2, 2, RATE, 0, "NONE", "not compressed"))
        audio.writeframes(frames)
    return output.getvalue()
