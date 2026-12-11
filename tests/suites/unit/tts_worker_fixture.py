"""Small synchronous synthesizer run by the real worker subprocess."""

from __future__ import annotations

import os
import signal
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from numpy.typing import NDArray


@dataclass
class Batch:
    voice: str
    language: str
    text: str


class Synthesizer:
    def bind(self, voice: str) -> object:
        return voice

    def prepare(self, voice: object, text: str, language: str) -> list[object]:
        assert isinstance(voice, str)
        if text.startswith("slow-prepare:"):
            Path(text.split(":", 1)[1]).touch()
            time.sleep(0.4)
        return [Batch(voice, language, item) for item in text.split("|")]

    def synthesize(self, batch: object) -> tuple[NDArray[np.float32], int]:
        assert isinstance(batch, Batch)
        voice, language, text = batch.voice, batch.language, batch.text
        if text.startswith("wedge:"):
            signal.signal(signal.SIGTERM, signal.SIG_IGN)
            Path(text.split(":", 1)[1]).touch()
            time.sleep(60)
        if text == "crash":
            os._exit(7)
        if text.startswith("large-ignore-term:"):
            signal.signal(signal.SIGTERM, signal.SIG_IGN)
            Path(text.split(":", 1)[1]).touch()
            return np.zeros(1_000_000, dtype=np.float32), 24000
        if text.startswith("helper:"):
            helper = os.fork()
            if helper == 0:
                signal.signal(signal.SIGTERM, signal.SIG_IGN)
                Path(text.split(":", 1)[1]).write_text(str(os.getpid()))
                time.sleep(60)
                os._exit(0)
            while not Path(text.split(":", 1)[1]).exists():
                time.sleep(0.005)
        if text.startswith("large:"):
            Path(text.split(":", 1)[1]).touch()
            return np.zeros(1_000_000, dtype=np.float32), 24000
        return np.array(
            [os.getpid(), len(voice), len(language)], dtype=np.float32
        ), 24000


def create() -> Synthesizer:
    return Synthesizer()


def wedged_load() -> Synthesizer:
    signal.signal(signal.SIGTERM, signal.SIG_IGN)
    Path(os.environ["TTS_TEST_LOAD_MARKER"]).write_text(str(os.getpid()))
    time.sleep(60)
    return Synthesizer()
