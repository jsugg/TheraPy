"""The inference service's three engines, standing in: light, and strict about wholeness.

An outage test is about what reaches the server and in what order, on a machine where
the real recogniser can take minutes. The decoder here knows four recordings and
answers with the words of the one it was given, only when the whole of it is there.
"""

from __future__ import annotations

import os
import time
import wave
from pathlib import Path
from typing import Final

import numpy as np
from numpy.typing import NDArray

from therapy.inference.types import DecodedUtterance

_AUDIO: Final = Path(__file__).resolve().parents[2] / "data" / "audio"
_RATE: Final = 16_000
_STEP: Final = _RATE // 100
#: Each phrase a person says in these tests: its recording, its words, their language.
PHRASES: Final = {
    "before": ("one_sentence_16k.wav", "I had a long day and I would like to talk about it.", "en"),
    "during": ("dia-largo.wav", "Hoy tuve un día muy largo.", "es"),
    "later": ("hola-alder.wav", "Hola, buenas tardes.", "es"),
    "after": ("como-estas.wav", "¿Cómo estás esta mañana?", "es"),
}
#: A folder where a file named after an engine makes that engine fail for as long as it is there.
FAULTS_ENV: Final = "THERAPY_TEST_ENGINE_FAULTS"
#: How long a spoken reply lasts.
REPLY_S_ENV: Final = "THERAPY_TEST_REPLY_S"
_DECODE_S: Final = 0.5
_WHOLE: Final = 0.8


def _work(engine: str) -> None:
    folder = os.environ.get(FAULTS_ENV)
    if folder and (Path(folder) / engine).exists():
        raise RuntimeError(f"{engine} fails, as told")


def _loudness(samples: NDArray[np.float32]) -> NDArray[np.float32]:
    """The sound's outline, one value every 10 ms."""
    steps = len(samples) // _STEP
    return np.sqrt(np.mean(np.square(samples[: steps * _STEP].reshape(steps, _STEP)), axis=1))


def _likeness(heard: NDArray[np.float32], phrase: NDArray[np.float32]) -> float:
    """How well the whole phrase is found in what was heard, wherever it begins.

    The share of its outline that differs, so a missing end counts for what it held.
    """
    padded = np.concatenate([heard, np.zeros(len(phrase), dtype=np.float32)])
    best = 0.0
    for start in range(len(padded) - len(phrase)):
        part = padded[start : start + len(phrase)]
        loudest = float(part.max())
        if loudest < 1e-3:
            continue
        part = part * (float(phrase.max()) / loudest)
        best = max(best, 1.0 - float(np.abs(part - phrase).sum() / phrase.sum()))
    return best


def create_decoder() -> object:
    outlines: dict[str, NDArray[np.float32]] = {}
    for name, (recording, _, _) in PHRASES.items():
        with wave.open(str(_AUDIO / recording), "rb") as source:
            pcm = np.frombuffer(source.readframes(source.getnframes()), dtype=np.int16)
        outlines[name] = _loudness(pcm.astype(np.float32) / 32768.0)

    def decode(audio: bytes, no_speech: float, language: str | None) -> DecodedUtterance:
        del no_speech, language
        time.sleep(_DECODE_S)
        _work("hearing")
        heard = _loudness(np.frombuffer(audio, dtype=np.int16).astype(np.float32) / 32768.0)
        likeness = {name: _likeness(heard, outline) for name, outline in outlines.items()}
        best = max(likeness, key=lambda name: likeness[name])
        _, words, spoken = PHRASES[best]
        if likeness[best] < _WHOLE:
            words = f"Only part of {best!r} arrived ({likeness[best]:.2f})."
        return DecodedUtterance(
            text=words, language=spoken, language_probability=1.0, segments=1, implausible=0,
            rejected=False, quality="high",
        )

    return decode


class _Voice:
    voices_artifact = "stand-in"

    def bind(self, voice: str) -> object:
        return voice

    def prepare(self, voice: object, text: str, language: str, *, speed: float = 1.0) -> list[object]:
        del voice, language, speed
        return [text]

    def synthesize(self, batch: object) -> tuple[NDArray[np.float32], int]:
        del batch
        _work("speaking")
        samples = np.arange(int(24_000 * float(os.environ.get(REPLY_S_ENV, "1"))))
        return (0.05 * np.sin(samples * 2 * np.pi * 220 / 24_000)).astype(np.float32), 24_000


def create_synthesizer() -> object:
    return _Voice()


class _Recall:
    def embed_documents(self, texts: list[str]) -> list[NDArray[np.float32]]:
        return [self.embed_query(text) for text in texts]

    def embed_query(self, text: str) -> NDArray[np.float32]:
        vector = np.random.default_rng(abs(hash(text)) % 2**32).standard_normal(384)
        return (vector / np.linalg.norm(vector)).astype(np.float32)


def create_embedder() -> object:
    return _Recall()
