"""A voice turn encodes its audio once, and still reads the same words.

With no language given, faster-whisper encodes a short utterance twice: once to
detect the language and again to decode it, discarding the first encoding. The
encoder is most of a short decode (2.6 s of 5.5 s on the production CPU, measured
2026-11-24), so every voice turn paid for it twice. Real weights, real
recordings: one encoder pass per window, and the same words, language and
confidence that upstream detection gives.
"""

from __future__ import annotations

import wave
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import pytest
from faster_whisper import WhisperModel

from therapy.integrations.pipecat import pipeline
from therapy.integrations.pipecat.pipeline import MultilingualWhisperSTTService

if TYPE_CHECKING:
    from numpy.typing import NDArray

pytestmark = pytest.mark.integration

AUDIO = Path(__file__).resolve().parents[2] / "data" / "audio"
NO_SPEECH = 0.6


def _pcm(name: str) -> bytes:
    with wave.open(str(AUDIO / name)) as recording:
        assert recording.getframerate() == 16_000
        return recording.readframes(recording.getnframes())


@pytest.mark.parametrize("clip", ["dia-largo.wav", "one_sentence_16k.wav"])
def test_a_detected_language_utterance_is_encoded_once(
    clip: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Pin: one encoder pass, and the decode upstream detection would give."""
    model = MultilingualWhisperSTTService().loaded_model()
    pcm = _pcm(clip)
    audio = np.frombuffer(pcm, dtype=np.int16).astype(np.float32) / 32768.0
    language, probability, _ = WhisperModel.detect_language(model, audio=audio)
    upstream = pipeline._transcribe_utterance(  # pyright: ignore[reportPrivateUsage]
        model, audio, language, NO_SPEECH
    )

    encoded: list[tuple[int, ...]] = []
    real_encode = WhisperModel.encode

    def counting_encode(self: WhisperModel, features: NDArray[np.float32]) -> object:
        encoded.append(features.shape)
        return real_encode(self, features)

    monkeypatch.setattr(WhisperModel, "encode", counting_encode)
    decode = pipeline.load_stt_decoder()(pcm, NO_SPEECH, None)

    assert len(encoded) == 1, f"{clip} was encoded {len(encoded)} times: {encoded}"
    assert decode.language == language
    assert decode.text == upstream.text
    assert decode.text
    assert abs(decode.language_probability - probability) <= 0.02
