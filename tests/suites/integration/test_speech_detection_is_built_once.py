"""Speech detection is built at startup, not while a caller waits.

Every connection used to build its own Silero ONNX session (522 ms in-server on
the AC-14 red of 2026-10-09). The session is now built once; each connection
gets its own detector state over it, and must hear exactly what a detector
with a session of its own hears.
"""

from __future__ import annotations

import wave
from collections.abc import Callable
from pathlib import Path
from typing import cast

import numpy as np
import pytest
from pipecat.audio.vad.silero import SileroOnnxModel, SileroVADAnalyzer
from pipecat.audio.vad.vad_analyzer import VADParams

from therapy.integrations.pipecat import pipeline

_SPEECH = (
    Path(__file__).resolve().parents[2] / "data" / "audio" / "one_sentence_16k.wav"
)
_RATE = 16_000


def _frames() -> list[bytes]:
    with wave.open(str(_SPEECH), "rb") as clip:
        assert clip.getframerate() == _RATE
        pcm = clip.readframes(clip.getnframes())
    width = 512 * 2
    return [pcm[i : i + width] for i in range(0, len(pcm) - width + 1, width)]


@pytest.fixture
def warm(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(pipeline, "_silero_session", None)
    pipeline.prewarm_turn_detection()
    assert pipeline.turn_detection_is_warm()


def test_a_connection_builds_no_detector_session_once_warm(
    warm: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    built: list[object] = []
    original = cast(
        "Callable[..., None]",
        SileroOnnxModel.__init__,  # pyright: ignore[reportUnknownMemberType]
    )

    def counting_init(self: SileroOnnxModel, *args: object, **kwargs: object) -> None:
        built.append(args)
        original(self, *args, **kwargs)

    monkeypatch.setattr(SileroOnnxModel, "__init__", counting_init)

    first = pipeline._VerdictVADAnalyzer(params=VADParams())  # pyright: ignore[reportPrivateUsage]
    second = pipeline._VerdictVADAnalyzer(params=VADParams())  # pyright: ignore[reportPrivateUsage]

    assert built == [], "a connection built its own Silero session"
    assert first._model is not second._model  # pyright: ignore[reportPrivateUsage]
    assert first._model.session is second._model.session  # pyright: ignore[reportPrivateUsage]


def test_shared_session_detectors_hear_what_an_own_session_detector_hears(
    warm: None,
) -> None:
    frames = _frames()
    reference = SileroVADAnalyzer(params=VADParams())
    reference.set_sample_rate(_RATE)
    expected = [reference.voice_confidence(frame) for frame in frames]

    one = pipeline._VerdictVADAnalyzer(params=VADParams())  # pyright: ignore[reportPrivateUsage]
    two = pipeline._VerdictVADAnalyzer(params=VADParams())  # pyright: ignore[reportPrivateUsage]
    one.set_sample_rate(_RATE)
    two.set_sample_rate(_RATE)
    heard_one: list[float] = []
    heard_two: list[float] = []
    for frame in frames:  # interleaved: per-connection state must not bleed
        heard_one.append(one.voice_confidence(frame))
        heard_two.append(two.voice_confidence(frame))

    assert max(expected) > 0.5, "the fixture never scored as speech"
    assert np.array_equal(np.array(heard_one), np.array(expected))
    assert np.array_equal(np.array(heard_two), np.array(expected))
