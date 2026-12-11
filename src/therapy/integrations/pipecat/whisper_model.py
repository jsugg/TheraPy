"""Whisper that encodes an utterance's first window once, not twice.

Given no language, faster-whisper's ``transcribe`` encodes the first 30 s window
to detect the language, throws that encoding away, and encodes the window again
to decode it. The encoder is most of a short utterance's decode (2.6 s of 5.5 s
on the production CPU, measured 2026-11-24), and every voice turn arrives without a
language, so every turn paid for it twice.

Here the language is detected from the exact window the decode will encode, and
the decode is handed that encoding back. The decode itself is unchanged. The
detection differs from upstream only for audio shorter than one window, which
upstream reads with one more trailing mel frame (10 ms) than the decode does.
"""

from __future__ import annotations

import threading
from typing import TYPE_CHECKING

import numpy as np
from faster_whisper import WhisperModel
from faster_whisper.audio import pad_or_trim

if TYPE_CHECKING:
    from numpy.typing import NDArray


class _Detected(threading.local):
    """The last detection's window and encoding, per thread.

    Concurrent decodes share one model; a detection's encoding belongs to the
    decode running on the same thread.
    """

    window: tuple[NDArray[np.float32], object] | None = None


class SingleEncodeWhisperModel(WhisperModel):
    """A ``WhisperModel`` whose language detection hands its encoding to the decode."""

    def __init__(
        self,
        model_size_or_path: str | None,
        *,
        device: str = "auto",
        compute_type: str = "default",
        cpu_threads: int = 0,
    ) -> None:
        super().__init__(
            model_size_or_path,
            device=device,
            compute_type=compute_type,
            cpu_threads=cpu_threads,
        )
        self._detected = _Detected()

    def detect_language(
        self,
        audio: NDArray[np.float32] | None = None,
        features: NDArray[np.float32] | None = None,
        vad_filter: bool = False,
        vad_parameters: object = None,
        language_detection_segments: int = 1,
        language_detection_threshold: float = 0.5,
    ) -> tuple[str, float, list[tuple[str, float]]]:
        """Detect from the decode's own first window, keeping its encoding."""
        # ``transcribe`` passes features for one segment; anything else is a
        # caller asking upstream's question, so it gets upstream's answer.
        if audio is not None or features is None or language_detection_segments != 1:
            return super().detect_language(
                audio,
                features,
                vad_filter,
                vad_parameters,
                language_detection_segments,
                language_detection_threshold,
            )
        # ``generate_segments``' first window: it stops one frame short of the end.
        frames = min(self.feature_extractor.nb_max_frames, features.shape[-1] - 1)
        window = pad_or_trim(features[:, :frames])
        encoding = super().encode(window)
        results = self.model.detect_language(encoding)[0]
        # With one segment upstream takes the top language whatever the threshold.
        probabilities = [(token[2:-2], probability) for token, probability in results]
        language, probability = probabilities[0]
        self._detected.window = (window, encoding)
        return language, probability, probabilities

    def encode(self, features: NDArray[np.float32]) -> object:
        """Reuse the detection's encoding when the decode asks for that window."""
        kept = self._detected.window
        if kept is not None:
            # The decode's first encode is the only one it may serve.
            self._detected.window = None
            window, encoding = kept
            if features.shape == window.shape and np.array_equal(features, window):
                return encoding
        return super().encode(features)


__all__ = ["SingleEncodeWhisperModel"]
