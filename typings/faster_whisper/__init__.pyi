from collections.abc import Iterable
from typing import Protocol

import numpy as np
from numpy.typing import NDArray

class Segment:
    text: str
    no_speech_prob: float
    avg_logprob: float
    compression_ratio: float

class TranscriptionInfo:
    language: str | None
    language_probability: float

class _WhisperBackend(Protocol):
    def encode(self, *args: object, **kwargs: object) -> object: ...
    def generate(self, *args: object, **kwargs: object) -> object: ...
    def detect_language(
        self, encoder_output: object
    ) -> list[list[tuple[str, float]]]: ...

class _FeatureExtractor:
    nb_max_frames: int

class WhisperModel:
    model: _WhisperBackend
    feature_extractor: _FeatureExtractor

    def __init__(
        self,
        model_size_or_path: str | None,
        *,
        device: str = ...,
        compute_type: str = ...,
        cpu_threads: int = ...,
        local_files_only: bool = ...,
    ) -> None: ...
    def transcribe(
        self,
        audio: NDArray[np.float32],
        *,
        language: str | None = ...,
        condition_on_previous_text: bool = ...,
        beam_size: int = ...,
        best_of: int = ...,
    ) -> tuple[Iterable[Segment], TranscriptionInfo]: ...
    def detect_language(
        self,
        audio: NDArray[np.float32] | None = ...,
        features: NDArray[np.float32] | None = ...,
        vad_filter: bool = ...,
        vad_parameters: object = ...,
        language_detection_segments: int = ...,
        language_detection_threshold: float = ...,
    ) -> tuple[str, float, list[tuple[str, float]]]: ...
    def encode(self, features: NDArray[np.float32]) -> object: ...
