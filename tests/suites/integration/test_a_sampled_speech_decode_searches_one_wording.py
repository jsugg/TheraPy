"""The single-wording policy also applies when Whisper samples a fallback."""

from __future__ import annotations

from inspect import signature
from types import SimpleNamespace
from typing import TYPE_CHECKING, cast

import numpy as np
import pytest
from faster_whisper import WhisperModel

from therapy.integrations.pipecat import pipeline

if TYPE_CHECKING:
    from collections.abc import Callable
    from typing import Any

pytestmark = pytest.mark.integration


class _NativeGeneration:
    def __init__(self) -> None:
        self.requests: list[dict[str, object]] = []

    def generate(self, *_args: object, **kwargs: object) -> list[object]:
        self.requests.append(kwargs)
        return [
            SimpleNamespace(sequences_ids=[[1]], scores=[-0.1], no_speech_prob=0.01)
        ]


class _SampledRecogniser:
    """Use the installed fallback algorithm without loading model weights."""

    def __init__(self, native: _NativeGeneration) -> None:
        self.native = native

    def transcribe(
        self, _audio: object, **kwargs: object
    ) -> tuple[list[object], object]:
        options = SimpleNamespace(
            temperatures=(0.2,),
            max_initial_timestamp=1.0,
            max_new_tokens=None,
            beam_size=kwargs["beam_size"],
            # Match the installed transcribe default when the app omits it.
            best_of=kwargs.get(
                "best_of",
                signature(WhisperModel.transcribe).parameters["best_of"].default,
            ),
            patience=1.0,
            length_penalty=1.0,
            repetition_penalty=1.0,
            no_repeat_ngram_size=0,
            suppress_blank=True,
            suppress_tokens=[],
            compression_ratio_threshold=None,
            log_prob_threshold=None,
            no_speech_threshold=None,
        )
        owner = SimpleNamespace(model=self.native, time_precision=0.02, max_length=448)

        def decode_words(_tokens: list[int]) -> str:
            return "heard words"

        tokenizer = SimpleNamespace(decode=decode_words)
        # Exercise the real positive-temperature branch, including its mapping
        # from best_of to the native generator's num_hypotheses.
        boundary = vars(WhisperModel).get("generate_with_fallback")
        assert callable(boundary), "installed Whisper fallback boundary is missing"
        generate = cast(
            "Callable[[object, object, list[int], object, object], object]", boundary
        )
        generate(owner, object(), [1], tokenizer, options)
        return [], SimpleNamespace(language="en", language_probability=0.95)


def test_a_sampled_fallback_requests_one_native_wording() -> None:
    """Observe one complete sampled generation, not just the beam argument."""
    native = _NativeGeneration()
    recogniser = _SampledRecogniser(native)

    pipeline._transcribe_utterance(  # pyright: ignore[reportPrivateUsage]
        cast("Any", recogniser), np.zeros(16, dtype=np.float32), "en", 0.4
    )

    assert len(native.requests) == 1, native.requests
    request = native.requests[0]
    assert request["sampling_temperature"] == 0.2, request
    assert request["num_hypotheses"] == 1, (
        f"the app's one-wording policy widened during temperature fallback: {request}"
    )
