"""NVIDIA Parakeet TDT 0.6b v3 through onnx-asr, behind Whisper's decoder contract.

Selected by ``THERAPY_STT_LOCAL=parakeet``; needs the ``parakeet`` extra.
Parakeet names no language, so the transcript's own words name it.
"""

from collections.abc import Callable
from typing import Literal, Protocol

import numpy as np
from numpy.typing import NDArray

from therapy.dialogue.language_choice import utterance_language
from therapy.inference.types import DecodedUtterance
from therapy.perception.stt import parakeet_quantization, whisper_cpu_threads
from therapy.voice.streaming_stt import SILENT_PEAK_ABS

MODEL_NAME = "nemo-parakeet-tdt-0.6b-v3"


class _Recognizer(Protocol):
    def recognize(
        self, waveform: NDArray[np.float32], *, sample_rate: Literal[16000]
    ) -> str: ...


def parakeet_decoder(
    model: _Recognizer,
) -> Callable[[bytes, float, str | None], DecodedUtterance]:
    """Wrap a loaded model as the inference service's synchronous decoder."""

    def decode(
        audio: bytes, no_speech: float, language: str | None
    ) -> DecodedUtterance:
        pcm = np.frombuffer(audio, dtype=np.int16)
        peak = int(np.abs(pcm.astype(np.int32)).max()) if pcm.size else 0
        if peak < SILENT_PEAK_ABS:
            return DecodedUtterance(
                text="",
                language=None,
                language_probability=0.0,
                segments=0,
                implausible=0,
                rejected=False,
            )
        text = model.recognize(
            pcm.astype(np.float32) / 32768.0, sample_rate=16000
        ).strip()
        if language:
            detected, probability = language, 1.0
        elif text:
            detected, probability = utterance_language(text)
        else:
            detected, probability = None, 0.0
        return DecodedUtterance(
            text=text,
            language=detected,
            language_probability=probability,
            segments=1 if text else 0,
            implausible=0,
            rejected=False,
            no_speech_threshold=no_speech,
            recognizer="parakeet",
        )

    return decode


def load_parakeet_decoder() -> Callable[[bytes, float, str | None], DecodedUtterance]:
    """Load Parakeet with the configured weights, capped to the STT thread budget."""
    try:
        import onnx_asr  # pyright: ignore[reportMissingModuleSource]
    except ImportError as missing:
        raise ImportError(
            "THERAPY_STT_LOCAL=parakeet needs onnx-asr: uv sync --extra parakeet"
        ) from missing
    import onnxruntime as rt

    options = rt.SessionOptions()
    options.intra_op_num_threads = whisper_cpu_threads()
    options.inter_op_num_threads = 1
    quantization = parakeet_quantization()
    model = onnx_asr.load_model(
        MODEL_NAME,
        quantization="int8" if quantization == "int8" else None,
        sess_options=options,
    )
    return parakeet_decoder(model)
