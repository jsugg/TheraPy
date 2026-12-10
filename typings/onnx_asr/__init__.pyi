from typing import Literal, Protocol

import numpy as np
from numpy.typing import NDArray
from onnxruntime import SessionOptions

class _TextRecognizer(Protocol):
    def recognize(
        self, waveform: NDArray[np.float32], *, sample_rate: Literal[16000]
    ) -> str: ...

def load_model(
    model: str, *, quantization: str | None = ..., sess_options: SessionOptions | None = ...
) -> _TextRecognizer: ...
