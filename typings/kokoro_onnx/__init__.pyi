"""Only what the voice needs: building an engine around an existing session,
and speaking through one.

`kokoro_onnx` ships no stubs, and pipecat re-exports its `Kokoro` privately.
`from_session` is the seam the pipeline uses to give every connection an engine
that borrows the one ONNX session built at startup, instead of constructing a
new multi-second, GIL-holding one per connection. `create` is the seam the
voice-loop verification script speaks through, so the utterances it sends carry
the same weights the server answers with.
"""

import numpy as np
from numpy.typing import NDArray
from onnxruntime import InferenceSession

class Kokoro:
    def __init__(self, model_path: str, voices_path: str) -> None: ...
    @classmethod
    def from_session(
        cls,
        session: InferenceSession,
        voices_path: str,
    ) -> Kokoro: ...
    def create(
        self,
        text: str,
        voice: str | NDArray[np.float32],
        speed: float = ...,
        lang: str = ...,
        is_phonemes: bool = ...,
        trim: bool = ...,
    ) -> tuple[NDArray[np.float32], int]: ...
