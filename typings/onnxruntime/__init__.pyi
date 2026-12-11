"""Only what the voice needs: the session it builds once and shares.

`onnxruntime` ships no stubs. This describes the one call the pipeline makes
against it — constructing the Kokoro session at startup so no connection has to
build one — rather than the whole surface, which nothing here uses.
"""

from collections.abc import Mapping, Sequence

class SessionOptions:
    # The two thread pools the pipeline caps. ONNXRuntime exposes many more
    # knobs; only what is set here is described, for the same reason the class
    # below describes one constructor.
    intra_op_num_threads: int
    inter_op_num_threads: int
    def __init__(self) -> None: ...

class InferenceSession:
    def __init__(
        self,
        path_or_bytes: str,
        *,
        providers: Sequence[str] | None = ...,
        sess_options: SessionOptions | None = ...,
    ) -> None: ...
    # Smart Turn's hands-free check scores on the shared session directly.
    def run(self, output_names: Sequence[str] | None, input_feed: Mapping[str, object]) -> list[object]: ...
    def get_session_options(self) -> SessionOptions: ...
