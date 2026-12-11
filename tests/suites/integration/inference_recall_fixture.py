"""Process fixture for the inference service's recall lane: a stand-in embedder.

Records to `THERAPY_INFERENCE_FIXTURE_RECALL_LOG_PATH`, apart from the speech
fixtures' markers, and only when a test names it: as the lane's default
embedder it records nothing.
"""

from __future__ import annotations

import hashlib
import os
import time
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

#: The production model's width, so a stand-in answer passes the same checks.
DIMENSION = 384
RECALL_LOG_ENV = "THERAPY_INFERENCE_FIXTURE_RECALL_LOG_PATH"


def _record(marker: str) -> None:
    path = os.environ.get(RECALL_LOG_ENV)
    if not path:
        return
    with Path(path).open("a", encoding="utf-8") as stream:
        stream.write(marker + "\n")
        stream.flush()


def _wait_if_held(text: str) -> None:
    if not text.startswith("hold-"):
        return
    release = Path(os.environ["THERAPY_INFERENCE_FIXTURE_RELEASE_DIR"]) / text
    deadline = time.monotonic() + 10.0
    while not release.exists():
        if time.monotonic() >= deadline:
            raise TimeoutError(f"fixture release did not arrive for {text}")
        time.sleep(0.01)


def stand_in_vector(prefixed: str) -> NDArray[np.float32]:
    """The unit vector this fixture gives one prefixed text; a test recomputes it."""
    digest = hashlib.sha256(prefixed.encode("utf-8")).digest()
    rng = np.random.default_rng(int.from_bytes(digest[:8], "big"))
    vector = rng.standard_normal(DIMENSION)
    return (vector / np.linalg.norm(vector)).astype(np.float32)


class FileControlledEmbedder:
    """Record each text embedded, with this process's pid, and gate `hold-` texts."""

    def embed_documents(self, texts: list[str]) -> list[NDArray[np.float32]]:
        vectors: list[NDArray[np.float32]] = []
        for text in texts:
            _record(f"embed:{os.getpid()}:{text}")
            _wait_if_held(text)
            vectors.append(stand_in_vector(f"passage: {text}"))
        return vectors

    def embed_query(self, text: str) -> NDArray[np.float32]:
        _record(f"embed:{os.getpid()}:{text}")
        _wait_if_held(text)
        return stand_in_vector(f"query: {text}")


def create_embedder() -> FileControlledEmbedder:
    """Build the embedder, recording the build so a test can tell when it ran."""
    _record(f"build:{os.getpid()}")
    return FileControlledEmbedder()


def create_embedder_unless_disabled() -> FileControlledEmbedder:
    """Let the test disable recall on the replacement without changing speech."""
    switch = Path(os.environ["THERAPY_INFERENCE_FIXTURE_DISABLE_RECALL_PATH"])
    if switch.exists():
        raise RuntimeError("fixture recall failed")
    return create_embedder()


def read_markers(path: Path) -> list[str]:
    """Read all complete recall markers."""
    if not path.exists():
        return []
    return path.read_text().splitlines()
