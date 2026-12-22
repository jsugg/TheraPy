"""Put every model the tests load in its cache, so that no test downloads one."""

from __future__ import annotations

import hashlib
import os
import shutil
import urllib.request
from pathlib import Path


def fetch(url: str, sha256: str, destination: Path) -> None:
    """Download `url`; only a whole file with the pinned checksum gets the final name."""
    if destination.exists():
        return
    destination.parent.mkdir(parents=True, exist_ok=True)
    partial = destination.with_name(destination.name + ".partial")
    try:
        with urllib.request.urlopen(url, timeout=60) as response, partial.open("wb") as out:
            shutil.copyfileobj(response, out)
        with partial.open("rb") as downloaded:
            digest = hashlib.file_digest(downloaded, "sha256").hexdigest()
        if digest != sha256:
            raise ValueError(f"{url}: sha256 {digest}, expected {sha256}")
        partial.rename(destination)
    finally:
        partial.unlink(missing_ok=True)


def main() -> None:
    from huggingface_hub import (
        snapshot_download,  # pyright: ignore[reportUnknownVariableType]
    )
    from pipecat.services.kokoro.tts import (
        KOKORO_CACHE_DIR,
        KOKORO_MODEL_URL,
        KOKORO_VOICES_URL,
    )

    from therapy.knowledge.embeddings import FastEmbedBackend

    # Importing Pipecat downloads the tokenizer data, and only logs a failure.
    if not (Path.home() / "nltk_data/tokenizers/punkt_tab").is_dir():
        raise FileNotFoundError("nltk_data/tokenizers/punkt_tab")
    fetch(
        KOKORO_MODEL_URL,
        "7d5df8ecf7d4b1878015a32686053fd0eebe2bc377234608764cc0ef3636a6c5",
        KOKORO_CACHE_DIR / "kokoro-v1.0.onnx",
    )
    fetch(
        KOKORO_VOICES_URL,
        "bca610b8308e8d99f32e6fe4197e7ec01679264efed0cac9140fe9c29f1fbf7d",
        KOKORO_CACHE_DIR / "voices-v1.0.bin",
    )
    # The hub renames a file only once it is whole.
    snapshot_download("Systran/faster-whisper-small")
    os.environ["THERAPY_EMBEDDINGS_CACHE_DIR"] = str(Path.home() / ".cache/therapy/test-embeddings")
    FastEmbedBackend().warm()


if __name__ == "__main__":
    main()
