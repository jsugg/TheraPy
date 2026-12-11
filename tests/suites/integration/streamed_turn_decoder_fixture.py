"""Service-process stand-in decoder for the streamed-turn tests: it names what it hears."""

from __future__ import annotations

import hashlib
import os
from pathlib import Path

from therapy.inference.types import DecodedUtterance


def name(pcm: bytes) -> str:
    return "w" + hashlib.sha256(pcm).hexdigest()[:10]


class NamingDecoder:
    """Answers each decode with the digest of its bytes, and logs it with its language."""

    def __call__(self, audio: bytes, no_speech: float, language: str | None) -> DecodedUtterance:
        with Path(os.environ["THERAPY_INFERENCE_FIXTURE_LOG_PATH"]).open("a", encoding="utf-8") as log:
            log.write(f"{name(audio)} {language}\n")
        return DecodedUtterance(
            text=name(audio), language=language or "es", language_probability=0.93,
            segments=1, implausible=0, rejected=False, no_speech_threshold=no_speech,
        )


def create_decoder() -> NamingDecoder:
    return NamingDecoder()


def read_decodes(path: Path) -> list[tuple[str, str]]:
    if not path.exists():
        return []
    return [tuple(line.split(" ", 1)) for line in path.read_text(encoding="utf-8").splitlines()]  # type: ignore[misc]
