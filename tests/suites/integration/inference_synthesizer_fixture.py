"""Process fixture for synthesis scheduling integration tests."""

from __future__ import annotations

import os
import time
from contextlib import suppress
from dataclasses import dataclass
from pathlib import Path
from typing import cast

import numpy as np
from numpy.typing import NDArray


def record_marker(marker: str) -> None:
    """Append one marker to the fixture log the test reads (`read_markers`)."""
    path = Path(os.environ["THERAPY_INFERENCE_FIXTURE_LOG_PATH"])
    with path.open("a", encoding="utf-8") as stream:
        stream.write(marker + "\n")
        stream.flush()


def _wait_if_held(marker: str) -> None:
    if not marker.startswith("hold-"):
        return
    release = Path(os.environ["THERAPY_INFERENCE_FIXTURE_RELEASE_DIR"]) / marker
    deadline = time.monotonic() + 10.0
    while not release.exists():
        if time.monotonic() >= deadline:
            raise TimeoutError(f"fixture release did not arrive for {marker}")
        time.sleep(0.01)


class FileControlledDecoder:
    """Record and gate each decode by its PCM marker."""

    def __call__(
        self, audio: bytes, no_speech: float, language: str | None
    ) -> dict[str, object]:
        marker = audio.rstrip(b"\0").decode("ascii")
        record_marker(f"decode:{marker}")
        _wait_if_held(marker)
        return {
            "text": marker,
            "language": language or "en",
            "language_probability": 1.0,
            "segments": 1,
            "implausible": 0,
            "rejected": False,
            "rejected_by": [],
            "peak_no_speech_prob": 0.0,
            "lowest_avg_logprob": 0.0,
            "peak_compression_ratio": 0.0,
            "no_speech_threshold": no_speech,
        }


def _attempt_a_session_build(stage: str) -> None:
    """Ask ONNX Runtime for a session, standing in for a model build.

    Only with `THERAPY_INFERENCE_FIXTURE_BUILDS=1`. No model exists at the path,
    so the build fails, and the observer reports the attempt all the same.
    """
    if os.environ.get("THERAPY_INFERENCE_FIXTURE_BUILDS") != "1":
        return
    import onnxruntime

    missing = Path(os.environ["THERAPY_INFERENCE_FIXTURE_LOG_PATH"]).with_name(
        f"{stage}-build.onnx"
    )
    with suppress(Exception):
        onnxruntime.InferenceSession(str(missing), providers=["CPUExecutionProvider"])


@dataclass(frozen=True, slots=True)
class FixtureVoice:
    """A bound voice: what `prepare` needs to accept a reply."""

    name: str


def bind_log_path() -> Path:
    """Where each voice binding is recorded, apart from the batch markers."""
    return Path(os.environ["THERAPY_INFERENCE_FIXTURE_LOG_PATH"]).with_suffix(".binds")


class FileControlledSynthesizer:
    """Bind and record voices, split text into batches, then record and gate each."""

    voices_artifact = "fixture-voices"

    def bind(self, voice: str) -> FixtureVoice:
        _attempt_a_session_build("reply")
        with bind_log_path().open("a", encoding="utf-8") as stream:
            stream.write(f"bind:{voice}\n")
        return FixtureVoice(voice)

    def prepare(self, voice: object, text: str, language: str) -> list[object]:
        del language
        if not isinstance(voice, FixtureVoice):
            raise TypeError("fixture synthesis needs a bound voice")
        return list(text.split("|"))

    def synthesize(self, batch: object) -> tuple[NDArray[np.float32], int]:
        """One sample per batch, or `seconds` of audio for a batch `marker~seconds`."""
        if not isinstance(batch, str):
            raise TypeError("fixture batch must be a string")
        record_marker(f"batch:{batch}")
        marker, _, seconds = batch.partition("~")
        _wait_if_held(marker)
        samples = round(float(seconds) * 24_000) if seconds else 1
        return np.full(samples, len(marker) / 100.0, dtype=np.float32), 24_000


def create_decoder() -> FileControlledDecoder:
    """Build the file-controlled decoder."""
    return FileControlledDecoder()


#: Names a release file: the synthesizer's load waits for it, as a slow model load does.
LOAD_HOLD_ENV = "THERAPY_INFERENCE_FIXTURE_LOAD_HOLD"


def _wait_for_the_load_release() -> None:
    held = os.environ.get(LOAD_HOLD_ENV)
    if not held:
        return
    from therapy.inference.client import warm_timeout_s

    release = Path(os.environ["THERAPY_INFERENCE_FIXTURE_RELEASE_DIR"]) / held
    record_marker(f"load:{held}")
    # Never past the horizon a test waits for the service by.
    deadline = time.monotonic() + warm_timeout_s()
    while not release.exists():
        if time.monotonic() >= deadline:
            raise TimeoutError(f"fixture release did not arrive for {held}")
        time.sleep(0.01)


def create_synthesizer() -> FileControlledSynthesizer:
    """Build the file-controlled synthesizer."""
    _wait_for_the_load_release()
    _attempt_a_session_build("load")
    return FileControlledSynthesizer()


def create_kokoro_synthesizer() -> object:
    """Build the production synthesizer: Kokoro's tokenizer, batching and model."""
    from therapy.integrations.pipecat.pipeline import load_tts_synthesizer

    return load_tts_synthesizer()


#: A reply sentence holding this word fails to synthesize (`create_kokoro_synthesizer_failing_on_a_word`).
UNSAYABLE = "Unsayable"


class _KokoroFailingOnAWord:
    """The production synthesizer, but a sentence holding `UNSAYABLE` fails in
    `prepare`: a stand-in for a synthesis the service cannot carry out."""

    def __init__(self, kokoro: object) -> None:
        self._kokoro = kokoro
        self.voices_artifact = cast(str, getattr(kokoro, "voices_artifact"))  # noqa: B009

    def bind(self, voice: str) -> object:
        return getattr(self._kokoro, "bind")(voice)  # noqa: B009

    def prepare(self, voice: object, text: str, language: str) -> list[object]:
        if UNSAYABLE in text:
            raise ValueError(f"fixture synthesis failed for {text!r}")
        return getattr(self._kokoro, "prepare")(voice, text, language)  # noqa: B009

    def synthesize(self, batch: object) -> object:
        return getattr(self._kokoro, "synthesize")(batch)  # noqa: B009


def create_kokoro_synthesizer_failing_on_a_word() -> _KokoroFailingOnAWord:
    """Build the production synthesizer whose `UNSAYABLE` sentences fail."""
    return _KokoroFailingOnAWord(create_kokoro_synthesizer())


def read_markers(path: Path) -> list[str]:
    """Read all complete fixture markers."""
    if not path.exists():
        return []
    return path.read_text().splitlines()
