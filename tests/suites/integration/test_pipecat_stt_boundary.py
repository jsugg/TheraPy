from __future__ import annotations

import asyncio
import re
import shutil
import subprocess
import threading
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import TYPE_CHECKING, Protocol, cast

import numpy as np
import pytest
from numpy.typing import NDArray

if TYPE_CHECKING:
    from faster_whisper import WhisperModel

pytest.importorskip("pipecat")

from pipecat.frames.frames import TranscriptionFrame  # noqa: E402
from pipecat.services.kokoro.tts import KokoroTTSSettings  # noqa: E402
from pipecat.services.whisper.stt import WhisperSTTService  # noqa: E402
from pipecat.transcriptions.language import Language  # noqa: E402

from tests.utils.pipecat_frames_harness import (  # noqa: E402
    MetricCall,
)
from tests.utils.pipecat_frames_harness import metrics as metrics  # noqa: E402
from tests.utils.pipecat_frames_harness import named as _named  # noqa: E402
from therapy.integrations.pipecat import pipeline  # noqa: E402
from therapy.integrations.pipecat.pipeline import (  # noqa: E402
    MultilingualWhisperSTTService,
    tts_settings_for,
    vad_params,
)


@dataclass(frozen=True)
class _Segment:
    text: str
    no_speech_prob: float = 0.05
    avg_logprob: float = -0.1
    compression_ratio: float = 1.0


@dataclass(frozen=True)
class _TranscriptionInfo:
    language: str | None
    language_probability: float


class _FakeWhisper:
    """Small faster-whisper behavioral fake; decoding stays lazy-compatible."""

    def __init__(self, segments: list[_Segment], info: _TranscriptionInfo) -> None:
        self._segments = segments
        self._info = info
        self.calls: list[tuple[str | None, bool]] = []
        self.thread_ids: list[int] = []

    def transcribe(
        self,
        audio: NDArray[np.float32],
        *,
        language: str | None,
        condition_on_previous_text: bool,
    ) -> tuple[list[_Segment], _TranscriptionInfo]:
        assert audio.dtype == np.float32
        self.calls.append((language, condition_on_previous_text))
        self.thread_ids.append(threading.get_ident())
        return self._segments, self._info


class _TranscribeUtterance(Protocol):
    def __call__(
        self,
        model: WhisperModel,
        audio: NDArray[np.float32],
        language: str | None,
        no_speech_threshold: float,
    ) -> tuple[str, str | None, float]: ...


class _LoadWhisper(Protocol):
    def __call__(self, service: MultilingualWhisperSTTService) -> None: ...


def _transcribe_boundary() -> _TranscribeUtterance:
    value = vars(pipeline).get("_transcribe_utterance")
    assert callable(value)
    return cast(_TranscribeUtterance, value)


def _load_boundary() -> _LoadWhisper:
    value = vars(MultilingualWhisperSTTService).get("_load")
    assert callable(value)
    return cast(_LoadWhisper, value)


def test_transcribe_utterance_drops_rejected_segments_from_a_valid_decode() -> None:
    fake = _FakeWhisper(
        [
            _Segment(" Hola "),
            _Segment("You", no_speech_prob=0.860, avg_logprob=-0.923),
            _Segment(" me llamo Ana "),
            _Segment("Me llamo Ana. Me llamo Ana.", compression_ratio=3.1),
        ],
        _TranscriptionInfo("es", 0.94),
    )
    audio = np.array([0.0, 0.5, -0.5], dtype=np.float32)

    text, language, probability = _transcribe_boundary()(
        cast("WhisperModel", fake), audio, None, 0.6
    )

    assert text == "Hola me llamo Ana"
    assert language == "es"
    assert probability == 0.94
    assert fake.calls == [(None, False)]


def test_unsupported_hallucination_redecodes_in_conversation_language(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    foreign = _FakeWhisper(
        [_Segment("뵐게요. 뵐게요.", 0.2, -1.6, 3.1)],
        _TranscriptionInfo("ko", 0.99),
    )
    anchored = _FakeWhisper([_Segment("I need time.")], _TranscriptionInfo("en", 1.0))

    def transcribe(
        audio: NDArray[np.float32],
        *,
        language: str | None,
        condition_on_previous_text: bool,
    ) -> tuple[list[_Segment], _TranscriptionInfo]:
        decoder = foreign if language is None else anchored
        return decoder.transcribe(
            audio,
            language=language,
            condition_on_previous_text=condition_on_previous_text,
        )

    monkeypatch.setattr(MultilingualWhisperSTTService, "_load", lambda _service: None)
    service = MultilingualWhisperSTTService()
    monkeypatch.setattr(service, "_model", SimpleNamespace(transcribe=transcribe))

    async def collect() -> list[str]:
        return [frame.text async for frame in service.run_stt(bytes(3200))]

    assert asyncio.run(collect()) == ["I need time."]
    assert foreign.calls == [(None, False)]
    assert anchored.calls == [("en", False)]


@pytest.fixture(scope="module")
def cached_whisper() -> WhisperModel:
    from faster_whisper import WhisperModel
    from faster_whisper.utils import download_model
    from huggingface_hub.errors import LocalEntryNotFoundError

    try:
        model_path = download_model("small", local_files_only=True)
    except LocalEntryNotFoundError:
        pytest.skip("cached faster-whisper small model is required")
    return WhisperModel(model_path, device="cpu", compute_type="int8", cpu_threads=2)


@pytest.fixture
def flite_audio(tmp_path: Path) -> Callable[[str], NDArray[np.float32]]:
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg is None:
        pytest.skip("ffmpeg with flite is required")
    filters = subprocess.check_output([ffmpeg, "-hide_banner", "-filters"], text=True)
    if "flite" not in filters:
        pytest.skip("ffmpeg with flite is required")

    def synthesize(phrase: str) -> NDArray[np.float32]:
        (tmp_path / "phrase.txt").write_text(phrase, encoding="utf-8")
        audio = subprocess.check_output(
            [
                ffmpeg,
                "-v",
                "error",
                "-f",
                "lavfi",
                "-i",
                "flite=textfile=phrase.txt",
                "-ar",
                "16000",
                "-ac",
                "1",
                "-f",
                "f32le",
                "-",
            ],
            cwd=tmp_path,
        )
        return np.frombuffer(audio, dtype=np.float32)

    return synthesize


@pytest.mark.integration
def test_real_whisper_emits_no_frame_for_silence(
    cached_whisper: WhisperModel, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(pipeline, "_whisper_model", cached_whisper)
    service = MultilingualWhisperSTTService()

    async def collect() -> list[str]:
        return [frame.text async for frame in service.run_stt(bytes(3 * 16000 * 2))]

    texts = asyncio.run(collect())
    print(f"silence frames: {texts!r}")
    assert texts == []


@pytest.mark.integration
def test_real_whisper_drops_noise_tail(
    cached_whisper: WhisperModel, flite_audio: Callable[[str], NDArray[np.float32]]
) -> None:
    noise = np.random.default_rng(32).normal(0, 0.035, 32 * 16000).astype(np.float32)
    audio = np.concatenate((flite_audio("I need time."), noise))
    text, _, _ = _transcribe_boundary()(cached_whisper, audio, None, 0.6)

    print(f"noise tail transcript: {text!r}")
    assert text == "I need time."


@pytest.mark.integration
@pytest.mark.parametrize(
    ("phrase", "repetitions", "expected"),
    [
        ("I need time.", 3, r"I need time[.!]"),
        ("No, no, I need time!", 2, r"No(?:pe)?, no(?:pe)?, I need time[.!]"),
    ],
)
def test_real_whisper_preserves_repetition(
    cached_whisper: WhisperModel,
    flite_audio: Callable[[str], NDArray[np.float32]],
    phrase: str,
    repetitions: int,
    expected: str,
) -> None:
    passage = np.concatenate((flite_audio(phrase), np.zeros(6400, dtype=np.float32)))
    text, _, _ = _transcribe_boundary()(
        cached_whisper, np.tile(passage, repetitions), None, 0.6
    )

    print(f"{phrase!r} x{repetitions}: {text!r}")
    assert re.fullmatch(" ".join([expected] * repetitions), text, re.IGNORECASE)


def test_run_stt_decodes_in_worker_thread_and_records_turn(
    monkeypatch: pytest.MonkeyPatch, metrics: list[MetricCall]
) -> None:
    fake = _FakeWhisper(
        [_Segment("Hoy me siento cansado.")],
        _TranscriptionInfo("es", 0.97),
    )

    def fake_load(service: MultilingualWhisperSTTService) -> None:
        monkeypatch.setattr(service, "_model", cast("WhisperModel", fake))

    monkeypatch.setattr(MultilingualWhisperSTTService, "_load", fake_load)
    recorded: list[tuple[bytes, str, str]] = []
    service = MultilingualWhisperSTTService(
        recorder=lambda audio, text, language: recorded.append((audio, text, language))
    )
    audio = np.full(1_600, 500, dtype=np.int16).tobytes()
    event_loop_thread = threading.get_ident()

    async def collect() -> list[TranscriptionFrame]:
        return [frame async for frame in service.run_stt(audio)]

    frames = asyncio.run(collect())

    assert len(frames) == 1
    assert frames[0].text == "Hoy me siento cansado."
    assert frames[0].language is Language.ES
    assert recorded == [(audio, "Hoy me siento cansado.", "es")]
    assert fake.calls == [(None, False)]
    assert fake.thread_ids
    assert fake.thread_ids[0] != event_loop_thread
    assert _named(metrics, "therapy_stt_realtime_factor") == [
        {"outcome": "success"}
    ]


def test_stt_load_caches_one_model_for_later_services(
    monkeypatch: pytest.MonkeyPatch, metrics: list[MetricCall]
) -> None:
    fake = _FakeWhisper([], _TranscriptionInfo("en", 1.0))
    load = _load_boundary()

    def skip_load(_service: MultilingualWhisperSTTService) -> None:
        return None

    monkeypatch.setattr(MultilingualWhisperSTTService, "_load", skip_load)
    first = MultilingualWhisperSTTService()
    second = MultilingualWhisperSTTService()
    monkeypatch.setattr(pipeline, "_whisper_model", None)

    def base_load(service: WhisperSTTService) -> None:
        monkeypatch.setattr(service, "_model", cast("WhisperModel", fake))

    monkeypatch.setattr(WhisperSTTService, "_load", base_load)

    load(first)
    load(second)

    assert vars(first).get("_model") is fake
    assert vars(second).get("_model") is fake
    assert _named(metrics, "therapy_stt_model_load_seconds") == [
        {"outcome": "success"}
    ]


@pytest.mark.parametrize(
    ("language", "voice", "enum"),
    [
        ("en", "af_heart", Language.EN),
        ("es", "ef_dora", Language.ES),
        ("pt", "pf_dora", Language.PT),
    ],
)
def test_tts_settings_revoice_each_supported_language(
    language: str, voice: str, enum: Language
) -> None:
    settings = tts_settings_for(language).delta
    assert isinstance(settings, KokoroTTSSettings)
    assert settings.voice == voice
    assert settings.language is enum


def test_vad_params_use_defaults_and_env_overrides(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    defaults = vad_params()
    assert defaults.confidence == 0.6
    assert defaults.start_secs == 0.2
    assert defaults.stop_secs == 1.2
    assert defaults.min_volume == 0.3

    monkeypatch.setenv("THERAPY_VAD_CONFIDENCE", "0.72")
    monkeypatch.setenv("THERAPY_VAD_STOP_SECS", "0.85")
    monkeypatch.setenv("THERAPY_VAD_MIN_VOLUME", "0.15")
    overridden = vad_params()
    assert overridden.confidence == 0.72
    assert overridden.stop_secs == 0.85
    assert overridden.min_volume == 0.15
