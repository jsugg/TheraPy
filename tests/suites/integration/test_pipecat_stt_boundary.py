from __future__ import annotations

import asyncio
import threading
from dataclasses import dataclass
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

    def __init__(
        self, segments: list[_Segment], info: _TranscriptionInfo
    ) -> None:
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


@pytest.mark.parametrize(
    ("opening_logprob", "expected"), [(-0.1, "Hola me llamo Ana"), (-4.0, "")]
)
def test_transcribe_utterance_keeps_or_rejects_whole_decode(
    opening_logprob: float, expected: str
) -> None:
    fake = _FakeWhisper(
        [
            _Segment(
                " Hola ",
                no_speech_prob=0.99,
                avg_logprob=opening_logprob,
                compression_ratio=3.1,
            ),
            _Segment("me llamo Ana", no_speech_prob=0.99, avg_logprob=-4.0),
        ],
        _TranscriptionInfo("es", 0.94),
    )
    audio = np.array([0.0, 0.5, -0.5], dtype=np.float32)

    text, language, probability = _transcribe_boundary()(
        cast("WhisperModel", fake), audio, None, 0.6
    )

    assert text == expected
    assert language == "es"
    assert probability == 0.94
    assert fake.calls == [(None, False)]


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
