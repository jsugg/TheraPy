# pyright: reportPrivateUsage=false
"""`THERAPY_TTS` picks the speech provider; an external one never silences a reply.

Kokoro stays the default and the local fallback. ElevenLabs streams 24 kHz
16-bit mono PCM, the same audio Kokoro produces, so the live voice needs no new
conversion. Its API key reaches the request header and nowhere else: not an
exception, not a log record.
"""

from __future__ import annotations

import asyncio
import io
import json
import logging
from collections.abc import AsyncIterator, Callable, Iterator
from pathlib import Path
from typing import Any

import httpx
import numpy as np
import pytest
from pipecat.frames.frames import ErrorFrame, Frame, TTSAudioRawFrame
from pipecat.services.kokoro.tts import KokoroTTSSettings
from pipecat.transcriptions.language import Language

from tests.utils.pipecat_frames_harness import (
    _SERVICE_DONE,
    _delegated_voice,
    _DelegatedSynthesis,
    _service_audio,
)
from therapy.inference.client import InferenceUnavailable, SynthesisStream
from therapy.integrations.pipecat import pipeline
from therapy.speech import providers
from therapy.speech.providers import (
    ElevenLabsProvider,
    KokoroProvider,
    SpeechProviderError,
    provider_from_environment,
)
from therapy.speech.tts import voice_for

_KEY = "sk-test-secret-0123456789"
_LUNA = "EXAVITQu4vr4xnSDxMaL"
_NICO = "pNInz6obpgDQGcFmaJgB"

_ENVIRONMENT = (
    "THERAPY_TTS",
    "THERAPY_ELEVENLABS_API_KEY_FILE",
    "ELEVENLABS_API_KEY",
    "THERAPY_ELEVENLABS_MODEL",
    *(
        f"THERAPY_ELEVENLABS_VOICE_{persona}{suffix}"
        for persona in ("LUNA", "NICO", "ALDER", "ROWAN")
        for suffix in ("", "_EN", "_ES", "_PT")
    ),
)


@pytest.fixture(autouse=True)
def clean_environment(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    for name in _ENVIRONMENT:
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("THERAPY_DATA_DIR", str(tmp_path / "data"))


def _elevenlabs(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("THERAPY_TTS", "elevenlabs")
    monkeypatch.setenv("ELEVENLABS_API_KEY", _KEY)


class _Recorder:
    """A mocked ElevenLabs endpoint: records each request, answers from a script."""

    def __init__(self, answer: Callable[[httpx.Request], httpx.Response]) -> None:
        self.requests: list[httpx.Request] = []
        self._answer = answer
        self.transport = httpx.MockTransport(self._handle)

    def _handle(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        return self._answer(request)


def _pcm(*chunks: bytes, headers: dict[str, str] | None = None) -> Callable[[httpx.Request], httpx.Response]:
    async def body() -> AsyncIterator[bytes]:
        for chunk in chunks:
            yield chunk

    return lambda _request: httpx.Response(200, content=body(), headers=headers)


def _sync_pcm(*chunks: bytes, headers: dict[str, str] | None = None) -> Callable[[httpx.Request], httpx.Response]:
    def body() -> Iterator[bytes]:
        yield from chunks

    return lambda _request: httpx.Response(200, content=body(), headers=headers)


def _provider(recorder: _Recorder, **overrides: Any) -> ElevenLabsProvider:
    settings: dict[str, Any] = {
        "api_key": _KEY,
        "transport": recorder.transport,
        "sync_transport": recorder.transport,
    }
    settings.update(overrides)
    return ElevenLabsProvider(**settings)


async def _collect(
    provider: ElevenLabsProvider, text: str, *, voice: str, language: str
) -> list[bytes]:
    try:
        return [chunk async for chunk in provider.synthesize_stream(text, voice=voice, language=language)]
    finally:
        await provider.aclose()


# --- selection -------------------------------------------------------------


@pytest.mark.parametrize("value", [None, "", "kokoro", " Kokoro "])
def test_the_default_provider_is_local_kokoro(
    monkeypatch: pytest.MonkeyPatch, value: str | None
) -> None:
    if value is not None:
        monkeypatch.setenv("THERAPY_TTS", value)

    provider = provider_from_environment()

    assert isinstance(provider, KokoroProvider)
    assert provider.name == "kokoro"
    assert provider.sample_rate == 24_000
    assert provider.available
    for persona in (None, "luna", "nico"):
        for language in ("en", "es", "pt"):
            assert provider.voice_for(language, persona) == voice_for(language, persona)
    assert provider.voice_for("en-us", None) == "af_heart"
    assert provider.voice_for("pt-br", "nico") == "pm_alex"


def test_an_unknown_provider_is_refused(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("THERAPY_TTS", "polly")

    with pytest.raises(ValueError, match="THERAPY_TTS"):
        provider_from_environment()


def test_elevenlabs_without_a_key_fails_fast(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("THERAPY_TTS", "elevenlabs")

    with pytest.raises(ValueError, match="THERAPY_ELEVENLABS_API_KEY_FILE"):
        provider_from_environment()


def test_elevenlabs_with_an_empty_key_file_fails_fast(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    key_file = tmp_path / "elevenlabs.key"
    key_file.write_text("  \n", encoding="utf-8")
    monkeypatch.setenv("THERAPY_TTS", "elevenlabs")
    monkeypatch.setenv("THERAPY_ELEVENLABS_API_KEY_FILE", str(key_file))
    monkeypatch.setenv("ELEVENLABS_API_KEY", _KEY)

    with pytest.raises(ValueError, match="THERAPY_ELEVENLABS_API_KEY_FILE"):
        provider_from_environment()


def test_an_unreadable_key_file_fails_fast(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setenv("THERAPY_TTS", "elevenlabs")
    monkeypatch.setenv("THERAPY_ELEVENLABS_API_KEY_FILE", str(tmp_path / "missing"))

    with pytest.raises(ValueError, match="THERAPY_ELEVENLABS_API_KEY_FILE"):
        provider_from_environment()


def test_elevenlabs_reads_its_key_from_the_file_first(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    key_file = tmp_path / "elevenlabs.key"
    key_file.write_text(f"  {_KEY}\n", encoding="utf-8")
    key_file.chmod(0o600)
    monkeypatch.setenv("THERAPY_TTS", "elevenlabs")
    monkeypatch.setenv("THERAPY_ELEVENLABS_API_KEY_FILE", str(key_file))
    monkeypatch.setenv("ELEVENLABS_API_KEY", "sk-from-the-environment")

    provider = provider_from_environment()

    assert isinstance(provider, ElevenLabsProvider)
    assert provider._api_key == _KEY
    assert _KEY not in repr(provider)


def test_elevenlabs_falls_back_to_the_key_variable(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _elevenlabs(monkeypatch)

    provider = provider_from_environment()

    assert isinstance(provider, ElevenLabsProvider)
    assert provider.name == "elevenlabs"
    assert provider.sample_rate == 24_000
    assert provider._api_key == _KEY


# --- voices ----------------------------------------------------------------


def test_each_persona_has_its_own_elevenlabs_voice(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _elevenlabs(monkeypatch)
    provider = provider_from_environment()

    for language in ("en", "es", "pt", "en-us", "pt-br"):
        assert provider.voice_for(language, None) == _LUNA
        assert provider.voice_for(language, "luna") == _LUNA
        assert provider.voice_for(language, "nico") == _NICO
    assert provider.voice_for("en", "nobody") == _LUNA


@pytest.mark.parametrize("persona", ["nico", "alder", "rowan"])
@pytest.mark.parametrize(
    ("language", "kokoro_voice"),
    [("en", "am_michael"), ("es", "em_alex"), ("pt", "pm_alex")],
)
def test_current_and_retired_ids_select_nicos_voice(
    monkeypatch: pytest.MonkeyPatch, persona: str, language: str, kokoro_voice: str
) -> None:
    monkeypatch.delenv(f"THERAPY_VOICE_{language.upper()}", raising=False)
    assert KokoroProvider().voice_for(language, persona) == kokoro_voice
    assert ElevenLabsProvider(_KEY).voice_for(language, persona) == _NICO


@pytest.mark.parametrize("legacy_id", ["alder", "rowan"])
def test_legacy_elevenlabs_voice_settings_apply_to_nico(legacy_id: str) -> None:
    prefix = "THERAPY_ELEVENLABS_VOICE_"
    legacy = legacy_id.upper()
    environ = {
        "THERAPY_TTS": "elevenlabs",
        "ELEVENLABS_API_KEY": _KEY,
        f"{prefix}{legacy}": "legacy-voice",
        f"{prefix}{legacy}_ES": "legacy-es",
        f"{prefix}{legacy}_PT": "legacy-pt",
        f"{prefix}NICO_PT": "nico-pt",
    }
    provider = provider_from_environment(environ)
    assert provider.voice_for("en", "nico") == "legacy-voice"
    assert provider.voice_for("es", "nico") == "legacy-es"
    assert provider.voice_for("pt", legacy_id) == "nico-pt"


def test_persona_voices_follow_the_environment(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _elevenlabs(monkeypatch)
    monkeypatch.setenv("THERAPY_ELEVENLABS_VOICE_LUNA", "luna-voice")
    monkeypatch.setenv("THERAPY_ELEVENLABS_VOICE_NICO", "nico-voice")
    provider = provider_from_environment()

    assert provider.voice_for("es", "luna") == "luna-voice"
    assert provider.voice_for("es", "nico") == "nico-voice"


def test_a_persona_can_have_its_own_brazilian_portuguese_voice(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _elevenlabs(monkeypatch)
    monkeypatch.setenv("THERAPY_ELEVENLABS_VOICE_LUNA_PT", "luna-pt-br")
    monkeypatch.setenv("THERAPY_ELEVENLABS_VOICE_NICO", "nico-voice")
    provider = provider_from_environment()

    assert provider.voice_for("pt-br", "luna") == "luna-pt-br"
    assert provider.voice_for("pt", None) == "luna-pt-br"
    assert provider.voice_for("es", "luna") == _LUNA
    assert provider.voice_for("en-us", "luna") == _LUNA
    assert provider.voice_for("pt-br", "nico") == "nico-voice"


# --- request ---------------------------------------------------------------


@pytest.mark.parametrize(
    ("language", "code"), [("en-us", "en"), ("es", "es"), ("pt-br", "pt")]
)
def test_the_stream_request_carries_key_model_and_language(
    monkeypatch: pytest.MonkeyPatch, language: str, code: str
) -> None:
    _elevenlabs(monkeypatch)
    recorder = _Recorder(_pcm(b"\x01\x00\x02\x00"))
    configured = provider_from_environment()
    assert isinstance(configured, ElevenLabsProvider)
    provider = _provider(
        recorder,
        model=configured._model,
        voices=configured._voices,
    )

    chunks = asyncio.run(
        _collect(
            provider,
            "Hello there.",
            voice=provider.voice_for(language, "nico"),
            language=language,
        )
    )

    assert chunks == [b"\x01\x00\x02\x00"]
    [request] = recorder.requests
    assert request.method == "POST"
    assert request.url.scheme == "https"
    assert request.url.host == "api.elevenlabs.io"
    assert request.url.path == f"/v1/text-to-speech/{_NICO}/stream"
    assert request.url.params["output_format"] == "pcm_24000"
    assert request.headers["xi-api-key"] == _KEY
    body = json.loads(request.content)
    assert body["text"] == "Hello there."
    assert body["model_id"] == "eleven_flash_v2_5"
    assert body["language_code"] == code
    assert set(body["voice_settings"]) >= {"stability", "similarity_boost"}


def test_the_model_follows_the_environment_and_drops_an_unsupported_language(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _elevenlabs(monkeypatch)
    monkeypatch.setenv("THERAPY_ELEVENLABS_MODEL", "eleven_multilingual_v2")
    configured = provider_from_environment()
    assert isinstance(configured, ElevenLabsProvider)
    recorder = _Recorder(_pcm(b"\x00\x00"))
    provider = _provider(recorder, model=configured._model)

    asyncio.run(_collect(provider, "Hola.", voice=_LUNA, language="es"))

    body = json.loads(recorder.requests[0].content)
    assert body["model_id"] == "eleven_multilingual_v2"
    assert "language_code" not in body


def test_every_streamed_chunk_holds_whole_samples() -> None:
    recorder = _Recorder(
        _pcm(b"\x01", b"\x02\x03\x04", b"\x05", b"\x06\x07\x08", b"\x09")
    )
    provider = _provider(recorder)

    chunks = asyncio.run(_collect(provider, "Hello.", voice=_LUNA, language="en"))

    assert all(len(chunk) % 2 == 0 and chunk for chunk in chunks), chunks
    assert b"".join(chunks) == bytes(range(1, 9))


def test_batch_synthesis_returns_whole_samples() -> None:
    recorder = _Recorder(_sync_pcm(b"\x01", b"\x02\x03", b"\x04\x05"))
    provider = _provider(recorder)

    pcm = provider.synthesize("Hello.", voice=_LUNA, language="en")

    assert pcm == b"\x01\x02\x03\x04"
    assert recorder.requests[0].url.params["output_format"] == "pcm_24000"


# --- failures ----------------------------------------------------------------


def _refuse(status: int) -> Callable[[httpx.Request], httpx.Response]:
    return lambda _request: httpx.Response(
        status, json={"detail": {"status": "quota_exceeded"}}
    )


def _raise(
    failure: type[httpx.TransportError],
) -> Callable[[httpx.Request], httpx.Response]:
    def answer(request: httpx.Request) -> httpx.Response:
        raise failure("simulated", request=request)

    return answer


def _assert_no_key(failure: BaseException, log: str) -> None:
    for text in (str(failure), repr(failure), log):
        assert _KEY not in text
    assert failure.__cause__ is None
    assert failure.__context__ is None


@pytest.mark.parametrize(
    ("answer", "status", "reason"),
    [
        (_refuse(401), 401, "HTTP 401"),
        (_refuse(429), 429, "HTTP 429"),
        (_refuse(500), 500, "HTTP 500"),
        (_raise(httpx.ReadTimeout), None, "ReadTimeout"),
        (_raise(httpx.ConnectError), None, "ConnectError"),
    ],
)
def test_a_failed_request_names_only_its_status(
    answer: Callable[[httpx.Request], httpx.Response],
    status: int | None,
    reason: str,
    caplog: pytest.LogCaptureFixture,
) -> None:
    provider = _provider(_Recorder(answer))

    with caplog.at_level(logging.DEBUG):
        with pytest.raises(SpeechProviderError) as raised:
            asyncio.run(_collect(provider, "Hello.", voice=_LUNA, language="en"))

    assert raised.value.status == status
    assert raised.value.reason == reason
    _assert_no_key(raised.value, caplog.text)
    assert not provider.available


def test_a_failed_provider_rests_before_it_is_tried_again(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    now = [1_000.0]
    monkeypatch.setattr(providers.time, "monotonic", lambda: now[0])
    recorder = _Recorder(_refuse(503))
    provider = _provider(recorder)

    with pytest.raises(SpeechProviderError):
        asyncio.run(_collect(provider, "Hello.", voice=_LUNA, language="en"))
    assert not provider.available
    now[0] += providers.ELEVENLABS_COOLDOWN_S + 1

    assert provider.available


# --- the live voice ----------------------------------------------------------


class _AnsweringSynthesis(_DelegatedSynthesis):
    """The local Kokoro fallback: answers every request with one short batch."""

    def synthesize(self, text: str, **kwargs: Any) -> SynthesisStream:
        stream = super().synthesize(text, **kwargs)
        loop = asyncio.get_running_loop()
        samples = np.asarray([0.25, -0.25], dtype=np.float32)
        loop.call_soon(stream.deliver, _service_audio(0, samples))
        loop.call_soon(stream.deliver, _SERVICE_DONE)
        return stream


def _live_voice(
    monkeypatch: pytest.MonkeyPatch,
    recorder: _Recorder,
    *,
    persona: str | None = None,
) -> tuple[pipeline._SharedVoiceKokoroTTSService, _AnsweringSynthesis]:
    _elevenlabs(monkeypatch)
    synthesis = _AnsweringSynthesis()
    _delegated_voice(monkeypatch, synthesis)
    voice = pipeline._bind_connection_voice(
        KokoroTTSSettings(voice="af_heart", language=Language.EN), persona=persona
    )
    vars(voice)["_sample_rate"] = 16_000

    async def discard(context_id: str, frame: object) -> None:
        del context_id, frame

    monkeypatch.setattr(voice, "append_to_audio_context", discard)
    speech = voice._speech
    assert isinstance(speech, ElevenLabsProvider)
    speech._transport = recorder.transport
    return voice, synthesis


def _speak(
    voice: pipeline._SharedVoiceKokoroTTSService, *texts: str
) -> list[list[Frame | None]]:
    async def run() -> list[list[Frame | None]]:
        try:
            return [
                [frame async for frame in voice.run_tts(text, f"context-{index}")]
                for index, text in enumerate(texts)
            ]
        finally:
            await voice._speech.aclose() if voice._speech is not None else None

    return asyncio.run(run())


def _audio(frames: list[Frame | None]) -> list[bytes]:
    return [frame.audio for frame in frames if isinstance(frame, TTSAudioRawFrame)]


def test_the_live_voice_speaks_through_elevenlabs_in_the_persona_voice(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    recorder = _Recorder(_pcm(b"\x10\x00", b"\x20\x00\x30"))
    voice, synthesis = _live_voice(monkeypatch, recorder, persona="nico")

    [frames] = _speak(voice, "Hello there.")

    assert _audio(frames) == [b"resampled:\x10\x00", b"resampled:\x20\x00"]
    assert synthesis.requests == []
    [request] = recorder.requests
    assert request.url.path == f"/v1/text-to-speech/{_NICO}/stream"
    assert json.loads(request.content)["language_code"] == "en"


@pytest.mark.parametrize(
    "answer", [_refuse(429), _refuse(500), _raise(httpx.ReadTimeout)]
)
def test_a_failing_provider_falls_back_to_local_kokoro(
    monkeypatch: pytest.MonkeyPatch,
    broad_log: io.StringIO,
    caplog: pytest.LogCaptureFixture,
    capsys: pytest.CaptureFixture[str],
    answer: Callable[[httpx.Request], httpx.Response],
) -> None:
    recorder = _Recorder(answer)
    voice, synthesis = _live_voice(monkeypatch, recorder, persona="nico")

    with caplog.at_level(logging.DEBUG):
        first, second = _speak(voice, "Hello there.", "Still here.")

    assert len(recorder.requests) == 1, "a resting provider was called again"
    assert [request["text"] for request in synthesis.requests] == [
        "Hello there.",
        "Still here.",
    ]
    assert {request["voice"] for request in synthesis.requests} == {"af_heart"}
    assert _audio(first)
    assert _audio(second)
    log = broad_log.getvalue() + caplog.text + "".join(capsys.readouterr())
    assert "tts.provider_fallback" in log
    assert _KEY not in log


def test_a_reply_cut_off_mid_stream_is_not_repeated(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def body() -> AsyncIterator[bytes]:
        yield b"\x10\x00"
        raise httpx.ReadError("dropped")

    recorder = _Recorder(lambda _request: httpx.Response(200, content=body()))
    voice, synthesis = _live_voice(monkeypatch, recorder)

    [frames] = _speak(voice, "Hello there.")

    assert _audio(frames) == [b"resampled:\x10\x00"]
    assert isinstance(frames[-1], pipeline._SynthesisTruncatedFrame)
    assert frames[-1].context_id == "context-0"
    assert synthesis.requests == []


def test_the_default_live_voice_speaks_through_local_kokoro_only(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    synthesis = _AnsweringSynthesis()
    voice = _delegated_voice(monkeypatch, synthesis)

    [frames] = _speak(voice, "Hello there.")

    assert voice._speech is None
    assert [request["voice"] for request in synthesis.requests] == ["af_heart"]
    assert _audio(frames)


def test_a_delegated_voice_error_marks_pcm_as_truncated(monkeypatch: pytest.MonkeyPatch) -> None:
    synthesis = _DelegatedSynthesis()
    voice = _delegated_voice(monkeypatch, synthesis)

    async def scenario() -> list[Frame | None]:
        async def collect() -> list[Frame | None]:
            return [frame async for frame in voice.run_tts("Hello there.", "context-error")]

        task = asyncio.create_task(collect())
        await asyncio.wait_for(synthesis.started.wait(), timeout=2)
        [stream] = synthesis.streams
        stream.deliver(_service_audio(0, np.asarray([0.25, -0.25], dtype=np.float32)))
        stream.deliver(InferenceUnavailable("synthesize"))
        return await asyncio.wait_for(task, timeout=2)

    frames = asyncio.run(scenario())
    assert len(frames) == 3
    audio, terminal, error = frames
    assert isinstance(audio, TTSAudioRawFrame)
    assert audio.audio
    assert isinstance(terminal, pipeline._SynthesisTruncatedFrame)
    assert terminal.context_id == "context-error"
    assert isinstance(error, ErrorFrame)


def test_elevenlabs_applies_speed_to_each_stream_and_returns_the_audio() -> None:
    recorder = _Recorder(_pcm(b"\x03\x00\x04\x00"))
    provider = _provider(recorder)

    async def consume() -> None:
        try:
            for speed in (0.85, 1.15, 0.85):
                chunks = [
                    chunk async for chunk in provider.synthesize_stream(
                        "Hello", voice=_LUNA, language="en", speed=speed,
                    )
                ]
                assert b"".join(chunks) == b"\x03\x00\x04\x00"
        finally:
            await provider.aclose()

    asyncio.run(consume())
    assert [
        json.loads(request.content)["voice_settings"]["speed"] for request in recorder.requests
    ] == [0.85, 1.15, 0.85]


def test_explicit_elevenlabs_route_uses_stock_voice_and_separate_provider(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from therapy.extensions import TTSRoute
    from therapy.speech.providers import provider_for_route

    _elevenlabs(monkeypatch)
    monkeypatch.setenv("THERAPY_ELEVENLABS_VOICE_LUNA", "env-voice")
    route = TTSRoute("elevenlabs", api_key="foreign-key", model="test-model")
    provider = provider_for_route(route)
    other = provider_for_route(route)
    assert isinstance(provider, ElevenLabsProvider)
    assert other is not provider
    assert provider.model == "test-model"
    assert provider.voice_for("en", "luna") == _LUNA


def test_denied_tts_without_local_fallback_keeps_the_reply_text_only(monkeypatch: pytest.MonkeyPatch) -> None:
    from therapy import extensions
    from therapy.extensions import TTSRoute, WorkerPolicy

    _elevenlabs(monkeypatch)
    synthesis = _AnsweringSynthesis()
    _delegated_voice(monkeypatch, synthesis)
    route = TTSRoute("elevenlabs", api_key="foreign-key", route_stamp="voice:3:1:1", allow_local_fallback=False)
    monkeypatch.setattr(extensions, "_worker_policies", (WorkerPolicy(
        is_route_current=lambda _account, _slot, _stamp: False,
    ),))
    voice = pipeline._bind_connection_voice(
        KokoroTTSSettings(voice="af_heart", language=Language.EN), account_id="account", route=route,
    )
    recorder = _Recorder(_pcm(b"\x01\x00"))
    speech = voice._speech
    assert isinstance(speech, ElevenLabsProvider)
    speech._transport = recorder.transport

    [frames] = _speak(voice, "The words are still here.")
    assert _audio(frames) == []
    [terminal] = [frame for frame in frames if isinstance(frame, pipeline._SynthesisTruncatedFrame)]
    assert terminal.text_only
    assert recorder.requests == []
    assert synthesis.requests == []


# --- one voice resolver -------------------------------------------------------


_EVERY_PERSONA = (None, "luna", "nico", "alder", "rowan", "nobody")
_EVERY_LANGUAGE = ("en", "es", "pt", "en-us", "pt-br")


@pytest.mark.parametrize(
    ("voices", "picks", "reachable"),
    [
        (
            {"nico": "nico-voice", "alder_pt": "alder-pt", "rowan": "rowan-voice"},
            {("pt-br", "nico"): "alder-pt", ("en", "rowan"): "nico-voice", ("es", "alder"): "nico-voice"},
            {"nico-voice", "alder-pt", _LUNA},
        ),
        (
            {"rowan": "rowan-voice", "alder_pt": "alder-pt"},
            {("en", "nico"): "rowan-voice", ("pt", "rowan"): "alder-pt"},
            {"rowan-voice", "alder-pt", _LUNA},
        ),
        ({}, {("pt", "alder"): _NICO, ("es", None): _LUNA}, {_LUNA, _NICO}),
    ],
)
def test_synthesis_and_admission_read_one_voice_resolver(
    voices: dict[str, str],
    picks: dict[tuple[str, str | None], str],
    reachable: set[str],
) -> None:
    provider = ElevenLabsProvider(_KEY, voices=voices)

    for (language, persona), voice in picks.items():
        assert providers.resolve_elevenlabs_voice(voices, language, persona) == voice
    spoken = {
        provider.voice_for(language, persona)
        for language in _EVERY_LANGUAGE
        for persona in _EVERY_PERSONA
    }
    assert spoken == {
        providers.resolve_elevenlabs_voice(voices, language, persona)
        for language in _EVERY_LANGUAGE
        for persona in _EVERY_PERSONA
    }
    assert providers.resolved_elevenlabs_voices(voices) == spoken == reachable


# --- voice settings, speed and markup ----------------------------------------


def _wire(recorder: _Recorder) -> list[dict[str, Any]]:
    return [json.loads(request.content) for request in recorder.requests]


def test_route_voice_settings_merge_over_defaults_per_voice_and_under_the_owners_speed() -> None:
    from therapy.extensions import TTSRoute
    from therapy.speech.providers import provider_for_route

    recorder = _Recorder(_pcm(b"\x01\x00"))
    route = TTSRoute(
        "elevenlabs", api_key=_KEY,
        voice_settings={
            "default": {"stability": 0.75},
            "voice-b": {"similarity_boost": 0.9, "stability": 0.6, "speed": 1.1},
        },
    )
    provider = provider_for_route(route)
    assert isinstance(provider, ElevenLabsProvider)
    provider._transport = recorder.transport

    async def speak() -> None:
        try:
            for voice, speed in (("voice-a", 1.0), ("voice-b", 1.0), ("voice-b", 0.85)):
                [_ async for _ in provider.synthesize_stream("Hi.", voice=voice, language="en", speed=speed)]
        finally:
            await provider.aclose()

    asyncio.run(speak())

    base = {"stability": 0.5, "similarity_boost": 0.75, "style": 0.0, "use_speaker_boost": True}
    assert [body["voice_settings"] for body in _wire(recorder)] == [
        {**base, "stability": 0.75},
        {**base, "stability": 0.6, "similarity_boost": 0.9, "speed": 1.1},
        {**base, "stability": 0.6, "similarity_boost": 0.9, "speed": 0.85},
    ]


def test_a_route_without_voice_settings_sends_the_stock_settings() -> None:
    recorder = _Recorder(_pcm(b"\x01\x00"))
    asyncio.run(_collect(_provider(recorder), "Hi.", voice=_LUNA, language="en"))

    [body] = _wire(recorder)
    assert body["voice_settings"] == {
        "stability": 0.5, "similarity_boost": 0.75, "style": 0.0, "use_speaker_boost": True,
    }


@pytest.mark.parametrize(
    ("model", "honors_speed"),
    [
        ("eleven_v4_turbo", False),
        ("eleven_v4", False),
        ("eleven_v3", False),
        ("eleven_flash_v2_5", True),
        ("eleven_turbo_v2_5", True),
        ("eleven_multilingual_v2", True),
    ],
)
def test_only_models_that_honor_speed_say_so(model: str, honors_speed: bool) -> None:
    assert providers.elevenlabs_model_supports_speed(model) is honors_speed


@pytest.mark.parametrize(
    ("text", "spoken"),
    [
        ("Diga [sim], por favor.", "Diga sim, por favor."),
        ("¿［Sí］?", "¿Sí?"),
        ("[whispering] I hear you.", "whispering I hear you."),
        ("(whispering) I hear you.", "whispering I hear you."),
        ("（whispering） Olá.", "whispering Olá."),
        ("¿（Sí）?", "¿Sí?"),
        ("Respira (bem devagar), tá?", "Respira bem devagar, tá?"),
        ("【Nota】 Hola.", "Nota Hola."),
        ("{laughs} Okay (really).", "laughs Okay really."),
        ("«[Hola]»", "«Hola»"),
        ("<break time=\"2s\"/>", ""),
        ("＜break time=\"1s\"/＞ Oi.", "Oi."),
        ("Respira. <break time=\"1.5s\" /> Agora solta.", "Respira. Agora solta."),
        ("<speak><prosody rate=\"slow\">Calma</prosody></speak>.", "Calma."),
        ("Say <PHONEME alphabet=\"ipa\" ph=\"təˈmeɪtoʊ\">tomato</PHONEME>.", "Say tomato."),
        ("<emphasis level=\"strong\">Now</emphasis>, <say-as interpret-as=\"date\">today</say-as>.", "Now, today."),
        ("<sub alias=\"World Health\">WHO</sub> <mark name=\"a\"/><lang xml:lang=\"es\">hola</lang>.", "WHO hola."),
        ("<voice name=\"x\"><audio src=\"a.mp3\">Hi</audio></voice>", "Hi"),
        ("<whispering>Hi</whispering>", "whispering Hi whispering"),
        ("<p><s></s></p>", ""),
        ("<sub alias=\"Here. Now\">slow breath</sub>", "slow breath"),
        ("x<y>z", "x<y>z"),
        ('If x <s>z, <s xml:lang="en-US">pause</s>.', "If x z, pause."),
        ('<speak>Before the break<break time="1s"/><p>First. Second.</p></speak>', "Before the break First. Second."),
        ("If <emphasis>x</emphasis> <s>z.", "If x z."),
        ("x<s/2", "x<s/2"),
        ('<sub alias="say \uff1chi\uff1e. Please wait">Breathe now.</sub>', "Breathe now."),
        ("Take a breath<break", "Take a breath"),
        ("<s ()>Breathe now.</s>", "Breathe now."),
        ("<s <break/>>Breathe now.", "Breathe now."),
        ("<s " * 25 + "<break/>" + ">" * 25 + "Breathe now.", "Breathe now."),
        ("<sub alias=https://example.org/a\uff1eBreathe now.</sub>", "Breathe now."),
        ('https://example.com/a(b)\uff1cbreak time="1s"/\uff1eNow.', "https://example.com/a(b) Now."),
        ("See https://example.com/a(b) now.", "See https://example.com/a(b) now."),
        ("See (https://example.com/a(b)).", "See https://example.com/a(b)."),
        ("If x < 5 and y > 3, stop.", "If x < 5 and y > 3, stop."),
        ("x<5 and y>3", "x<5 and y>3"),
        ("If a < b and c > d, stop.", "If a < b and c > d, stop."),
        ("I <3 you.", "I <3 you."),
        ("Hello  there.", "Hello  there."),
    ],
)
def test_markup_is_neutralized_and_its_words_kept(text: str, spoken: str) -> None:
    assert providers.neutralize_markup(text) == spoken


@pytest.mark.parametrize("model", ["eleven_v4_turbo", "eleven_flash_v2_5"])
def test_every_elevenlabs_model_receives_neutralized_text(model: str) -> None:
    recorder = _Recorder(_pcm(b"\x01\x00"))
    asyncio.run(_collect(
        _provider(recorder, model=model),
        "Diga [sim], <break time=\"3s\"/> por favor.", voice=_LUNA, language="pt",
    ))
    sync = _Recorder(_sync_pcm(b"\x01\x00"))
    _provider(sync, model=model).synthesize("[warmly] Olá.", voice=_LUNA, language="pt")

    assert [body["text"] for body in _wire(recorder) + _wire(sync)] == [
        "Diga sim, por favor.", "warmly Olá.",
    ]


@pytest.mark.parametrize("text", ["<break time=\"2s\"/>", "＜break time=\"1s\"/＞ .", "()", "（）", "<p><s></s></p>"])
def test_a_markup_only_sentence_is_never_spoken_by_any_provider(
    monkeypatch: pytest.MonkeyPatch, text: str,
) -> None:
    recorder = _Recorder(_pcm(b"\x10\x00"))
    voice, synthesis = _live_voice(monkeypatch, recorder)

    [frames] = _speak(voice, text)

    assert recorder.requests == []
    assert synthesis.requests == []
    assert _audio(frames) == []


@pytest.mark.parametrize("answer", [_refuse(500), _raise(httpx.ReadTimeout)])
def test_the_local_fallback_hears_the_same_words_elevenlabs_was_sent(
    monkeypatch: pytest.MonkeyPatch, answer: Callable[[httpx.Request], httpx.Response],
) -> None:
    recorder = _Recorder(answer)
    voice, synthesis = _live_voice(monkeypatch, recorder)

    _speak(voice, "Respira. <break time=\"1s\"/> [calmly] Agora.")

    assert [body["text"] for body in _wire(recorder)] == ["Respira. calmly Agora."]
    assert [request["text"] for request in synthesis.requests] == ["Respira. calmly Agora."]


# --- usage receipts -----------------------------------------------------------


def _held_body(
    request_seen: asyncio.Event, release: asyncio.Event, headers: dict[str, str],
) -> Callable[[httpx.Request], httpx.Response]:
    async def body() -> AsyncIterator[bytes]:
        request_seen.set()
        await release.wait()
        yield b"\x01\x00"

    return lambda _request: httpx.Response(200, headers=headers, content=body())


@pytest.mark.parametrize(
    ("headers", "cost", "request_id"),
    [
        ({"character-cost": "28", "request-id": "req-1"}, 28.0, "req-1"),
        ({"character-cost": "nan"}, None, None),
        ({"character-cost": "-1"}, None, None),
        ({"character-cost": "inf"}, None, None),
        ({"character-cost": "lots"}, None, None),
        ({}, None, None),
    ],
)
def test_usage_is_reported_on_the_status_line_before_any_audio_and_survives_a_barge_in(
    headers: dict[str, str], cost: float | None, request_id: str | None,
) -> None:
    receipts: list[tuple[int, float | None, str | None]] = []

    def record(characters: int, cost_units: float | None, request_id: str | None) -> None:
        receipts.append((characters, cost_units, request_id))

    async def scenario() -> None:
        request_seen, release = asyncio.Event(), asyncio.Event()
        provider = _provider(_Recorder(_held_body(request_seen, release, headers)))

        async def listen() -> None:
            with providers.elevenlabs_usage(record):
                async for _chunk in provider.synthesize_stream(
                    "Diga [sim], por favor.", voice=_LUNA, language="pt",
                ):
                    pytest.fail("no audio was released")

        listening = asyncio.create_task(listen())
        await asyncio.wait_for(request_seen.wait(), timeout=2)
        assert receipts == [(len("Diga sim, por favor."), cost, request_id)]
        listening.cancel()
        with pytest.raises(asyncio.CancelledError):
            await listening
        await provider.aclose()

    asyncio.run(scenario())
    assert len(receipts) == 1


@pytest.mark.parametrize("answer", [_refuse(401), _refuse(500), _raise(httpx.ConnectError)])
def test_a_refused_request_reports_no_usage(answer: Callable[[httpx.Request], httpx.Response]) -> None:
    receipts: list[int] = []

    def record(characters: int, cost_units: float | None, request_id: str | None) -> None:
        del cost_units, request_id
        receipts.append(characters)

    async def scenario() -> None:
        with providers.elevenlabs_usage(record):
            await _collect(_provider(_Recorder(answer)), "Hello.", voice=_LUNA, language="en")

    with pytest.raises(SpeechProviderError):
        asyncio.run(scenario())
    assert receipts == []


def _billed_voice(
    monkeypatch: pytest.MonkeyPatch, recorder: _Recorder, reports: list[object],
) -> pipeline._SharedVoiceKokoroTTSService:
    from therapy import extensions
    from therapy.extensions import TTSRoute, WorkerPolicy

    _delegated_voice(monkeypatch, _AnsweringSynthesis())
    monkeypatch.setattr(extensions, "_worker_policies", (WorkerPolicy(
        is_route_current=lambda _account, _slot, _stamp: True,
        record_tts_usage=reports.append,
    ),))
    route = TTSRoute(
        "elevenlabs", api_key=_KEY, model="eleven_v4_turbo", credential_ref="tts-key",
        route_id="voice-route", route_stamp="voice:7:1:1",
    )
    voice = pipeline._bind_connection_voice(
        KokoroTTSSettings(voice="af_heart", language=Language.EN), account_id="account-1", route=route,
    )
    vars(voice)["_sample_rate"] = 16_000

    async def discard(context_id: str, frame: object) -> None:
        del context_id, frame

    monkeypatch.setattr(voice, "append_to_audio_context", discard)
    speech = voice._speech
    assert isinstance(speech, ElevenLabsProvider)
    speech._transport = recorder.transport
    return voice


def test_a_reply_the_owner_talks_over_is_still_billed_off_the_audio_path(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from therapy.extensions import TTSUsageReport
    from therapy.observability.model import WorkloadClass

    reports: list[object] = []
    backlog: list[asyncio.Event] = []
    run_in_thread = pipeline.run_in_thread

    async def behind_a_backlog(workload: WorkloadClass, func: Callable[..., Any], *args: Any) -> Any:
        if workload is WorkloadClass.BACKGROUND:
            await backlog[0].wait()
        return await run_in_thread(workload, func, *args)

    monkeypatch.setattr(pipeline, "run_in_thread", behind_a_backlog)

    async def scenario() -> None:
        backlog.append(asyncio.Event())
        request_seen, release = asyncio.Event(), asyncio.Event()
        recorder = _Recorder(_held_body(
            request_seen, release, {"character-cost": "28", "request-id": "req-9"},
        ))
        voice = _billed_voice(monkeypatch, recorder, reports)

        async def speak() -> None:
            async for _frame in voice.run_tts("[softly] I hear you.", "context-barge"):
                pytest.fail("no audio was released")

        speaking = asyncio.create_task(speak())
        await asyncio.wait_for(request_seen.wait(), timeout=2)
        speaking.cancel()
        with pytest.raises(asyncio.CancelledError):
            await speaking
        assert reports == []
        backlog[0].set()
        for _ in range(200):
            if reports:
                break
            await asyncio.sleep(0.01)
        assert voice._speech is not None
        await voice._speech.aclose()

    asyncio.run(scenario())

    [report] = reports
    assert isinstance(report, TTSUsageReport)
    assert report.attempt_id
    assert report == TTSUsageReport(
        account_id="account-1", attempt_id=report.attempt_id, provider="elevenlabs",
        model="eleven_v4_turbo", credential_ref="tts-key", route_id="voice-route",
        route_stamp="voice:7:1:1", characters=len("softly I hear you."),
        provider_cost_units=28.0, provider_request_id="req-9",
    )


def test_a_slow_usage_recorder_never_holds_the_audio(monkeypatch: pytest.MonkeyPatch) -> None:
    import threading

    entered, release = threading.Event(), threading.Event()
    reports: list[object] = []

    def slow_record(report: object) -> None:
        entered.set()
        release.wait(5)
        reports.append(report)

    recorder = _Recorder(_pcm(b"\x10\x00", b"\x20\x00"))
    voice = _billed_voice(monkeypatch, recorder, reports)
    from therapy import extensions
    from therapy.extensions import WorkerPolicy

    monkeypatch.setattr(extensions, "_worker_policies", (WorkerPolicy(
        is_route_current=lambda _account, _slot, _stamp: True, record_tts_usage=slow_record,
    ),))

    async def scenario() -> list[Frame | None]:
        try:
            frames = [frame async for frame in voice.run_tts("Hello there.", "context-slow")]
            assert entered.wait(2)
            assert reports == []
            return frames
        finally:
            release.set()
            assert voice._speech is not None
            await voice._speech.aclose()

    frames = asyncio.run(scenario())
    assert _audio(frames) == [b"resampled:\x10\x00", b"resampled:\x20\x00"]


def test_every_context_teardown_forgets_its_speed_and_cutoff(monkeypatch: pytest.MonkeyPatch) -> None:
    from pipecat.frames.frames import CancelFrame

    voice, _synthesis = _live_voice(monkeypatch, _Recorder(_pcm(b"\x10\x00")))

    def remember(*contexts: str) -> None:
        for context_id in contexts:
            voice._context_speeds[context_id] = 0.85
            voice._speech_cutoffs.add(context_id)
            voice._external_spoke_contexts.add(context_id)
            voice._local_spoke_contexts.add(context_id)
            voice._speech_aborts[context_id] = asyncio.Event()

    async def scenario() -> None:
        remember("completed", "interrupted", "kept")
        await voice.on_audio_context_completed("completed")
        assert voice._external_spoke_contexts == {"interrupted", "kept"}
        assert voice._local_spoke_contexts == {"interrupted", "kept"}
        assert set(voice._speech_aborts) == {"interrupted", "kept"}
        await voice.on_audio_context_interrupted("interrupted")
        assert voice._context_speeds == {"kept": 0.85}
        assert voice._speech_cutoffs == {"kept"}
        assert voice._external_spoke_contexts == {"kept"}
        assert voice._local_spoke_contexts == {"kept"}
        assert set(voice._speech_aborts) == {"kept"}
        remember("aborted")
        await voice.reset_tts_path_state("abort", CancelFrame(), pipeline.FrameDirection.DOWNSTREAM)
        assert voice._context_speeds == {}
        assert voice._speech_cutoffs == set()
        assert voice._external_spoke_contexts == set()
        assert voice._local_spoke_contexts == set()
        assert voice._speech_aborts == {}
        remember("cancelled")
        monkeypatch.setattr(pipeline.KokoroTTSService, "cancel", _noop_cancel)
        await voice.cancel(CancelFrame())
        assert voice._context_speeds == {}
        assert voice._speech_cutoffs == set()
        assert voice._external_spoke_contexts == set()
        assert voice._local_spoke_contexts == set()
        assert voice._speech_aborts == {}

    asyncio.run(scenario())


async def _noop_cancel(self: object, frame: object) -> None:
    del self, frame


def test_env_elevenlabs_bills_when_policy_registers_only_record_tts_usage(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from therapy import extensions
    from therapy.extensions import TTSUsageReport, WorkerPolicy

    _delegated_voice(monkeypatch, _AnsweringSynthesis())
    monkeypatch.setenv("THERAPY_TTS", "elevenlabs")
    monkeypatch.setenv("ELEVENLABS_API_KEY", "sk-env-only")
    monkeypatch.setenv("THERAPY_ELEVENLABS_MODEL", "eleven_v4_turbo")
    reports: list[TTSUsageReport] = []
    monkeypatch.setattr(extensions, "_extensions", ())
    monkeypatch.setattr(
        extensions,
        "_worker_policies",
        (WorkerPolicy(record_tts_usage=reports.append),),
    )

    recorder = _Recorder(_pcm(b"\x10\x00", headers={"character-cost": "12", "request-id": "req-env"}))

    def _from_env(*_args: object, **_kwargs: object) -> ElevenLabsProvider:
        return _provider(recorder, model="eleven_v4_turbo")

    monkeypatch.setattr(providers, "provider_from_environment", _from_env)
    settings = KokoroTTSSettings(voice=voice_for("en", "luna"), language=Language.EN)
    voice = pipeline._build_connection_voice_for_policy(settings, persona="luna", policy_account_id="acct-env-1")
    vars(voice)["_sample_rate"] = 16_000

    async def discard(context_id: str, frame: object) -> None:
        del context_id, frame

    monkeypatch.setattr(voice, "append_to_audio_context", discard)

    async def scenario() -> list[Frame | None]:
        try:
            return [frame async for frame in voice.run_tts("Hello world.", "ctx-env-only")]
        finally:
            await voice.cleanup()
            await pipeline.drain_tts_usage_reports(timeout_s=5.0)

    frames = asyncio.run(scenario())
    assert _audio(frames) == [b"resampled:\x10\x00"]
    assert len(reports) == 1
    assert reports[0].account_id == "acct-env-1"
    assert reports[0].characters == len("Hello world.")
    assert reports[0].provider_cost_units == 12.0
    assert reports[0].provider_request_id == "req-env"


def test_synchronous_elevenlabs_synthesize_reports_usage_headers() -> None:
    seen: list[tuple[int, float | None, str | None]] = []
    sync_recorder = _Recorder(_sync_pcm(b"\x10\x00", headers={"character-cost": "19", "request-id": "req-sync"}))
    provider = _provider(sync_recorder, model="eleven_v4_turbo")

    with providers.elevenlabs_usage(lambda chars, units, req_id: seen.append((chars, units, req_id))):
        pcm = provider.synthesize("Olá mundo.", voice=_LUNA, language="pt")

    assert pcm == b"\x10\x00"
    assert seen == [(len("Olá mundo."), 19.0, "req-sync")]


def test_tts_usage_backlog_is_spooled_without_drops_retries_errors_and_drains_on_cleanup(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import threading

    from therapy import extensions
    from therapy.extensions import TTSUsageReport, WorkerPolicy

    entered, release = threading.Event(), threading.Event()
    recorded: list[str] = []
    events: list[tuple[str, dict[str, object]]] = []
    boom_failed = False

    def blocked_then_fail_once(report: TTSUsageReport) -> None:
        nonlocal boom_failed
        if report.attempt_id == "first":
            entered.set()
            release.wait(5)
        if report.attempt_id == "boom" and not boom_failed:
            boom_failed = True
            raise RuntimeError("sqlite locked")
        recorded.append(report.attempt_id)

    monkeypatch.setattr(extensions, "_extensions", ())
    monkeypatch.setattr(
        extensions, "_worker_policies", (WorkerPolicy(record_tts_usage=blocked_then_fail_once),)
    )
    def _capture_event(name: str, **kwargs: object) -> None:
        events.append((name, kwargs))

    monkeypatch.setattr(pipeline, "emit_event", _capture_event)
    monkeypatch.setattr("therapy.observability.logging.emit_event", _capture_event)

    def _mk(attempt_id: str) -> TTSUsageReport:
        return TTSUsageReport(
            account_id="acct-1",
            attempt_id=attempt_id,
            provider="elevenlabs",
            model="eleven_v4_turbo",
            credential_ref="k",
            route_id="r",
            route_stamp="s",
            characters=10,
            provider_cost_units=2.0,
            provider_request_id=None,
        )

    burst = 100

    async def scenario() -> None:
        pipeline._report_tts_usage_in_background(_mk("first"))
        await asyncio.to_thread(entered.wait, 2)
        pipeline._report_tts_usage_in_background(_mk("boom"))
        for i in range(burst):
            pipeline._report_tts_usage_in_background(_mk(f"item-{i}"))
        # Backlog is durably spooled on disk with zero dropped receipts.
        assert not any(
            name == "tts.usage_report" and kw.get("outcome") == "dropped" for name, kw in events
        )
        release.set()
        await pipeline.drain_tts_usage_reports(timeout_s=5.0)

    asyncio.run(scenario())
    assert recorded == ["first", "boom", *(f"item-{i}" for i in range(burst))]
    assert any(
        name == "tts.usage_report" and kw.get("outcome") == "error" and kw.get("error_type") == "RuntimeError"
        for name, kw in events
    )


def test_streamed_ssml_attribute_does_not_split_sentences_into_fragments(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Streaming `<sub alias="Here. Now">slow breath</sub>` across chunks must
    neutralize the tag before sentence aggregation so neither ElevenLabs nor
    Kokoro sees broken attribute fragments."""
    from collections.abc import AsyncGenerator

    recorder = _Recorder(_pcm(b"\x10\x00"))
    voice, _synthesis = _live_voice(monkeypatch, recorder)

    async def scenario() -> list[str]:
        spoken_texts: list[str] = []
        orig_run_tts = voice.run_tts

        async def spy_run_tts(text: str, context_id: str) -> AsyncGenerator[Frame | None, None]:
            spoken_texts.append(text)
            async for frame in orig_run_tts(text, context_id):
                yield frame

        monkeypatch.setattr(voice, "run_tts", spy_run_tts)
        chunks = ["<sub ", 'alias="Here.', ' Now">slow ', "breath</s", "ub>"]
        aggregated: list[str] = []
        for chunk in chunks:
            async for agg in voice._text_aggregator.aggregate(chunk):
                aggregated.append(agg.text)
        flushed = await voice._text_aggregator.flush()
        if flushed is not None and flushed.text:
            aggregated.append(flushed.text)
        for sentence in aggregated:
            async for _ in voice.run_tts(sentence, "ctx-ssml-stream"):
                pass
        assert voice._speech is not None
        await voice._speech.aclose()
        return spoken_texts

    spoken = asyncio.run(scenario())
    assert spoken == ["slow breath"]
    assert [body["text"] for body in _wire(recorder)] == ["slow breath"]
    for req_text in [body["text"] for body in _wire(recorder)]:
        assert "alias" not in str(req_text)
        assert "Here" not in str(req_text)
        assert "Now" not in str(req_text)


@pytest.mark.parametrize(
    ("chunks", "expected"),
    [
        (["Take<sub ", 'alias="Here.', ' Now"> a ', "breath</s", "ub>."], ["Take a breath."]),
        (["<sub ", 'alias="a > b.', ' Next">slow ', "breath</sub>"], ["slow breath"]),
        (["<sub\n ", 'alias="Here.\n', 'Now">slow ', "breath</sub>"], ["slow breath"]),
        (["x<", "y>", "z."], ["x<y>z."]),
        (
            ["<sub alias=\"", "x" * 600, " INTERNAL ALIAS. ", "y" * 100, '">slow ', "breath</sub>"],
            ["slow breath"],
        ),
    ],
)
def test_streamed_ssml_after_word_quoted_gt_and_multiline_attributes_never_leak(
    monkeypatch: pytest.MonkeyPatch,
    chunks: list[str],
    expected: list[str],
) -> None:
    recorder = _Recorder(_pcm(b"\x10\x00"))
    voice, _synthesis = _live_voice(monkeypatch, recorder)

    async def scenario() -> None:
        aggregated: list[str] = []
        for chunk in chunks:
            async for agg in voice._text_aggregator.aggregate(chunk):
                aggregated.append(agg.text)
        flushed = await voice._text_aggregator.flush()
        if flushed is not None and flushed.text:
            aggregated.append(flushed.text)
        for sentence in aggregated:
            async for _ in voice.run_tts(sentence, "ctx-ssml-edge"):
                pass
        assert voice._speech is not None
        await voice._speech.aclose()

    asyncio.run(scenario())
    assert [body["text"] for body in _wire(recorder)] == expected


@pytest.mark.parametrize(
    ("chunks", "first_sentence"),
    [
        (("<don't", "> First sentence. ", "Second sentence. ", "Tail"), "don't First sentence."),
        (("<don't ", "rush> First sentence. ", "Second sentence. ", "Tail"), "<don't rush> First sentence."),
    ],
    ids=["single-token-apostrophe-tag", "multi-word-apostrophe-angle"],
)
def test_apostrophe_inside_angle_tag_does_not_stall_streamed_sentences(
    monkeypatch: pytest.MonkeyPatch,
    chunks: tuple[str, ...],
    first_sentence: str,
) -> None:
    """An apostrophe like `<don't>` or `<don't rush>` is not an attribute quote:
    on Kokoro it must not stall subsequent sentences until flush(), and on
    ElevenLabs the sanitizer must release it immediately while buffering the
    whole reply until flush()."""
    kokoro_voice = _delegated_voice(monkeypatch, _AnsweringSynthesis())
    recorder = _Recorder(_pcm(b"\x10\x00"))
    el_voice, _synthesis = _live_voice(monkeypatch, recorder)

    async def scenario() -> tuple[list[str], list[str], str, str]:
        kokoro_before_flush: list[str] = []
        for chunk in chunks:
            async for agg in kokoro_voice._text_aggregator.aggregate(chunk):
                kokoro_before_flush.append(agg.text)

        el_before_flush: list[str] = []
        for chunk in chunks:
            async for agg in el_voice._text_aggregator.aggregate(chunk):
                el_before_flush.append(agg.text)
        el_agg = el_voice._text_aggregator
        assert isinstance(el_agg, pipeline._MarkupSanitizingTextAggregator)
        pending_after_feed = el_agg._sanitizer.buffered_text
        flushed = await el_agg.flush()
        assert flushed is not None
        assert el_voice._speech is not None
        await el_voice._speech.aclose()
        return kokoro_before_flush, el_before_flush, pending_after_feed, flushed.text

    kokoro_emitted, el_emitted, pending_after_feed, el_flushed = asyncio.run(scenario())
    assert len(kokoro_emitted) >= 2
    assert kokoro_emitted[0] == first_sentence
    assert kokoro_emitted[1] == "Second sentence."
    assert el_emitted == []
    assert pending_after_feed == ""
    assert el_flushed == f"{first_sentence} Second sentence. Tail"


@pytest.mark.parametrize(
    ("turn1_chunks", "expected_first"),
    [
        (["Take a breath. ", '<sub alias="', "x" * 600], "Take a breath."),
        (["Take a breath. ", '<sub alias="SECRET ATTR'], "Take a breath."),
        (["Take a breath. ", "<sub alias"], "Take a breath."),
        (["Take a breath", "<break"], "Take a breath"),
        (["Take a breath", "<s xml:lang"], "Take a breath"),
    ],
    ids=[
        "long-unterminated-ssml",
        "short-unterminated-ssml",
        "truncated-before-equals-ssml",
        "after-word-multi-letter-ssml-head",
        "after-word-single-letter-ssml-attr",
    ],
)
def test_unterminated_ssml_on_turn_end_discards_incomplete_tag_and_next_turn_speaks(
    monkeypatch: pytest.MonkeyPatch,
    turn1_chunks: list[str],
    expected_first: str,
) -> None:
    """An unterminated SSML tag at response end (short, truncated before `=`,
    or >512 chars) must be discarded at flush() without leaking attributes AND
    must reset parser state so the next reply speaks normally on both ElevenLabs
    and the Kokoro fallback."""
    recorder = _Recorder(_pcm(b"\x10\x00"))
    voice, _synthesis = _live_voice(monkeypatch, recorder)

    fallback_recorder = _Recorder(_refuse(500))
    fallback_voice, fallback_synthesis = _live_voice(monkeypatch, fallback_recorder)

    async def speak_turn(target: Any, chunks: list[str], ctx: str) -> None:
        aggregated: list[str] = []
        for chunk in chunks:
            async for agg in target._text_aggregator.aggregate(chunk):
                aggregated.append(agg.text)
        flushed = await target._text_aggregator.flush()
        if flushed is not None and flushed.text:
            aggregated.append(flushed.text)
        for sentence in aggregated:
            async for _ in target.run_tts(sentence, ctx):
                pass

    async def scenario() -> None:
        for target, prefix in ((voice, "el"), (fallback_voice, "kokoro")):
            await speak_turn(target, turn1_chunks, f"ctx-{prefix}-1")
            await speak_turn(target, ["Next turn speaks cleanly."], f"ctx-{prefix}-2")
            assert target._speech is not None
            await target._speech.aclose()

    asyncio.run(scenario())
    sent = [str(body["text"]) for body in _wire(recorder)]
    kokoro_sent = [request["text"] for request in fallback_synthesis.requests]
    assert sent == [expected_first, "Next turn speaks cleanly."]
    assert kokoro_sent == [expected_first, "Next turn speaks cleanly."]
    assert all("SECRET" not in text and "alias" not in text and "xml:lang" not in text for text in (*sent, *kokoro_sent))


@pytest.mark.parametrize(
    ("chunks", "expected"),
    [
        (["If x<s ", "then leave it alone."], ["If x<s then leave it alone."]),
        (["If x <s ", "then leave it alone."], ["If x <s then leave it alone."]),
        (["If x<s and ", "y>z."], ["If x<s and y>z."]),
        (["If x <s and ", "y>z."], ["If x <s and y>z."]),
        (["If x <y>", "z."], ["If x <y>z."]),
        (["If x ", "<s>", "z."], ["If x z."]),
        (["If x", "<s>", "z."], ["If x z."]),
        (["If <emphasis>x</emphasis> ", "<s>z."], ["If x z."]),
        (["<s>", "Hello.", "</s>"], ["Hello."]),
        (["<s >", "Hello.", "</s>"], ["Hello."]),
        (["If x <s>z and ", "<s>real</s>."], ["If x z and real."]),
        (
            ["If x ", "<s>", "z, ", '<s xml:lang="en-US">', "pause", "</s>."],
            ["If x z, pause."],
        ),
        (
            ['If x <s>z, <s xml:lang="en-US">pause</s>.'],
            ["If x z, pause."],
        ),
        (
            ["If x <s>z, ", "<s xml:lang=", " " * 515, '"en-US">pause</s>.'],
            ["If x z, pause."],
        ),
        (
            ['<speak>Before the break<break time="1s"/><p>First. Second.</p></speak>'],
            ["Before the break First.", "Second."],
        ),
        (
            ["<speak>Before the break", '<break time="1s"/>', "<p>First. ", "Second.</p></speak>"],
            ["Before the break First.", "Second."],
        ),
        (
            ["Before the break <p>First. ", "Second. ", "Third.</p>"],
            ["Before the break First.", "Second.", "Third."],
        ),
        (
            ["Before the break <p>First. ", "Second. ", "Third."],
            ["Before the break First.", "Second.", "Third."],
        ),
        (
            ["<speak>If x ", "<s>", "z.</speak>"],
            ["If x z."],
        ),
        (["<p><s>First. ", "Second.</s></p>"], ["First.", "Second."]),
        (["<p>First.", "</p><p>Second. ", "Third.</p>"], ["First.", "Second.", "Third."]),
        (["If x<s and ", "y<p."], ["If x<s and y<p."]),
        (["If x<s/2 ", "then stop."], ["If x<s/2 then stop."]),
        (["<sub alias=UNSPOKEN", '<break time="1s"/>', "Continue."], ["Continue."]),
        (["<sub alias", '<break time="1s"/>', "Continue."], ["Continue."]),
        (["Take a breath", "<s xml:lang", '<break time="1s"/>', "Continue."], ["Take a breath Continue."]),
        (["Take a breath", "<break", '<break time="1s"/>', "Continue."], ["Take a breath Continue."]),
        (['<sub alias="say \uff1chi\uff1e. ', 'Please wait">Breathe now.</sub>'], ["Breathe now."]),
        (["<s ()>", "Breathe now.", "</s>"], ["Breathe now."]),
        (["<s " * 25, "<break/>", ">" * 25, "Breathe now."], ["Breathe now."]),
        (["<sub alias=https://example.org/a\uff1e", "Breathe now.</sub>"], ["Breathe now."]),
        (["If x<s"], ["If x<s"]),
        (["<VO\u0130CE name"], ["<VO\u0130CE name"]),
        (["<\u017fub alias", '<break time="1s"/>', "Continue."], ["<\u017fub alias Continue."]),
        (['<sub alias="UNSPOKEN', '<break time="1s"/>', "Continue."], ["Continue."]),
        (
            ["First sentence.", "<sub alias=UNSPOKEN", '<break time="1s"/>', "Continue."],
            ["First sentence.", "Continue."],
        ),
        (
            ["Take a breath. ", '<sub alias="', "x" * 600, "<break time='1s'/>", "Continue."],
            ["Take a breath.", "Continue."],
        ),
    ],
    ids=[
        "compact-comparison-x<s",
        "spaced-comparison-x-<s",
        "comparison-x<s-and-y>z",
        "spaced-comparison-x-<s-and-y>z",
        "spaced-comparison-x-<y>z",
        "complete-bare-s-spaced-stripped",
        "complete-bare-s-compact-stripped",
        "emphasis-followed-by-bare-s-stripped",
        "paired-s-ssml-stripped",
        "paired-spaced-s-ssml-stripped",
        "complete-bare-s-before-paired-s-stripped",
        "complete-bare-s-before-attributed-s-streamed",
        "complete-bare-s-before-attributed-s-single-chunk",
        "complete-bare-s-before-long-attributed-s-streamed",
        "speak-break-paragraph-single-chunk",
        "speak-break-paragraph-streamed",
        "bare-paragraph-mid-sentence-closed-streamed",
        "bare-paragraph-mid-sentence-same-prefix-unclosed",
        "speak-wrapped-complete-bare-s-stripped",
        "nested-multi-sentence-p-s-ssml-stripped",
        "back-to-back-paragraphs-streamed",
        "two-comparisons-x<s-and-y<p",
        "comparison-with-division-x<s/2",
        "unfinished-unquoted-ssml-before-next-tag",
        "unfinished-pre-equals-ssml-before-next-tag",
        "after-word-single-letter-ssml-before-next-tag",
        "after-word-multi-letter-ssml-before-next-tag",
        "fullwidth-angle-data-inside-quoted-ssml-attr",
        "brackets-inside-angle-never-create-tag-divergence",
        "deeply-nested-ssml-converges-past-20-layers",
        "url-in-fullwidth-ssml-attr-preserves-spoken-text",
        "undecided-single-letter-comparison-at-eof",
        "unicode-dotted-i-voice-no-keyerror",
        "unicode-long-s-sub-no-keyerror",
        "unfinished-quoted-ssml-before-next-tag",
        "sentence-boundary-unfinished-ssml-before-next-tag",
        "long-unfinished-ssml-before-different-quote-next-tag",
    ],
)
def test_comparisons_survive_and_unfinished_ssml_before_new_tag_is_dropped_on_both_providers(
    monkeypatch: pytest.MonkeyPatch,
    chunks: list[str],
    expected: list[str],
) -> None:
    """Compact comparisons like `If x<s then leave it alone.` must reach
    synthesis intact, while an unfinished SSML opener followed by another `<`
    must be discarded on Kokoro primary (sentence-split), ElevenLabs primary
    (whole-reply when <= 300 chars), and the ElevenLabs -> Kokoro fallback."""
    async def drive(target: Any, ctx: str) -> None:
        aggregated: list[str] = []
        for chunk in chunks:
            async for agg in target._text_aggregator.aggregate(chunk):
                aggregated.append(agg.text)
        flushed = await target._text_aggregator.flush()
        if flushed is not None and flushed.text:
            aggregated.append(flushed.text)
        for sentence in aggregated:
            async for _ in target.run_tts(sentence, ctx):
                pass
        if target._speech is not None:
            await target._speech.aclose()

    async def scenario() -> tuple[list[str], list[str], list[str]]:
        # 1. Kokoro primary path (sentence-by-sentence)
        kokoro_synthesis = _AnsweringSynthesis()
        kokoro_voice = _delegated_voice(monkeypatch, kokoro_synthesis)
        await drive(kokoro_voice, "ctx-kokoro-primary")

        # 2. ElevenLabs path (whole-reply aggregation, no micro-sentence split)
        recorder = _Recorder(_pcm(b"\x10\x00"))
        voice, _synthesis = _live_voice(monkeypatch, recorder)
        await drive(voice, "ctx-el")

        # 3. Kokoro fallback path (ElevenLabs fails with 500 -> Kokoro speaks full reply)
        fallback_recorder = _Recorder(_refuse(500))
        fallback_voice, fallback_synthesis = _live_voice(monkeypatch, fallback_recorder)
        await drive(fallback_voice, "ctx-kokoro-fallback")
        return (
            [request["text"] for request in kokoro_synthesis.requests],
            [str(body["text"]) for body in _wire(recorder)],
            [request["text"] for request in fallback_synthesis.requests],
        )

    kokoro_texts, el_texts, fallback_texts = asyncio.run(scenario())
    joined = [" ".join(expected)] if expected else []
    assert kokoro_texts == expected
    assert el_texts == joined
    assert fallback_texts == joined


def test_long_streamed_paragraph_and_inline_s_emit_per_chunk_without_stalling(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A >2,700-char `<p>...</p>` paragraph streamed sentence by sentence must
    strip `<p>`/`</p>` and synthesize after EACH chunk on Kokoro primary (never
    stalling until flush), AND `If x <s>z.` followed by two more sentences must
    synthesize sentence-by-sentence on Kokoro primary. On ElevenLabs, the
    sanitizer must still release immediately (no pending tag buffer stall) while
    `_WholeReplyTextAggregator` buffers until flush and smart-chunks the long
    paragraph without dropping words; on chunk-0 failure, Kokoro speaks the full
    sanitized reply."""
    # 1. 2,794-char streamed <p>...</p> paragraph (41 sentences, 1 per chunk)
    sentence = "Take one steady breath and let your shoulders drop slowly right now."
    sentences = [sentence] * 41
    paragraph_chunks = [
        "<p>" + sentences[0] + " ",
        *(f"{s} " for s in sentences[1:-1]),
        sentences[-1] + "</p>",
    ]
    assert len("".join(paragraph_chunks)) > 2750

    # 2. Complete `<s>` followed by two more sentences (must emit on chunk 2 & 3, before flush!)
    comp_chunks = ["If x <s>z.", " A new sentence.", " A third sentence."]

    async def drive_kokoro_primary(
        chunks: list[str], ctx: str
    ) -> tuple[list[str], list[int]]:
        synthesis = _AnsweringSynthesis()
        voice = _delegated_voice(monkeypatch, synthesis)
        counts_after_chunk: list[int] = []
        for chunk in chunks:
            async for agg in voice._text_aggregator.aggregate(chunk):
                async for _ in voice.run_tts(agg.text, ctx):
                    pass
            counts_after_chunk.append(len(synthesis.requests))
        flushed = await voice._text_aggregator.flush()
        if flushed is not None and flushed.text:
            async for _ in voice.run_tts(flushed.text, ctx):
                pass
        return [request["text"] for request in synthesis.requests], counts_after_chunk

    async def drive_elevenlabs(
        recorder: _Recorder, chunks: list[str], ctx: str, *, fallback: bool
    ) -> tuple[list[str], list[int], list[str]]:
        voice, synthesis = _live_voice(monkeypatch, recorder)
        agg_wrapper = voice._text_aggregator
        assert isinstance(agg_wrapper, pipeline._MarkupSanitizingTextAggregator)
        counts_after_chunk: list[int] = []
        pending_after_chunk: list[str] = []
        for chunk in chunks:
            async for agg in agg_wrapper.aggregate(chunk):
                async for _ in voice.run_tts(agg.text, ctx):
                    pass
            pending_after_chunk.append(agg_wrapper._sanitizer.buffered_text)
            current = (
                len(synthesis.requests) if fallback else len(_wire(recorder))
            )
            counts_after_chunk.append(current)
        flushed = await agg_wrapper.flush()
        if flushed is not None and flushed.text:
            async for _ in voice.run_tts(flushed.text, ctx):
                pass
        assert voice._speech is not None
        await voice._speech.aclose()
        texts = (
            [request["text"] for request in synthesis.requests]
            if fallback
            else [str(body["text"]) for body in _wire(recorder)]
        )
        return texts, counts_after_chunk, pending_after_chunk

    async def scenario() -> dict[str, Any]:
        return {
            "ko-primary-para": await drive_kokoro_primary(paragraph_chunks, "ctx-kop-p"),
            "ko-primary-comp": await drive_kokoro_primary(comp_chunks, "ctx-kop-c"),
            "el-para": await drive_elevenlabs(_Recorder(_pcm(b"\x10\x00")), paragraph_chunks, "ctx-el-p", fallback=False),
            "ko-fb-para": await drive_elevenlabs(_Recorder(_refuse(500)), paragraph_chunks, "ctx-kofb-p", fallback=True),
            "el-comp": await drive_elevenlabs(_Recorder(_pcm(b"\x10\x00")), comp_chunks, "ctx-el-c", fallback=False),
            "ko-fb-comp": await drive_elevenlabs(_Recorder(_refuse(500)), comp_chunks, "ctx-kofb-c", fallback=True),
        }

    results = asyncio.run(scenario())

    # Kokoro primary: SimpleTextAggregator emits each sentence as soon as the next
    # non-whitespace character arrives (chunk 2 emits sentence 1, ..., chunk 41 emits sentence 40).
    kp_texts, kp_counts = results["ko-primary-para"]
    assert kp_texts == sentences
    assert kp_counts == [0, *range(1, 41)]
    kc_texts, kc_counts = results["ko-primary-comp"]
    assert kc_counts == [0, 1, 2]
    assert kc_texts == ["If x z.", "A new sentence.", "A third sentence."]

    # ElevenLabs primary & fallback: sanitizer never stalls pending markup; whole reply
    # flushes once, then ElevenLabs smart-chunks the 2,794-char paragraph (~285 chars/chunk)
    # and keeps the 3-sentence short comparison in 1 chunk.
    el_p_texts, el_p_counts, el_p_pending = results["el-para"]
    assert el_p_counts == [0] * len(paragraph_chunks)
    assert all(p == "" for p in el_p_pending)
    assert " ".join(el_p_texts) == " ".join(sentences)
    assert len(el_p_texts) < len(sentences)
    assert all(100 <= len(t) <= 420 for t in el_p_texts)

    kofb_p_texts, kofb_p_counts, _ = results["ko-fb-para"]
    assert kofb_p_counts == [0] * len(paragraph_chunks)
    assert kofb_p_texts == [" ".join(sentences)]

    el_c_texts, el_c_counts, el_c_pending = results["el-comp"]
    assert el_c_counts == [0, 0, 0]
    assert all(p == "" for p in el_c_pending)
    assert el_c_texts == ["If x z. A new sentence. A third sentence."]

    kofb_c_texts, kofb_c_counts, _ = results["ko-fb-comp"]
    assert kofb_c_counts == [0, 0, 0]
    assert kofb_c_texts == ["If x z. A new sentence. A third sentence."]


def test_markup_stream_sanitizer_is_chunk_invariant_and_neutralize_is_idempotent() -> None:
    """Every 2-chunk split and 1-char streaming partition of the corpus must
    produce identical MarkupStreamSanitizer output to batch, and
    neutralize_markup() must be idempotent."""
    corpus = [
        "If x<s then leave it alone.",
        "If x <s then leave it alone.",
        "If x<s and y>z.",
        "If x <s and y>z.",
        "If x <y>z.",
        "If x<s/2 then stop.",
        "If x <s>z, <s xml:lang=\"en-US\">pause</s>.",
        "If <emphasis>x</emphasis> <s>z.",
        '<speak>Before the break<break time="1s"/><p>First. Second.</p></speak>',
        "Before the break <p>First. Second. Third.</p>",
        "Before the break <p>First. Second. Third.",
        "<p><s></s></p>",
        '<sub alias="a > b. Next">slow breath</sub>',
        '<sub alias="say \uff1chi\uff1e. Please wait">Breathe now.</sub>',
        "Take a breath<break",
        "<s ()>Breathe now.</s>",
        "<s <break/>>Breathe now.",
        "<s " * 25 + "<break/>" + ">" * 25 + "Breathe now.",
        "<sub alias=https://example.org/a\uff1eBreathe now.</sub>",
        "If x<s",
        '<sub alias=UNSPOKEN<break time="1s"/>Continue.',
        '<sub alias="UNSPOKEN<break time="1s"/>Continue.',
        "Take a breath<s xml:lang",
        'Take a breath<s xml:lang<break time="1s"/>Continue.',
        "<VO\u0130CE name",
        '<\u017fub alias<break time="1s"/>Continue.',
        "<whispering>Hi</whispering>",
        "<don't> First sentence.",
        "<don't rush> First sentence.",
        "Diga [sim], (calma) por favor.",
        "See https://example.com/a(b) now.",
        "If x < 5 and y > 3, stop.",
        "I <3 you.",
    ]
    for sample in corpus:
        batch_san = providers.MarkupStreamSanitizer()
        expected = batch_san.feed(sample) + batch_san.flush()

        # Every single 2-chunk split index
        for split in range(len(sample) + 1):
            split_san = providers.MarkupStreamSanitizer()
            actual = split_san.feed(sample[:split]) + split_san.feed(sample[split:]) + split_san.flush()
            assert actual == expected, f"2-split@{split} mismatch for {sample!r}: {actual!r} != {expected!r}"

        # 1-char-at-a-time streaming
        char_san = providers.MarkupStreamSanitizer()
        char_out = "".join(char_san.feed(ch) for ch in sample) + char_san.flush()
        assert char_out == expected, f"char-stream mismatch for {sample!r}: {char_out!r} != {expected!r}"

        # Batch neutralize_markup idempotency
        once = providers.neutralize_markup(sample)
        twice = providers.neutralize_markup(once)
        assert twice == once, f"not idempotent for {sample!r}: {once!r} -> {twice!r}"


def test_direct_synthesis_and_run_tts_match_streaming_on_deep_nesting_and_fullwidth_url_delimiter(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Direct ElevenLabs synthesize() and direct run_tts() (ElevenLabs and
    Kokoro fallback) must converge past 20 nested tag layers and preserve
    spoken text after a URL terminated by fullwidth `＞`."""
    cases = [
        "<s " * 25 + "<break/>" + ">" * 25 + "Breathe now.",
        "<sub alias=https://example.org/a\uff1eBreathe now.</sub>",
    ]
    async def _run_direct(target: Any, text: str, ctx: str) -> None:
        async for _ in target.run_tts(text, ctx):
            pass
        assert target._speech is not None
        await target._speech.aclose()

    for raw in cases:
        # 1. Direct ElevenLabsProvider.synthesize()
        direct_rec = _Recorder(lambda _req: httpx.Response(200, content=b"\x10\x00"))
        provider = _provider(direct_rec)
        provider.synthesize(raw, voice=_LUNA, language="en")
        assert [str(body["text"]) for body in _wire(direct_rec)] == ["Breathe now."]

        # 2. Direct run_tts() -> ElevenLabs
        el_rec = _Recorder(_pcm(b"\x10\x00"))
        el_voice, _ = _live_voice(monkeypatch, el_rec)
        asyncio.run(_run_direct(el_voice, raw, "ctx-direct-el"))
        assert [str(body["text"]) for body in _wire(el_rec)] == ["Breathe now."]

        # 3. Direct run_tts() -> Kokoro fallback
        ko_rec = _Recorder(_refuse(500))
        ko_voice, ko_synth = _live_voice(monkeypatch, ko_rec)
        asyncio.run(_run_direct(ko_voice, raw, "ctx-direct-ko"))
        assert [request["text"] for request in ko_synth.requests] == ["Breathe now."]


def test_markup_aggregator_exposes_buffered_text_and_clears_on_flush_and_interruption(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Muted-reply leak guards read `voice._text_aggregator._text`; it must
    reflect both inner and sanitizer buffered text and clear to empty on
    flush() and handle_interruption()."""
    recorder = _Recorder(_pcm(b"\x10\x00"))
    voice, _ = _live_voice(monkeypatch, recorder)

    async def scenario() -> None:
        agg = voice._text_aggregator
        assert agg._text == ""
        _ = [item async for item in agg.aggregate("Hello <sub")]
        assert agg._text == "Hello <sub"
        await agg.handle_interruption()
        assert agg._text == ""
        _ = [item async for item in agg.aggregate("Second <break")]
        assert agg._text == "Second <break"
        flushed = await agg.flush()
        assert flushed is not None
        assert flushed.text == "Second"
        assert agg._text == ""
        assert voice._speech is not None
        await voice._speech.aclose()

    asyncio.run(scenario())


def test_kokoro_primary_and_fallback_report_tts_usage_without_false_reports_on_elevenlabs_recovery(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Kokoro synthesis (both primary Kokoro routes and ElevenLabs->Kokoro
    fallback) must emit a Kokoro TTSUsageReport once audio is produced, while
    a subsequent recovered ElevenLabs reply emits only its ElevenLabs report."""
    from therapy import extensions
    from therapy.extensions import TTSRoute, TTSUsageReport, WorkerPolicy

    reports: list[TTSUsageReport] = []
    el_stamp = "juliana-tts@juliana:1:gen:0"
    ko_stamp = "local-tts@default:1::0"
    route_by_account = {
        "acct-el": TTSRoute(
            "elevenlabs",
            api_key="synthetic-key",
            credential_ref="elevenlabs-zdr",
            model="eleven_v4_turbo",
            route_id="juliana-tts",
            route_revision="1",
            route_stamp=el_stamp,
        ),
        "acct-ko": TTSRoute(
            "kokoro",
            retention_policy="local_only",
            route_id="local-tts",
            route_revision="1",
            route_stamp=ko_stamp,
        ),
    }

    policy = WorkerPolicy(
        resolve_tts=lambda acct: route_by_account.get(acct),
        admit_speech_provider=lambda _acct, _ident: True,
        is_route_current=lambda _acct, _slot, _stamp: True,
        record_tts_usage=reports.append,
    )
    monkeypatch.setattr(extensions, "_worker_policies", (policy,))
    monkeypatch.setattr(extensions, "_extensions", ())

    synthesis = _AnsweringSynthesis()
    _delegated_voice(monkeypatch, synthesis)

    # 1. ElevenLabs fails on turn 1 -> falls back to Kokoro; recovers on turn 2.
    el_ok = _pcm(b"\x10\x00" * 32, headers={"character-cost": "10", "request-id": "req-el-ok"})
    attempt = [0]

    def answer(request: httpx.Request) -> httpx.Response:
        attempt[0] += 1
        return httpx.Response(500) if attempt[0] == 1 else el_ok(request)

    recorder = _Recorder(answer)
    el_voice = pipeline._build_connection_voice_for_policy(
        KokoroTTSSettings(voice="af_heart", language=Language.EN),
        persona="luna",
        policy_account_id="acct-el",
    )
    assert isinstance(el_voice._speech, providers.ElevenLabsProvider)
    el_voice._speech._transport = recorder.transport
    vars(el_voice)["_sample_rate"] = 16_000

    # 2. Primary Kokoro route.
    ko_voice = pipeline._build_connection_voice_for_policy(
        KokoroTTSSettings(voice="af_heart", language=Language.EN),
        persona="luna",
        policy_account_id="acct-ko",
    )
    vars(ko_voice)["_sample_rate"] = 16_000

    async def scenario() -> None:
        # Turn 1 on acct-el: ElevenLabs 500 -> Kokoro fallback speaks.
        frames1 = [f async for f in el_voice.run_tts("Fallback reply.", "ctx-fb-1")]
        assert frames1
        # Reset provider cooldown so turn 2 tries ElevenLabs and succeeds.
        assert isinstance(el_voice._speech, providers.ElevenLabsProvider)
        el_voice._speech._resting_until = 0.0
        frames2 = [f async for f in el_voice.run_tts("Recovered reply.", "ctx-el-2")]
        assert frames2
        # Primary Kokoro turn on acct-ko.
        frames3 = [f async for f in ko_voice.run_tts("Local Kokoro reply.", "ctx-ko-3")]
        assert frames3
        await pipeline.drain_tts_usage_reports()
        await el_voice._speech.aclose()

    asyncio.run(scenario())

    assert [(r.account_id, r.provider, r.model, r.route_id, r.route_stamp, r.characters) for r in reports] == [
        ("acct-el", "kokoro", "kokoro", "local-tts", el_stamp, len("Fallback reply.")),
        ("acct-el", "elevenlabs", "eleven_v4_turbo", "juliana-tts", el_stamp, len("Recovered reply.")),
        ("acct-ko", "kokoro", "kokoro", "local-tts", ko_stamp, len("Local Kokoro reply.")),
    ]


@pytest.mark.parametrize("mode", ["delegated", "native"])
def test_kokoro_usage_waits_for_first_nonempty_pcm_on_delegated_and_native_paths(
    monkeypatch: pytest.MonkeyPatch,
    mode: str,
) -> None:
    """Both delegated and native Kokoro paths must report TTS usage only after
    `_audio_frame()` produces a nonempty PCM frame, never when resampling fails
    or returns empty bytes."""
    import numpy as np

    from therapy import extensions
    from therapy.extensions import TTSRoute, TTSUsageReport, WorkerPolicy

    ko_stamp = "local-tts@default:1::0"
    route = TTSRoute(
        "kokoro",
        retention_policy="local_only",
        route_id="local-tts",
        route_revision="1",
        route_stamp=ko_stamp,
    )

    class _NativeStub:
        tokenizer = object()

        def get_voice_style(self, _voice_name: str) -> object:
            return np.zeros(1, dtype=np.float32)

    class _ScriptedResampler:
        def __init__(self, outcomes: list[bytes | Exception]) -> None:
            self._outcomes = list(outcomes)

        async def resample(
            self, _pcm: bytes, _src_rate: int, _dst_rate: int
        ) -> bytes:
            outcome = self._outcomes.pop(0)
            if isinstance(outcome, Exception):
                raise outcome
            return outcome

    class _MultiChunkSynthesis(_DelegatedSynthesis):
        def __init__(self, count: int) -> None:
            super().__init__()
            self._count = count

        def synthesize(self, text: str, **kwargs: Any) -> SynthesisStream:
            stream = super().synthesize(text, **kwargs)
            loop = asyncio.get_running_loop()
            samples = np.full(240, 0.2, dtype=np.float32)
            for idx in range(self._count):
                loop.call_soon(stream.deliver, _service_audio(idx, samples))
            loop.call_soon(stream.deliver, _SERVICE_DONE)
            return stream

    reports: list[TTSUsageReport] = []
    policy = WorkerPolicy(
        resolve_tts=lambda _acct: route,
        admit_speech_provider=lambda _acct, _ident: True,
        is_route_current=lambda _acct, _slot, _stamp: True,
        record_tts_usage=reports.append,
    )
    monkeypatch.setattr(extensions, "_worker_policies", (policy,))
    monkeypatch.setattr(extensions, "_extensions", ())
    if mode == "delegated":
        _delegated_voice(monkeypatch, _MultiChunkSynthesis(3))
    else:
        def _fake_phonemize(_tok: object, _text: str, _lang: object) -> str:
            return "ph"

        def _fake_batches(_native: object, _ph: str) -> list[str]:
            return ["b1", "b2", "b3"]

        def _fake_create_audio(
            _native: object, _ph: str, _voice: object, _speed: float
        ) -> tuple[Any, int]:
            return np.full(240, 0.2, dtype=np.float32), 24_000

        monkeypatch.setattr(pipeline, "_uses_inference_service", lambda: False)
        monkeypatch.setattr(pipeline.espeak_copies, "phonemize", _fake_phonemize)
        monkeypatch.setattr(pipeline, "_kokoro_phoneme_batches", _fake_batches)
        monkeypatch.setattr(pipeline, "_kokoro_create_audio", _fake_create_audio)

    def _make_voice(outcomes: list[bytes | Exception]) -> pipeline._SharedVoiceKokoroTTSService:
        voice = pipeline._build_connection_voice_for_policy(
            KokoroTTSSettings(voice="af_heart", language=Language.EN),
            persona="luna",
            policy_account_id="acct-ko",
        )
        vars(voice)["_sample_rate"] = 16_000
        vars(voice)["_resampler"] = _ScriptedResampler(outcomes)
        if mode == "native":
            vars(voice)["_kokoro"] = _NativeStub()
        return voice

    async def run_cases() -> None:
        # 1. Resampler raises on first chunk -> zero usage reports.
        v_err = _make_voice([RuntimeError("resample boom")])
        _ = [f async for f in v_err.run_tts("Fail on resample.", f"ctx-{mode}-err")]
        # 2. Resampler yields empty bytes for every chunk -> zero usage reports.
        v_empty = _make_voice([b"", b"", b""])
        _ = [f async for f in v_empty.run_tts("Empty pcm only.", f"ctx-{mode}-empty")]
        # 3. Empty first chunk, then two nonempty chunks -> exactly one usage report.
        v_ok = _make_voice([b"", b"\x10\x00" * 16, b"\x10\x00" * 16])
        frames_ok = [
            f async for f in v_ok.run_tts("Real Kokoro audio.", f"ctx-{mode}-ok")
        ]
        assert any(
            isinstance(f, TTSAudioRawFrame) and bool(f.audio) for f in frames_ok
        )
        # 4. Generator closed immediately upon receiving the first nonempty PCM frame
        # (barge-in / interruption at first audio) -> still emits exactly one report.
        v_cut = _make_voice([b"", b"\x10\x00" * 16, b"\x10\x00" * 16])
        gen = v_cut.run_tts("Cut at first audio.", f"ctx-{mode}-cut")
        got_first_pcm = False
        try:
            async for frame in gen:
                if isinstance(frame, TTSAudioRawFrame) and bool(frame.audio):
                    got_first_pcm = True
                    break
        finally:
            await gen.aclose()
        assert got_first_pcm
        await pipeline.drain_tts_usage_reports()

    asyncio.run(run_cases())

    assert [
        (r.account_id, r.provider, r.model, r.route_id, r.route_stamp, r.characters)
        for r in reports
    ] == [
        ("acct-ko", "kokoro", "kokoro", "local-tts", ko_stamp, len("Real Kokoro audio.")),
        ("acct-ko", "kokoro", "kokoro", "local-tts", ko_stamp, len("Cut at first audio.")),
    ], f"{mode} path emitted unexpected usage reports: {reports!r}"


@pytest.mark.parametrize("mode", ["delegated", "native"])
def test_kokoro_connection_fallback_preserves_unavailable_route_stamp_on_usage_report(
    monkeypatch: pytest.MonkeyPatch,
    mode: str,
) -> None:
    """When `resolve_tts` raises `InferenceRouteUnavailable(..., allow_local_fallback=True,
    route_stamp=...)` at connection setup (e.g., ElevenLabs credential unavailable),
    Kokoro fallback must preserve `error.route_stamp` on its `TTSUsageReport` so
    downstream metering attributes usage to the profile bound at connection setup."""
    import numpy as np

    from therapy import extensions
    from therapy.extensions import (
        InferenceRouteUnavailable,
        TTSUsageReport,
        WorkerPolicy,
    )

    fallback_stamp = "local-tts@juliana:1::0"
    reports: list[TTSUsageReport] = []

    def _unavailable(_acct: str) -> None:
        raise InferenceRouteUnavailable(
            "credential_unavailable",
            allow_local_fallback=True,
            route_stamp=fallback_stamp,
        )

    class _NativeStub:
        tokenizer = object()

        def get_voice_style(self, _voice_name: str) -> object:
            return np.zeros(1, dtype=np.float32)

    class _FixedResampler:
        async def resample(
            self, _pcm: bytes, _src_rate: int, _dst_rate: int
        ) -> bytes:
            return b"\x10\x00" * 16

    policy = WorkerPolicy(
        resolve_tts=_unavailable,
        admit_speech_provider=lambda _acct, _ident: True,
        is_route_current=lambda _acct, _slot, _stamp: True,
        record_tts_usage=reports.append,
    )
    monkeypatch.setattr(extensions, "_worker_policies", (policy,))
    monkeypatch.setattr(extensions, "_extensions", ())
    if mode == "delegated":
        _delegated_voice(monkeypatch, _AnsweringSynthesis())
    else:
        def _fake_phonemize(_tok: object, _text: str, _lang: object) -> str:
            return "ph"

        def _fake_batches(_native: object, _ph: str) -> list[str]:
            return ["b1"]

        def _fake_create_audio(
            _native: object, _ph: str, _voice: object, _speed: float
        ) -> tuple[Any, int]:
            return np.full(240, 0.2, dtype=np.float32), 24_000

        monkeypatch.setattr(pipeline, "_uses_inference_service", lambda: False)
        monkeypatch.setattr(pipeline.espeak_copies, "phonemize", _fake_phonemize)
        monkeypatch.setattr(pipeline, "_kokoro_phoneme_batches", _fake_batches)
        monkeypatch.setattr(pipeline, "_kokoro_create_audio", _fake_create_audio)

    voice = pipeline._build_connection_voice_for_policy(
        KokoroTTSSettings(voice="af_heart", language=Language.EN),
        persona="luna",
        policy_account_id="acct-fallback",
    )
    vars(voice)["_sample_rate"] = 16_000
    vars(voice)["_resampler"] = _FixedResampler()
    if mode == "native":
        vars(voice)["_kokoro"] = _NativeStub()

    async def run() -> None:
        frames = [
            f async for f in voice.run_tts("Fallback with stamp.", f"ctx-stamp-{mode}")
        ]
        assert any(isinstance(f, TTSAudioRawFrame) and bool(f.audio) for f in frames)
        await pipeline.drain_tts_usage_reports()

    asyncio.run(run())

    assert [
        (r.account_id, r.provider, r.model, r.route_id, r.route_stamp, r.characters)
        for r in reports
    ] == [
        ("acct-fallback", "kokoro", "kokoro", "local-tts", fallback_stamp, len("Fallback with stamp.")),
    ]


def test_slow_billing_recorder_never_delays_unrelated_call_cleanup_and_closed_loops_gc(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import gc
    import threading
    import weakref

    from therapy import extensions
    from therapy.extensions import TTSUsageReport, WorkerPolicy

    entered, release = threading.Event(), threading.Event()
    recorded: list[str] = []

    def slow_record(report: TTSUsageReport) -> None:
        if report.attempt_id == "blocked-call-a":
            entered.set()
            release.wait(5)
        recorded.append(report.attempt_id)

    monkeypatch.setattr(extensions, "_extensions", ())
    monkeypatch.setattr(extensions, "_worker_policies", (WorkerPolicy(record_tts_usage=slow_record),))

    def _mk(attempt_id: str) -> TTSUsageReport:
        return TTSUsageReport(
            account_id="acct-a",
            attempt_id=attempt_id,
            provider="elevenlabs",
            model="eleven_v4_turbo",
            credential_ref="k",
            route_id="r",
            route_stamp="s",
            characters=5,
            provider_cost_units=1.0,
            provider_request_id=None,
        )

    voice_b, _synthesis = _live_voice(monkeypatch, _Recorder(_pcm(b"\x10\x00")))

    async def teardown_while_blocked() -> None:
        pipeline._report_tts_usage_in_background(_mk("blocked-call-a"))
        await asyncio.to_thread(entered.wait, 2)
        try:
            # Unrelated call B cleanup must NOT wait for call A's blocked receipt!
            await asyncio.wait_for(voice_b.cleanup(), timeout=0.5)
        finally:
            release.set()
            await pipeline.drain_tts_usage_reports(timeout_s=5.0)

    asyncio.run(teardown_while_blocked())
    assert "blocked-call-a" in recorded

    # P3: Closed event loops must not be retained by _tts_usage_drains after draining.
    def _record_id(report: TTSUsageReport) -> None:
        recorded.append(report.attempt_id)

    monkeypatch.setattr(extensions, "_worker_policies", (WorkerPolicy(record_tts_usage=_record_id),))
    loop_refs: list[weakref.ReferenceType[asyncio.AbstractEventLoop]] = []
    for idx in range(3):
        loop = asyncio.new_event_loop()
        loop_refs.append(weakref.ref(loop))
        try:
            async def _one(tag: str = f"gc-{idx}") -> None:
                pipeline._report_tts_usage_in_background(_mk(tag))
                await pipeline.drain_tts_usage_reports(timeout_s=5.0)

            loop.run_until_complete(_one())
        finally:
            loop.close()
        del loop
    gc.collect()
    assert [ref() for ref in loop_refs] == [None, None, None]

    # P3: A timed-out drain with queued receipts must also release the closed loop on GC.
    entered2, release2 = threading.Event(), threading.Event()

    def slow_for_timeout(report: TTSUsageReport) -> None:
        if report.attempt_id == "timeout-blocked":
            entered2.set()
            release2.wait(5)

    monkeypatch.setattr(extensions, "_worker_policies", (WorkerPolicy(record_tts_usage=slow_for_timeout),))
    timed_out_loop = asyncio.new_event_loop()
    timed_out_ref = weakref.ref(timed_out_loop)
    try:
        async def _timeout_scenario() -> None:
            pipeline._report_tts_usage_in_background(_mk("timeout-blocked"))
            await asyncio.to_thread(entered2.wait, 2)
            pipeline._report_tts_usage_in_background(_mk("timeout-queued"))
            await pipeline.drain_tts_usage_reports(timeout_s=0.05)

        timed_out_loop.run_until_complete(_timeout_scenario())
        # Cancel any leftover tasks as asyncio.run() does before closing.
        pending = asyncio.all_tasks(timed_out_loop)
        for task in pending:
            task.cancel()
        if pending:
            timed_out_loop.run_until_complete(asyncio.gather(*pending, return_exceptions=True))
    finally:
        release2.set()
        timed_out_loop.close()
    del timed_out_loop
    # The released delivery commits its ack on a background thread, whose executor
    # future pins the loop until that thread returns.
    import time

    from therapy.speech.usage_spool import TTSUsageSpool

    deadline = time.monotonic() + 2.0
    gc.collect()
    while timed_out_ref() is not None and time.monotonic() < deadline:
        time.sleep(0.01)
        gc.collect()
    assert timed_out_ref() is None
    assert "timeout-blocked" not in [r.attempt_id for r in TTSUsageSpool().read_pending()]


def test_before_request_hook_survives_a_repeat_run_on_the_same_request() -> None:
    ambient_hits: list[str] = []
    explicit_hits: list[str] = []

    async def ambient() -> None:
        ambient_hits.append("ambient")

    async def explicit() -> None:
        explicit_hits.append("explicit")

    async def scenario() -> None:
        with providers.elevenlabs_before_request(ambient):
            for hook in (explicit, None):
                request = httpx.Request(
                    "POST",
                    "https://api.elevenlabs.io/v1/text-to-speech/x/stream",
                    extensions={providers._BEFORE_REQUEST_EXTENSION: hook},
                )
                await providers._run_tts_before_request(request)
                await providers._run_tts_before_request(request)

    asyncio.run(scenario())
    assert explicit_hits == ["explicit", "explicit"]
    assert ambient_hits == []
