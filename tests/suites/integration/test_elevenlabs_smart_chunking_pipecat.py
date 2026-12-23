# pyright: reportPrivateUsage=false
"""Pipecat pipeline integration tests for ElevenLabs smart chunking & paced dispatch.

Exercises `_SharedVoiceKokoroTTSService` through real Pipecat frame processing,
audio contexts, `_SynthesisExecutionSupervisor`, and `AssistantVoiceArchiver`:
- Short multi-sentence replies dispatch ONE ElevenLabs HTTP request (not split on `.`/`!`/`?`).
- Multi-paragraph replies dispatch chunked requests with `previous_text`/`next_text`
  and paced dispatch keyed to buffered PCM runway.
- Barge-in (`InterruptionFrame` / `_CancelSynthesisFrame`) during chunk 1 prevents
  chunk 2 HTTP dispatch and billing.
- Paced waits longer than Pipecat's `stop_frame_timeout_s` keep the audio context
  alive so `AssistantVoiceArchiver` persists seamless continuous PCM.
- Fallback invariants (chunk 0 -> full reply on Kokoro or text-only; chunk >= 1 ->
  `_SynthesisTruncatedFrame`, never mixing voices; mid-wait route revocation).
- Kokoro primary mode retains sentence-by-sentence aggregation unchanged.
"""

from __future__ import annotations

import asyncio
import json
import logging
import struct
import threading
import time
from collections.abc import AsyncIterator, Awaitable, Callable, Coroutine
from dataclasses import replace
from pathlib import Path
from typing import Any

import httpx
import numpy as np
import pytest

pytest.importorskip("pipecat")

from pipecat.frames.frames import (
    AggregatedTextFrame,
    EndFrame,
    ErrorFrame,
    Frame,
    InterruptionFrame,
    LLMFullResponseEndFrame,
    LLMFullResponseStartFrame,
    LLMTextFrame,
    OutputTransportMessageUrgentFrame,
    TTSAudioRawFrame,
    TTSSpeakFrame,
    TTSStartedFrame,
    TTSStoppedFrame,
)
from pipecat.pipeline.pipeline import Pipeline
from pipecat.pipeline.runner import WorkerRunner
from pipecat.pipeline.worker import PipelineParams, PipelineWorker
from pipecat.processors.frame_processor import FrameDirection, FrameProcessor
from pipecat.services.kokoro.tts import KokoroTTSSettings
from pipecat.transcriptions.language import Language
from pipecat.utils.text.base_text_aggregator import AggregationType

from tests.utils.pipecat_frames_harness import (
    _SERVICE_DONE,
    _delegated_voice,
    _DelegatedSynthesis,
    _service_audio,
)
from therapy import extensions
from therapy.extensions import TTSRoute, TTSUsageReport, WorkerPolicy
from therapy.inference.client import SynthesisStream
from therapy.integrations.pipecat import pipeline
from therapy.speech.providers import PCM_SAMPLE_RATE, ElevenLabsProvider

_KEY = "sk-test-secret-0123456789"


@pytest.fixture(autouse=True)
def isolate_tts_usage_data_dir(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setenv("THERAPY_DATA_DIR", str(tmp_path / "data"))


def _tone_pcm(duration_s: float, *, amplitude: int = 1200, sample_rate: int = PCM_SAMPLE_RATE) -> bytes:
    """Deterministic non-zero 16-bit mono PCM of exact `duration_s` seconds."""
    sample_count = int(round(duration_s * sample_rate))
    return struct.pack(f"<{sample_count}h", *(amplitude if i % 2 == 0 else -amplitude for i in range(sample_count)))


class _TimedRecorder:
    """Mock ElevenLabs HTTP endpoint recording requests and monotonic arrival times."""

    def __init__(self, answer: Callable[[httpx.Request, int], httpx.Response]) -> None:
        self.requests: list[httpx.Request] = []
        self.timestamps: list[float] = []
        self._answer = answer
        self.transport = httpx.MockTransport(self._handle)

    def _handle(self, request: httpx.Request) -> httpx.Response:
        idx = len(self.requests)
        self.requests.append(request)
        self.timestamps.append(time.monotonic())
        return self._answer(request, idx)

    def bodies(self) -> list[dict[str, Any]]:
        return [json.loads(req.content) for req in self.requests]


class _AsyncTimedRecorder(_TimedRecorder):
    """Async mock ElevenLabs HTTP endpoint supporting delayed responses."""

    def __init__(
        self, answer: Callable[[httpx.Request, int], Awaitable[httpx.Response]]
    ) -> None:
        self.requests = []
        self.timestamps = []
        self._async_answer = answer
        self.transport = httpx.MockTransport(self._handle_async)

    async def _handle_async(self, request: httpx.Request) -> httpx.Response:
        idx = len(self.requests)
        self.requests.append(request)
        self.timestamps.append(time.monotonic())
        return await self._async_answer(request, idx)


def _pcm_response(
    pcm: bytes,
    *,
    packet_bytes: int = 4800,
    headers: dict[str, str] | None = None,
    on_first_chunk: Callable[[], None] | None = None,
) -> httpx.Response:
    async def body() -> AsyncIterator[bytes]:
        sent_first = False
        for offset in range(0, len(pcm), packet_bytes):
            if not sent_first:
                sent_first = True
                if on_first_chunk is not None:
                    on_first_chunk()
            yield pcm[offset : offset + packet_bytes]

    return httpx.Response(200, content=body(), headers=headers)


class _AnsweringKokoro(_DelegatedSynthesis):
    """Local Kokoro fallback answering every request with one short batch."""

    def synthesize(self, text: str, **kwargs: Any) -> SynthesisStream:
        stream = super().synthesize(text, **kwargs)
        loop = asyncio.get_running_loop()
        samples = np.full(240, 0.2, dtype=np.float32)
        loop.call_soon(stream.deliver, _service_audio(0, samples))
        loop.call_soon(stream.deliver, _SERVICE_DONE)
        return stream


class _PassthroughResampler:
    """Identity resampler for 24 kHz -> 24 kHz exact PCM byte preservation."""

    async def resample(self, pcm: bytes, src_rate: int, dst_rate: int) -> bytes:
        assert src_rate == dst_rate
        return pcm


class _FrameCollector(FrameProcessor):
    def __init__(self) -> None:
        pipeline._initialize_frame_processor(self)
        self.frames: list[Frame] = []

    async def process_frame(self, frame: Frame, direction: FrameDirection) -> None:
        await super().process_frame(frame, direction)
        self.frames.append(frame)
        await self.push_frame(frame, direction)


def _elevenlabs_service(
    monkeypatch: pytest.MonkeyPatch,
    recorder: _TimedRecorder,
    *,
    reports: list[TTSUsageReport] | None = None,
    allow_local_fallback: bool = True,
    admit_speech_provider: Callable[[str, Any], bool] | None = None,
    is_route_current: Callable[[str, str, str], bool] | None = None,
    stop_frame_timeout_s: float | None = None,
    pacing_lead_s: float | None = None,
) -> tuple[pipeline._SharedVoiceKokoroTTSService, _AnsweringKokoro]:
    synthesis = _AnsweringKokoro()
    _delegated_voice(monkeypatch, synthesis)
    route = TTSRoute(
        "elevenlabs",
        api_key=_KEY,
        model="eleven_v4_turbo",
        credential_ref="tts-key",
        route_id="voice-route",
        route_stamp="voice:1:1:1",
        allow_local_fallback=allow_local_fallback,
    )
    policies: tuple[WorkerPolicy, ...] = (
        WorkerPolicy(
            admit_speech_provider=admit_speech_provider,
            is_route_current=is_route_current or (lambda _a, _s, _st: True),
            record_tts_usage=reports.append if reports is not None else None,
        ),
    )
    monkeypatch.setattr(extensions, "_extensions", ())
    monkeypatch.setattr(extensions, "_worker_policies", policies)
    voice = pipeline._bind_connection_voice(
        KokoroTTSSettings(voice="af_heart", language=Language.PT),
        persona="luna",
        account_id="acct-test",
        route=route,
    )
    assert isinstance(voice._speech, ElevenLabsProvider)
    voice._speech._transport = recorder.transport
    vars(voice)["_sample_rate"] = PCM_SAMPLE_RATE
    vars(voice)["_resampler"] = _PassthroughResampler()
    if stop_frame_timeout_s is not None:
        voice._stop_frame_timeout_s = stop_frame_timeout_s
    if pacing_lead_s is not None:
        voice._elevenlabs_pacing_lead_s = pacing_lead_s
    return voice, synthesis


async def _run_pipeline(
    processors: list[FrameProcessor],
    drive: Callable[[PipelineWorker], Coroutine[object, object, None]],
    *,
    timeout_s: float = 15.0,
) -> None:
    worker = PipelineWorker(
        Pipeline(processors),
        params=PipelineParams(audio_out_sample_rate=PCM_SAMPLE_RATE),
        enable_rtvi=False,
        cancel_timeout_secs=1.0,
    )
    runner = WorkerRunner(handle_sigint=False)
    await runner.add_workers(worker)
    running = asyncio.create_task(runner.run())
    try:
        await asyncio.wait_for(drive(worker), timeout=timeout_s)
        await asyncio.wait_for(running, timeout=timeout_s)
    finally:
        if not running.done():
            running.cancel()
            try:
                await asyncio.wait_for(running, timeout=1.0)
            except (asyncio.CancelledError, TimeoutError):
                pass


def _three_paragraph_reply() -> tuple[str, str, str, str]:
    p0 = "Oi!"
    p1 = (
        "Que bom que você conseguiu tirar esse tempinho agora para conversar com "
        "calma sobre como foi o seu dia inteiro e o que ficou pesando desde ontem."
    )
    p2 = (
        "Quando a semana acumula tantas cobranças pequenas ao mesmo tempo, é muito "
        "natural sentir o corpo pedindo pausa antes mesmo de a cabeça notar o cansaço."
    )
    p3 = (
        "Podemos escolher só um ponto pequeno para olhar agora sem pressa, "
        "deixando o resto guardado para quando você tiver mais fôlego hoje."
    )
    return f"{p0}\n\n{p1}\n\n{p2}\n\n{p3}", f"{p0}\n\n{p1}", p2, p3


# --- 1. Short multi-sentence reply -> 1 ElevenLabs HTTP request --------------


@pytest.mark.parametrize(
    "text_chunks",
    [
        ["Oi! Tudo bem por aqui? Que bom falar com você."],
        ["Oi! ", "Tudo bem por aqui? ", "Que bom falar com você."],
    ],
    ids=["single-frame-buffered", "streamed-multi-frame"],
)
def test_short_multi_sentence_reply_dispatches_single_elevenlabs_request(
    monkeypatch: pytest.MonkeyPatch,
    text_chunks: list[str],
) -> None:
    expected = "Oi! Tudo bem por aqui? Que bom falar com você."
    pcm = _tone_pcm(0.15)
    reports: list[TTSUsageReport] = []

    def answer(request: httpx.Request, _idx: int) -> httpx.Response:
        body = json.loads(request.content)
        return _pcm_response(
            pcm,
            headers={"character-cost": str(len(body["text"])), "request-id": "req-short"},
        )

    recorder = _TimedRecorder(answer)
    voice, synthesis = _elevenlabs_service(monkeypatch, recorder, reports=reports)
    collector = _FrameCollector()

    async def run() -> None:
        async def feed(worker: PipelineWorker) -> None:
            await worker.queue_frames(
                [
                    LLMFullResponseStartFrame(),
                    *(LLMTextFrame(text=chunk) for chunk in text_chunks),
                    LLMFullResponseEndFrame(),
                    EndFrame(),
                ]
            )

        await _run_pipeline([voice, collector], feed)
        await pipeline.drain_tts_usage_reports(timeout_s=5.0)

    asyncio.run(run())

    bodies = recorder.bodies()
    assert len(bodies) == 1, f"Expected 1 HTTP request, got {len(bodies)}: {bodies!r}"
    assert bodies[0]["text"] == expected
    assert "previous_text" not in bodies[0]
    assert "next_text" not in bodies[0]
    assert synthesis.requests == []
    audio_bytes = b"".join(
        f.audio for f in collector.frames if isinstance(f, TTSAudioRawFrame)
    )
    assert audio_bytes == pcm
    assert len(reports) == 1
    assert reports[0].characters == len(expected)


# --- 2. Multi-paragraph reply -> exact context + paced dispatch + archive ----


def test_multi_paragraph_reply_dispatches_with_prosody_context_and_pacing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    reply, c0, c1, c2 = _three_paragraph_reply()
    chunk_dur_s = 0.40
    lead_s = 0.12
    chunk_pcms = [
        _tone_pcm(chunk_dur_s, amplitude=1000),
        _tone_pcm(chunk_dur_s, amplitude=2000),
        _tone_pcm(chunk_dur_s, amplitude=3000),
    ]
    first_pcm_at: list[float] = []
    reports: list[TTSUsageReport] = []

    def answer(request: httpx.Request, idx: int) -> httpx.Response:
        body = json.loads(request.content)
        return _pcm_response(
            chunk_pcms[idx],
            headers={"character-cost": str(len(body["text"])), "request-id": f"req-{idx}"},
            on_first_chunk=lambda: first_pcm_at.append(time.monotonic()),
        )

    recorder = _TimedRecorder(answer)
    voice, synthesis = _elevenlabs_service(
        monkeypatch, recorder, reports=reports, pacing_lead_s=lead_s
    )
    archived: list[tuple[int, bytes, int]] = []

    def persist(turn_id: int, claim: str | None, pcm: bytes, rate: int) -> bool:
        del claim
        archived.append((turn_id, pcm, rate))
        return True

    archiver = pipeline.AssistantVoiceArchiver(persist=persist)
    collector = _FrameCollector()

    async def run() -> None:
        async def feed(worker: PipelineWorker) -> None:
            exec_frame = pipeline._SynthesisExecutionFrame(
                turn_id=7, claim_token="claim-7", execution_id="exec-7"
            )
            transcript = OutputTransportMessageUrgentFrame(
                message={
                    "type": "transcript",
                    "role": "assistant",
                    "id": 7,
                    "text": reply,
                    "audio_pending": True,
                    "_synthesis_id": "exec-7",
                }
            )
            await worker.queue_frames(
                [
                    exec_frame,
                    transcript,
                    LLMFullResponseStartFrame(),
                    LLMTextFrame(text=reply),
                    LLMFullResponseEndFrame(),
                    EndFrame(),
                ]
            )

        await _run_pipeline([voice, archiver, collector], feed)
        await pipeline.drain_tts_usage_reports(timeout_s=5.0)

    asyncio.run(run())

    bodies = recorder.bodies()
    assert [b["text"] for b in bodies] == [c0, c1, c2]
    assert "previous_text" not in bodies[0]
    assert bodies[0]["next_text"] == c1
    assert bodies[1]["previous_text"] == c0
    assert bodies[1]["next_text"] == c2
    assert bodies[2]["previous_text"] == c1
    assert "next_text" not in bodies[2]

    # Pacing verification: chunk 1 must wait until remaining runway approaches lead_s,
    # NOT fire eagerly right after chunk 0 finishes streaming.
    expected_wait_s = chunk_dur_s - lead_s
    gap_0_to_1 = recorder.timestamps[1] - first_pcm_at[0]
    gap_1_to_2 = recorder.timestamps[2] - first_pcm_at[0]
    assert gap_0_to_1 >= expected_wait_s - 0.05, (
        f"Chunk 1 fired too eagerly: {gap_0_to_1:.3f}s < {expected_wait_s - 0.05:.3f}s"
    )
    assert gap_1_to_2 >= (2 * chunk_dur_s - lead_s) - 0.08, (
        f"Chunk 2 fired too eagerly: {gap_1_to_2:.3f}s"
    )

    # Exact billing: 1 report per chunk, metering body["text"] ONLY (never context).
    assert [r.characters for r in reports] == [len(c0), len(c1), len(c2)]
    assert [r.provider_request_id for r in reports] == ["req-0", "req-1", "req-2"]
    assert synthesis.requests == []

    # Archiver persisted exact seamless concatenated PCM with 1 start & 1 stop.
    assert len([f for f in collector.frames if isinstance(f, TTSStartedFrame)]) == 1
    assert len([f for f in collector.frames if isinstance(f, TTSStoppedFrame)]) == 1
    assert archived == [(7, b"".join(chunk_pcms), PCM_SAMPLE_RATE)]


# --- 3. Barge-in / cancellation during chunk 1 prevents chunk 2 & billing ----


@pytest.mark.parametrize("cancel_mode", ["interruption", "cancel_frame"])
def test_barge_in_during_chunk_one_prevents_chunk_two_request_and_billing(
    monkeypatch: pytest.MonkeyPatch,
    cancel_mode: str,
) -> None:
    reply, c0, _c1, _c2 = _three_paragraph_reply()
    chunk0_pcm = _tone_pcm(0.80, amplitude=1500)
    reports: list[TTSUsageReport] = []
    chunk0_audio_arrived = asyncio.Event()

    def answer(request: httpx.Request, idx: int) -> httpx.Response:
        body = json.loads(request.content)
        return _pcm_response(
            chunk0_pcm,
            packet_bytes=len(chunk0_pcm),
            headers={"character-cost": str(len(body["text"])), "request-id": f"req-{idx}"},
        )

    recorder = _TimedRecorder(answer)
    voice, synthesis = _elevenlabs_service(
        monkeypatch, recorder, reports=reports, pacing_lead_s=0.15
    )

    class _AudioWatcher(FrameProcessor):
        async def process_frame(self, frame: Frame, direction: FrameDirection) -> None:
            await super().process_frame(frame, direction)
            if isinstance(frame, TTSAudioRawFrame) and frame.audio:
                chunk0_audio_arrived.set()
            await self.push_frame(frame, direction)

    watcher = _AudioWatcher()

    async def run() -> None:
        async def drive(worker: PipelineWorker) -> None:
            await worker.queue_frames(
                [
                    pipeline._SynthesisExecutionFrame(
                        turn_id=9, claim_token="claim-9", execution_id="exec-9"
                    ),
                    LLMFullResponseStartFrame(),
                    LLMTextFrame(text=reply),
                    LLMFullResponseEndFrame(),
                ]
            )
            await asyncio.wait_for(chunk0_audio_arrived.wait(), timeout=2.0)
            await asyncio.sleep(0.05)
            if cancel_mode == "interruption":
                await worker.queue_frame(InterruptionFrame())
            else:
                await worker.queue_frame(
                    pipeline._CancelSynthesisFrame(execution_id="exec-9")
                )
            # Wait past chunk 0's full runway to prove chunk 1 never leaks in background.
            await asyncio.sleep(0.85)
            await worker.queue_frame(EndFrame())

        await _run_pipeline([voice, watcher], drive)
        await pipeline.drain_tts_usage_reports(timeout_s=5.0)

    asyncio.run(run())

    assert len(recorder.requests) == 1, (
        f"Chunk 2 must not be dispatched after {cancel_mode}, got {len(recorder.requests)} requests"
    )
    assert recorder.bodies()[0]["text"] == c0
    assert len(reports) == 1
    assert reports[0].characters == len(c0)
    assert synthesis.requests == []


# --- 4. Long chunk (> stop_frame_timeout_s) keeps audio context open ---------


def test_long_chunk_paced_wait_keeps_pipecat_audio_context_open_and_archives_seamlessly(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    p1 = (
        "Primeiro parágrafo suficientemente longo para disparar a divisão por "
        "parágrafos no ElevenLabs e produzir um bloco de áudio mais longo do que "
        "o timeout ocioso do contexto de áudio do Pipecat."
    )
    p2 = (
        "Segundo parágrafo que chega somente depois da espera compassada e deve "
        "ser anexado no mesmo contexto de áudio sem fechar antes nem truncar nada."
    )
    reply = f"{p1}\n\n{p2}"
    chunk0_pcm = _tone_pcm(0.50, amplitude=1100)
    chunk1_pcm = _tone_pcm(0.25, amplitude=2200)
    pcms = [chunk0_pcm, chunk1_pcm]

    def answer(request: httpx.Request, idx: int) -> httpx.Response:
        body = json.loads(request.content)
        return _pcm_response(
            pcms[idx],
            headers={"character-cost": str(len(body["text"])), "request-id": f"req-{idx}"},
        )

    recorder = _TimedRecorder(answer)
    # Tight stop_frame_timeout_s (0.12 s) vs ~0.40 s paced wait!
    voice, _synthesis = _elevenlabs_service(
        monkeypatch,
        recorder,
        stop_frame_timeout_s=0.12,
        pacing_lead_s=0.10,
    )
    archived: list[tuple[int, bytes, int]] = []
    archiver = pipeline.AssistantVoiceArchiver(
        persist=lambda turn_id, _claim, pcm, rate: archived.append((turn_id, pcm, rate)) or True
    )
    collector = _FrameCollector()

    async def run() -> None:
        async def feed(worker: PipelineWorker) -> None:
            await worker.queue_frames(
                [
                    pipeline._SynthesisExecutionFrame(
                        turn_id=11, claim_token="claim-11", execution_id="exec-11"
                    ),
                    OutputTransportMessageUrgentFrame(
                        message={
                            "type": "transcript",
                            "role": "assistant",
                            "id": 11,
                            "text": reply,
                            "audio_pending": True,
                            "_synthesis_id": "exec-11",
                        }
                    ),
                    LLMFullResponseStartFrame(),
                    LLMTextFrame(text=reply),
                    LLMFullResponseEndFrame(),
                    EndFrame(),
                ]
            )

        await _run_pipeline([voice, archiver, collector], feed)

    asyncio.run(run())

    assert len(recorder.requests) == 2
    assert recorder.timestamps[1] - recorder.timestamps[0] >= 0.30, (
        "Paced wait must actually cross stop_frame_timeout_s (0.12 s)"
    )
    assert len([f for f in collector.frames if isinstance(f, TTSStartedFrame)]) == 1
    assert len([f for f in collector.frames if isinstance(f, TTSStoppedFrame)]) == 1
    assert archived == [(11, chunk0_pcm + chunk1_pcm, PCM_SAMPLE_RATE)]


# --- 5. Paced wait reports held/running phases to execution supervisor -------


def test_long_chunk_paced_wait_pauses_reply_clock_in_execution_supervisor(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    p1 = (
        "Primeiro parágrafo comprido o suficiente para ultrapassar o limite "
        "inicial e acionar a divisão inteligente em blocos com envio compassado "
        "para evitar cobrança extra em interrupções."
    )
    p2 = (
        "Segundo parágrafo enviado depois da janela de espera para confirmar que "
        "o supervisor pausa o relógio de silêncio durante a espera intencional."
    )
    reply = f"{p1}\n\n{p2}"
    pcm = _tone_pcm(0.35)
    recorder = _TimedRecorder(lambda _req, _idx: _pcm_response(pcm))
    voice, _synthesis = _elevenlabs_service(monkeypatch, recorder, pacing_lead_s=0.10)
    observed_phases: list[str] = []

    async def on_started(_execution: pipeline._SynthesisExecutionFrame) -> bool:
        return True

    supervisor = pipeline._SynthesisExecutionSupervisor(
        on_started=on_started,
        on_phase=lambda _exec, phase: observed_phases.append(phase),
    )

    async def run() -> None:
        async def feed(worker: PipelineWorker) -> None:
            await worker.queue_frames(
                [
                    pipeline._SynthesisExecutionFrame(
                        turn_id=12, claim_token="claim-12", execution_id="exec-12"
                    ),
                    LLMFullResponseStartFrame(),
                    LLMTextFrame(text=reply),
                    LLMFullResponseEndFrame(),
                    EndFrame(),
                ]
            )

        await _run_pipeline([voice, supervisor], feed)

    asyncio.run(run())

    assert len(recorder.requests) == 2
    assert observed_phases == ["held", "running"]


# --- 6. Fallback invariants: chunk 0 vs chunk >= 1 vs mid-wait revocation ----


@pytest.mark.parametrize("denial", [401, 402, 403, 429])
def test_pooled_voice_retries_only_the_refused_paragraph_and_refreshes_on_the_next_reply(
    monkeypatch: pytest.MonkeyPatch, denial: int,
) -> None:
    reply, first, second, third = _three_paragraph_reply()
    last = "Obrigada por compartilhar."
    pcm = {t: _tone_pcm(0.04, amplitude=i * 500) for i, t in enumerate((first, second, third, last), 1)}
    reports: list[TTSUsageReport] = []
    paused: set[str] = set()
    attempts: list[tuple[str, str]] = []

    def answer(request: httpx.Request, idx: int) -> httpx.Response:
        if idx == 1:
            return httpx.Response(denial)
        return _pcm_response(pcm[json.loads(request.content)["text"]], headers={"request-id": str(idx)})

    recorder = _TimedRecorder(answer)
    voice, synthesis = _elevenlabs_service(monkeypatch, recorder, reports=reports)
    primary, reserve = _pooled_routes(monkeypatch, voice, recorder)

    def pause(slot: str, ref: str, generation: str, status: int, _retry: float | None) -> None:
        if (slot, ref, generation, status) == ("tts", "tts-key", "", denial):
            paused.add(ref)

    def admit(_account: str, identity: extensions.SpeechProviderIdentity) -> bool:
        if attempt_id := pipeline.current_tts_attempt_id():
            attempts.append((identity.credential_ref or "", attempt_id))
        return identity.credential_ref not in paused

    monkeypatch.setattr(extensions, "_worker_policies", (WorkerPolicy(
        resolve_tts=lambda _: reserve if paused else primary,
        report_provider_status=pause,
        is_credential_available=lambda _slot, ref, _gen: ref not in paused,
        admit_speech_provider=admit,
        is_route_current=lambda _account, _slot, stamp: stamp in {primary.route_stamp, reserve.route_stamp},
        record_tts_usage=reports.append,
    ),))

    async def run() -> list[Frame | None]:
        try:
            frames = [f async for f in voice.run_tts(reply, "ctx-pool")]
            frames.extend([f async for f in voice.run_tts(last, "ctx-next")])
            paused.clear()
            frames.extend([f async for f in voice.run_tts(first, "ctx-restored")])
            return frames
        finally:
            await voice.cleanup()
            await pipeline.drain_tts_usage_reports(timeout_s=5.0)

    frames = asyncio.run(run())
    assert [b["text"] for b in recorder.bodies()] == [first, second, second, third, last, first]
    assert recorder.bodies()[1] == recorder.bodies()[2]
    assert len({str(req.url) for req in recorder.requests}) == 1
    assert [r.headers["xi-api-key"] for r in recorder.requests] == [
        _KEY, _KEY, "reserve", "reserve", "reserve", _KEY,
    ]
    assert synthesis.requests == []
    assert not any(isinstance(f, (ErrorFrame, pipeline._SynthesisTruncatedFrame)) for f in frames)
    audio = b"".join(f.audio for f in frames if isinstance(f, TTSAudioRawFrame))
    assert audio == pcm[first] + pcm[second] + pcm[third] + pcm[last] + pcm[first]
    assert len({attempt for _, attempt in attempts}) == len(attempts) == 6
    assert sorted((r.credential_ref, r.attempt_id) for r in reports) == sorted(attempts[:1] + attempts[2:])
    assert {r.provider_request_id for r in reports} == {"0", "2", "3", "4", "5"}
    assert {r.route_stamp for r in reports if r.credential_ref == "reserve"} == {reserve.route_stamp}


def _pooled_routes(
    monkeypatch: pytest.MonkeyPatch, voice: pipeline._SharedVoiceKokoroTTSService, recorder: _TimedRecorder,
) -> tuple[TTSRoute, TTSRoute]:
    assert voice._speech_route is not None
    primary = replace(voice._speech_route, credential_pool=True, retention_policy="standard")
    reserve = replace(
        primary, api_key="reserve", credential_ref="reserve", credential_generation="gen-2",
        route_stamp="voice:1:gen-2:1",
    )
    voice._speech_route = primary
    factory = pipeline.provider_for_route

    def bind(route: TTSRoute | None) -> ElevenLabsProvider:
        provider = factory(route)
        assert isinstance(provider, ElevenLabsProvider)
        provider._transport = recorder.transport
        return provider

    monkeypatch.setattr(pipeline, "provider_for_route", bind)
    return primary, reserve


@pytest.mark.parametrize("mode", ["accepted", "partial", "revoked", "interrupted", "both-refused"])
def test_pooled_voice_never_replays_accepted_audio_or_bypasses_admission(
    monkeypatch: pytest.MonkeyPatch, mode: str,
) -> None:
    reports: list[TTSUsageReport] = []
    pcm = _tone_pcm(0.05)
    context = "ctx-pool-abort"

    def unavailable_after_acceptance() -> None:
        raise extensions.InferenceRouteUnavailable("credential_unavailable")

    def answer(_request: httpx.Request, _idx: int) -> httpx.Response:
        if mode == "interrupted":
            voice._speech_aborts[context].set()
        if mode == "accepted":
            return _pcm_response(pcm, on_first_chunk=unavailable_after_acceptance)
        if mode == "partial":
            return _pcm_response(pcm, packet_bytes=len(pcm) // 2)
        return httpx.Response(402)

    recorder = _TimedRecorder(answer)
    voice, synthesis = _elevenlabs_service(monkeypatch, recorder, reports=reports, allow_local_fallback=False)
    primary, reserve = _pooled_routes(monkeypatch, voice, recorder)
    checks = 0

    def available(_slot: str, ref: str, _gen: str) -> bool:
        nonlocal checks
        if not recorder.requests or mode != "partial" or ref == "reserve":
            return True
        checks += 1
        return checks == 1

    monkeypatch.setattr(extensions, "_worker_policies", (WorkerPolicy(
        resolve_tts=lambda _: reserve if recorder.requests else primary,
        is_credential_available=available,
        is_route_current=lambda _a, _s, _stamp: mode != "revoked" or not recorder.requests,
        record_tts_usage=reports.append,
        report_provider_status=lambda _s, _r, _g, _code, _retry: None,
    ),))

    async def run() -> list[Frame | None]:
        try:
            return [f async for f in voice.run_tts("Olá, bom dia.", context)]
        finally:
            await voice.cleanup()
            await pipeline.drain_tts_usage_reports(timeout_s=5.0)

    frames = asyncio.run(run())
    assert len(recorder.requests) == (2 if mode == "both-refused" else 1)
    assert synthesis.requests == []
    assert not any(isinstance(f, ErrorFrame) for f in frames)
    assert len(reports) == int(mode in {"accepted", "partial"})
    audio = b"".join(f.audio for f in frames if isinstance(f, TTSAudioRawFrame))
    assert audio == (pcm[:len(pcm) // 2] if mode == "partial" else b"")
    assert any(isinstance(f, pipeline._SynthesisTruncatedFrame) for f in frames) == (mode != "interrupted")


def test_chunk_zero_failure_falls_back_to_kokoro_for_entire_reply(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    reply, c0, _c1, _c2 = _three_paragraph_reply()
    recorder = _TimedRecorder(lambda _req, _idx: httpx.Response(500))
    voice, synthesis = _elevenlabs_service(
        monkeypatch, recorder, allow_local_fallback=True, pacing_lead_s=0.05
    )
    collector = _FrameCollector()

    async def run() -> None:
        async def feed(worker: PipelineWorker) -> None:
            await worker.queue_frames(
                [
                    LLMFullResponseStartFrame(),
                    LLMTextFrame(text=reply),
                    LLMFullResponseEndFrame(),
                    EndFrame(),
                ]
            )

        await _run_pipeline([voice, collector], feed)

    asyncio.run(run())

    assert len(recorder.requests) == 1
    assert recorder.bodies()[0]["text"] == c0
    # Kokoro fallback MUST speak the ENTIRE reply, not just chunk 0.
    assert [req["text"] for req in synthesis.requests] == [reply]
    assert not any(isinstance(f, pipeline._SynthesisTruncatedFrame) for f in collector.frames)
    assert any(isinstance(f, TTSAudioRawFrame) and f.audio for f in collector.frames)


def test_resting_elevenlabs_provider_falls_back_to_kokoro_for_entire_reply(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    reply, _c0, _c1, _c2 = _three_paragraph_reply()
    recorder = _TimedRecorder(lambda _req, _idx: _pcm_response(_tone_pcm(0.1)))
    voice, synthesis = _elevenlabs_service(
        monkeypatch, recorder, allow_local_fallback=True
    )
    assert isinstance(voice._speech, ElevenLabsProvider)
    voice._speech._resting_until = time.monotonic() + 60.0
    collector = _FrameCollector()

    async def run() -> None:
        async def feed(worker: PipelineWorker) -> None:
            await worker.queue_frames(
                [
                    LLMFullResponseStartFrame(),
                    LLMTextFrame(text=reply),
                    LLMFullResponseEndFrame(),
                    EndFrame(),
                ]
            )

        await _run_pipeline([voice, collector], feed)

    asyncio.run(run())

    assert recorder.requests == []
    assert [req["text"] for req in synthesis.requests] == [reply]
    assert not any(isinstance(f, pipeline._SynthesisTruncatedFrame) for f in collector.frames)
    assert any(isinstance(f, TTSAudioRawFrame) and f.audio for f in collector.frames)


def test_chunk_zero_failure_without_local_fallback_emits_text_only_truncated(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    reply, _c0, _c1, _c2 = _three_paragraph_reply()
    recorder = _TimedRecorder(lambda _req, _idx: httpx.Response(500))
    voice, synthesis = _elevenlabs_service(
        monkeypatch, recorder, allow_local_fallback=False, pacing_lead_s=0.05
    )

    async def run() -> list[Frame | None]:
        try:
            return [frame async for frame in voice.run_tts(reply, "ctx-no-fb")]
        finally:
            await voice.cleanup()

    frames = asyncio.run(run())

    assert len(recorder.requests) == 1
    assert synthesis.requests == []
    assert not any(isinstance(f, ErrorFrame) for f in frames), frames
    assert not any(isinstance(f, TTSAudioRawFrame) for f in frames)
    [trunc] = [f for f in frames if isinstance(f, pipeline._SynthesisTruncatedFrame)]
    assert trunc.context_id == "ctx-no-fb"
    assert trunc.text_only is True


def test_chunk_two_failure_truncates_without_mixing_kokoro_voice(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    reply, c0, c1, _c2 = _three_paragraph_reply()
    chunk0_pcm = _tone_pcm(0.15)
    reports: list[TTSUsageReport] = []

    def answer(request: httpx.Request, idx: int) -> httpx.Response:
        if idx == 0:
            body = json.loads(request.content)
            return _pcm_response(
                chunk0_pcm,
                headers={"character-cost": str(len(body["text"])), "request-id": "req-0"},
            )
        return httpx.Response(500)

    recorder = _TimedRecorder(answer)
    voice, synthesis = _elevenlabs_service(
        monkeypatch, recorder, reports=reports, allow_local_fallback=True, pacing_lead_s=0.10
    )

    async def run() -> list[Frame | None]:
        try:
            return [frame async for frame in voice.run_tts(reply, "ctx-c2-fail")]
        finally:
            await voice.cleanup()
            await pipeline.drain_tts_usage_reports(timeout_s=5.0)

    frames = asyncio.run(run())

    assert [b["text"] for b in recorder.bodies()] == [c0, c1]
    assert synthesis.requests == [], "Never mix Kokoro after ElevenLabs already yielded audio"
    assert not any(isinstance(f, ErrorFrame) for f in frames), frames
    audio = b"".join(f.audio for f in frames if isinstance(f, TTSAudioRawFrame))
    assert audio == chunk0_pcm
    [trunc] = [f for f in frames if isinstance(f, pipeline._SynthesisTruncatedFrame)]
    assert trunc.context_id == "ctx-c2-fail"
    assert trunc.text_only is False
    assert "ctx-c2-fail" in voice._speech_cutoffs
    assert len(reports) == 1
    assert reports[0].characters == len(c0)


def test_route_revocation_during_paced_wait_blocks_chunk_two_before_http(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    reply, c0, _c1, _c2 = _three_paragraph_reply()
    chunk0_pcm = _tone_pcm(0.30)
    revoked = False
    reports: list[TTSUsageReport] = []

    def answer(request: httpx.Request, idx: int) -> httpx.Response:
        body = json.loads(request.content)
        return _pcm_response(
            chunk0_pcm,
            packet_bytes=len(chunk0_pcm),
            headers={"character-cost": str(len(body["text"])), "request-id": f"req-{idx}"},
        )

    recorder = _TimedRecorder(answer)
    voice, synthesis = _elevenlabs_service(
        monkeypatch,
        recorder,
        reports=reports,
        allow_local_fallback=True,
        is_route_current=lambda _a, _s, _st: not revoked,
        pacing_lead_s=0.05,
    )

    async def run() -> list[Frame | None]:
        nonlocal revoked
        out: list[Frame | None] = []
        try:
            async for frame in voice.run_tts(reply, "ctx-revoke"):
                out.append(frame)
                if isinstance(frame, TTSAudioRawFrame) and frame.audio:
                    # Revoke route right after chunk 0 delivers its last/first audio,
                    # before chunk 1 fires after the paced wait.
                    revoked = True
            return out
        finally:
            await voice.cleanup()
            await pipeline.drain_tts_usage_reports(timeout_s=5.0)

    frames = asyncio.run(run())

    assert len(recorder.requests) == 1
    assert recorder.bodies()[0]["text"] == c0
    assert synthesis.requests == []
    assert not any(isinstance(f, ErrorFrame) for f in frames), frames
    audio = b"".join(f.audio for f in frames if isinstance(f, TTSAudioRawFrame))
    assert audio == chunk0_pcm
    [trunc] = [f for f in frames if isinstance(f, pipeline._SynthesisTruncatedFrame)]
    assert trunc.context_id == "ctx-revoke"
    assert trunc.text_only is False
    assert len(reports) == 1


def test_tts_speak_frame_dispatches_single_elevenlabs_request_for_short_reply(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    text = "Oi! Voltei por aqui. Pode continuar quando quiser."
    pcm = _tone_pcm(0.12)
    recorder = _TimedRecorder(lambda _req, _idx: _pcm_response(pcm))
    voice, synthesis = _elevenlabs_service(monkeypatch, recorder)
    collector = _FrameCollector()

    async def run() -> None:
        async def feed(worker: PipelineWorker) -> None:
            await worker.queue_frames([TTSSpeakFrame(text=text), EndFrame()])

        await _run_pipeline([voice, collector], feed)

    asyncio.run(run())

    assert [b["text"] for b in recorder.bodies()] == [text]
    assert synthesis.requests == []
    assert b"".join(f.audio for f in collector.frames if isinstance(f, TTSAudioRawFrame)) == pcm


def test_departing_session_skips_live_pacing_sleep(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from therapy.voice.fence import fenced_session

    reply, c0, c1, c2 = _three_paragraph_reply()
    pcm = _tone_pcm(1.0)
    recorder = _TimedRecorder(lambda _req, _idx: _pcm_response(pcm))
    voice, _synthesis = _elevenlabs_service(monkeypatch, recorder, pacing_lead_s=0.10)

    async def run() -> list[Frame | None]:
        try:
            with fenced_session(lambda: False):
                return [frame async for frame in voice.run_tts(reply, "ctx-departing")]
        finally:
            await voice.cleanup()

    started = time.monotonic()
    frames = asyncio.run(run())
    elapsed = time.monotonic() - started

    assert [b["text"] for b in recorder.bodies()] == [c0, c1, c2]
    assert not any(isinstance(f, ErrorFrame) for f in frames), frames
    assert elapsed < 0.8, f"Departing session should not sleep out 1.0s playout runway: {elapsed:.3f}s"


def test_ssml_sanitized_multi_paragraph_reply_keeps_paragraph_chunking_in_pipeline(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    p1 = (
        "Primeiro parágrafo com acolhimento e clareza para confirmar que a "
        "remoção de marcação SSML no agregador mantém as quebras de parágrafo "
        "intactas antes da divisão."
    )
    p2 = (
        "Segundo parágrafo com ritmo tranquilo e espaço suficiente para ser "
        "enviado em um segundo pedido já recebendo o primeiro parágrafo como "
        "contexto anterior."
    )
    streamed = [
        '<speak><break time="1s"/> ',
        p1,
        '\n\n<sub alias="HIDDEN. DO NOT SPEAK"></sub>',
        p2,
        "</speak>",
    ]
    pcm = _tone_pcm(0.10)
    recorder = _TimedRecorder(lambda _req, _idx: _pcm_response(pcm))
    voice, synthesis = _elevenlabs_service(monkeypatch, recorder, pacing_lead_s=0.10)
    collector = _FrameCollector()

    async def run() -> None:
        async def feed(worker: PipelineWorker) -> None:
            await worker.queue_frames(
                [
                    LLMFullResponseStartFrame(),
                    *(LLMTextFrame(text=chunk) for chunk in streamed),
                    LLMFullResponseEndFrame(),
                    EndFrame(),
                ]
            )

        await _run_pipeline([voice, collector], feed)

    asyncio.run(run())

    bodies = recorder.bodies()
    assert [b["text"] for b in bodies] == [p1, p2]
    assert bodies[0]["next_text"] == p2
    assert bodies[1]["previous_text"] == p1
    assert all("HIDDEN" not in json.dumps(b) and "<speak" not in json.dumps(b) for b in bodies)
    assert synthesis.requests == []


def test_interrupted_canonical_elevenlabs_reply_stops_chunk_two_and_runs_next_reply(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Interrupting an uninterruptible canonical ElevenLabs reply during chunk 1's
    paced wait must abort chunk 2 without killing Pipecat's frame-processing task,
    so the next reply still synthesizes and completes."""
    from therapy.memory.store import VoiceReplyRecovery

    reply_a, c0, _c1, _c2 = _three_paragraph_reply()
    reply_b = "Oi! Segunda resposta curta."
    chunk_a_pcm = _tone_pcm(0.90, amplitude=1300)
    chunk_b_pcm = _tone_pcm(0.10, amplitude=2600)
    first_audio = asyncio.Event()

    def answer(_request: httpx.Request, idx: int) -> httpx.Response:
        return _pcm_response(chunk_a_pcm if idx == 0 else chunk_b_pcm)

    recorder = _TimedRecorder(answer)
    voice, synthesis = _elevenlabs_service(monkeypatch, recorder, pacing_lead_s=0.10)

    class _Watcher(FrameProcessor):
        def __init__(self) -> None:
            pipeline._initialize_frame_processor(self)
            self.audio_chunks: list[bytes] = []

        async def process_frame(self, frame: Frame, direction: FrameDirection) -> None:
            await super().process_frame(frame, direction)
            if isinstance(frame, TTSAudioRawFrame) and frame.audio:
                self.audio_chunks.append(frame.audio)
                first_audio.set()
            await self.push_frame(frame, direction)

    watcher = _Watcher()

    async def run() -> None:
        rec_a = VoiceReplyRecovery(
            assistant_turn_id=51,
            session_id="sess-canon",
            client_turn_ids=("c-51",),
            claim_token="claim-51",
            synthesis_attempts=1,
            language="pt",
            text=reply_a,
        )
        rec_b = VoiceReplyRecovery(
            assistant_turn_id=52,
            session_id="sess-canon",
            client_turn_ids=("c-52",),
            claim_token="claim-52",
            synthesis_attempts=1,
            language="pt",
            text=reply_b,
        )

        async def drive(worker: PipelineWorker) -> None:
            await worker.queue_frames(list(pipeline._canonical_reply_response_frames(rec_a)))
            await asyncio.wait_for(first_audio.wait(), timeout=2.0)
            await asyncio.sleep(0.05)
            await worker.queue_frame(InterruptionFrame())
            await asyncio.sleep(0.05)
            await worker.queue_frames(
                [*pipeline._canonical_reply_response_frames(rec_b), EndFrame()]
            )

        await _run_pipeline([voice, watcher], drive)

    asyncio.run(run())

    assert [b["text"] for b in recorder.bodies()] == [c0, reply_b]
    assert synthesis.requests == []
    assert chunk_b_pcm in watcher.audio_chunks or b"".join(watcher.audio_chunks).endswith(chunk_b_pcm)


# --- 7. Kokoro primary mode retains sentence-by-sentence aggregation ---------


def test_kokoro_primary_keeps_sentence_by_sentence_aggregation_unchanged(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    synthesis = _AnsweringKokoro()
    _delegated_voice(monkeypatch, synthesis)
    voice = pipeline._bind_connection_voice(
        KokoroTTSSettings(voice="af_heart", language=Language.PT)
    )
    vars(voice)["_resampler"] = _PassthroughResampler()
    assert voice._speech is None
    collector = _FrameCollector()

    async def run() -> None:
        async def feed(worker: PipelineWorker) -> None:
            await worker.queue_frames(
                [
                    LLMFullResponseStartFrame(),
                    LLMTextFrame(text="Oi! Tudo bem por aqui? Que bom falar com você."),
                    LLMFullResponseEndFrame(),
                    EndFrame(),
                ]
            )

        await _run_pipeline([voice, collector], feed)

    asyncio.run(run())

    assert [req["text"] for req in synthesis.requests] == [
        "Oi!",
        "Tudo bem por aqui?",
        "Que bom falar com você.",
    ]


# --- 8. Review hardening: truncation archival, abort races, multi-call, empty 200, pacing ---


def test_chunk_two_failure_discards_partial_pcm_and_settles_without_complete_audio(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """When chunk 0 yields PCM and chunk 1 fails HTTP 500, the archiver must NOT
    persist the partial PCM or publish `has_audio=True`; it discards partial PCM
    and settles the reply honestly as truncated text-only."""
    reply, _c0, _c1, _c2 = _three_paragraph_reply()
    partial_pcm = _tone_pcm(0.04, amplitude=1400)
    events: list[tuple[str, dict[str, object]]] = []

    def record_event(name: str, **kwargs: object) -> None:
        events.append((name, kwargs))

    monkeypatch.setattr(pipeline, "emit_event", record_event)

    def answer(request: httpx.Request, idx: int) -> httpx.Response:
        if idx == 0:
            body = json.loads(request.content)
            return _pcm_response(
                partial_pcm,
                packet_bytes=len(partial_pcm),
                headers={"character-cost": str(len(body["text"])), "request-id": "req-0"},
            )
        return httpx.Response(500)

    recorder = _TimedRecorder(answer)
    voice, synthesis = _elevenlabs_service(
        monkeypatch, recorder, allow_local_fallback=True, pacing_lead_s=0.10
    )
    archived: list[tuple[int, bytes, int]] = []
    settled: list[str] = []
    completed: list[str | None] = []
    archiver = pipeline.AssistantVoiceArchiver(
        persist=lambda turn_id, _claim, pcm, rate: archived.append((turn_id, pcm, rate)) or True,
        settle_text=lambda execution: settled.append(execution.execution_id) or True,
        answer_completed=lambda execution: completed.append(
            execution.execution_id if execution is not None else None
        ),
        text_hold_s=60.0,
    )
    collector = _FrameCollector()

    async def run() -> None:
        async def feed(worker: PipelineWorker) -> None:
            await worker.queue_frames(
                [
                    pipeline._SynthesisExecutionFrame(
                        turn_id=31,
                        claim_token="claim-31",
                        execution_id="exec-31",
                        client_turn_id="client-31",
                    ),
                    OutputTransportMessageUrgentFrame(
                        message={
                            "type": "transcript",
                            "role": "assistant",
                            "id": 31,
                            "text": reply,
                            "audio_pending": True,
                            "_synthesis_id": "exec-31",
                        }
                    ),
                    LLMFullResponseStartFrame(),
                    LLMTextFrame(text=reply),
                    LLMFullResponseEndFrame(),
                    EndFrame(),
                ]
            )

        await _run_pipeline([voice, archiver, collector], feed)

    asyncio.run(run())

    assert archived == [], f"Partial PCM must never be persisted: {archived!r}"
    assert synthesis.requests == []
    assert settled == ["exec-31"]
    assert completed == ["exec-31"]
    transcripts = [
        f.message
        for f in collector.frames
        if isinstance(f, OutputTransportMessageUrgentFrame)
        and f.message.get("type") == "transcript"
    ]
    assert len(transcripts) == 1
    assert "has_audio" not in transcripts[0], transcripts[0]
    assert "audio_pending" not in transcripts[0], transcripts[0]
    archive_events = [
        attrs
        for name, attrs in events
        if name == "voice.reply_archived" and attrs.get("turn_id") == "client-31"
    ]
    assert len(archive_events) == 1
    assert archive_events[0]["outcome"] == "truncated"
    assert "count" not in archive_events[0]


def test_archiver_truncated_frame_without_settle_text_does_not_mark_complete_or_persist(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    events: list[tuple[str, dict[str, object]]] = []

    def record_event(name: str, **kwargs: object) -> None:
        events.append((name, kwargs))

    monkeypatch.setattr(pipeline, "emit_event", record_event)
    archived: list[bytes] = []
    completed: list[object] = []
    pushed: list[Frame] = []
    archiver = pipeline.AssistantVoiceArchiver(
        persist=lambda _tid, _claim, pcm, _rate: archived.append(pcm) or True,
        settle_text=lambda _execution: False,
        answer_completed=completed.append,
        text_hold_s=60.0,
    )

    async def capture(frame: Frame, direction: FrameDirection = FrameDirection.DOWNSTREAM) -> None:
        del direction
        pushed.append(frame)

    monkeypatch.setattr(archiver, "push_frame", capture)
    down = FrameDirection.DOWNSTREAM

    async def run() -> None:
        await archiver.process_frame(
            pipeline._SynthesisExecutionFrame(
                turn_id=32, claim_token="claim-32", execution_id="exec-32"
            ),
            down,
        )
        await archiver.process_frame(
            OutputTransportMessageUrgentFrame(
                message={
                    "type": "transcript",
                    "role": "assistant",
                    "id": 32,
                    "text": "Partial reply.",
                    "audio_pending": True,
                    "_synthesis_id": "exec-32",
                }
            ),
            down,
        )
        await archiver.process_frame(TTSStartedFrame(context_id="ctx-32"), down)
        await archiver.process_frame(
            TTSAudioRawFrame(audio=b"\x01\x00" * 40, sample_rate=PCM_SAMPLE_RATE, num_channels=1),
            down,
        )
        await archiver.process_frame(pipeline._SynthesisTruncatedFrame(context_id="ctx-32"), down)
        # Late audio after truncation must also be discarded.
        await archiver.process_frame(
            TTSAudioRawFrame(audio=b"\x02\x00" * 40, sample_rate=PCM_SAMPLE_RATE, num_channels=1),
            down,
        )
        await archiver.process_frame(TTSStoppedFrame(context_id="ctx-32"), down)

    asyncio.run(run())

    assert archived == []
    assert completed == []
    [transcript] = [
        f.message for f in pushed if isinstance(f, OutputTransportMessageUrgentFrame)
    ]
    assert "has_audio" not in transcript
    assert [attrs["outcome"] for name, attrs in events if name == "voice.reply_archived"] == [
        "released_no_audio"
    ]


def test_barge_in_during_blocked_chunk_two_admission_prevents_second_post_and_usage(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Blocking chunk 1's admission check, delivering `InterruptionFrame` on an
    uninterruptible canonical reply, then releasing admission must neither send
    the second POST nor record a second usage receipt."""
    from therapy.memory.store import VoiceReplyRecovery

    reply, c0, _c1, _c2 = _three_paragraph_reply()
    chunk0_pcm = _tone_pcm(0.08, amplitude=1200)
    reports: list[TTSUsageReport] = []
    chunk0_delivered = threading.Event()
    admission_entered = threading.Event()
    admission_release = threading.Event()
    blocked_once = False

    def admit(_account: str, _identity: Any) -> bool:
        nonlocal blocked_once
        if chunk0_delivered.is_set() and not blocked_once:
            blocked_once = True
            admission_entered.set()
            admission_release.wait(timeout=5.0)
        return True

    def answer(request: httpx.Request, idx: int) -> httpx.Response:
        body = json.loads(request.content)
        return _pcm_response(
            chunk0_pcm,
            packet_bytes=len(chunk0_pcm),
            headers={"character-cost": str(len(body["text"])), "request-id": f"req-{idx}"},
        )

    recorder = _TimedRecorder(answer)
    voice, synthesis = _elevenlabs_service(
        monkeypatch,
        recorder,
        reports=reports,
        admit_speech_provider=admit,
        pacing_lead_s=0.05,
    )

    class _Watcher(FrameProcessor):
        def __init__(self) -> None:
            pipeline._initialize_frame_processor(self)

        async def process_frame(self, frame: Frame, direction: FrameDirection) -> None:
            await super().process_frame(frame, direction)
            if isinstance(frame, TTSAudioRawFrame) and frame.audio:
                chunk0_delivered.set()
            await self.push_frame(frame, direction)

    watcher = _Watcher()
    rec = VoiceReplyRecovery(
        assistant_turn_id=61,
        session_id="sess-admit",
        client_turn_ids=("c-61",),
        claim_token="claim-61",
        synthesis_attempts=1,
        language="pt",
        text=reply,
    )
    completed_before_release = False

    async def run() -> None:
        nonlocal completed_before_release

        async def drive(worker: PipelineWorker) -> None:
            nonlocal completed_before_release
            try:
                await worker.queue_frames(list(pipeline._canonical_reply_response_frames(rec)))
                assert await asyncio.to_thread(admission_entered.wait, 3.0)
                await worker.queue_frame(InterruptionFrame())
                # Release admission shortly after interruption; neither before nor after
                # may chunk 1 hit the transport or meter usage.
                await asyncio.sleep(0.08)
                completed_before_release = len(recorder.requests) == 1
                admission_release.set()
                await asyncio.sleep(0.20)
                await worker.queue_frame(EndFrame())
            except BaseException:
                admission_release.set()
                raise

        try:
            await _run_pipeline([voice, watcher], drive, timeout_s=5.0)
        finally:
            admission_release.set()
        await pipeline.drain_tts_usage_reports(timeout_s=5.0)

    asyncio.run(run())

    assert completed_before_release
    assert [b["text"] for b in recorder.bodies()] == [c0]
    assert len(reports) == 1
    assert reports[0].characters == len(c0)
    assert synthesis.requests == []


def test_barge_in_after_admission_returns_blocks_post_inside_before_request(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Even when `_authorize_tts` returns on the same tick that abort is set,
    the `before_request` hook re-checks abort before httpx sends the POST."""
    reply, c0, _c1, _c2 = _three_paragraph_reply()
    chunk0_pcm = _tone_pcm(0.05, amplitude=1200)
    reports: list[TTSUsageReport] = []
    chunk0_seen = False
    aborted_on_return = False

    def answer(request: httpx.Request, idx: int) -> httpx.Response:
        body = json.loads(request.content)
        return _pcm_response(
            chunk0_pcm,
            packet_bytes=len(chunk0_pcm),
            headers={"character-cost": str(len(body["text"])), "request-id": f"req-{idx}"},
        )

    recorder = _TimedRecorder(answer)
    voice_holder: list[pipeline._SharedVoiceKokoroTTSService] = []
    real_to_thread = asyncio.to_thread

    async def fake_to_thread(func: Callable[..., Any], /, *args: Any, **kwargs: Any) -> Any:
        nonlocal aborted_on_return
        result = await real_to_thread(func, *args, **kwargs)
        if chunk0_seen and not aborted_on_return and func.__name__ == "_check_tts":
            aborted_on_return = True
            for abort in voice_holder[0]._speech_aborts.values():
                abort.set()
        return result

    voice, synthesis = _elevenlabs_service(
        monkeypatch, recorder, reports=reports, pacing_lead_s=0.10
    )
    voice_holder.append(voice)
    monkeypatch.setattr(asyncio, "to_thread", fake_to_thread)

    async def run() -> list[Frame | None]:
        nonlocal chunk0_seen
        out: list[Frame | None] = []
        try:
            async for frame in voice.run_tts(reply, "ctx-race"):
                out.append(frame)
                if isinstance(frame, TTSAudioRawFrame) and frame.audio:
                    chunk0_seen = True
            return out
        finally:
            await voice.cleanup()
            await pipeline.drain_tts_usage_reports(timeout_s=5.0)

    frames = asyncio.run(run())

    assert aborted_on_return
    assert [b["text"] for b in recorder.bodies()] == [c0]
    assert len(reports) == 1
    assert synthesis.requests == []
    assert not any(isinstance(f, ErrorFrame) for f in frames)


def test_barge_in_cancels_pending_chunk_zero_read_and_unblocks_next_reply(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Interrupting a canonical reply whose chunk 0 HTTP read is hanging must
    close that stream promptly, skip Kokoro fallback, and let the next reply run."""
    from therapy.memory.store import VoiceReplyRecovery

    reply_a = "Primeira resposta pendente na leitura."
    reply_b = "Segunda resposta imediata."
    reply_b_pcm = _tone_pcm(0.08, amplitude=2100)
    read_started = asyncio.Event()
    never_release = asyncio.Event()
    stream_closed = asyncio.Event()
    reply_b_arrived = asyncio.Event()

    def answer(_request: httpx.Request, idx: int) -> httpx.Response:
        if idx == 0:

            async def hanging_body() -> AsyncIterator[bytes]:
                read_started.set()
                try:
                    await never_release.wait()
                    yield b""
                finally:
                    stream_closed.set()

            return httpx.Response(200, content=hanging_body())
        return _pcm_response(reply_b_pcm, packet_bytes=len(reply_b_pcm))

    recorder = _TimedRecorder(answer)
    voice, synthesis = _elevenlabs_service(monkeypatch, recorder, allow_local_fallback=True)

    class _Watcher(FrameProcessor):
        def __init__(self) -> None:
            pipeline._initialize_frame_processor(self)
            self.audio: list[bytes] = []

        async def process_frame(self, frame: Frame, direction: FrameDirection) -> None:
            await super().process_frame(frame, direction)
            if isinstance(frame, TTSAudioRawFrame) and frame.audio:
                self.audio.append(frame.audio)
                if frame.audio == reply_b_pcm:
                    reply_b_arrived.set()
            await self.push_frame(frame, direction)

    watcher = _Watcher()
    rec_a = VoiceReplyRecovery(
        assistant_turn_id=71,
        session_id="sess-hang",
        client_turn_ids=("c-71",),
        claim_token="claim-71",
        synthesis_attempts=1,
        language="pt",
        text=reply_a,
    )
    rec_b = VoiceReplyRecovery(
        assistant_turn_id=72,
        session_id="sess-hang",
        client_turn_ids=("c-72",),
        claim_token="claim-72",
        synthesis_attempts=1,
        language="pt",
        text=reply_b,
    )

    async def run() -> None:
        async def drive(worker: PipelineWorker) -> None:
            try:
                await worker.queue_frames(list(pipeline._canonical_reply_response_frames(rec_a)))
                await asyncio.wait_for(read_started.wait(), timeout=2.0)
                await worker.queue_frame(InterruptionFrame())
                await asyncio.wait_for(stream_closed.wait(), timeout=1.5)
                await worker.queue_frames(
                    [*pipeline._canonical_reply_response_frames(rec_b), EndFrame()]
                )
                await asyncio.wait_for(reply_b_arrived.wait(), timeout=2.0)
            except BaseException:
                never_release.set()
                raise

        await _run_pipeline([voice, watcher], drive, timeout_s=5.0)

    asyncio.run(run())

    assert [b["text"] for b in recorder.bodies()] == [reply_a, reply_b]
    assert synthesis.requests == []
    assert watcher.audio == [reply_b_pcm]


def test_barge_in_with_read_timeout_before_pcm_does_not_invoke_kokoro_fallback(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """If an already-interrupted chunk 0 read ends with ReadTimeout before PCM,
    the interrupted reply must return quietly without calling Kokoro fallback."""
    started = asyncio.Event()
    release = asyncio.Event()

    def answer(_request: httpx.Request, _idx: int) -> httpx.Response:
        async def timeout_body() -> AsyncIterator[bytes]:
            started.set()
            try:
                await release.wait()
            except asyncio.CancelledError:
                raise httpx.ReadTimeout("late timeout") from None
            yield b""

        return httpx.Response(200, content=timeout_body())

    recorder = _TimedRecorder(answer)
    voice, synthesis = _elevenlabs_service(monkeypatch, recorder, allow_local_fallback=True)

    async def run() -> list[Frame | None]:
        async def collect() -> list[Frame | None]:
            return [frame async for frame in voice.run_tts("Olá mundo.", "ctx-timeout")]

        task = asyncio.create_task(collect())
        try:
            await asyncio.wait_for(started.wait(), timeout=2.0)
            await voice.on_audio_context_interrupted("ctx-timeout")
            return await asyncio.wait_for(task, timeout=2.0)
        finally:
            release.set()
            if not task.done():
                task.cancel()
            await voice.cleanup()

    frames = asyncio.run(run())

    assert synthesis.requests == []
    assert frames == []


@pytest.mark.parametrize("failure_mode", ["http_500", "provider_resting"])
def test_second_run_tts_in_same_context_truncates_instead_of_switching_to_kokoro(
    monkeypatch: pytest.MonkeyPatch,
    failure_mode: str,
) -> None:
    """Multiple `AggregatedTextFrame`s / `run_tts` calls sharing one `context_id`
    must never fall back to Kokoro after ElevenLabs already voiced frame 0."""
    pcm0 = _tone_pcm(0.05, amplitude=1000)

    def answer(_request: httpx.Request, idx: int) -> httpx.Response:
        if idx == 0:
            return _pcm_response(pcm0, packet_bytes=len(pcm0))
        return httpx.Response(500)

    recorder = _TimedRecorder(answer)
    voice, synthesis = _elevenlabs_service(monkeypatch, recorder, allow_local_fallback=True)
    archived: list[bytes] = []
    archiver = pipeline.AssistantVoiceArchiver(
        persist=lambda _tid, _claim, pcm, _rate: archived.append(pcm) or True
    )
    collector = _FrameCollector()

    async def run() -> None:
        if failure_mode == "provider_resting":
            # Flip provider into cooldown right after frame 0 finishes voicing.
            real_run_tts = voice.run_tts
            calls = 0

            async def wrapped_run_tts(text: str, context_id: str) -> AsyncIterator[Frame | None]:
                nonlocal calls
                calls += 1
                if calls == 2:
                    assert isinstance(voice._speech, ElevenLabsProvider)
                    voice._speech._resting_until = time.monotonic() + 60.0
                async for item in real_run_tts(text, context_id):
                    yield item

            monkeypatch.setattr(voice, "run_tts", wrapped_run_tts)

        async def feed(worker: PipelineWorker) -> None:
            await worker.queue_frames(
                [
                    pipeline._SynthesisExecutionFrame(
                        turn_id=41, claim_token="claim-41", execution_id="exec-41"
                    ),
                    OutputTransportMessageUrgentFrame(
                        message={
                            "type": "transcript",
                            "role": "assistant",
                            "id": 41,
                            "text": "First frame. Second frame. Third frame.",
                            "audio_pending": True,
                            "_synthesis_id": "exec-41",
                        }
                    ),
                    LLMFullResponseStartFrame(),
                    AggregatedTextFrame("First frame.", AggregationType.SENTENCE),
                    AggregatedTextFrame("Second frame.", AggregationType.SENTENCE),
                    AggregatedTextFrame("Third frame.", AggregationType.SENTENCE),
                    LLMFullResponseEndFrame(),
                    EndFrame(),
                ]
            )

        await _run_pipeline([voice, archiver, collector], feed)

    asyncio.run(run())

    assert synthesis.requests == [], "Never switch to Kokoro on a later run_tts in the same context"
    expected_requests = ["First frame.", "Second frame."] if failure_mode == "http_500" else ["First frame."]
    assert [b["text"] for b in recorder.bodies()] == expected_requests
    assert archived == [], "Truncated multi-frame reply must not persist partial audio"
    [transcript] = [
        f.message
        for f in collector.frames
        if isinstance(f, OutputTransportMessageUrgentFrame)
        and f.message.get("type") == "transcript"
    ]
    assert "has_audio" not in transcript


@pytest.mark.parametrize("empty_body", [b"", b"\x01"], ids=["zero-bytes", "one-stray-byte"])
@pytest.mark.parametrize("failing_chunk", [0, 1], ids=["chunk-0", "chunk-1"])
def test_empty_http_200_body_falls_back_on_chunk_zero_and_truncates_on_chunk_one(
    monkeypatch: pytest.MonkeyPatch,
    empty_body: bytes,
    failing_chunk: int,
) -> None:
    """An HTTP 200 body with 0 complete PCM samples must not silently drop a
    paragraph: chunk 0 triggers full-reply Kokoro fallback (no chunk 1/2), and
    chunk 1 truncates without dispatching chunk 2 or archiving partial PCM."""
    reply, c0, c1, _c2 = _three_paragraph_reply()
    good_pcm = _tone_pcm(0.05, amplitude=1500)
    reports: list[TTSUsageReport] = []

    def answer(request: httpx.Request, idx: int) -> httpx.Response:
        body = json.loads(request.content)
        headers = {"character-cost": str(len(body["text"])), "request-id": f"req-{idx}"}
        if idx == failing_chunk:
            return _pcm_response(empty_body, headers=headers)
        return _pcm_response(good_pcm, packet_bytes=len(good_pcm), headers=headers)

    recorder = _TimedRecorder(answer)
    voice, synthesis = _elevenlabs_service(
        monkeypatch, recorder, reports=reports, allow_local_fallback=True, pacing_lead_s=0.10
    )
    archived: list[bytes] = []
    archiver = pipeline.AssistantVoiceArchiver(
        persist=lambda _tid, _claim, pcm, _rate: archived.append(pcm) or True
    )
    collector = _FrameCollector()

    async def run() -> None:
        async def feed(worker: PipelineWorker) -> None:
            await worker.queue_frames(
                [
                    pipeline._SynthesisExecutionFrame(
                        turn_id=51, claim_token="claim-51", execution_id="exec-51"
                    ),
                    OutputTransportMessageUrgentFrame(
                        message={
                            "type": "transcript",
                            "role": "assistant",
                            "id": 51,
                            "text": reply,
                            "audio_pending": True,
                            "_synthesis_id": "exec-51",
                        }
                    ),
                    LLMFullResponseStartFrame(),
                    LLMTextFrame(text=reply),
                    LLMFullResponseEndFrame(),
                    EndFrame(),
                ]
            )

        await _run_pipeline([voice, archiver, collector], feed)
        await pipeline.drain_tts_usage_reports(timeout_s=5.0)

    asyncio.run(run())

    el_reports = [r for r in reports if r.provider == "elevenlabs"]
    kokoro_reports = [r for r in reports if r.provider == "kokoro"]
    if failing_chunk == 0:
        assert [b["text"] for b in recorder.bodies()] == [c0]
        assert len(el_reports) == 1
        assert [r.characters for r in kokoro_reports] == [len(reply)]
        assert [req["text"] for req in synthesis.requests] == [reply]
        assert len(archived) == 1
    else:
        assert [b["text"] for b in recorder.bodies()] == [c0, c1]
        assert len(el_reports) == 2
        assert kokoro_reports == []
        assert synthesis.requests == []
        assert archived == []
        [transcript] = [
            f.message
            for f in collector.frames
            if isinstance(f, OutputTransportMessageUrgentFrame)
            and f.message.get("type") == "transcript"
        ]
        assert "has_audio" not in transcript


def test_default_pacing_lead_absorbs_500ms_ttfb_and_blocks_early_barge_in(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Default pacing lead is 0.90 s: a 500 ms TTFB on chunk 1 lands with zero
    underrun, while barge-in at 0.2 s on a 2.0 s chunk still avoids chunk 2."""
    assert pipeline._ELEVENLABS_PACING_LEAD_S == 0.90
    p1 = (
        "Primeiro parágrafo suficientemente comprido para disparar a divisão "
        "por parágrafos e entregar um segundo e meio de áudio contínuo antes "
        "da janela de envio do segundo bloco."
    )
    p2 = (
        "Segundo parágrafo com latência inicial simulada de quinhentos "
        "milissegundos para confirmar que o áudio chega antes do esgotamento."
    )
    reply = f"{p1}\n\n{p2}"

    # Part A: 1.5 s chunk 0 + 0.50 s TTFB on chunk 1 -> zero underrun.
    chunk0_dur_s = 1.50
    ttfb_s = 0.50
    chunk0_pcm = _tone_pcm(chunk0_dur_s, amplitude=1000)
    chunk1_pcm = _tone_pcm(0.10, amplitude=2000)
    first_pcm_at: list[float] = []

    def answer_ttfb(_request: httpx.Request, idx: int) -> httpx.Response:
        if idx == 0:
            return _pcm_response(
                chunk0_pcm,
                packet_bytes=len(chunk0_pcm),
                on_first_chunk=lambda: first_pcm_at.append(time.monotonic()),
            )

        async def slow_body() -> AsyncIterator[bytes]:
            await asyncio.sleep(ttfb_s)
            first_pcm_at.append(time.monotonic())
            yield chunk1_pcm

        return httpx.Response(200, content=slow_body())

    rec_ttfb = _TimedRecorder(answer_ttfb)
    voice_ttfb, _ = _elevenlabs_service(monkeypatch, rec_ttfb)

    async def run_ttfb() -> None:
        try:
            _ = [frame async for frame in voice_ttfb.run_tts(reply, "ctx-ttfb")]
        finally:
            await voice_ttfb.cleanup()

    asyncio.run(run_ttfb())
    assert len(first_pcm_at) == 2
    assert first_pcm_at[1] < first_pcm_at[0] + chunk0_dur_s, (
        f"Chunk 1 underran chunk 0 by {first_pcm_at[1] - (first_pcm_at[0] + chunk0_dur_s):.3f}s"
    )

    # Part B: 2.0 s chunk 0 + barge-in at 0.2 s -> chunk 1 never dispatched.
    long_pcm = _tone_pcm(2.0, amplitude=1300)
    reports: list[TTSUsageReport] = []
    audio_seen = asyncio.Event()
    rec_barge = _TimedRecorder(
        lambda req, idx: _pcm_response(
            long_pcm,
            packet_bytes=len(long_pcm),
            headers={
                "character-cost": str(len(json.loads(req.content)["text"])),
                "request-id": f"b-{idx}",
            },
        )
    )
    voice_barge, _ = _elevenlabs_service(monkeypatch, rec_barge, reports=reports)

    class _Watcher(FrameProcessor):
        def __init__(self) -> None:
            pipeline._initialize_frame_processor(self)

        async def process_frame(self, frame: Frame, direction: FrameDirection) -> None:
            await super().process_frame(frame, direction)
            if isinstance(frame, TTSAudioRawFrame) and frame.audio:
                audio_seen.set()
            await self.push_frame(frame, direction)

    async def run_barge() -> None:
        async def drive(worker: PipelineWorker) -> None:
            await worker.queue_frames(
                [
                    LLMFullResponseStartFrame(),
                    LLMTextFrame(text=reply),
                    LLMFullResponseEndFrame(),
                ]
            )
            await asyncio.wait_for(audio_seen.wait(), timeout=2.0)
            await asyncio.sleep(0.20)
            await worker.queue_frame(InterruptionFrame())
            await asyncio.sleep(1.10)
            await worker.queue_frame(EndFrame())

        await _run_pipeline([voice_barge, _Watcher()], drive, timeout_s=5.0)
        await pipeline.drain_tts_usage_reports(timeout_s=5.0)

    asyncio.run(run_barge())
    assert len(rec_barge.requests) == 1
    assert len(reports) == 1


def test_departing_session_mid_paced_wait_wakes_promptly(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """When `session_is_live()` turns False after a paced wait has already started,
    the wait must wake within the short poll bound rather than sleeping 5 s."""
    from therapy.voice.fence import fenced_session

    reply, c0, c1, c2 = _three_paragraph_reply()
    pcm = _tone_pcm(6.0, amplitude=1100)
    live = True
    chunk0_sent = asyncio.Event()

    def answer(_request: httpx.Request, idx: int) -> httpx.Response:
        return _pcm_response(
            pcm if idx == 0 else _tone_pcm(0.05),
            packet_bytes=len(pcm),
            on_first_chunk=chunk0_sent.set if idx == 0 else None,
        )

    recorder = _TimedRecorder(answer)
    voice, _ = _elevenlabs_service(monkeypatch, recorder)

    async def run() -> float:
        nonlocal live

        async def collect() -> list[Frame | None]:
            with fenced_session(lambda: live):
                return [frame async for frame in voice.run_tts(reply, "ctx-depart-mid")]

        task = asyncio.create_task(collect())
        try:
            await asyncio.wait_for(chunk0_sent.wait(), timeout=2.0)
            await asyncio.sleep(0.10)
            departed_at = time.monotonic()
            live = False
            await asyncio.wait_for(task, timeout=2.0)
            return time.monotonic() - departed_at
        finally:
            if not task.done():
                task.cancel()
            await voice.cleanup()

    elapsed_after_departure = asyncio.run(run())
    assert [b["text"] for b in recorder.bodies()] == [c0, c1, c2]
    assert elapsed_after_departure < 1.0, (
        f"Departing session waited {elapsed_after_departure:.3f}s instead of waking promptly"
    )


# --- 9. Re-review fixes: pre-run_tts barge-in, slow chunk 1, Kokoro pin, settle error, cancel ---


@pytest.mark.parametrize("pause_point", ["before_run_tts", "before_create_audio_context"])
def test_canonical_reply_paused_before_run_tts_does_not_post_after_barge_in(
    monkeypatch: pytest.MonkeyPatch,
    pause_point: str,
) -> None:
    """Pausing an uninterruptible canonical reply right before `run_tts` starts,
    delivering `InterruptionFrame`, then resuming must send 0 ElevenLabs POSTs
    and 0 Kokoro requests for the interrupted reply while letting the next
    canonical reply complete normally."""
    from therapy.memory.store import VoiceReplyRecovery

    reply_a = "Primeira resposta canônica pausada antes da síntese."
    reply_b = "Segunda resposta canônica depois da interrupção."
    pcm_b = _tone_pcm(0.08, amplitude=2400)
    reports: list[TTSUsageReport] = []

    def answer(request: httpx.Request, idx: int) -> httpx.Response:
        body = json.loads(request.content)
        return _pcm_response(
            pcm_b,
            packet_bytes=len(pcm_b),
            headers={"character-cost": str(len(body["text"])), "request-id": f"req-{idx}"},
        )

    recorder = _TimedRecorder(answer)
    voice, synthesis = _elevenlabs_service(monkeypatch, recorder, reports=reports)
    entered = asyncio.Event()
    release = asyncio.Event()
    paused_once = False
    reply_b_audio = asyncio.Event()

    if pause_point == "before_run_tts":
        real_run_tts = voice.run_tts

        async def paused_run_tts(text: str, context_id: str) -> AsyncIterator[Frame | None]:
            nonlocal paused_once
            if not paused_once and text == reply_a:
                paused_once = True
                entered.set()
                await release.wait()
            async for frame in real_run_tts(text, context_id):
                yield frame

        monkeypatch.setattr(voice, "run_tts", paused_run_tts)
    else:
        real_create = voice.create_audio_context

        async def paused_create(context_id: str) -> None:
            nonlocal paused_once
            if not paused_once:
                paused_once = True
                entered.set()
                await release.wait()
            await real_create(context_id)

        monkeypatch.setattr(voice, "create_audio_context", paused_create)

    class _Watcher(FrameProcessor):
        def __init__(self) -> None:
            pipeline._initialize_frame_processor(self)
            self.audio: list[bytes] = []

        async def process_frame(self, frame: Frame, direction: FrameDirection) -> None:
            await super().process_frame(frame, direction)
            if isinstance(frame, TTSAudioRawFrame) and frame.audio:
                self.audio.append(frame.audio)
                if frame.audio == pcm_b:
                    reply_b_audio.set()
            await self.push_frame(frame, direction)

    watcher = _Watcher()
    rec_a = VoiceReplyRecovery(
        assistant_turn_id=81,
        session_id="sess-pre-run-tts",
        client_turn_ids=("c-81",),
        claim_token="claim-81",
        synthesis_attempts=1,
        language="pt",
        text=reply_a,
    )
    rec_b = VoiceReplyRecovery(
        assistant_turn_id=82,
        session_id="sess-pre-run-tts",
        client_turn_ids=("c-82",),
        claim_token="claim-82",
        synthesis_attempts=1,
        language="pt",
        text=reply_b,
    )

    async def run() -> None:
        async def drive(worker: PipelineWorker) -> None:
            try:
                await worker.queue_frames(list(pipeline._canonical_reply_response_frames(rec_a)))
                await asyncio.wait_for(entered.wait(), timeout=2.0)
                await worker.queue_frame(InterruptionFrame())
                await asyncio.sleep(0.05)
                release.set()
                await asyncio.sleep(0.05)
                assert recorder.requests == [], (
                    f"Interrupted canonical reply posted to ElevenLabs: {recorder.bodies()!r}"
                )
                await worker.queue_frames(
                    [*pipeline._canonical_reply_response_frames(rec_b), EndFrame()]
                )
                await asyncio.wait_for(reply_b_audio.wait(), timeout=2.0)
            except BaseException:
                release.set()
                raise

        await _run_pipeline([voice, watcher], drive, timeout_s=5.0)
        await pipeline.drain_tts_usage_reports(timeout_s=5.0)

    asyncio.run(run())

    assert [b["text"] for b in recorder.bodies()] == [reply_b]
    assert [r.characters for r in reports] == [len(reply_b)]
    assert synthesis.requests == []
    assert watcher.audio == [pcm_b]


def test_canonical_reply_paused_between_start_and_text_does_not_post_after_interruption_and_append_skips_aborted_context(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Pausing after forwarding _CanonicalReplyStartFrame until InterruptionFrame completes
    must block the remaining _CanonicalReplyTextFrame/_CanonicalReplyEndFrame from posting,
    and appending to an aborted turn context when create_audio_context returned early must not raise KeyError."""
    from therapy.memory.store import VoiceReplyRecovery

    reply_a = "Primeira resposta canônica interrompida entre início e texto."
    reply_b = "Segunda resposta canônica depois da interrupção completa."
    pcm_b = _tone_pcm(0.08, amplitude=2400)
    reports: list[TTSUsageReport] = []

    def answer(request: httpx.Request, idx: int) -> httpx.Response:
        body = json.loads(request.content)
        return _pcm_response(
            pcm_b,
            packet_bytes=len(pcm_b),
            headers={"character-cost": str(len(body["text"])), "request-id": f"req-split-{idx}"},
        )

    recorder = _TimedRecorder(answer)
    voice, synthesis = _elevenlabs_service(monkeypatch, recorder, reports=reports)
    reply_b_audio = asyncio.Event()

    class _Watcher(FrameProcessor):
        def __init__(self) -> None:
            pipeline._initialize_frame_processor(self)
            self.audio: list[bytes] = []

        async def process_frame(self, frame: Frame, direction: FrameDirection) -> None:
            await super().process_frame(frame, direction)
            if isinstance(frame, TTSAudioRawFrame) and frame.audio:
                self.audio.append(frame.audio)
                if frame.audio == pcm_b:
                    reply_b_audio.set()
            await self.push_frame(frame, direction)

    watcher = _Watcher()
    rec_a = VoiceReplyRecovery(
        assistant_turn_id=91,
        session_id="sess-split-canonical",
        client_turn_ids=("c-91",),
        claim_token="claim-91",
        synthesis_attempts=1,
        language="pt",
        text=reply_a,
    )
    rec_b = VoiceReplyRecovery(
        assistant_turn_id=92,
        session_id="sess-split-canonical",
        client_turn_ids=("c-92",),
        claim_token="claim-92",
        synthesis_attempts=1,
        language="pt",
        text=reply_b,
    )

    async def run() -> None:
        # 1. P2 check: append_to_audio_context when context is aborted & absent while _turn_context_id matches.
        stale_ctx = "aborted-turn-ctx"
        voice._turn_context_id = stale_ctx
        voice._interrupted_contexts.add(stale_ctx)
        await voice.append_to_audio_context(stale_ctx, TTSAudioRawFrame(audio=pcm_b, sample_rate=24000, num_channels=1))
        assert not voice.audio_context_available(stale_ctx)
        voice._turn_context_id = None

        # 2. P1 check: StartFrame forwarded -> InterruptionFrame completes -> TextFrame + EndFrame arrive.
        start_a, text_a, end_a = pipeline._canonical_reply_response_frames(rec_a)

        async def drive(worker: PipelineWorker) -> None:
            await worker.queue_frame(start_a)
            await asyncio.sleep(0.05)
            await worker.queue_frame(InterruptionFrame())
            await asyncio.sleep(0.05)
            await worker.queue_frames([text_a, end_a])
            await asyncio.sleep(0.05)
            assert recorder.requests == [], f"Interrupted split canonical reply posted: {recorder.bodies()!r}"
            await worker.queue_frames([*pipeline._canonical_reply_response_frames(rec_b), EndFrame()])
            await asyncio.wait_for(reply_b_audio.wait(), timeout=2.0)

        await _run_pipeline([voice, watcher], drive, timeout_s=5.0)
        await pipeline.drain_tts_usage_reports(timeout_s=5.0)

    asyncio.run(run())
    assert [b["text"] for b in recorder.bodies()] == [reply_b]
    assert [r.characters for r in reports] == [len(reply_b)]
    assert synthesis.requests == []
    assert watcher.audio == [pcm_b]


@pytest.mark.parametrize("may_stream", [False, True])
def test_bot_text_relay_paused_after_canonical_start_does_not_leak_stale_text_after_interruption(
    monkeypatch: pytest.MonkeyPatch,
    may_stream: bool,
) -> None:
    """When BotTextRelay pauses right after forwarding `_CanonicalReplyStartFrame`
    and an `InterruptionFrame` finishes through TTS before the relay resumes, the
    relayed canonical text must keep its recovery identity so TTS drops it instead
    of buffering it into the next reply's ElevenLabs request."""
    from therapy.memory.store import VoiceReplyRecovery

    reply_a = "Primeira resposta canônica pausada logo após o início no relay."
    reply_b = "Segunda resposta canônica enviada depois que a interrupção terminou."
    pcm_b = _tone_pcm(0.08, amplitude=2400)
    reports: list[TTSUsageReport] = []

    def answer(request: httpx.Request, idx: int) -> httpx.Response:
        body = json.loads(request.content)
        return _pcm_response(
            pcm_b,
            packet_bytes=len(pcm_b),
            headers={"character-cost": str(len(body["text"])), "request-id": f"req-relay-{idx}"},
        )

    recorder = _TimedRecorder(answer)
    voice, synthesis = _elevenlabs_service(monkeypatch, recorder, reports=reports)
    start_forwarded = asyncio.Event()
    release_after_start = asyncio.Event()
    reply_b_audio = asyncio.Event()

    class _PausingBotTextRelay(pipeline.BotTextRelay):
        def __init__(self) -> None:
            super().__init__(get_language=lambda: "pt", may_stream=lambda: may_stream)
            self._paused_once = False

        async def push_frame(
            self,
            frame: Frame,
            direction: FrameDirection = FrameDirection.DOWNSTREAM,
        ) -> None:
            await super().push_frame(frame, direction)
            if (
                not self._paused_once
                and direction == FrameDirection.DOWNSTREAM
                and isinstance(frame, pipeline._CanonicalReplyStartFrame)
            ):
                self._paused_once = True
                start_forwarded.set()
                await release_after_start.wait()

    class _Watcher(FrameProcessor):
        def __init__(self) -> None:
            pipeline._initialize_frame_processor(self)
            self.audio: list[bytes] = []

        async def process_frame(self, frame: Frame, direction: FrameDirection) -> None:
            await super().process_frame(frame, direction)
            if isinstance(frame, TTSAudioRawFrame) and frame.audio:
                self.audio.append(frame.audio)
                if frame.audio == pcm_b:
                    reply_b_audio.set()
            await self.push_frame(frame, direction)

    relay = _PausingBotTextRelay()
    watcher = _Watcher()
    rec_a = VoiceReplyRecovery(
        assistant_turn_id=95,
        session_id="sess-relay-canonical",
        client_turn_ids=("c-95",),
        claim_token="claim-95",
        synthesis_attempts=1,
        language="pt",
        text=reply_a,
    )
    rec_b = VoiceReplyRecovery(
        assistant_turn_id=96,
        session_id="sess-relay-canonical",
        client_turn_ids=("c-96",),
        claim_token="claim-96",
        synthesis_attempts=1,
        language="pt",
        text=reply_b,
    )

    async def run() -> None:
        async def drive(worker: PipelineWorker) -> None:
            try:
                await worker.queue_frames(list(pipeline._canonical_reply_response_frames(rec_a)))
                await asyncio.wait_for(start_forwarded.wait(), timeout=2.0)
                await asyncio.sleep(0.05)
                await worker.queue_frame(InterruptionFrame())
                await asyncio.sleep(0.08)
                release_after_start.set()
                await asyncio.sleep(0.08)
                assert recorder.requests == [], (
                    f"Interrupted canonical reply through BotTextRelay posted: {recorder.bodies()!r}"
                )
                await worker.queue_frames(
                    [*pipeline._canonical_reply_response_frames(rec_b), EndFrame()]
                )
                await asyncio.wait_for(reply_b_audio.wait(), timeout=2.0)
            except BaseException:
                release_after_start.set()
                raise

        await _run_pipeline([relay, voice, watcher], drive, timeout_s=5.0)
        await pipeline.drain_tts_usage_reports(timeout_s=5.0)

    asyncio.run(run())
    assert [b["text"] for b in recorder.bodies()] == [reply_b]
    assert [r.characters for r in reports] == [len(reply_b)]
    assert synthesis.requests == []
    assert watcher.audio == [pcm_b]


@pytest.mark.parametrize(
    ("mode", "may_stream", "persisted"),
    [
        ("buffered", False, False),
        ("buffered_persisted", False, True),
        ("streaming", True, False),
    ],
)
def test_interruption_overtaking_queued_canonical_start_blocks_stale_synthesis(
    monkeypatch: pytest.MonkeyPatch,
    mode: str,
    may_stream: bool,
    persisted: bool,
) -> None:
    """When `InterruptionFrame` finishes on TTS before TTS processes an already
    queued `_CanonicalReplyStartFrame`, TTS must keep that reply bound to its
    pre-interruption epoch and block stale ElevenLabs synthesis and audio in both
    streaming and buffered (including persisted) modes."""
    del mode
    from therapy.memory.store import VoiceReplyRecovery

    reply_a = "Primeira resposta canônica enfileirada antes da interrupção."
    reply_b = "Segunda resposta canônica depois que a interrupção terminou."
    pcm_a = _tone_pcm(0.06, amplitude=1700)
    pcm_b = _tone_pcm(0.08, amplitude=2400)
    reports: list[TTSUsageReport] = []

    def answer(request: httpx.Request, idx: int) -> httpx.Response:
        body = json.loads(request.content)
        pcm = pcm_a if reply_a in body["text"] else pcm_b
        return _pcm_response(
            pcm,
            packet_bytes=len(pcm),
            headers={"character-cost": str(len(body["text"])), "request-id": f"req-ov-{idx}"},
        )

    recorder = _TimedRecorder(answer)
    voice, synthesis = _elevenlabs_service(monkeypatch, recorder, reports=reports)
    start_queued_before_process = asyncio.Event()
    release_start_process = asyncio.Event()
    interruption_finished = asyncio.Event()
    reply_b_audio = asyncio.Event()

    real_process_frame = voice.process_frame
    paused_once = False

    async def pausing_voice_process_frame(
        frame: Frame, direction: FrameDirection
    ) -> None:
        nonlocal paused_once
        if (
            not paused_once
            and direction == FrameDirection.DOWNSTREAM
            and isinstance(frame, pipeline._CanonicalReplyStartFrame)
        ):
            paused_once = True
            start_queued_before_process.set()
            await release_start_process.wait()
        await real_process_frame(frame, direction)
        if direction == FrameDirection.DOWNSTREAM and isinstance(
            frame, InterruptionFrame
        ):
            interruption_finished.set()

    monkeypatch.setattr(voice, "process_frame", pausing_voice_process_frame)

    def persist_reply(
        text: str,
        recovery: VoiceReplyRecovery | None,
        _generation: int | None,
        _covered: tuple[int, ...],
        _safety: bool,
    ) -> pipeline.RecordedReply:
        assert recovery is not None
        return pipeline.PersistedVoiceTurn(
            id=recovery.assistant_turn_id,
            session_id=recovery.session_id,
            expects_audio=True,
            text=text,
            language=recovery.language,
            audio_claim=recovery.claim_token,
            synthesis_id=f"synth-{recovery.assistant_turn_id}",
        )

    relay = pipeline.BotTextRelay(
        get_language=lambda: "pt",
        recorder=persist_reply if persisted else None,
        may_stream=lambda: may_stream,
    )

    class _Watcher(FrameProcessor):
        def __init__(self) -> None:
            pipeline._initialize_frame_processor(self)
            self.audio: list[bytes] = []

        async def process_frame(self, frame: Frame, direction: FrameDirection) -> None:
            await super().process_frame(frame, direction)
            if isinstance(frame, TTSAudioRawFrame) and frame.audio:
                self.audio.append(frame.audio)
                if frame.audio == pcm_b:
                    reply_b_audio.set()
            await self.push_frame(frame, direction)

    watcher = _Watcher()
    rec_a = VoiceReplyRecovery(
        assistant_turn_id=97,
        session_id="sess-overtake-canonical",
        client_turn_ids=("c-97",),
        claim_token="claim-97",
        synthesis_attempts=1,
        language="pt",
        text=reply_a,
    )
    rec_b = VoiceReplyRecovery(
        assistant_turn_id=98,
        session_id="sess-overtake-canonical",
        client_turn_ids=("c-98",),
        claim_token="claim-98",
        synthesis_attempts=1,
        language="pt",
        text=reply_b,
    )

    async def run() -> None:
        async def drive(worker: PipelineWorker) -> None:
            try:
                await worker.queue_frames(
                    list(pipeline._canonical_reply_response_frames(rec_a))
                )
                await asyncio.wait_for(start_queued_before_process.wait(), timeout=2.0)
                await worker.queue_frame(InterruptionFrame())
                await asyncio.wait_for(interruption_finished.wait(), timeout=2.0)
                release_start_process.set()
                await asyncio.sleep(0.08)
                assert recorder.requests == [], (
                    f"Overtaken canonical reply posted to ElevenLabs: {recorder.bodies()!r}"
                )
                assert watcher.audio == [], (
                    f"Overtaken canonical reply emitted stale audio: {len(watcher.audio)} frames"
                )
                await worker.queue_frames(
                    [*pipeline._canonical_reply_response_frames(rec_b), EndFrame()]
                )
                await asyncio.wait_for(reply_b_audio.wait(), timeout=2.0)
            except BaseException:
                release_start_process.set()
                raise

        await _run_pipeline([relay, voice, watcher], drive, timeout_s=5.0)
        await pipeline.drain_tts_usage_reports(timeout_s=5.0)

    asyncio.run(run())
    assert [b["text"] for b in recorder.bodies()] == [reply_b]
    assert [r.characters for r in reports] == [len(reply_b)]
    assert synthesis.requests == []
    assert watcher.audio == [pcm_b]


@pytest.mark.parametrize(
    ("mode", "may_stream", "persisted"),
    [
        ("buffered", False, False),
        ("buffered_persisted", False, True),
        ("streaming", True, False),
    ],
)
def test_interruption_overtaking_canonical_reply_inside_bot_text_relay_blocks_stale_synthesis_and_execution(
    monkeypatch: pytest.MonkeyPatch,
    mode: str,
    may_stream: bool,
    persisted: bool,
) -> None:
    """When `InterruptionFrame` overtakes a canonical reply suspended inside
    `BotTextRelay` (e.g. during `_record` or `_set_tts_language`), TTS must send
    0 ElevenLabs requests and 0 stale audio for the interrupted reply, and
    `AssistantVoiceArchiver` must archive the next reply's exact PCM under the
    next reply's own turn/claim — never under the interrupted reply's turn/claim."""
    del mode
    from therapy.memory.store import VoiceReplyRecovery

    reply_a = "Primeira resposta canônica pausada dentro do BotTextRelay."
    reply_b = "Segunda resposta canônica gravada depois da interrupção."
    pcm_a = _tone_pcm(0.06, amplitude=1600)
    pcm_b = _tone_pcm(0.08, amplitude=2500)
    reports: list[TTSUsageReport] = []

    def answer(request: httpx.Request, idx: int) -> httpx.Response:
        body = json.loads(request.content)
        pcm = pcm_a if reply_a in body["text"] else pcm_b
        return _pcm_response(
            pcm,
            packet_bytes=len(pcm),
            headers={"character-cost": str(len(body["text"])), "request-id": f"req-rel-ov-{idx}"},
        )

    recorder = _TimedRecorder(answer)
    voice, synthesis = _elevenlabs_service(monkeypatch, recorder, reports=reports)
    suspended_in_relay = asyncio.Event()
    release_relay = asyncio.Event()
    interruption_passed_tts = asyncio.Event()
    archived: list[tuple[int, str | None, bytes, int]] = []
    archived_event = asyncio.Event()

    real_voice_process = voice.process_frame

    async def watching_voice_process(frame: Frame, direction: FrameDirection) -> None:
        await real_voice_process(frame, direction)
        if direction == FrameDirection.DOWNSTREAM and isinstance(frame, InterruptionFrame):
            interruption_passed_tts.set()

    monkeypatch.setattr(voice, "process_frame", watching_voice_process)

    def persist_reply(
        text: str,
        recovery: VoiceReplyRecovery | None,
        _generation: int | None,
        _covered: tuple[int, ...],
        _safety: bool,
    ) -> pipeline.RecordedReply:
        assert recovery is not None
        return pipeline.PersistedVoiceTurn(
            id=recovery.assistant_turn_id,
            session_id=recovery.session_id,
            expects_audio=True,
            text=text,
            language=recovery.language,
            audio_claim=recovery.claim_token,
            synthesis_id=f"synth-rel-{recovery.assistant_turn_id}",
        )

    paused_once = False

    async def pause_before_record(
        recovery: VoiceReplyRecovery | None, _generation: int | None
    ) -> None:
        nonlocal paused_once
        if not paused_once and recovery is not None and recovery.assistant_turn_id == 97:
            paused_once = True
            suspended_in_relay.set()
            await release_relay.wait()

    class _SuspendingRelay(pipeline.BotTextRelay):
        def __init__(self) -> None:
            super().__init__(
                get_language=lambda: "pt",
                recorder=persist_reply if persisted else None,
                may_stream=lambda: may_stream,
                before_record=pause_before_record if persisted else None,
            )
            self._paused_lang = False

        async def _set_tts_language(self, language: str, direction: FrameDirection) -> None:
            if not persisted and not self._paused_lang:
                self._paused_lang = True
                suspended_in_relay.set()
                await release_relay.wait()
            await super()._set_tts_language(language, direction)

    def _archive_persist(
        turn_id: int, claim_token: str | None, pcm: bytes, sample_rate: int
    ) -> bool:
        archived.append((turn_id, claim_token, pcm, sample_rate))
        archived_event.set()
        return True

    archiver = pipeline.AssistantVoiceArchiver(persist=_archive_persist)

    class _Watcher(FrameProcessor):
        def __init__(self) -> None:
            pipeline._initialize_frame_processor(self)
            self.audio: list[bytes] = []

        async def process_frame(self, frame: Frame, direction: FrameDirection) -> None:
            await super().process_frame(frame, direction)
            if isinstance(frame, TTSAudioRawFrame) and frame.audio:
                self.audio.append(frame.audio)
            await self.push_frame(frame, direction)

    relay = _SuspendingRelay()
    watcher = _Watcher()
    rec_a = VoiceReplyRecovery(
        assistant_turn_id=97,
        session_id="sess-relay-overtake",
        client_turn_ids=("c-97",),
        claim_token="claim-a",
        synthesis_attempts=1,
        language="pt",
        text=reply_a,
    )
    rec_b = VoiceReplyRecovery(
        assistant_turn_id=98,
        session_id="sess-relay-overtake",
        client_turn_ids=("c-98",),
        claim_token="claim-b",
        synthesis_attempts=1,
        language="pt",
        text=reply_b,
    )

    async def run() -> None:
        async def drive(worker: PipelineWorker) -> None:
            try:
                await worker.queue_frames(
                    list(pipeline._canonical_reply_response_frames(rec_a))
                )
                await asyncio.wait_for(suspended_in_relay.wait(), timeout=2.0)
                await worker.queue_frame(InterruptionFrame())
                await asyncio.wait_for(interruption_passed_tts.wait(), timeout=2.0)
                release_relay.set()
                await asyncio.sleep(0.08)
                assert recorder.requests == [], (
                    f"Interrupted relay canonical reply posted: {recorder.bodies()!r}"
                )
                assert watcher.audio == [], (
                    f"Interrupted relay canonical reply emitted audio: {len(watcher.audio)}"
                )
                await worker.queue_frames(
                    [*pipeline._canonical_reply_response_frames(rec_b), EndFrame()]
                )
                if persisted:
                    await asyncio.wait_for(archived_event.wait(), timeout=2.0)
            except BaseException:
                release_relay.set()
                raise

        await _run_pipeline([relay, voice, watcher, archiver], drive, timeout_s=5.0)
        await pipeline.drain_tts_usage_reports(timeout_s=5.0)

    asyncio.run(run())
    assert [b["text"] for b in recorder.bodies()] == [reply_b]
    assert [r.characters for r in reports] == [len(reply_b)]
    assert synthesis.requests == []
    assert watcher.audio == [pcm_b]
    if persisted:
        assert archived == [(98, "claim-b", pcm_b, 24_000)]


def test_interruption_overtaking_execution_and_canonical_start_does_not_misattribute_next_reply_archive(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """When `InterruptionFrame` overtakes both `_SynthesisExecutionFrame` and
    `_CanonicalReplyStartFrame` at TTS, TTS must invalidate the execution together
    with its canonical reply so `AssistantVoiceArchiver` never archives reply 98's
    PCM under interrupted turn 97 and `claim-a`."""
    from therapy.memory.store import VoiceReplyRecovery

    reply_a = "Primeira resposta com execução enfileirada antes da interrupção."
    reply_b = "Segunda resposta que deve ser arquivada sob o próprio turno."
    pcm_a = _tone_pcm(0.06, amplitude=1500)
    pcm_b = _tone_pcm(0.08, amplitude=2600)
    reports: list[TTSUsageReport] = []

    def answer(request: httpx.Request, idx: int) -> httpx.Response:
        body = json.loads(request.content)
        pcm = pcm_a if reply_a in body["text"] else pcm_b
        return _pcm_response(
            pcm,
            packet_bytes=len(pcm),
            headers={"character-cost": str(len(body["text"])), "request-id": f"req-exec-{idx}"},
        )

    recorder = _TimedRecorder(answer)
    voice, synthesis = _elevenlabs_service(monkeypatch, recorder, reports=reports)
    start_reached = asyncio.Event()
    release_start = asyncio.Event()
    interruption_done = asyncio.Event()
    archived: list[tuple[int, str | None, bytes, int]] = []
    archived_event = asyncio.Event()

    real_voice_process = voice.process_frame
    paused_once = False

    async def pausing_voice_process(frame: Frame, direction: FrameDirection) -> None:
        nonlocal paused_once
        if (
            not paused_once
            and direction == FrameDirection.DOWNSTREAM
            and isinstance(frame, pipeline._CanonicalReplyStartFrame)
        ):
            paused_once = True
            start_reached.set()
            await release_start.wait()
        await real_voice_process(frame, direction)
        if direction == FrameDirection.DOWNSTREAM and isinstance(frame, InterruptionFrame):
            interruption_done.set()

    monkeypatch.setattr(voice, "process_frame", pausing_voice_process)

    def _archive_persist(
        turn_id: int, claim_token: str | None, pcm: bytes, sample_rate: int
    ) -> bool:
        archived.append((turn_id, claim_token, pcm, sample_rate))
        archived_event.set()
        return True

    archiver = pipeline.AssistantVoiceArchiver(persist=_archive_persist)

    rec_a = VoiceReplyRecovery(
        assistant_turn_id=97,
        session_id="sess-exec-overtake",
        client_turn_ids=("c-97",),
        claim_token="claim-a",
        synthesis_attempts=1,
        language="pt",
        text=reply_a,
    )
    rec_b = VoiceReplyRecovery(
        assistant_turn_id=98,
        session_id="sess-exec-overtake",
        client_turn_ids=("c-98",),
        claim_token="claim-b",
        synthesis_attempts=1,
        language="pt",
        text=reply_b,
    )
    exec_a = pipeline._SynthesisExecutionFrame(
        turn_id=97, claim_token="claim-a", execution_id="exec-97"
    )
    exec_b = pipeline._SynthesisExecutionFrame(
        turn_id=98, claim_token="claim-b", execution_id="exec-98"
    )

    async def run() -> None:
        async def drive(worker: PipelineWorker) -> None:
            try:
                start_a, text_a, end_a = pipeline._canonical_reply_response_frames(rec_a)
                await worker.queue_frame(start_a)
                await asyncio.wait_for(start_reached.wait(), timeout=2.0)
                await worker.queue_frame(InterruptionFrame())
                await asyncio.wait_for(interruption_done.wait(), timeout=2.0)
                release_start.set()
                await worker.queue_frames([exec_a, text_a, end_a])
                await asyncio.sleep(0.08)
                assert recorder.requests == [], (
                    f"Interrupted canonical reply posted: {recorder.bodies()!r}"
                )
                await worker.queue_frames(
                    [exec_b, *pipeline._canonical_reply_response_frames(rec_b), EndFrame()]
                )
                await asyncio.wait_for(archived_event.wait(), timeout=2.0)
            except BaseException:
                release_start.set()
                raise

        await _run_pipeline([voice, archiver], drive, timeout_s=5.0)
        await pipeline.drain_tts_usage_reports(timeout_s=5.0)

    asyncio.run(run())
    assert [b["text"] for b in recorder.bodies()] == [reply_b]
    assert [r.characters for r in reports] == [len(reply_b)]
    assert synthesis.requests == []
    assert archived == [(98, "claim-b", pcm_b, 24_000)]


@pytest.mark.parametrize("provider", ["elevenlabs", "kokoro"])
def test_cancelling_interrupted_canonical_execution_does_not_mute_next_reply(
    monkeypatch: pytest.MonkeyPatch,
    provider: str,
) -> None:
    """Pausing `BotTextRelay` while pushing `_SynthesisExecutionFrame` for reply 97,
    letting `InterruptionFrame` pass TTS, then resuming must let `_CancelSynthesisFrame`
    cancel reply 97 without setting `_response_cancelled` across into fresh reply 98,
    on both ElevenLabs and Kokoro paths."""
    from therapy.memory.store import VoiceReplyRecovery

    reply_a = "Primeira resposta interrompida durante envio da execução."
    reply_b = "Segunda resposta fresca que precisa falar e arquivar."
    pcm_a = _tone_pcm(0.06, amplitude=1500)
    pcm_b = _tone_pcm(0.08, amplitude=2600)
    reports: list[TTSUsageReport] = []

    def answer(request: httpx.Request, idx: int) -> httpx.Response:
        body = json.loads(request.content)
        pcm = pcm_a if reply_a in body["text"] else pcm_b
        return _pcm_response(
            pcm,
            packet_bytes=len(pcm),
            headers={"character-cost": str(len(body["text"])), "request-id": f"req-cancel-{idx}"},
        )

    recorder = _TimedRecorder(answer)
    if provider == "elevenlabs":
        voice, synthesis = _elevenlabs_service(monkeypatch, recorder, reports=reports)
    else:
        synthesis = _AnsweringKokoro()
        _delegated_voice(monkeypatch, synthesis)
        monkeypatch.setattr(extensions, "_extensions", ())
        monkeypatch.setattr(extensions, "_worker_policies", ())
        voice = pipeline._bind_connection_voice(
            KokoroTTSSettings(voice="af_heart", language=Language.PT),
            persona="luna",
            account_id="acct-test",
            route=None,
        )
        vars(voice)["_sample_rate"] = PCM_SAMPLE_RATE
        vars(voice)["_resampler"] = _PassthroughResampler()

    paused_pushing_exec = asyncio.Event()
    release_exec_push = asyncio.Event()
    interruption_passed_tts = asyncio.Event()
    archived: list[tuple[int, str | None, bytes, int]] = []
    archived_event = asyncio.Event()

    real_voice_process = voice.process_frame

    async def watching_voice_process(frame: Frame, direction: FrameDirection) -> None:
        await real_voice_process(frame, direction)
        if direction == FrameDirection.DOWNSTREAM and isinstance(frame, InterruptionFrame):
            interruption_passed_tts.set()

    monkeypatch.setattr(voice, "process_frame", watching_voice_process)

    def persist_reply(
        text: str,
        recovery: VoiceReplyRecovery | None,
        _generation: int | None,
        _covered: tuple[int, ...],
        _safety: bool,
    ) -> pipeline.RecordedReply:
        assert recovery is not None
        return pipeline.PersistedVoiceTurn(
            id=recovery.assistant_turn_id,
            session_id=recovery.session_id,
            expects_audio=True,
            text=text,
            language=recovery.language,
            audio_claim=recovery.claim_token,
            synthesis_id=f"synth-cancel-{recovery.assistant_turn_id}",
        )

    class _ExecPausingRelay(pipeline.BotTextRelay):
        def __init__(self) -> None:
            super().__init__(
                get_language=lambda: "pt",
                recorder=persist_reply,
                may_stream=lambda: False,
            )
            self._paused_exec = False

        async def push_frame(
            self,
            frame: Frame,
            direction: FrameDirection = FrameDirection.DOWNSTREAM,
        ) -> None:
            if (
                not self._paused_exec
                and direction == FrameDirection.DOWNSTREAM
                and isinstance(frame, pipeline._SynthesisExecutionFrame)
                and frame.turn_id == 97
            ):
                self._paused_exec = True
                paused_pushing_exec.set()
                await release_exec_push.wait()
            await super().push_frame(frame, direction)

    def _archive_persist(
        turn_id: int, claim_token: str | None, pcm: bytes, sample_rate: int
    ) -> bool:
        archived.append((turn_id, claim_token, pcm, sample_rate))
        archived_event.set()
        return True

    archiver = pipeline.AssistantVoiceArchiver(persist=_archive_persist)

    class _Watcher(FrameProcessor):
        def __init__(self) -> None:
            pipeline._initialize_frame_processor(self)
            self.audio: list[bytes] = []

        async def process_frame(self, frame: Frame, direction: FrameDirection) -> None:
            await super().process_frame(frame, direction)
            if isinstance(frame, TTSAudioRawFrame) and frame.audio:
                self.audio.append(frame.audio)
            await self.push_frame(frame, direction)

    relay = _ExecPausingRelay()
    watcher = _Watcher()
    rec_a = VoiceReplyRecovery(
        assistant_turn_id=97,
        session_id="sess-cancel-mute",
        client_turn_ids=("c-97",),
        claim_token="claim-a",
        synthesis_attempts=1,
        language="pt",
        text=reply_a,
    )
    rec_b = VoiceReplyRecovery(
        assistant_turn_id=98,
        session_id="sess-cancel-mute",
        client_turn_ids=("c-98",),
        claim_token="claim-b",
        synthesis_attempts=1,
        language="pt",
        text=reply_b,
    )

    async def run() -> None:
        async def drive(worker: PipelineWorker) -> None:
            try:
                await worker.queue_frames(
                    list(pipeline._canonical_reply_response_frames(rec_a))
                )
                await asyncio.wait_for(paused_pushing_exec.wait(), timeout=2.0)
                await worker.queue_frame(InterruptionFrame())
                await asyncio.wait_for(interruption_passed_tts.wait(), timeout=2.0)
                release_exec_push.set()
                await asyncio.sleep(0.08)
                assert recorder.requests == []
                assert synthesis.requests == []
                assert watcher.audio == []
                await worker.queue_frames(
                    [*pipeline._canonical_reply_response_frames(rec_b), EndFrame()]
                )
                await asyncio.wait_for(archived_event.wait(), timeout=2.0)
            except BaseException:
                release_exec_push.set()
                raise

        await _run_pipeline([relay, voice, watcher, archiver], drive, timeout_s=5.0)
        await pipeline.drain_tts_usage_reports(timeout_s=5.0)

    asyncio.run(run())
    if provider == "elevenlabs":
        assert [b["text"] for b in recorder.bodies()] == [reply_b]
        assert [r.characters for r in reports] == [len(reply_b)]
        assert synthesis.requests == []
        assert watcher.audio == [pcm_b]
        assert archived == [(98, "claim-b", pcm_b, 24_000)]
    else:
        assert recorder.requests == []
        assert [req["text"] for req in synthesis.requests] == [reply_b]
        assert len(watcher.audio) == 1
        assert watcher.audio[0]
        assert len(archived) == 1
        assert archived[0][:2] == (98, "claim-b")
        assert archived[0][2] == watcher.audio[0]
        assert archived[0][3] == 24_000


class _SteadyLoop(asyncio.SelectorEventLoop):
    """An event loop whose clock counts only what it meant to wait.

    A busy machine wakes it late. On the wall clock the stop limit then expires together with the
    keepalive that was due long before it.
    """

    def __init__(self) -> None:
        super().__init__()
        self._now = 0.0
        selector: Any = vars(self)["_selector"]
        select = selector.select

        def wait(timeout: float | None = None) -> Any:
            started = time.monotonic()
            events = select(timeout)
            waited = time.monotonic() - started
            self._now += waited if timeout is None else min(waited, timeout)
            return events

        selector.select = wait

    def time(self) -> float:
        return self._now


@pytest.mark.parametrize("slow_stage", ["http_response", "stream_read", "admission"])
def test_slow_second_chunk_error_does_not_archive_partial_audio_as_complete(
    monkeypatch: pytest.MonkeyPatch,
    slow_stage: str,
) -> None:
    """When chunk 1's admission, HTTP response, or stream read takes longer than
    Pipecat's `stop_frame_timeout_s` and then fails, the audio context must stay
    alive so `TTSStoppedFrame` never fires prematurely to archive chunk 0 with
    `has_audio=True`."""
    reply, c0, c1, _c2 = _three_paragraph_reply()
    chunk0_pcm = _tone_pcm(0.04, amplitude=1300)
    events: list[tuple[str, dict[str, object]]] = []

    def record_event(name: str, **kwargs: object) -> None:
        events.append((name, kwargs))

    monkeypatch.setattr(pipeline, "emit_event", record_event)

    stop_timeout_s = 0.08
    slow_delay_s = 0.28
    admit_calls = 0

    def admit(_account: str, _identity: Any) -> bool:
        nonlocal admit_calls
        admit_calls += 1
        # Call 1: chunk 0 before_request; call 2: chunk 0 post-PCM; call 3: chunk 1 before_request.
        if slow_stage == "admission" and admit_calls == 3:
            time.sleep(slow_delay_s)
        return True

    async def answer(request: httpx.Request, idx: int) -> httpx.Response:
        if idx == 0:
            body = json.loads(request.content)
            return _pcm_response(
                chunk0_pcm,
                packet_bytes=len(chunk0_pcm),
                headers={"character-cost": str(len(body["text"])), "request-id": "req-0"},
            )
        if slow_stage == "stream_read":

            async def slow_failing_body() -> AsyncIterator[bytes]:
                await asyncio.sleep(slow_delay_s)
                raise httpx.ReadTimeout("chunk 1 stream stalled")
                yield b""  # pragma: no cover

            return httpx.Response(200, content=slow_failing_body())
        if slow_stage == "http_response":
            await asyncio.sleep(slow_delay_s)
        return httpx.Response(500)

    recorder = _AsyncTimedRecorder(answer)
    voice, synthesis = _elevenlabs_service(
        monkeypatch,
        recorder,
        allow_local_fallback=True,
        admit_speech_provider=admit if slow_stage == "admission" else None,
        stop_frame_timeout_s=stop_timeout_s,
        pacing_lead_s=0.10,
    )
    archived: list[tuple[int, bytes, int]] = []
    settled: list[str] = []
    completed: list[str | None] = []
    archiver = pipeline.AssistantVoiceArchiver(
        persist=lambda tid, _claim, pcm, rate: archived.append((tid, pcm, rate)) or True,
        settle_text=lambda execution: settled.append(execution.execution_id) or True,
        answer_completed=lambda execution: completed.append(
            execution.execution_id if execution is not None else None
        ),
        text_hold_s=60.0,
    )
    collector = _FrameCollector()

    async def run() -> None:
        async def feed(worker: PipelineWorker) -> None:
            await worker.queue_frames(
                [
                    pipeline._SynthesisExecutionFrame(
                        turn_id=91,
                        claim_token="claim-91",
                        execution_id="exec-91",
                        client_turn_id="client-91",
                    ),
                    OutputTransportMessageUrgentFrame(
                        message={
                            "type": "transcript",
                            "role": "assistant",
                            "id": 91,
                            "text": reply,
                            "audio_pending": True,
                            "_synthesis_id": "exec-91",
                        }
                    ),
                    LLMFullResponseStartFrame(),
                    LLMTextFrame(text=reply),
                    LLMFullResponseEndFrame(),
                    EndFrame(),
                ]
            )

        await _run_pipeline([voice, archiver, collector], feed, timeout_s=5.0)

    asyncio.run(run(), loop_factory=_SteadyLoop)

    assert [b["text"] for b in recorder.bodies()] == [c0, c1]
    assert synthesis.requests == []
    assert archived == [], f"Partial chunk 0 PCM must never archive as complete: {archived!r}"
    assert settled == ["exec-91"]
    assert completed == ["exec-91"]
    assert len([f for f in collector.frames if isinstance(f, TTSStoppedFrame)]) == 1
    transcripts = [
        f.message
        for f in collector.frames
        if isinstance(f, OutputTransportMessageUrgentFrame)
        and f.message.get("type") == "transcript"
    ]
    assert len(transcripts) == 1
    assert "has_audio" not in transcripts[0], transcripts[0]
    archive_events = [
        attrs
        for name, attrs in events
        if name == "voice.reply_archived" and attrs.get("turn_id") == "client-91"
    ]
    assert len(archive_events) == 1
    assert archive_events[0]["outcome"] == "truncated"


@pytest.mark.parametrize("empty_body", [b"", b"\x01"], ids=["zero-bytes", "one-stray-byte"])
def test_empty_http_200_on_first_aggregate_pins_same_context_to_kokoro(
    monkeypatch: pytest.MonkeyPatch,
    empty_body: bytes,
) -> None:
    """When aggregate 0 returns an empty HTTP 200 (leaving ElevenLabs available)
    and falls back to Kokoro, aggregate 1 in the same `context_id` must stay on
    Kokoro instead of switching back to ElevenLabs and mixing voices in one reply."""
    el_pcm = _tone_pcm(0.05, amplitude=9999)

    def answer(_request: httpx.Request, idx: int) -> httpx.Response:
        if idx == 0:
            return _pcm_response(empty_body)
        return _pcm_response(el_pcm, packet_bytes=len(el_pcm))

    recorder = _TimedRecorder(answer)
    voice, synthesis = _elevenlabs_service(monkeypatch, recorder, allow_local_fallback=True)
    archived: list[tuple[int, bytes, int]] = []
    archiver = pipeline.AssistantVoiceArchiver(
        persist=lambda tid, _claim, pcm, rate: archived.append((tid, pcm, rate)) or True
    )
    collector = _FrameCollector()

    async def run() -> None:
        async def feed(worker: PipelineWorker) -> None:
            await worker.queue_frames(
                [
                    pipeline._SynthesisExecutionFrame(
                        turn_id=101, claim_token="claim-101", execution_id="exec-101"
                    ),
                    OutputTransportMessageUrgentFrame(
                        message={
                            "type": "transcript",
                            "role": "assistant",
                            "id": 101,
                            "text": "First aggregate. Second aggregate.",
                            "audio_pending": True,
                            "_synthesis_id": "exec-101",
                        }
                    ),
                    LLMFullResponseStartFrame(),
                    AggregatedTextFrame("First aggregate.", AggregationType.SENTENCE),
                    AggregatedTextFrame("Second aggregate.", AggregationType.SENTENCE),
                    LLMFullResponseEndFrame(),
                    # Next reply in a brand-new context_id must be allowed to use ElevenLabs again.
                    LLMFullResponseStartFrame(),
                    AggregatedTextFrame("Fresh reply.", AggregationType.SENTENCE),
                    LLMFullResponseEndFrame(),
                    EndFrame(),
                ]
            )

        await _run_pipeline([voice, archiver, collector], feed, timeout_s=5.0)

    asyncio.run(run())

    assert [b["text"] for b in recorder.bodies()] == ["First aggregate.", "Fresh reply."]
    assert [req["text"] for req in synthesis.requests] == [
        "First aggregate.",
        "Second aggregate.",
    ]
    assert len(archived) == 1
    assert el_pcm not in archived[0][1], "First reply mixed Kokoro and ElevenLabs PCM"
    assert voice._local_spoke_contexts == set()


def test_archiver_settle_text_exception_still_releases_transcript_without_completing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """If `settle_text` raises (e.g. OSError), the archiver must log a warning
    event without text/secrets, release the held transcript as unsettled
    (`released_no_audio`), and NOT invoke `answer_completed`."""
    events: list[tuple[str, dict[str, object]]] = []

    def record_event(name: str, **kwargs: object) -> None:
        events.append((name, kwargs))

    monkeypatch.setattr(pipeline, "emit_event", record_event)
    secret_text = "Confidential therapy transcript text."
    archived: list[bytes] = []
    completed: list[object] = []
    pushed: list[Frame] = []

    def failing_settle(_execution: pipeline._SynthesisExecutionFrame) -> bool:
        raise OSError("disk full: /var/secret/path")

    archiver = pipeline.AssistantVoiceArchiver(
        persist=lambda _tid, _claim, pcm, _rate: archived.append(pcm) or True,
        settle_text=failing_settle,
        answer_completed=completed.append,
        text_hold_s=60.0,
    )

    async def capture(frame: Frame, direction: FrameDirection = FrameDirection.DOWNSTREAM) -> None:
        del direction
        pushed.append(frame)

    monkeypatch.setattr(archiver, "push_frame", capture)
    down = FrameDirection.DOWNSTREAM

    async def run() -> None:
        await archiver.process_frame(
            pipeline._SynthesisExecutionFrame(
                turn_id=111,
                claim_token="claim-111",
                execution_id="exec-111",
                client_turn_id="client-111",
            ),
            down,
        )
        await archiver.process_frame(
            OutputTransportMessageUrgentFrame(
                message={
                    "type": "transcript",
                    "role": "assistant",
                    "id": 111,
                    "text": secret_text,
                    "audio_pending": True,
                    "_synthesis_id": "exec-111",
                }
            ),
            down,
        )
        await archiver.process_frame(TTSStartedFrame(context_id="ctx-111"), down)
        await archiver.process_frame(
            TTSAudioRawFrame(audio=b"\x01\x00" * 40, sample_rate=PCM_SAMPLE_RATE, num_channels=1),
            down,
        )
        await archiver.process_frame(pipeline._SynthesisTruncatedFrame(context_id="ctx-111"), down)
        await archiver.process_frame(TTSStoppedFrame(context_id="ctx-111"), down)

    asyncio.run(run())

    assert archived == []
    assert completed == []
    [transcript] = [
        f.message for f in pushed if isinstance(f, OutputTransportMessageUrgentFrame)
    ]
    assert transcript["text"] == secret_text
    assert "has_audio" not in transcript
    assert "audio_pending" not in transcript
    archive_events = [attrs for name, attrs in events if name == "voice.reply_archived"]
    assert [attrs["outcome"] for attrs in archive_events] == ["released_no_audio"]
    settle_warnings = [
        attrs for name, attrs in events if name == "voice.reply_text_settle_failed"
    ]
    assert len(settle_warnings) == 1
    assert settle_warnings[0]["severity"] == logging.WARNING
    assert settle_warnings[0]["error_type"] == "OSError"
    assert secret_text not in repr(settle_warnings[0])
    assert "/var/secret/path" not in repr(settle_warnings[0])


def test_await_or_abort_reraises_caller_cancellation_while_draining_child() -> None:
    """Cancelling the caller task while `_await_or_abort` is draining a child
    after `abort` fired must finish cleaning up the child and re-raise
    `asyncio.CancelledError` instead of returning `_StreamStop.ABORTED`."""

    async def run() -> None:
        abort = asyncio.Event()
        cleanup_entered = asyncio.Event()
        allow_cleanup_finish = asyncio.Event()
        child_exited = asyncio.Event()

        async def slow_cleanup_work() -> str:
            try:
                await asyncio.Event().wait()
                return "unreachable"
            finally:
                cleanup_entered.set()
                try:
                    await asyncio.shield(allow_cleanup_finish.wait())
                except asyncio.CancelledError:
                    await allow_cleanup_finish.wait()
                finally:
                    child_exited.set()

        caller = asyncio.create_task(pipeline._await_or_abort(slow_cleanup_work(), abort))
        await asyncio.sleep(0)
        abort.set()
        await asyncio.wait_for(cleanup_entered.wait(), timeout=2.0)

        caller.cancel()
        await asyncio.sleep(0)
        allow_cleanup_finish.set()

        with pytest.raises(asyncio.CancelledError):
            await asyncio.wait_for(caller, timeout=2.0)
        assert child_exited.is_set()

    asyncio.run(run())
