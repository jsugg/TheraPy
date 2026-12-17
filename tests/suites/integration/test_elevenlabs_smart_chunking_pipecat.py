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
import struct
import time
from collections.abc import AsyncIterator, Callable, Coroutine
from typing import Any

import httpx
import numpy as np
import pytest

pytest.importorskip("pipecat")

from pipecat.frames.frames import (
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
    )
    runner = WorkerRunner(handle_sigint=False)
    await runner.add_workers(worker)
    await asyncio.wait_for(asyncio.gather(runner.run(), drive(worker)), timeout=timeout_s)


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
