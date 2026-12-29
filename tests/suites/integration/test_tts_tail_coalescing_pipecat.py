# pyright: reportPrivateUsage=false
"""Pipecat pipeline integration tests for Wave 2c Path 1 BotTextRelay TTS tail coalescing."""

from __future__ import annotations

import asyncio
import hashlib
import json
import sqlite3
import struct
import time
from collections.abc import Callable, Coroutine
from contextlib import closing
from pathlib import Path
from typing import Any

import httpx
import numpy as np
import pytest

pytest.importorskip("pipecat")

from pipecat.frames.frames import (
    EndFrame,
    Frame,
    InterruptionFrame,
    LLMFullResponseEndFrame,
    LLMFullResponseStartFrame,
    LLMTextFrame,
    TTSAudioRawFrame,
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
from therapy.extensions import TTSRoute, WorkerPolicy
from therapy.inference.client import SynthesisStream
from therapy.integrations.pipecat import pipeline
from therapy.memory.store import MemoryStore
from therapy.speech.chunking import (
    HARD_CAP_CHARS,
    MAX_CHUNK_CHARS,
    MIN_TAIL_CHARS,
    TTS_TAIL_COALESCE_ENV,
)
from therapy.speech.providers import PCM_SAMPLE_RATE, ElevenLabsProvider

pytestmark = pytest.mark.integration

_KEY = "sk-test-secret-0123456789"
_PCM_SEED = b"\x10\x27\xf0\xd8"


def _pcm_for_text(text: str, *, duration_s: float = 0.08) -> bytes:
    """Deterministic, non-silent 16-bit mono PCM keyed to `text` so dropped, repeated,
    or reordered segments change the played & archived bytes."""
    n_samples = int(round(duration_s * PCM_SAMPLE_RATE))
    digest = hashlib.sha256(text.encode("utf-8")).digest()
    samples: list[int] = []
    for i in range(n_samples):
        raw = digest[i % len(digest)]
        amp = 600 + (raw * 10)
        samples.append(amp if i % 2 == 0 else -amp)
    return struct.pack(f"<{n_samples}h", *samples)


class _ElevenLabsRecorder:
    """Mock ElevenLabs HTTP endpoint recording outbound JSON payloads & arrival order."""

    def __init__(
        self,
        *,
        duration_s: float = 0.08,
        on_request: Callable[[int, dict[str, Any]], None] | None = None,
    ) -> None:
        self.requests: list[dict[str, Any]] = []
        self.timestamps: list[float] = []
        self.pcm_by_call: list[bytes] = []
        self._duration_s = duration_s
        self._on_request = on_request
        self.transport = httpx.MockTransport(self._handle)

    def _handle(self, request: httpx.Request) -> httpx.Response:
        idx = len(self.requests)
        body = json.loads(request.content)
        self.requests.append(body)
        self.timestamps.append(time.monotonic())
        if self._on_request is not None:
            self._on_request(idx, body)
        pcm = _pcm_for_text(body["text"], duration_s=self._duration_s)
        self.pcm_by_call.append(pcm)
        return httpx.Response(200, content=pcm)


class _AnsweringKokoro(_DelegatedSynthesis):
    def synthesize(self, text: str, **kwargs: Any) -> SynthesisStream:
        stream = super().synthesize(text, **kwargs)
        loop = asyncio.get_running_loop()
        samples = np.full(240, 0.2, dtype=np.float32)
        loop.call_soon(stream.deliver, _service_audio(0, samples))
        loop.call_soon(stream.deliver, _SERVICE_DONE)
        return stream


class _PassthroughResampler:
    async def resample(self, pcm: bytes, src_rate: int, dst_rate: int) -> bytes:
        assert src_rate == dst_rate
        return pcm


class _AudioCapture(FrameProcessor):
    """Captures played TTSAudioRawFrame bytes and signals first audio."""

    def __init__(self) -> None:
        pipeline._initialize_frame_processor(self)
        self.played_chunks: list[bytes] = []
        self.first_audio = asyncio.Event()
        self.started_count = 0
        self.stopped_count = 0

    @property
    def played_pcm(self) -> bytes:
        return b"".join(self.played_chunks)

    async def process_frame(self, frame: Frame, direction: FrameDirection) -> None:
        await super().process_frame(frame, direction)
        if isinstance(frame, TTSStartedFrame):
            self.started_count += 1
        elif isinstance(frame, TTSAudioRawFrame):
            self.played_chunks.append(bytes(frame.audio))
            self.first_audio.set()
        elif isinstance(frame, TTSStoppedFrame):
            self.stopped_count += 1
        await self.push_frame(frame, direction)


def _make_elevenlabs_tts(
    monkeypatch: pytest.MonkeyPatch,
    recorder: _ElevenLabsRecorder,
    *,
    pacing_lead_s: float = 0.05,
) -> pipeline._SharedVoiceKokoroTTSService:
    synthesis = _AnsweringKokoro()
    _delegated_voice(monkeypatch, synthesis)
    route = TTSRoute(
        "elevenlabs",
        api_key=_KEY,
        model="eleven_v4_turbo",
        credential_ref="tts-key",
        route_id="voice-route",
        route_stamp="voice:1:1:1",
        allow_local_fallback=False,
    )
    policies: tuple[WorkerPolicy, ...] = (
        WorkerPolicy(is_route_current=lambda _a, _s, _st: True),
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
    voice._elevenlabs_pacing_lead_s = pacing_lead_s
    return voice


def _seed_stream_store(
    tmp_path: Path,
) -> tuple[MemoryStore, str, pipeline.MemoryStoreReplyStreams]:
    store = MemoryStore(tmp_path)
    session_id = store.create_session()
    client_turn_id = "turn-wave2c-1"
    store.accept_voice_intake(session_id, client_turn_id, _PCM_SEED * 80, 16_000)
    claimed = store.claim_voice_intake(client_turn_id, claimant="worker-1")
    assert claimed is not None
    assert claimed.claim_token is not None
    write = store.add_turn_once(
        session_id,
        "user",
        "voice",
        "pt",
        "Essa semana foi bem corrida.",
        client_turn_id=client_turn_id,
        voice_intake_claim=claimed.claim_token,
    )
    assert write.inserted
    claim_token = claimed.claim_token
    answers_id = write.turn_id

    def target(_start: LLMFullResponseStartFrame | None) -> pipeline.ReplyStreamTarget:
        return pipeline.ReplyStreamTarget(
            client_turn_ids=(client_turn_id,),
            claim_token=claim_token,
            answers_turn_id=answers_id,
        )

    streams = pipeline.MemoryStoreReplyStreams(store, session_id, target=target)
    return store, session_id, streams


def _assistant_turns(store: MemoryStore, session_id: str) -> list[dict[str, Any]]:
    with closing(sqlite3.connect(store.db_path)) as conn:
        conn.row_factory = sqlite3.Row
        return [
            dict(r)
            for r in conn.execute(
                "SELECT id, text, modality, interrupted_reason FROM turns "
                "WHERE session_id = ? AND role = 'assistant' ORDER BY id",
                (session_id,),
            )
        ]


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


def _run(coro: Coroutine[Any, Any, None]) -> None:
    asyncio.run(coro)


def test_path1_three_sentence_staging_turn_coalesces_s2_and_orphan_s3_with_zero_s1_ttfa_delay(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Reproduces staging Fernanda Turn 8 (77 + 169 + 33 ch):
    - With THERAPY_TTS_TAIL_COALESCE=1: S1 starts immediately BEFORE llm_eof (0 TTFA penalty),
      S2+S3 coalesce into ONE ElevenLabs HTTP call (2 total calls instead of 3, zero <100ch orphan),
      previous_text chains cleanly, and played PCM == archived PCM with zero silence/dropouts.
    - With THERAPY_TTS_TAIL_COALESCE=0: reproduces the 3-call baseline (including the 33ch orphan)."""
    monkeypatch.setenv("THERAPY_DATA_DIR", str(tmp_path / "data"))

    s1 = "Parece que voce carregou muitas cobrancas ao mesmo tempo nessa semana inteira."
    s2 = (
        "Quando o dia termina sem um respiro de verdade, a mente continua em alerta e "
        "qualquer pedido pequeno parece exigir uma energia que ja acabou faz tempo no seu corpo."
    )
    s3 = "O que mais pesou para voce hoje?"
    assert 60 <= len(s1) <= 90
    assert 150 <= len(s2) <= 185
    assert 25 <= len(s3) < 60
    assert len(f"{s2} {s3}") <= 300

    def run_scenario(flag: str, subdir: str) -> tuple[list[dict[str, Any]], bool, bytes, bytes]:
        monkeypatch.setenv(TTS_TAIL_COALESCE_ENV, flag)
        s1_sent_before_eof = False
        s1_called = asyncio.Event()

        def on_req(idx: int, _body: dict[str, Any]) -> None:
            if idx == 0:
                s1_called.set()

        recorder = _ElevenLabsRecorder(duration_s=0.10, on_request=on_req)
        tts = _make_elevenlabs_tts(monkeypatch, recorder, pacing_lead_s=0.05)
        sub = tmp_path / subdir
        sub.mkdir(parents=True, exist_ok=True)
        store, _session_id, streams = _seed_stream_store(sub)
        archived: list[bytes] = []

        def persist_audio(turn_id: int, _claim: str | None, pcm: bytes, _rate: int) -> bool:
            assert turn_id > 0
            archived.append(pcm)
            return True

        archiver = pipeline.AssistantVoiceArchiver(persist=persist_audio)
        relay = pipeline.BotTextRelay(
            get_language=lambda: "pt",
            speech_boundary=tts.speech_boundary,
            reply_streams=streams,
        )
        capture = _AudioCapture()

        async def drive(worker: PipelineWorker) -> None:
            nonlocal s1_sent_before_eof
            start = LLMFullResponseStartFrame()
            start.metadata[pipeline._REPLY_GENERATION] = 1
            await worker.queue_frames([start, LLMTextFrame(text=s1 + " " + s2[:12])])
            await asyncio.wait_for(s1_called.wait(), timeout=3.0)
            s1_sent_before_eof = True
            await worker.queue_frames(
                [
                    LLMTextFrame(text=s2[12:] + " " + s3[:6]),
                    LLMTextFrame(text=s3[6:]),
                ]
            )
            end = LLMFullResponseEndFrame()
            end.metadata[pipeline._REPLY_GENERATION] = 1
            await worker.queue_frames([end])
            deadline = time.monotonic() + 5.0
            while not archived and time.monotonic() < deadline:
                await asyncio.sleep(0.02)
            await worker.queue_frame(EndFrame())

        _run(_run_pipeline([relay, tts, archiver, capture], drive))
        assert len(archived) == 1
        assert store is not None
        return recorder.requests, s1_sent_before_eof, capture.played_pcm, archived[0]

    off_reqs, off_s1_early, off_played, off_archived = run_scenario("0", "off")
    assert off_s1_early is True
    assert len(off_reqs) == 3
    assert off_reqs[0]["text"].strip() == s1
    assert off_reqs[1]["text"].strip() == s2
    assert off_reqs[2]["text"].strip() == s3
    assert len(off_reqs[2]["text"].strip()) < 60
    assert off_played == off_archived

    on_reqs, on_s1_early, on_played, on_archived = run_scenario("1", "on")
    assert on_s1_early is True
    assert len(on_reqs) == 2
    assert on_reqs[0]["text"].strip() == s1
    assert on_reqs[1]["text"].strip() == f"{s2} {s3}"
    assert on_reqs[1].get("previous_text", "").strip() == s1
    assert on_played == on_archived
    assert len(on_played) > 0
    # P2-2: Verify actual played & archived audio waveform is non-silent (RMS > 0, no all-zero gaps)
    samples = np.frombuffer(on_played, dtype=np.int16).astype(np.float64)
    rms = float(np.sqrt(np.mean(samples * samples)))
    assert rms > 400.0
    # Check 20ms windows have no inserted dead silence
    win = int(0.02 * PCM_SAMPLE_RATE)
    for start_i in range(0, len(samples) - win + 1, win):
        assert float(np.max(np.abs(samples[start_i : start_i + win]))) > 100.0


def test_path1_medium_long_tail_splits_via_chunk_elevenlabs_text_with_real_next_text(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """A 360-410ch post-S1 tail (< MAX_CHUNK_CHARS=420, > SINGLE_CHUNK_MAX_CHARS=300)
    waits for llm_eof and passes whole into chunk_elevenlabs_text(), producing >= 100ch
    balanced chunks WITH real next_text lookahead on chunk 0 of the tail."""
    monkeypatch.setenv("THERAPY_DATA_DIR", str(tmp_path / "data"))
    monkeypatch.setenv(TTS_TAIL_COALESCE_ENV, "1")

    s1 = "Faz muito sentido voce se sentir assim depois de um dia tao puxado."
    p2 = (
        "Quando voce tenta dar conta de todas as expectativas ao mesmo tempo durante horas "
        "seguidas, o corpo acaba mandando sinais bem claros de cansaco antes mesmo de voce "
        "perceber o proprio limite no trabalho."
    )
    p3 = (
        "Se a gente desacelerar um pouco agora e respirar com calma, qual parte desse peso "
        "voce sente que poderia ficar para amanha sem gerar culpa nenhuma em voce?"
    )
    tail_full = f"{p2}\n\n{p3}"
    assert 300 < len(tail_full) < MAX_CHUNK_CHARS
    assert len(p2) >= MIN_TAIL_CHARS
    assert len(p3) >= MIN_TAIL_CHARS

    recorder = _ElevenLabsRecorder(duration_s=0.06)
    tts = _make_elevenlabs_tts(monkeypatch, recorder, pacing_lead_s=0.04)
    _store, _session_id, streams = _seed_stream_store(tmp_path)
    relay = pipeline.BotTextRelay(
        get_language=lambda: "pt",
        speech_boundary=tts.speech_boundary,
        reply_streams=streams,
    )
    capture = _AudioCapture()

    async def drive(worker: PipelineWorker) -> None:
        start = LLMFullResponseStartFrame()
        start.metadata[pipeline._REPLY_GENERATION] = 1
        await worker.queue_frames(
            [
                start,
                LLMTextFrame(text=s1 + " " + p2),
                LLMTextFrame(text="\n\n" + p3),
            ]
        )
        end = LLMFullResponseEndFrame()
        end.metadata[pipeline._REPLY_GENERATION] = 1
        await worker.queue_frames([end])
        deadline = time.monotonic() + 5.0
        while len(recorder.requests) < 3 and time.monotonic() < deadline:
            await asyncio.sleep(0.02)
        await worker.queue_frame(EndFrame())

    _run(_run_pipeline([relay, tts, capture], drive))
    assert len(recorder.requests) == 3
    assert recorder.requests[0]["text"].strip() == s1
    assert recorder.requests[1]["text"].strip() == p2
    assert recorder.requests[1].get("next_text", "").strip() == p3
    assert recorder.requests[1].get("previous_text", "").strip() == s1
    assert recorder.requests[2]["text"].strip() == p3
    assert recorder.requests[2].get("previous_text", "").strip() == p2
    assert all(
        len(r["text"].strip()) >= MIN_TAIL_CHARS or i == 0
        for i, r in enumerate(recorder.requests)
    )


def test_path1_very_long_reply_flushes_midstream_without_creating_orphan_tail(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """When post-S1 text exceeds MAX_CHUNK_CHARS=420 mid-stream, BotTextRelay flushes
    a <= 420ch sentence batch ONLY when the remaining buffered text is >= MIN_TAIL_CHARS=100,
    preventing both runway starvation on long replies and closing <100ch orphans."""
    monkeypatch.setenv("THERAPY_DATA_DIR", str(tmp_path / "data"))
    monkeypatch.setenv(TTS_TAIL_COALESCE_ENV, "1")

    s1 = "Vou organizar isso em partes bem claras para ficar mais leve de acompanhar."
    s2 = (
        "Primeiro vale reconhecer que voce ja percorreu um caminho muito grande nas ultimas "
        "semanas, mesmo quando os dias pareciam repetitivos e sem avanco visivel para voce."
    )
    s3 = (
        "Segundo, observar onde o cansaco comeca a apertar ajuda a escolher pausas curtas "
        "antes que o desgaste vire frustracao acumulada no fim da noite em casa."
    )
    s4 = (
        "Terceiro, dividir essa carga em passos menores permite testar uma mudanca concreta "
        "amanha cedo sem cobrar perfeicao de voce logo na primeira tentativa."
    )
    assert len(f"{s2} {s3}") <= MAX_CHUNK_CHARS
    assert len(f"{s2} {s3} {s4}") > MAX_CHUNK_CHARS
    assert len(s4) >= MIN_TAIL_CHARS

    midstream_flushed = asyncio.Event()

    def on_req(idx: int, _body: dict[str, Any]) -> None:
        if idx == 1:
            midstream_flushed.set()

    recorder = _ElevenLabsRecorder(duration_s=0.05, on_request=on_req)
    tts = _make_elevenlabs_tts(monkeypatch, recorder, pacing_lead_s=0.04)
    _store, _session_id, streams = _seed_stream_store(tmp_path)
    relay = pipeline.BotTextRelay(
        get_language=lambda: "pt",
        speech_boundary=tts.speech_boundary,
        reply_streams=streams,
    )
    capture = _AudioCapture()

    async def drive(worker: PipelineWorker) -> None:
        start = LLMFullResponseStartFrame()
        start.metadata[pipeline._REPLY_GENERATION] = 1
        await worker.queue_frames(
            [
                start,
                LLMTextFrame(text=s1 + " " + s2[:12]),
                LLMTextFrame(text=s2[12:] + " " + s3),
                LLMTextFrame(text=" " + s4),
            ]
        )
        await asyncio.wait_for(midstream_flushed.wait(), timeout=3.0)
        end = LLMFullResponseEndFrame()
        end.metadata[pipeline._REPLY_GENERATION] = 1
        await worker.queue_frames([end])
        deadline = time.monotonic() + 5.0
        while len(recorder.requests) < 3 and time.monotonic() < deadline:
            await asyncio.sleep(0.02)
        await worker.queue_frame(EndFrame())

    _run(_run_pipeline([relay, tts, capture], drive))
    post_s1_reqs = recorder.requests[1:]
    # Mid-stream coalesced flush emits S2+S3 (321ch <= MAX_CHUNK_CHARS=420 -> 1 single request!),
    # then EOF emits S4 (152ch >= MIN_TAIL_CHARS=100): 2 post-S1 calls total, zero orphans!
    assert len(post_s1_reqs) == 2
    assert all(len(r["text"].strip()) >= MIN_TAIL_CHARS for r in post_s1_reqs)
    assert post_s1_reqs[0]["text"].strip() == f"{s2} {s3}"
    assert post_s1_reqs[0].get("previous_text", "").strip() == s1
    assert post_s1_reqs[1]["text"].strip() == s4
    assert post_s1_reqs[1].get("previous_text", "").strip() == f"{s2} {s3}"


def test_path1_barge_in_during_s1_cancels_buffered_tail_without_wasting_tts_calls(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """User barge-in during S1 while S2 has already finished streaming (coalescing ON)
    must cancel immediately: zero post-S1 ElevenLabs HTTP calls and DB stores ONLY S1.
    With coalescing OFF, S2 would already have been committed mid-stream."""
    monkeypatch.setenv("THERAPY_DATA_DIR", str(tmp_path / "data"))
    monkeypatch.setenv(TTS_TAIL_COALESCE_ENV, "1")

    s1 = "Parece que voce carregou muitas cobrancas ao mesmo tempo nessa semana inteira."
    s2 = "Quando o dia termina sem um respiro de verdade, a mente continua em alerta."
    s3 = "O que mais pesou hoje?"

    s1_called = asyncio.Event()

    def on_req(idx: int, _body: dict[str, Any]) -> None:
        if idx == 0:
            s1_called.set()

    recorder = _ElevenLabsRecorder(duration_s=1.50, on_request=on_req)
    tts = _make_elevenlabs_tts(monkeypatch, recorder, pacing_lead_s=0.30)
    store, session_id, streams = _seed_stream_store(tmp_path)
    relay = pipeline.BotTextRelay(
        get_language=lambda: "pt",
        speech_boundary=tts.speech_boundary,
        reply_streams=streams,
    )
    capture = _AudioCapture()

    async def drive(worker: PipelineWorker) -> None:
        start = LLMFullResponseStartFrame()
        start.metadata[pipeline._REPLY_GENERATION] = 1
        # Stream incrementally so S2 completes BEFORE barge-in (under flag=0 S2 commits!)
        await worker.queue_frames([start, LLMTextFrame(text=s1 + " " + s2[:10])])
        await asyncio.wait_for(s1_called.wait(), timeout=3.0)
        await worker.queue_frames([LLMTextFrame(text=s2[10:] + " " + s3[:6])])
        await asyncio.sleep(0.08)
        await worker.queue_frames([InterruptionFrame()])
        end = LLMFullResponseEndFrame()
        end.metadata[pipeline._REPLY_GENERATION] = 1
        await worker.queue_frames([end])
        await asyncio.sleep(0.15)
        await worker.queue_frame(EndFrame())

    _run(_run_pipeline([relay, tts, capture], drive))
    assert len(recorder.requests) == 1
    assert recorder.requests[0]["text"].strip() == s1
    asst = _assistant_turns(store, session_id)
    assert len(asst) == 1
    assert asst[0]["text"].strip() == s1


def test_path1_short_s1_flushes_s2_before_runway_starvation(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Reproduces Sol P0-1a: S1 produces 1.2s of PCM with production 0.90s pacing lead
    while S2 arrives early and S3 stalls until t=2.0s. BotTextRelay MUST flush S2
    proactively before S1's playback runway expires (zero audible dropout)."""
    monkeypatch.setenv("THERAPY_DATA_DIR", str(tmp_path / "data"))
    monkeypatch.setenv(TTS_TAIL_COALESCE_ENV, "1")

    s1 = "Parece que voce carregou muitas cobrancas nessa semana."
    s2 = "Quando o dia termina sem respiro, a mente continua em alerta o tempo inteiro."
    s3 = "O que pesou hoje?"

    s1_called = asyncio.Event()
    s2_called = asyncio.Event()

    def on_req(idx: int, _body: dict[str, Any]) -> None:
        if idx == 0:
            s1_called.set()
        elif idx == 1:
            s2_called.set()

    # Exact Sol probe geometry: 1.2s PCM for S1 with production 0.90s pacing lead
    recorder = _ElevenLabsRecorder(duration_s=1.20, on_request=on_req)
    tts = _make_elevenlabs_tts(monkeypatch, recorder, pacing_lead_s=0.90)
    _store, _session_id, streams = _seed_stream_store(tmp_path)
    relay = pipeline.BotTextRelay(
        get_language=lambda: "pt",
        speech_boundary=tts.speech_boundary,
        reply_streams=streams,
    )
    capture = _AudioCapture()

    async def drive(worker: PipelineWorker) -> None:
        start = LLMFullResponseStartFrame()
        start.metadata[pipeline._REPLY_GENERATION] = 1
        await worker.queue_frames([start, LLMTextFrame(text=s1 + " " + s2[:12])])
        await asyncio.wait_for(s1_called.wait(), timeout=3.0)
        # S2 finishes early, then LLM stalls for 1.5s before S3 + EOF
        await worker.queue_frames([LLMTextFrame(text=s2[12:] + " " + s3[:6])])
        # S2 MUST flush proactively before S1's 1.2s audio finishes (well under 0.90s!)
        await asyncio.wait_for(s2_called.wait(), timeout=0.95)
        await asyncio.sleep(0.15)
        await worker.queue_frames([LLMTextFrame(text=s3[6:])])
        end = LLMFullResponseEndFrame()
        end.metadata[pipeline._REPLY_GENERATION] = 1
        await worker.queue_frames([end])
        await asyncio.sleep(0.15)
        await worker.queue_frame(EndFrame())

    _run(_run_pipeline([relay, tts, capture], drive))
    assert len(recorder.requests) >= 2
    s1_to_s2_s = recorder.timestamps[1] - recorder.timestamps[0]
    # Must dispatch well before S1's 1.2s audio expires (no 816ms audible gap!)
    assert s1_to_s2_s < 0.85, f"S2 waited {s1_to_s2_s:.3f}s after 1.2s S1 (audible gap!)"


def test_path1_unpunctuated_long_tail_flushes_pre_eof_without_runway_starvation(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Reproduces Sol P0-1b: a 1,158-char unpunctuated post-S1 tail must produce
    bounded pre-EOF whitespace cuts (<= MAX_CHUNK_CHARS) instead of buffering until EOF."""
    monkeypatch.setenv("THERAPY_DATA_DIR", str(tmp_path / "data"))
    monkeypatch.setenv(TTS_TAIL_COALESCE_ENV, "1")

    s1 = "Vou pensar nisso com voce em voz alta agora mesmo sem pressa."
    unpunctuated_tail = "Respirando " + " ".join(
        ["devagar e observando cada pensamento com calma"] * 24
    )
    assert len(unpunctuated_tail) >= 1100
    assert "." not in unpunctuated_tail

    pre_eof_flushed = asyncio.Event()

    def on_req(idx: int, _body: dict[str, Any]) -> None:
        if idx == 1:
            pre_eof_flushed.set()

    recorder = _ElevenLabsRecorder(duration_s=0.10, on_request=on_req)
    tts = _make_elevenlabs_tts(monkeypatch, recorder, pacing_lead_s=0.05)
    _store, _session_id, streams = _seed_stream_store(tmp_path)
    relay = pipeline.BotTextRelay(
        get_language=lambda: "pt",
        speech_boundary=tts.speech_boundary,
        reply_streams=streams,
    )
    capture = _AudioCapture()

    async def drive(worker: PipelineWorker) -> None:
        start = LLMFullResponseStartFrame()
        start.metadata[pipeline._REPLY_GENERATION] = 1
        await worker.queue_frames(
            [
                start,
                LLMTextFrame(text=s1 + " " + unpunctuated_tail[:40]),
                LLMTextFrame(text=unpunctuated_tail[40:700]),
            ]
        )
        # Must flush a bounded chunk BEFORE EOF arrives!
        await asyncio.wait_for(pre_eof_flushed.wait(), timeout=2.0)
        await worker.queue_frames([LLMTextFrame(text=unpunctuated_tail[700:])])
        end = LLMFullResponseEndFrame()
        end.metadata[pipeline._REPLY_GENERATION] = 1
        await worker.queue_frames([end])
        deadline = time.monotonic() + 5.0
        while len(recorder.requests) < 3 and time.monotonic() < deadline:
            await asyncio.sleep(0.02)
        await worker.queue_frame(EndFrame())

    _run(_run_pipeline([relay, tts, capture], drive))
    assert len(recorder.requests) >= 3
    # Pre-EOF whitespace cut is bounded by MAX_CHUNK_CHARS; every chunk respects HARD_CAP_CHARS.
    assert len(recorder.requests[1]["text"].strip()) <= MAX_CHUNK_CHARS
    for req in recorder.requests[1:]:
        assert len(req["text"].strip()) <= HARD_CAP_CHARS


def test_path1_short_51ch_sentence_before_426ch_sentence_not_split_as_microchunk(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Reproduces Sol P2-1: a 51-char S2 followed by a 426-char S3 must NOT peel off
    the 51-char S2 as a tiny standalone call."""
    monkeypatch.setenv("THERAPY_DATA_DIR", str(tmp_path / "data"))
    monkeypatch.setenv(TTS_TAIL_COALESCE_ENV, "1")

    s1 = "Faz muito sentido voce compartilhar isso comigo agora neste momento."
    s2_short = "Eu estou aqui escutando cada detalhe com muita calma."  # 53 chars
    s3_long = (
        "Quando tudo parece acontecer ao mesmo tempo durante a semana e voce tenta manter "
        "o controle de cada responsabilidade em casa e no trabalho sem pedir ajuda para "
        "ninguem por perto, o cansaco vai se acumulando em camadas bem silenciosas ate "
        "que um pequeno imprevisto no fim do dia transborda toda a paciencia que voce "
        "vinha segurando com tanto esforco desde segunda de manha sem conseguir descansar "
        "um unico minuto direito hoje."
    )  # 426 chars
    assert 45 <= len(s2_short) < 60
    assert len(s3_long) > MAX_CHUNK_CHARS

    recorder = _ElevenLabsRecorder(duration_s=1.00)
    tts = _make_elevenlabs_tts(monkeypatch, recorder, pacing_lead_s=0.10)
    _store, _session_id, streams = _seed_stream_store(tmp_path)
    relay = pipeline.BotTextRelay(
        get_language=lambda: "pt",
        speech_boundary=tts.speech_boundary,
        reply_streams=streams,
    )
    capture = _AudioCapture()

    async def drive(worker: PipelineWorker) -> None:
        start = LLMFullResponseStartFrame()
        start.metadata[pipeline._REPLY_GENERATION] = 1
        await worker.queue_frames(
            [
                start,
                LLMTextFrame(text=s1 + " " + s2_short[:10]),
                LLMTextFrame(text=s2_short[10:] + " " + s3_long),
            ]
        )
        end = LLMFullResponseEndFrame()
        end.metadata[pipeline._REPLY_GENERATION] = 1
        await worker.queue_frames([end])
        deadline = time.monotonic() + 5.0
        while len(recorder.requests) < 2 and time.monotonic() < deadline:
            await asyncio.sleep(0.02)
        await asyncio.sleep(0.15)
        await worker.queue_frame(EndFrame())

    _run(_run_pipeline([relay, tts, capture], drive))
    post_s1 = recorder.requests[1:]
    assert len(post_s1) >= 1
    assert all(len(r["text"].strip()) >= MIN_TAIL_CHARS for r in post_s1)


def test_path1_barge_in_during_eof_append_never_saves_unsynthesized_tail_to_sqlite(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Reproduces Sol P1-2: if barge-in arrives while EOF is appending the buffered tail,
    the tail frame is suppressed from ElevenLabs AND SQLite must persist ONLY S1
    (never committing unsynthesized S2+S3 with interrupted_reason='barge_in')."""
    monkeypatch.setenv("THERAPY_DATA_DIR", str(tmp_path / "data"))
    monkeypatch.setenv(TTS_TAIL_COALESCE_ENV, "1")

    s1 = "Parece que voce carregou muitas cobrancas ao mesmo tempo nessa semana inteira."
    s2 = "Quando o dia termina sem um respiro de verdade, a mente continua em alerta."
    s3 = "O que mais pesou hoje?"

    import threading

    s1_called = asyncio.Event()
    append_entered = threading.Event()
    append_release = threading.Event()

    def on_req(idx: int, _body: dict[str, Any]) -> None:
        if idx == 0:
            s1_called.set()

    recorder = _ElevenLabsRecorder(duration_s=1.00, on_request=on_req)
    tts = _make_elevenlabs_tts(monkeypatch, recorder, pacing_lead_s=0.10)
    store, session_id, streams = _seed_stream_store(tmp_path)

    real_append = streams.append

    def gated_append(active: Any, text: str) -> Any:
        append_entered.set()
        assert append_release.wait(5.0)
        return real_append(active, text)

    streams.append = gated_append  # type: ignore[method-assign]

    relay = pipeline.BotTextRelay(
        get_language=lambda: "pt",
        speech_boundary=tts.speech_boundary,
        reply_streams=streams,
    )
    capture = _AudioCapture()

    async def drive(worker: PipelineWorker) -> None:
        start = LLMFullResponseStartFrame()
        start.metadata[pipeline._REPLY_GENERATION] = 1
        await worker.queue_frames(
            [
                start,
                LLMTextFrame(text=s1 + " " + s2[:12]),
            ]
        )
        await asyncio.wait_for(s1_called.wait(), timeout=3.0)
        await worker.queue_frames([LLMTextFrame(text=s2[12:] + " " + s3)])
        end = LLMFullResponseEndFrame()
        end.metadata[pipeline._REPLY_GENERATION] = 1
        await worker.queue_frames([end])
        # Wait until EOF close has entered append on the worker thread, then fire barge-in!
        deadline = time.monotonic() + 3.0
        while not append_entered.is_set() and time.monotonic() < deadline:
            await asyncio.sleep(0.01)
        assert append_entered.is_set()
        relay.note_stream_barge_in()
        await worker.queue_frames([InterruptionFrame()])
        append_release.set()
        await asyncio.sleep(0.25)
        await worker.queue_frame(EndFrame())

    _run(_run_pipeline([relay, tts, capture], drive))
    # Only S1 ever reached ElevenLabs
    assert len(recorder.requests) == 1
    assert recorder.requests[0]["text"].strip() == s1
    # SQLite MUST store ONLY S1 (never unsynthesized S2+S3!)
    asst = _assistant_turns(store, session_id)
    assert len(asst) == 1
    assert asst[0]["text"].strip() == s1
    assert asst[0]["interrupted_reason"] == "barge_in"


def test_path1_runway_due_flushes_s2_ending_at_period_without_waiting_for_s3(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Reproduces Sol R2 P0 Subcase A: S1 has 1.2s PCM with 0.90s pacing lead and the
    model pauses right after S2's period BEFORE emitting any S3 token. When runway_due
    fires, BotTextRelay MUST flush S2 immediately (zero 817ms audible gap) and ignore
    any stale _CoalesceRunwayDueFrame from an earlier timer_token."""
    monkeypatch.setenv("THERAPY_DATA_DIR", str(tmp_path / "data"))
    monkeypatch.setenv(TTS_TAIL_COALESCE_ENV, "1")

    s1 = "Parece que voce carregou muitas cobrancas nessa semana."
    s2 = "Quando o dia termina sem respiro, a mente continua em alerta o tempo inteiro."
    s3 = "O que mais pesou hoje?"

    s1_called = asyncio.Event()
    s2_called = asyncio.Event()

    def on_req(idx: int, _body: dict[str, Any]) -> None:
        if idx == 0:
            s1_called.set()
        elif idx == 1:
            s2_called.set()

    recorder = _ElevenLabsRecorder(duration_s=1.20, on_request=on_req)
    tts = _make_elevenlabs_tts(monkeypatch, recorder, pacing_lead_s=0.90)
    _store, _session_id, streams = _seed_stream_store(tmp_path)
    relay = pipeline.BotTextRelay(
        get_language=lambda: "pt",
        speech_boundary=tts.speech_boundary,
        reply_streams=streams,
    )
    capture = _AudioCapture()

    async def drive(worker: PipelineWorker) -> None:
        start = LLMFullResponseStartFrame()
        start.metadata[pipeline._REPLY_GENERATION] = 1
        await worker.queue_frames([start, LLMTextFrame(text=s1 + " " + s2[:12])])
        await asyncio.wait_for(s1_called.wait(), timeout=3.0)
        # Deliver ONLY the rest of S2 ending cleanly at its period — NO S3 token yet!
        await worker.queue_frames([LLMTextFrame(text=s2[12:])])
        # S2 MUST flush proactively before S1's 1.2s audio finishes (well under 0.85s!)
        await asyncio.wait_for(s2_called.wait(), timeout=0.95)
        # Send a stale _CoalesceRunwayDueFrame with an old timer_token (0): must be ignored!
        active_stream = relay._stream
        await worker.queue_frames(
            [
                pipeline._CoalesceRunwayDueFrame(
                    reply_sequence=relay._reply_sequence,
                    execution_id=None if active_stream is None else active_stream.execution_id,
                    timer_token=0,
                )
            ]
        )
        await asyncio.sleep(0.05)
        await worker.queue_frames([LLMTextFrame(text=" " + s3)])
        end = LLMFullResponseEndFrame()
        end.metadata[pipeline._REPLY_GENERATION] = 1
        await worker.queue_frames([end])
        deadline = time.monotonic() + 3.0
        while len(recorder.requests) < 3 and time.monotonic() < deadline:
            await asyncio.sleep(0.02)
        await worker.queue_frame(EndFrame())

    _run(_run_pipeline([relay, tts, capture], drive))
    assert len(recorder.requests) == 3
    assert recorder.requests[0]["text"].strip() == s1
    assert recorder.requests[1]["text"].strip() == s2
    assert recorder.requests[2]["text"].strip() == s3
    s1_to_s2_s = recorder.timestamps[1] - recorder.timestamps[0]
    assert s1_to_s2_s < 0.85, f"S2 waited {s1_to_s2_s:.3f}s after 1.2s S1 (pause-after-period gap!)"


def test_path1_unpunctuated_long_tail_flushes_sub_420_remainder_before_runway_starvation(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Reproduces Sol R2 P0 Subcase B: on a 1,158-char unpunctuated tail, after two
    ~415-char pre-EOF cuts leave a ~327-char unpunctuated remainder (< 420ch) while the
    model stalls before EOF, runway_due MUST flush that remainder pre-EOF (0ms gap)."""
    monkeypatch.setenv("THERAPY_DATA_DIR", str(tmp_path / "data"))
    monkeypatch.setenv(TTS_TAIL_COALESCE_ENV, "1")

    s1 = "Vou pensar nisso com voce em voz alta agora mesmo sem pressa."
    unpunctuated_tail = "Respirando " + " ".join(
        ["devagar e observando cada pensamento com calma"] * 24
    )
    assert len(unpunctuated_tail) >= 1100
    assert "." not in unpunctuated_tail

    third_tail_flushed = asyncio.Event()

    def on_req(idx: int, _body: dict[str, Any]) -> None:
        # idx=0: S1, idx=1: chunk1 (~415ch), idx=2: chunk2 (~415ch), idx=3: ~327ch remainder
        if idx == 3:
            third_tail_flushed.set()

    recorder = _ElevenLabsRecorder(duration_s=0.35, on_request=on_req)
    tts = _make_elevenlabs_tts(monkeypatch, recorder, pacing_lead_s=0.20)
    _store, _session_id, streams = _seed_stream_store(tmp_path)
    relay = pipeline.BotTextRelay(
        get_language=lambda: "pt",
        speech_boundary=tts.speech_boundary,
        reply_streams=streams,
    )
    capture = _AudioCapture()

    async def drive(worker: PipelineWorker) -> None:
        start = LLMFullResponseStartFrame()
        start.metadata[pipeline._REPLY_GENERATION] = 1
        await worker.queue_frames(
            [
                start,
                LLMTextFrame(text=s1 + " " + unpunctuated_tail[:40]),
                LLMTextFrame(text=unpunctuated_tail[40:600]),
                LLMTextFrame(text=unpunctuated_tail[600:]),
            ]
        )
        # All 3 post-S1 chunks (including the final ~327ch < 420ch remainder!) MUST flush
        # BEFORE EOF arrives when runway_due fires!
        await asyncio.wait_for(third_tail_flushed.wait(), timeout=2.0)
        end = LLMFullResponseEndFrame()
        end.metadata[pipeline._REPLY_GENERATION] = 1
        await worker.queue_frames([end])
        await asyncio.sleep(0.10)
        await worker.queue_frame(EndFrame())

    _run(_run_pipeline([relay, tts, capture], drive))
    assert len(recorder.requests) >= 4
    for req in recorder.requests[1:]:
        assert len(req["text"].strip()) <= MAX_CHUNK_CHARS


def test_path1_barge_in_during_pre_eof_runway_flush_never_saves_unsynthesized_s2_to_sqlite(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Reproduces Sol R2 P1: if barge-in arrives while a pre-EOF runway flush is appending
    S2 on the worker thread, S2's TTS frame is suppressed AND SQLite MUST finalize ONLY S1
    with interrupted_reason='barge_in' (never persisting unsynthesized S1+S2)."""
    monkeypatch.setenv("THERAPY_DATA_DIR", str(tmp_path / "data"))
    monkeypatch.setenv(TTS_TAIL_COALESCE_ENV, "1")

    s1 = "Parece que voce carregou muitas cobrancas nessa semana."
    s2 = "Quando o dia termina sem respiro, a mente continua em alerta o tempo inteiro."
    s3 = "O que mais pesou hoje?"

    import threading

    s1_called = asyncio.Event()
    append_entered = threading.Event()
    append_release = threading.Event()

    def on_req(idx: int, _body: dict[str, Any]) -> None:
        if idx == 0:
            s1_called.set()

    recorder = _ElevenLabsRecorder(duration_s=0.50, on_request=on_req)
    tts = _make_elevenlabs_tts(monkeypatch, recorder, pacing_lead_s=0.35)
    store, session_id, streams = _seed_stream_store(tmp_path)

    real_append = streams.append

    def gated_append(active: Any, text: str) -> Any:
        append_entered.set()
        assert append_release.wait(5.0)
        return real_append(active, text)

    streams.append = gated_append  # type: ignore[method-assign]

    relay = pipeline.BotTextRelay(
        get_language=lambda: "pt",
        speech_boundary=tts.speech_boundary,
        reply_streams=streams,
    )
    capture = _AudioCapture()

    async def drive(worker: PipelineWorker) -> None:
        start = LLMFullResponseStartFrame()
        start.metadata[pipeline._REPLY_GENERATION] = 1
        await worker.queue_frames([start, LLMTextFrame(text=s1 + " " + s2[:12])])
        await asyncio.wait_for(s1_called.wait(), timeout=3.0)
        # Deliver S2 + start of S3, let pre-EOF runway flush trigger streams.append(S2)
        await worker.queue_frames([LLMTextFrame(text=s2[12:] + " " + s3[:6])])
        deadline = time.monotonic() + 3.0
        while not append_entered.is_set() and time.monotonic() < deadline:
            await asyncio.sleep(0.01)
        assert append_entered.is_set()
        # Fire barge-in BEFORE EOF while pre-EOF append is blocked on the worker thread!
        relay.note_stream_barge_in()
        await worker.queue_frames(
            [pipeline._BargeInInterruptionFrame(replies=frozenset())]
        )
        append_release.set()
        await asyncio.sleep(0.20)
        end = LLMFullResponseEndFrame()
        end.metadata[pipeline._REPLY_GENERATION] = 1
        await worker.queue_frames([end])
        await asyncio.sleep(0.15)
        await worker.queue_frame(EndFrame())

    _run(_run_pipeline([relay, tts, capture], drive))
    assert len(recorder.requests) == 1
    assert recorder.requests[0]["text"].strip() == s1
    asst = _assistant_turns(store, session_id)
    assert len(asst) == 1
    assert asst[0]["text"].strip() == s1
    assert asst[0]["interrupted_reason"] == "barge_in"


def test_path1_kokoro_primary_keeps_sentence_streaming_unchanged_even_with_flag_on(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """When speech_boundary is None (Kokoro primary), THERAPY_TTS_TAIL_COALESCE=1 must NOT alter
    Kokoro's sentence-by-sentence streaming."""
    monkeypatch.setenv("THERAPY_DATA_DIR", str(tmp_path / "data"))
    monkeypatch.setenv(TTS_TAIL_COALESCE_ENV, "1")

    s1 = "First sentence for Kokoro voice streaming check."
    s2 = "Second sentence should stream right away on Kokoro."
    s3 = "Short end?"

    _store, _session_id, streams = _seed_stream_store(tmp_path)
    pushed_texts: list[str] = []

    class _TextSink(FrameProcessor):
        def __init__(self) -> None:
            pipeline._initialize_frame_processor(self)

        async def process_frame(self, frame: Frame, direction: FrameDirection) -> None:
            await super().process_frame(frame, direction)
            if isinstance(frame, LLMTextFrame):
                pushed_texts.append(frame.text.strip())
            await self.push_frame(frame, direction)

    relay = pipeline.BotTextRelay(
        get_language=lambda: "en",
        speech_boundary=None,
        reply_streams=streams,
    )
    sink = _TextSink()

    async def drive(worker: PipelineWorker) -> None:
        start = LLMFullResponseStartFrame()
        start.metadata[pipeline._REPLY_GENERATION] = 1
        await worker.queue_frames(
            [
                start,
                LLMTextFrame(text=s1 + " " + s2[:8]),
            ]
        )
        deadline = time.monotonic() + 2.0
        while len(pushed_texts) < 1 and time.monotonic() < deadline:
            await asyncio.sleep(0.02)
        await worker.queue_frames([LLMTextFrame(text=s2[8:] + " " + s3[:6])])
        while len(pushed_texts) < 2 and time.monotonic() < deadline:
            await asyncio.sleep(0.02)
        await worker.queue_frames([LLMTextFrame(text=s3[6:])])
        end = LLMFullResponseEndFrame()
        end.metadata[pipeline._REPLY_GENERATION] = 1
        await worker.queue_frames([end])
        await asyncio.sleep(0.1)
        await worker.queue_frame(EndFrame())

    _run(_run_pipeline([relay, sink], drive))
    assert pushed_texts == [s1, s2, s3]


def test_path1_unreserved_stream_coalesces_and_flushes_at_eof(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """When BotTextRelay has no ReplyStreamPublisher (unreserved self._speaking),
    THERAPY_TTS_TAIL_COALESCE=1 still coalesces post-S1 sentences and flushes cleanly at EOF."""
    monkeypatch.setenv("THERAPY_DATA_DIR", str(tmp_path / "data"))
    monkeypatch.setenv(TTS_TAIL_COALESCE_ENV, "1")

    s1 = "Parece que voce carregou muitas cobrancas ao mesmo tempo nessa semana inteira."
    s2 = "Quando o dia termina sem um respiro, a mente continua em alerta."
    s3 = "O que mais pesou hoje?"

    pushed_texts: list[str] = []

    class _TextSink(FrameProcessor):
        def __init__(self) -> None:
            pipeline._initialize_frame_processor(self)

        async def process_frame(self, frame: Frame, direction: FrameDirection) -> None:
            await super().process_frame(frame, direction)
            if isinstance(frame, LLMTextFrame):
                pushed_texts.append(frame.text.strip())
            await self.push_frame(frame, direction)

    relay = pipeline.BotTextRelay(
        get_language=lambda: "pt",
        speech_boundary=pipeline.ElevenLabsStreamBoundary,
        reply_streams=None,
    )
    sink = _TextSink()

    async def drive(worker: PipelineWorker) -> None:
        start = LLMFullResponseStartFrame()
        await worker.queue_frames(
            [
                start,
                LLMTextFrame(text=s1 + " " + s2[:12]),
                LLMTextFrame(text=s2[12:] + " " + s3[:6]),
                LLMTextFrame(text=s3[6:]),
                LLMFullResponseEndFrame(),
            ]
        )
        deadline = time.monotonic() + 3.0
        while len(pushed_texts) < 2 and time.monotonic() < deadline:
            await asyncio.sleep(0.02)
        await worker.queue_frame(EndFrame())

    _run(_run_pipeline([relay, sink], drive))
    assert pushed_texts == [s1, f"{s2} {s3}"]
