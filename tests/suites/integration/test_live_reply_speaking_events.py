"""Live-speaking wire events emitted at first assistant PCM before archive completion.

Covers both buffered paced replies (where the canonical turn id is already
committed before first PCM, while `AssistantVoiceArchiver` holds `transcript`
for up to 20 s) and streamed replies (`active_reply_streams`, where the turn id
is not committed until the end of the reply), plus barge-in truncation and
uncommitted abort cleanup.
"""

from __future__ import annotations

import asyncio
import json
from collections.abc import Mapping
from contextlib import suppress
from pathlib import Path
from typing import cast

import pytest

pytest.importorskip("pipecat")

from pipecat.frames.frames import (
    EndFrame,
    Frame,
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

from tests.suites.integration.test_streaming_reply_pipeline import (
    _RATE,  # pyright: ignore[reportPrivateUsage]
    _S2_HEAD,  # pyright: ignore[reportPrivateUsage]
    _S2_REST,  # pyright: ignore[reportPrivateUsage]
    S1,
    _Heard,  # pyright: ignore[reportPrivateUsage]
    _Output,  # pyright: ignore[reportPrivateUsage]
    _pcm_for,  # pyright: ignore[reportPrivateUsage]
    _rig,  # pyright: ignore[reportPrivateUsage]
    _until,  # pyright: ignore[reportPrivateUsage]
)
from therapy.integrations.pipecat import pipeline
from therapy.memory.store import MemoryStore, track_display_delivery

pytestmark = pytest.mark.integration

DOWN = FrameDirection.DOWNSTREAM


class _PacedMultiChunkVoice(FrameProcessor):
    """Emits a first PCM chunk immediately, waits on a gate, then emits chunk 2 and stops."""

    def __init__(self, release_tail: asyncio.Event) -> None:
        pipeline._initialize_frame_processor(self)  # pyright: ignore[reportPrivateUsage]
        self._release_tail = release_tail
        self._context: str | None = None
        self._skip = False
        self._text = ""
        self.first_pcm_sent = asyncio.Event()

    async def process_frame(self, frame: Frame, direction: FrameDirection) -> None:
        await super().process_frame(frame, direction)
        if direction == DOWN:
            if isinstance(frame, LLMFullResponseStartFrame):
                self._skip = frame.skip_tts is True
                self._text = ""
            elif isinstance(frame, LLMTextFrame) and not self._skip and frame.skip_tts is not True:
                self._text += frame.text
                await self.push_frame(frame, direction)
                return
            elif isinstance(frame, LLMFullResponseEndFrame) and not self._skip and self._text:
                self._context = "paced-voice-1"
                chunk_a = _pcm_for(self._text + "-part-a")
                chunk_b = _pcm_for(self._text + "-part-b")
                await self.push_frame(TTSStartedFrame(context_id=self._context), direction)
                await self.push_frame(
                    TTSAudioRawFrame(
                        audio=chunk_a,
                        sample_rate=_RATE,
                        num_channels=1,
                        context_id=self._context,
                    ),
                    direction,
                )
                self.first_pcm_sent.set()
                await self._release_tail.wait()
                await self.push_frame(
                    TTSAudioRawFrame(
                        audio=chunk_b,
                        sample_rate=_RATE,
                        num_channels=1,
                        context_id=self._context,
                    ),
                    direction,
                )
                await self.push_frame(TTSStoppedFrame(context_id=self._context), direction)
                self._context = None
        await self.push_frame(frame, direction)


async def _run_pipeline(
    processors: list[FrameProcessor],
    drive: object,
) -> None:
    worker = PipelineWorker(
        Pipeline(processors),
        params=PipelineParams(),
        enable_rtvi=False,
    )
    runner = WorkerRunner(handle_sigint=False)
    await runner.add_workers(worker)
    running = asyncio.create_task(runner.run())
    try:
        await cast("asyncio.Future[None]", drive(worker))  # type: ignore[operator]
        await worker.queue_frame(EndFrame())
        await asyncio.wait_for(running, timeout=5.0)
    finally:
        if not running.done():
            await worker.cancel()
            with suppress(Exception):
                await running


def test_buffered_paced_reply_emits_reply_speaking_at_first_pcm_before_transcript(
    tmp_path: Path,
) -> None:
    """Buffered paced replies emit `reply_speaking` (start) at first PCM with the
    committed turn id, coalesced `reply_to_voice_turn_ids`, and zero draft text while
    `AssistantVoiceArchiver` still holds the canonical `transcript`."""
    store = MemoryStore(tmp_path)
    session_id = store.create_session()
    client_ids = ("c-buf-1", "c-buf-2", "c-buf-3")
    claims: dict[str, str] = {}
    for cid in client_ids:
        store.accept_voice_intake(session_id, cid, _pcm_for(cid), 16_000)
        [claim] = store.claim_pending_voice_intakes(
            session_id, claimant="paced-worker", limit=1, allow_behind_claims=dict(claims)
        )
        assert claim.claim_token is not None
        claims[cid] = claim.claim_token
        store.add_turn_once(
            session_id,
            "user",
            "voice",
            "en",
            f"Message {cid}",
            client_turn_id=cid,
            audio=_pcm_for(cid),
            voice_intake_claim=claim.claim_token,
        )

    reply_text = "I hear all three parts of what you shared, let us take them step by step."
    committed_id: list[int] = []

    def record(
        text: str,
        _recovery: object,
        _generation: int | None,
        _covered: tuple[int, ...],
        _safety: bool,
    ) -> pipeline.PersistedVoiceTurn:
        with track_display_delivery():
            write = store.commit_voice_reply(
                session_id, list(client_ids), claims, "voice", "en", text
            )
        assert write.verdict == "won"
        committed_id.append(write.turn_id)
        return pipeline.PersistedVoiceTurn(
            id=write.turn_id,
            session_id=session_id,
            expects_audio=True,
            text=text,
            language="en",
            audio_claim=claims[client_ids[0]],
            synthesis_id=f"paced-{write.turn_id}",
            client_turn_id=None,
            reply_to_voice_turn_ids=client_ids,
        )

    def persist(turn_id: int, _claim: str | None, pcm: bytes, rate: int) -> bool:
        return store.set_turn_audio(session_id, turn_id, pcm, rate)

    relay = pipeline.BotTextRelay(
        get_language=lambda: "en",
        recorder=record,
        may_stream=lambda: False,
        pc_id="pc-paced",
    )
    release_tail = asyncio.Event()
    voice = _PacedMultiChunkVoice(release_tail)
    archiver = pipeline.AssistantVoiceArchiver(persist=persist, text_hold_s=20.0)
    display = pipeline._OrderedAnswerDisplay(  # pyright: ignore[reportPrivateUsage]
        store, lambda: True, "pc-paced"
    )
    heard = _Heard()
    output = _Output(heard)
    archiver.bind_live_playout(output, lambda: display.generation)

    mid_flight_speaking: list[Mapping[str, object]] = []
    mid_flight_transcripts: list[Mapping[str, object]] = []
    mid_flight_playout: list[Mapping[str, object]] = []

    async def drive(worker: PipelineWorker) -> None:
        start = LLMFullResponseStartFrame()
        end = LLMFullResponseEndFrame()
        await worker.queue_frames([start, LLMTextFrame(text=reply_text), end])
        await asyncio.wait_for(voice.first_pcm_sent.wait(), timeout=3.0)
        await _until(
            lambda: bool(heard.messages("reply_speaking")),
            "reply_speaking start emitted before TTSStoppedFrame",
        )
        mid_flight_speaking.extend(heard.messages("reply_speaking"))
        mid_flight_transcripts.extend(heard.messages("transcript"))
        mid_flight_playout.extend(heard.messages("answer_playout"))
        release_tail.set()
        await _until(
            lambda: bool(heard.messages("transcript")),
            "canonical transcript released after archive",
        )

    asyncio.run(_run_pipeline([relay, voice, archiver, display, output], drive))

    assert len(committed_id) == 1
    turn_id = committed_id[0]

    assert mid_flight_transcripts == [], (
        "canonical transcript must still be held while TTS is mid-flight"
    )
    assert len(mid_flight_speaking) == 1, mid_flight_speaking
    start_msg = mid_flight_speaking[0]
    assert start_msg["type"] == "reply_speaking"
    assert start_msg["phase"] == "start"
    assert start_msg["session_id"] == session_id
    assert start_msg["owner_generation"] == display.generation
    assert start_msg["pc_id"] == "pc-paced"
    assert start_msg["id"] == turn_id
    assert start_msg["language"] == "en"
    assert start_msg["reply_to_voice_turn_ids"] == list(client_ids)
    assert isinstance(start_msg.get("execution_id"), str)
    assert start_msg["execution_id"]
    assert isinstance(start_msg.get("presentation_seq"), int)
    assert "text" not in start_msg
    assert reply_text not in json.dumps(start_msg)

    # answer_playout remains completely intact.
    assert any(
        m.get("phase") == "start" and m.get("answer_turn_id") == turn_id
        for m in mid_flight_playout
    )

    # Emitted only once across multiple PCM chunks, and never discarded on clean finish.
    all_speaking = heard.messages("reply_speaking")
    assert len(all_speaking) == 1, all_speaking

    transcripts = heard.messages("transcript")
    assert len(transcripts) == 1
    final_msg = transcripts[0]
    assert final_msg["id"] == turn_id
    assert final_msg["has_audio"] is True
    assert isinstance(final_msg.get("peaks"), str)
    assert final_msg["peaks"]
    assert isinstance(final_msg.get("audio_duration_ms"), int)
    assert cast(int, final_msg["audio_duration_ms"]) > 0
    assert final_msg["reply_to_voice_turn_ids"] == list(client_ids)
    assert isinstance(final_msg.get("display_token"), str)


def test_streamed_reply_emits_reply_speaking_at_first_s1_pcm_and_links_by_stream_id(
    tmp_path: Path,
) -> None:
    """Streamed replies emit `reply_speaking` (start) at first S1 PCM before commit
    (with `stream_id` and `reply_to_voice_turn_ids`, no `id`, zero draft text), and
    the canonical `transcript` carries the same `stream_id` when committed."""
    rig = _rig(tmp_path, may_stream=True)
    display = pipeline._OrderedAnswerDisplay(  # pyright: ignore[reportPrivateUsage]
        rig.store, lambda: True, "pc-stream"
    )

    def persist(turn_id: int, _claim: str | None, pcm: bytes, rate: int) -> bool:
        rig.archived.append((turn_id, _claim, pcm))
        return rig.store.set_turn_audio(rig.session_id, turn_id, pcm, rate)

    archiver = pipeline.AssistantVoiceArchiver(persist=persist, text_hold_s=20.0)
    output = _Output(rig.heard)
    archiver.bind_live_playout(output, lambda: display.generation)

    s1_speaking: list[Mapping[str, object]] = []
    s1_transcripts: list[Mapping[str, object]] = []

    async def drive(worker: PipelineWorker) -> None:
        start = LLMFullResponseStartFrame()
        start.metadata[pipeline._REPLY_GENERATION] = 1  # pyright: ignore[reportPrivateUsage]
        end = LLMFullResponseEndFrame()
        end.metadata[pipeline._REPLY_GENERATION] = 1  # pyright: ignore[reportPrivateUsage]
        await worker.queue_frames([start, LLMTextFrame(text=S1 + _S2_HEAD)])
        await asyncio.wait_for(rig.heard.first_audio.wait(), timeout=3.0)
        await _until(
            lambda: bool(rig.heard.messages("reply_speaking")),
            "reply_speaking start emitted on first S1 PCM",
        )
        s1_speaking.extend(rig.heard.messages("reply_speaking"))
        s1_transcripts.extend(rig.heard.messages("transcript"))
        await worker.queue_frames([LLMTextFrame(text=_S2_REST), end])
        await _until(
            lambda: bool(rig.heard.messages("transcript")),
            "canonical streamed transcript released",
        )

    asyncio.run(_run_pipeline([rig.relay, rig.voice, archiver, display, output], drive))

    assert s1_transcripts == [], "streamed reply must not send transcript before commit"
    assert len(s1_speaking) == 1
    start_msg = s1_speaking[0]
    assert start_msg["phase"] == "start"
    assert start_msg["session_id"] == rig.session_id
    assert start_msg["owner_generation"] == display.generation
    assert start_msg["pc_id"] == "pc-stream"
    assert "id" not in start_msg
    assert isinstance(start_msg.get("stream_id"), str)
    assert start_msg["stream_id"]
    assert start_msg["reply_to_voice_turn_ids"] == ["c-stream-1"]
    assert isinstance(start_msg.get("presentation_seq"), int)
    assert "text" not in start_msg
    assert S1.strip() not in json.dumps(start_msg)

    assert len(rig.heard.messages("reply_speaking")) == 1
    transcripts = rig.heard.messages("transcript")
    assert len(transcripts) == 1
    final_msg = transcripts[0]
    assert final_msg["stream_id"] == start_msg["stream_id"]
    assert isinstance(final_msg.get("id"), int)
    assert final_msg["has_audio"] is True
    assert isinstance(final_msg.get("peaks"), str)
    assert final_msg["peaks"]


def test_streamed_reply_barge_in_commits_truncated_transcript_with_matching_stream_id(
    tmp_path: Path,
) -> None:
    """When the user barges in after S1 starts speaking, the server commits truncated
    words with the same `stream_id` and does NOT emit `discarded: true`."""
    rig = _rig(tmp_path, may_stream=True)
    display = pipeline._OrderedAnswerDisplay(  # pyright: ignore[reportPrivateUsage]
        rig.store, lambda: True, "pc-stream"
    )
    archiver = pipeline.AssistantVoiceArchiver(
        persist=lambda _turn, _claim, _pcm, _rate: True, text_hold_s=20.0
    )
    output = _Output(rig.heard)
    archiver.bind_live_playout(output, lambda: display.generation)

    async def drive(worker: PipelineWorker) -> None:
        start = LLMFullResponseStartFrame()
        start.metadata[pipeline._REPLY_GENERATION] = 1  # pyright: ignore[reportPrivateUsage]
        await worker.queue_frames([start, LLMTextFrame(text=S1 + _S2_HEAD)])
        await asyncio.wait_for(rig.heard.first_audio.wait(), timeout=3.0)
        await _until(
            lambda: bool(rig.heard.messages("reply_speaking")),
            "reply_speaking start emitted",
        )
        await worker.queue_frame(
            pipeline._BargeInInterruptionFrame(replies=frozenset())  # pyright: ignore[reportPrivateUsage]
        )
        await _until(
            lambda: bool(rig.heard.messages("transcript")),
            "truncated barge-in transcript emitted",
        )

    asyncio.run(_run_pipeline([rig.relay, rig.voice, archiver, display, output], drive))

    speaking = rig.heard.messages("reply_speaking")
    assert len(speaking) == 1
    assert speaking[0]["phase"] == "start"
    transcripts = rig.heard.messages("transcript")
    assert len(transcripts) == 1
    assert transcripts[0]["stream_id"] == speaking[0]["stream_id"]
    assert transcripts[0].get("has_audio") is not True


def test_aborted_uncommitted_streamed_reply_emits_discarded_reply_speaking_end(
    tmp_path: Path,
) -> None:
    """If a live-speaking streamed reply is cancelled/discarded with zero committed
    turn (e.g. lease lost or finalize fails), the server emits `reply_speaking`
    `phase='end', discarded=True` so the client removes the transient bubble."""
    rig = _rig(tmp_path, may_stream=True)
    display = pipeline._OrderedAnswerDisplay(  # pyright: ignore[reportPrivateUsage]
        rig.store, lambda: True, "pc-stream"
    )
    archiver = pipeline.AssistantVoiceArchiver(
        persist=lambda _turn, _claim, _pcm, _rate: True, text_hold_s=20.0
    )
    output = _Output(rig.heard)
    archiver.bind_live_playout(output, lambda: display.generation)

    # Simulate another owner taking over / finalizing returning None so no turn commits.
    real_finalize = rig.relay._reply_streams.finalize  # type: ignore[union-attr]
    assert real_finalize is not None
    rig.relay._reply_streams.finalize = lambda *_args, **_kwargs: None  # type: ignore[union-attr,method-assign]

    async def drive(worker: PipelineWorker) -> None:
        start = LLMFullResponseStartFrame()
        start.metadata[pipeline._REPLY_GENERATION] = 1  # pyright: ignore[reportPrivateUsage]
        end = LLMFullResponseEndFrame()
        end.metadata[pipeline._REPLY_GENERATION] = 1  # pyright: ignore[reportPrivateUsage]
        await worker.queue_frames([start, LLMTextFrame(text=S1 + _S2_HEAD)])
        await asyncio.wait_for(rig.heard.first_audio.wait(), timeout=3.0)
        await _until(
            lambda: bool(rig.heard.messages("reply_speaking")),
            "reply_speaking start emitted",
        )
        await worker.queue_frame(end)
        await _until(
            lambda: any(
                m.get("phase") == "end" and m.get("discarded") is True
                for m in rig.heard.messages("reply_speaking")
            ),
            "reply_speaking end discarded emitted",
        )

    asyncio.run(_run_pipeline([rig.relay, rig.voice, archiver, display, output], drive))

    speaking = rig.heard.messages("reply_speaking")
    assert [m["phase"] for m in speaking] == ["start", "end"]
    assert speaking[1]["discarded"] is True
    assert speaking[1]["execution_id"] == speaking[0]["execution_id"]
    assert speaking[1]["stream_id"] == speaking[0]["stream_id"]
    assert rig.heard.messages("transcript") == []
