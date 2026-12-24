"""Guarded replies through the production relay, TTS, archive, and store."""

# pyright: reportPrivateUsage=false

from __future__ import annotations

import asyncio
import json
import os
import threading
import uuid
import wave
from collections.abc import AsyncIterator, Callable, Generator
from contextlib import aclosing, contextmanager
from pathlib import Path
from typing import Any, cast
from unittest.mock import patch

import httpx
import pytest
from pipecat.frames.frames import LLMContextFrame, LLMTextFrame
from pipecat.processors.frame_processor import FrameDirection

from tests.suites.integration import test_voice_turn_pipeline as scenario
from tests.suites.integration.test_streaming_reply_pipeline import (
    _assistant_turns,
    _pcm_for,
    _real_voice,
)
from therapy import extensions
from therapy.dialogue import policy_completion, responder
from therapy.dialogue.egress_gate import (
    EgressEvent,
    EgressHoldbackGate,
    ReleaseComplete,
)
from therapy.extensions import (
    AssistantTurnCommit,
    LLMRoute,
    ReplyDraft,
    ReplyPolicyContext,
    ReplyPolicyOverride,
    ReplyQualification,
    TTSRoute,
    TTSUsageReport,
    WorkerPolicy,
)
from therapy.integrations.pipecat import pipeline
from therapy.memory.store import MemoryStore
from therapy.speech.providers import ElevenLabsProvider
from therapy.speech.usage_spool import TTSUsageSpool

pytestmark = pytest.mark.integration
S1 = "I hear you."
S2 = "We can take this one small step at a time."
REGEN = "Take a moment to notice how you feel."
LONG_S1 = "I hear how heavy this week has been for you."
FALLBACK = "Let's try again in a moment."
PRE_S1_FALLBACKS = {"reject", "lexical", "timeout", "before_headers"}
UNVOICED_CLOSES = {"cancel", "floor", "during_reserve", "pending_barge_in", "before_playout"}
RESERVATION_DRIFT = {"closing_policy_changed", "reserve_prefix_aborted"}
SAFETY_DRIFT = {"safety_mid_tail", "safety_after_tail"}
REJECTED_TAIL_LANGUAGES = {
    "pinned_french": "Je comprends que cette situation soit très difficile pour vous.",
    "pinned_spanish": "Entiendo que esta situación te resulta muy difícil de afrontar.",
    "unpinned_french": "Je comprends que cette situation soit très difficile pour vous.",
    "unpinned_spanish": "Entiendo que esta situación te resulta muy difícil de afrontar.",
}


def _segmented_pcm(text: str) -> bytes:
    return _pcm_for(text) + b"\0\0" * 240 + _pcm_for(f"{text} next")


async def _until(test: Callable[[], object], *, timeout: float = 4) -> None:
    async with asyncio.timeout(timeout):
        while not test():
            await asyncio.sleep(0.005)


class _ReplyBody(httpx.AsyncByteStream):
    def __init__(self, opening: str, tail: str, resume: asyncio.Event) -> None:
        self.opening = opening
        self.tail = tail
        self.resume = resume
        self.closed = False

    async def __aiter__(self) -> AsyncIterator[bytes]:
        for index, text in enumerate((self.opening, self.tail)):
            if index:
                await self.resume.wait()
            yield (
                "data: " + json.dumps({
                    "id": "generation-test", "model": "vendor/model", "provider": "Backend",
                    "choices": [{"delta": {"content": text}}],
                }) + "\n\n"
            ).encode()
        yield b"data: [DONE]\n\n"

    async def aclose(self) -> None:
        self.closed = True


def _run_reply(
    monkeypatch: pytest.MonkeyPatch, data_dir: Path, *,
    mode: str, gate: str | None, early: bool, outcome: str = "complete",
    capture: str = "manual", expect_stream: bool | None = None,
) -> None:
    streaming = mode != "off" if expect_stream is None else expect_stream
    allow_tail = asyncio.Event()
    request_arrived = asyncio.Event()
    speech_requests: list[dict[str, Any]] = []
    before_segment = asyncio.Event()
    allow_segment = asyncio.Event()
    pending_cut = asyncio.Event()
    reserve_entered = threading.Event()
    allow_reserve = threading.Event()
    held_forever = asyncio.Event()
    retry_verified = asyncio.Event()
    release_retry = asyncio.Event()
    retry_held = asyncio.Event()
    route_policy_changed = False
    prefix_blocked = False
    safety_changed = False
    reservation_attempts = 0
    completions: list[ReleaseComplete] = []
    guard_exited = threading.Event()
    heard_credit: list[tuple[int, int | None]] = []
    committed_prefixes: list[str] = []
    prompts: list[list[dict[str, str]]] = []
    bodies: list[_ReplyBody] = []
    policy_contexts: list[ReplyPolicyContext] = []
    commits: list[AssistantTurnCommit] = []
    receipts: list[TTSUsageReport] = []
    store = MemoryStore(data_dir)
    client_turn = uuid.uuid4().hex
    next_turn = f"{client_turn}-next"
    opening = S1 if outcome == "short" else LONG_S1
    complete_tail = {
        "regen", "truncate", "barge_in", "tail_timeout", "tail_regen_error",
        "policy_changed", "safety_mid_tail",
    }
    tail = REJECTED_TAIL_LANGUAGES.get(outcome, S2 if outcome in complete_tail else S2.removesuffix("."))
    if outcome == "pinned_neutral":
        tail = "OK."
    if outcome == "barge_in":
        tail += " Where would you like to start?"
    retry_opening = "Take a moment to notice how you feel right now."
    retry_text = retry_opening + " We have time." if outcome == "retry_held" else REGEN
    if outcome in SAFETY_DRIFT | REJECTED_TAIL_LANGUAGES.keys() | {"tail_regen_error"}:
        real_run_gate = EgressHoldbackGate.run

        async def run_gate(self: EgressHoldbackGate) -> AsyncIterator[EgressEvent]:
            async with aclosing(real_run_gate(self)) as events:
                async for event in events:
                    if isinstance(event, ReleaseComplete):
                        completions.append(event)
                    yield event

        monkeypatch.setattr(EgressHoldbackGate, "run", run_gate)
    stale_session = store.create_session() if gate is None else None
    stale_memory = pipeline.MEMORY_MARKER + " Synthetic recalled detail."
    request_before_guard = pipeline._provider_request
    real_memory_guard = MemoryStore.hold_memory_revision_guard

    def add_memory_note(frame: LLMContextFrame, **kwargs: Any) -> LLMContextFrame:
        request = request_before_guard(frame, **kwargs)
        request.context.add_message({"role": "system", "content": stale_memory})
        return request

    @contextmanager
    def revoke_memory_at_handoff(self: MemoryStore) -> Generator[tuple[str, int, int] | None, None, None]:
        assert stale_session is not None
        assert self.delete_session(stale_session)
        with real_memory_guard(self) as revision:
            yield revision
        guard_exited.set()

    if gate is None:
        monkeypatch.setattr(pipeline, "_provider_request", add_memory_note)
        monkeypatch.setattr(MemoryStore, "hold_memory_revision_guard", revoke_memory_at_handoff)

    real_finalize = MemoryStore.finalize_reply_stream

    def finalize(self: MemoryStore, stream_id: str, **kwargs: Any) -> object:
        with self._connect() as connection:
            row = connection.execute(
                "SELECT committed_text FROM active_reply_streams WHERE stream_id = ?", (stream_id,),
            ).fetchone()
        if row is not None:
            committed_prefixes.append(row["committed_text"])
        return real_finalize(self, stream_id, **kwargs)

    monkeypatch.setattr(MemoryStore, "finalize_reply_stream", finalize)
    route = LLMRoute(
        "openrouter", "vendor/model", model_revision="vendor/model",
        api_key="test-key", base_url="https://gateway.invalid/v1",
        provider_tag="backend", retention_policy="zero_retention",
        route_stamp="chat:test",
    )
    speech_route = TTSRoute(
        "elevenlabs", api_key="test-key", route_stamp="speech:test",
        retention_policy="zero_retention", zero_retention_params={"enable_logging": False},
    )
    voice = _real_voice(monkeypatch, data_dir, "elevenlabs")
    monkeypatch.setenv("THERAPY_DATA_DIR", str(data_dir))
    async def speech_response(request: httpx.Request) -> httpx.Response:
        body = cast(dict[str, Any], json.loads(request.content))
        speech_requests.append(body)
        if outcome == "speech_error" and body["text"] == tail:
            return httpx.Response(500)
        if outcome in {"before_headers", "before_playout"} and body["text"] == opening:
            await held_forever.wait()
        return httpx.Response(
            200, content=_segmented_pcm(body["text"]),
            headers={"character-cost": "3", "request-id": str(len(speech_requests))},
        )

    speech = ElevenLabsProvider(
        "test-key", zero_retention_params=speech_route.zero_retention_params,
        transport=httpx.MockTransport(speech_response),
    )
    monkeypatch.setattr(voice.service, "_speech", speech)
    monkeypatch.setattr(voice.service, "_speech_route", speech_route)
    monkeypatch.setattr(voice.service, "_allow_local_fallback", True)

    def policy(context: ReplyPolicyContext) -> ReplyPolicyOverride | None:
        policy_contexts.append(context)
        if gate is None:
            return None
        return ReplyPolicyOverride(
            policy_revision="updated" if route_policy_changed else "stable", egress_gate_mode=cast(Any, gate),
            allow_speculative_tts=outcome not in {"before_playout", "after_playout"} and (
                context.attempt == 1 or outcome not in PRE_S1_FALLBACKS
            ),
            requires_draft_qualification=True, fallback_reply=FALLBACK, safety_action=safety_changed,
        )

    async def qualify(draft: ReplyDraft) -> ReplyQualification:
        if outcome in {"barge_in", "after_playout"}:
            await held_forever.wait()
        if outcome == "retry_held" and draft.attempt == 2:
            retry_verified.set()
            await release_retry.wait()
        approved = outcome not in {
            "regen", "truncate", "tail_timeout", "tail_regen_error", "retry_held",
            *PRE_S1_FALLBACKS, *RESERVATION_DRIFT,
        } or (outcome in {"regen", "retry_held", *RESERVATION_DRIFT} and draft.attempt == 2)
        return ReplyQualification(approved, safety_action=outcome == "safety")

    async def qualify_prefix(_: ReplyDraft) -> bool:
        if outcome in {"cancel", "floor", "timeout", "before_headers"}:
            await held_forever.wait()
        if outcome == "reject":
            await _until(lambda: any(report.disposition == "speculative" for report in receipts))
            return False
        return True

    def abort_prefix(_: ReplyPolicyContext, text: str) -> bool:
        return (outcome == "lexical" and (opening in text or REGEN in text)) or (
            prefix_blocked and opening in text
        )

    if outcome in {"timeout", "before_headers"}:
        monkeypatch.setattr(pipeline, "FOREGROUND_REPLY_FIRST_WORD_S", 0.7)
    if outcome in {"floor", "during_reserve"}:
        monkeypatch.setattr(pipeline, "USER_FLOOR_CONFIRMED_S", 0)
    if outcome == "closing_policy_changed":
        real_wait_closing = pipeline.BotTextRelay.wait_closing_stream

        async def wait_closing(self: pipeline.BotTextRelay) -> None:
            before_segment.set()
            await allow_segment.wait()
            await real_wait_closing(self)

        monkeypatch.setattr(pipeline.BotTextRelay, "wait_closing_stream", wait_closing)
    if outcome == "during_reserve" or outcome in RESERVATION_DRIFT:
        real_reserve = MemoryStore.reserve_reply_stream

        def reserve(self: MemoryStore, *args: Any, **kwargs: Any) -> object:
            nonlocal reservation_attempts
            reservation_attempts += 1
            if outcome != "closing_policy_changed":
                reserve_entered.set()
                assert allow_reserve.wait(4)
            return real_reserve(self, *args, **kwargs)

        monkeypatch.setattr(MemoryStore, "reserve_reply_stream", reserve)
    if outcome in {"pending_barge_in", "before_playout"}:
        real_cut = pipeline.BotTextRelay._cut_stream

        async def cut(self: pipeline.BotTextRelay, reason: str, direction: FrameDirection) -> None:
            await real_cut(self, reason, direction)
            if reason == "barge_in":
                pending_cut.set()

        monkeypatch.setattr(pipeline.BotTextRelay, "_cut_stream", cut)
    if outcome == "pending_barge_in":
        real_segment = pipeline.BotTextRelay._voice_gated_segment

        async def segment(
            self: pipeline.BotTextRelay, frame: LLMTextFrame, direction: FrameDirection,
        ) -> None:
            before_segment.set()
            await allow_segment.wait()
            await real_segment(self, frame, direction)

        monkeypatch.setattr(pipeline.BotTextRelay, "_voice_gated_segment", segment)
    if outcome == "tail_timeout":
        monkeypatch.setattr(pipeline, "_TAIL_REGEN_TIMEOUT_S", 0.1)
    if outcome == "tail_regen_error":
        monkeypatch.setattr(policy_completion, "ASK_AGAIN_FOR_S", 0.0)
    if outcome == "stream_deadline":
        monkeypatch.setattr(pipeline, "FOREGROUND_REPLY_NO_PROGRESS_S", 0.5)
    if outcome == "retry_held":
        real_hold = pipeline.FloorHoldPark.hold

        def hold(
            self: pipeline.FloorHoldPark, generation: int, staged: pipeline._StagedReply | None = None,
        ) -> pipeline._HeldReply:
            held = real_hold(self, generation, staged)
            if staged is not None:
                retry_held.set()
            return held

        monkeypatch.setattr(pipeline.FloorHoldPark, "hold", hold)
    if outcome == "barge_in":
        real_note = pipeline._StreamedBargeIns.note

        def note(
            self: pipeline._StreamedBargeIns, execution_id: str, turn_id: str,
            heard_ms: int, heard_words: int | None = None,
        ) -> None:
            heard_credit.append((heard_ms, heard_words))
            real_note(self, execution_id, turn_id, heard_ms, heard_words)

        monkeypatch.setattr(pipeline._StreamedBargeIns, "note", note)

    async def llm(_: httpx.AsyncHTTPTransport, request: httpx.Request) -> httpx.Response:
        body = cast(dict[str, Any], json.loads(request.content))
        if gate is None:
            # HandoffAwaitable signals the off-loop guard thread to release on
            # suspension without blocking the loop; wait for that thread to exit
            # the SQLite guard rather than racing its OS wakeup synchronously.
            assert await asyncio.to_thread(guard_exited.wait, 2.0)
            assert stale_memory not in str(body["messages"])
        prompts.append(body["messages"])
        if expect_stream is not None:
            assert bool(body.get("stream")) is expect_stream
        request_arrived.set()
        if outcome == "tail_regen_error" and len(prompts) == 2:
            raise RuntimeError("continuation failed")
        if not body.get("stream"):
            await allow_tail.wait()
            return httpx.Response(200, json={
                "model": "vendor/model", "provider": "Backend",
                "choices": [{"message": {"role": "assistant", "content": f"{opening} {tail}"}}],
            })
        # A word of lookahead confirms the boundary before we stall the stream.
        head, separator, rest = tail.partition(" ")
        first = opening + " " + head + separator
        stream = _ReplyBody(
            first if len(prompts) == 1 else retry_text,
            rest if len(prompts) == 1 else "",
            held_forever if outcome == "tail_timeout" and len(prompts) == 2 else allow_tail,
        )
        bodies.append(stream)
        return httpx.Response(200, stream=stream, headers={"content-type": "text/event-stream"})

    make_responder = responder.make_text_responder

    def real_responder(selected: LLMRoute | None = None) -> responder.TextResponder:
        with patch.dict(os.environ, {"THERAPY_TEST_MODE": "0"}):
            return make_responder(selected)

    monkeypatch.setenv("THERAPY_TEST_MODE", "1")
    monkeypatch.setenv("THERAPY_REPLY_STREAMING", mode)
    monkeypatch.setattr(responder, "make_text_responder", real_responder)
    monkeypatch.setattr(httpx.AsyncHTTPTransport, "handle_async_request", llm)
    monkeypatch.setattr(pipeline, "SmallWebRTCTransport", scenario._RecordingTransport)
    monkeypatch.setattr(pipeline, "_DeterministicTestTTS", lambda: voice.service)
    monkeypatch.setattr(extensions, "_worker_policies", (WorkerPolicy(
        resolve_llm=lambda _account, _purpose: route, reply_policy=policy,
        qualify_reply=qualify, qualify_reply_prefix=qualify_prefix, abort_draft_prefix=abort_prefix,
        is_route_current=lambda _account, _slot, _stamp: True,
        record_tts_usage=None if outcome == "no_usage_recorder" else receipts.append,
        on_assistant_turn_committed=commits.append,
    ),))
    scenario._simulate_stt_on_release(monkeypatch, "Can we talk?", recognizer="faster-whisper")
    played = b""

    async def drive(handler: scenario._AppMessageHandler, incoming: object) -> None:
        nonlocal played, route_policy_changed, prefix_blocked, safety_changed
        transport = cast(scenario._RecordingTransport, incoming)
        if outcome.startswith("pinned_"):
            await handler(transport, {"type": "reply_language", "language": "en"}, "test-client")
        await scenario._deliver_audio_turn(handler, transport, client_turn, capture_mode=capture)

        def no_stream() -> bool:
            return all(not store.active_reply_streams(str(row["id"])) for row in store.sessions())

        async def speak_over_reply() -> None:
            await handler(transport, {
                "type": "user_speaking", "active": True, "turn_id": next_turn,
                "seq": 1, "reason": "onset", "client_heard_ms": 90,
            }, "test-client")

        await asyncio.wait_for(request_arrived.wait(), timeout=4)
        if outcome in RESERVATION_DRIFT:
            if outcome == "closing_policy_changed":
                await asyncio.wait_for(before_segment.wait(), timeout=4)
                route_policy_changed = True
                allow_segment.set()
            else:
                try:
                    await _until(reserve_entered.is_set)
                    prefix_blocked = True
                finally:
                    allow_reserve.set()
            allow_tail.set()
            await _until(scenario._recorded_assistant_transcripts)
            played = b"".join(frame.audio for frame in transport.output_processor.tts_audio)
            assert no_stream()
            return
        if outcome in UNVOICED_CLOSES:
            if outcome == "pending_barge_in":
                await asyncio.wait_for(before_segment.wait(), timeout=4)
                assert not no_stream()
            elif outcome == "before_playout":
                await _until(lambda: speech_requests)
                assert not no_stream()
            else:
                await _until(lambda: any(report.disposition == "speculative" for report in receipts))
            assert transport.output_processor.tts_audio == []
            if outcome != "cancel":
                if outcome == "during_reserve":
                    await _until(reserve_entered.is_set)
                try:
                    await speak_over_reply()
                finally:
                    allow_reserve.set()
                try:
                    await _until(lambda: bodies[0].closed)
                    if outcome in {"pending_barge_in", "before_playout"}:
                        await asyncio.wait_for(pending_cut.wait(), timeout=4)
                    await _until(no_stream)
                finally:
                    if outcome == "before_playout":
                        held_forever.set()
                    allow_segment.set()
            return
        if outcome == "retry_held":
            await _until(lambda: speech_requests)
            allow_tail.set()
            await asyncio.wait_for(retry_verified.wait(), timeout=4)
            await speak_over_reply()
            release_retry.set()
            await asyncio.wait_for(retry_held.wait(), timeout=4)
            assert transport.output_processor.tts_audio == []
            assert no_stream()
            await handler(transport, {
                "type": "user_speaking", "active": False, "turn_id": next_turn,
                "seq": 2, "reason": "cancelled",
            }, "test-client")
            await _until(scenario._recorded_assistant_transcripts)
            played = b"".join(frame.audio for frame in transport.output_processor.tts_audio)
            return
        if outcome in PRE_S1_FALLBACKS:
            if outcome == "reject":
                allow_tail.set()
            if outcome == "lexical":
                await _until(lambda: len(bodies) == 2 and all(body.closed for body in bodies))
                assert not allow_tail.is_set()
            await _until(scenario._recorded_assistant_transcripts)
            assert no_stream()
            assert [body["text"] for body in speech_requests if body["text"] != FALLBACK] == (
                [opening] if outcome != "lexical" else []
            )
        else:
            try:
                if early:
                    await _until(lambda: transport.output_processor.tts_audio)
                    assert not allow_tail.is_set()
                    assert not bodies[0].closed
                    [session] = store.sessions()
                    [active] = store.active_reply_streams(str(session["id"]))
                    assert active.committed_text == opening
                else:
                    if outcome == "short":
                        assert not speech_requests
                    elif streaming:
                        await _until(lambda: speech_requests)
                    assert transport.output_processor.tts_audio == []
                    assert no_stream()
            finally:
                if outcome == "policy_changed":
                    route_policy_changed = True
                if outcome in SAFETY_DRIFT:
                    safety_changed = True
                if outcome != "stream_deadline":
                    allow_tail.set()
            if outcome == "barge_in":
                await _until(lambda: any(
                    report.disposition == "speculative" and report.provider_request_id == "2"
                    for report in receipts
                ))
                await asyncio.sleep(pipeline._BARGE_IN_PLAYOUT_LAG_MS / 1000 + 0.02)
                await speak_over_reply()
            if outcome == "after_playout":
                await _until(
                    lambda: b"".join(frame.audio for frame in transport.output_processor.tts_audio)
                    == _segmented_pcm(opening),
                )
                await speak_over_reply()
            await _until(scenario._recorded_assistant_transcripts)
        played = b"".join(frame.audio for frame in transport.output_processor.tts_audio)

    scenario._run_bot_with_delivery(monkeypatch, drive)
    [session] = store.sessions()
    sid = str(session["id"])
    assert store.active_reply_streams(sid) == []
    assert all(body.closed for body in bodies)
    assert TTSUsageSpool(data_dir).read_pending() == []
    if outcome in RESERVATION_DRIFT:
        assert reservation_attempts == (1 if outcome == "reserve_prefix_aborted" else 0)
        assert committed_prefixes == []
        assert [row["text"] for row in _assistant_turns(store, sid)] == [REGEN]
        assert played == _segmented_pcm(REGEN)
        assert [report.disposition for report in receipts if report.provider_request_id == "1"] == [
            "speculative", "speculative_discarded",
        ]
        return
    if outcome in UNVOICED_CLOSES:
        assert _assistant_turns(store, sid) == []
        assert scenario._recorded_assistant_transcripts() == []
        assert scenario._RecordingTransport.current is not None
        assert scenario._RecordingTransport.current.output_processor.tts_audio == []
    else:
        [reply] = _assistant_turns(store, sid)
        [transcript] = cast(list[dict[str, object]], scenario._recorded_assistant_transcripts())
        archive = store.turn_audio_path(sid, reply["id"])
        if outcome in {"barge_in", "after_playout", "speech_error", "stream_deadline", "tail_regen_error"}:
            assert archive is None
            assert voice.synthesis.requests == []
            assert played == _segmented_pcm(opening)
            if outcome == "barge_in":
                assert (reply["text"], reply["interrupted_reason"]) == (opening, "barge_in")
                assert heard_credit == [(90, len(opening.split()))]
            elif outcome == "after_playout":
                assert (reply["text"], reply["interrupted_reason"]) == (opening, "barge_in")
            elif outcome == "tail_regen_error":
                [completion] = completions
                assert completion.reason == "tail_regen_failed"
                assert (reply["text"], reply["interrupted_reason"]) == (opening, "error")
            elif outcome == "stream_deadline":
                assert (reply["text"], reply["interrupted_reason"]) == (opening, "deadline")
    if outcome in UNVOICED_CLOSES | PRE_S1_FALLBACKS | {"barge_in"}:
        speculative_id = "2" if outcome == "barge_in" else "1"
        attempt = [
            report for report in receipts
            if report.provider_request_id == speculative_id and report.disposition.startswith("speculative")
        ]
        if outcome in {"lexical", "before_headers"}:
            assert attempt == []
        elif outcome not in {"pending_barge_in", "before_playout"}:
            assert [report.disposition for report in attempt] == ["speculative", "speculative_discarded"]
            assert attempt[0].attempt_id == attempt[1].attempt_id
        if outcome in PRE_S1_FALLBACKS:
            assert [row["text"] for row in _assistant_turns(store, sid)] == [FALLBACK]
            assert played == _segmented_pcm(FALLBACK)
        return
    if outcome in {"speech_error", "stream_deadline", "tail_regen_error", "after_playout"}:
        return
    [reply] = _assistant_turns(store, sid)
    [transcript] = cast(list[dict[str, object]], scenario._recorded_assistant_transcripts())
    archive = store.turn_audio_path(sid, reply["id"])
    assert archive is not None
    with wave.open(str(archive), "rb") as audio:
        assert audio.readframes(audio.getnframes()) == played
    assert reply["interrupted_reason"] is None
    if outcome == "retry_held":
        assert any(ctx.attempt == 2 for ctx in policy_contexts)
        assert reply["text"] == transcript["text"] == retry_text
        assert played == _segmented_pcm(retry_text)
        assert committed_prefixes == []
        assert [body["text"] for body in speech_requests] == [opening, retry_opening, retry_text]
        assert [report.disposition for report in receipts if report.provider_request_id == "2"] == [
            "speculative", "speculative_discarded",
        ]
        return
    truncated = outcome in {
        "truncate", "tail_timeout", "policy_changed", *SAFETY_DRIFT, *REJECTED_TAIL_LANGUAGES,
    }
    expected_tail = REGEN if outcome == "regen" else tail
    expected_text = opening if truncated else f"{opening} {expected_tail}"
    assert reply["text"] == transcript["text"] == expected_text
    if outcome == "short":
        assert [body["text"] for body in speech_requests] == [expected_text]
        assert played == _segmented_pcm(expected_text)
    elif streaming:
        assert played == _segmented_pcm(opening) + (
            b"" if truncated else _segmented_pcm(expected_tail)
        )
        assert committed_prefixes == ([expected_text] if early else [])
        if outcome in {"complete", "safety"}:
            assert len(speech_requests) == 2
        assert sum(body["text"] == opening for body in speech_requests) == 1
        onward = [body for body in speech_requests if body["text"] == expected_tail]
        if not truncated:
            [last] = onward
            assert last.get("previous_text") == opening
            assert "next_text" not in last
    if outcome == "regen":
        assert any(ctx.attempt == 2 and ctx.continuation_prefix == opening for ctx in policy_contexts)
        assert prompts[-1][-1]["role"] == "user"
        assert prompts[-1][0]["role"] == "system"
        assert opening in prompts[-1][0]["content"]
    if outcome in REJECTED_TAIL_LANGUAGES:
        assert [body["text"] for body in speech_requests] == [opening]
        assert voice.synthesis.requests == []
    if outcome in SAFETY_DRIFT | REJECTED_TAIL_LANGUAGES.keys():
        [completion] = completions
        assert (completion.text, completion.truncated, completion.reason, completion.safety_action) == (
            opening, True, "policy_changed", outcome in SAFETY_DRIFT,
        )
    if outcome in SAFETY_DRIFT:
        with store._connect() as connection:
            committed = connection.execute(
                "SELECT safety_action FROM assistant_commit_outbox WHERE turn_id = ?", (reply["id"],),
            ).fetchone()
        assert committed is not None
        assert committed["safety_action"] == 1
    assert commits[-1].safety_action is (outcome in {"safety", *SAFETY_DRIFT})
    assert transcript.get("safety_action", False) is (outcome in {"safety", *SAFETY_DRIFT})
    if gate is not None and streaming and outcome != "no_usage_recorder":
        first_attempt = next(report.attempt_id for report in receipts if report.disposition == "speculative")
        assert {report.disposition for report in receipts if report.attempt_id == first_attempt} == {
            "speculative", "speculative_delivered",
        }


@pytest.mark.parametrize(
    ("mode", "gate", "early", "outcome"),
    [
        ("off", "prefix_g2", False, "complete"),
        ("on", "whole", False, "complete"),
        ("on", None, True, "complete"),
        ("on", "prefix_g2", True, "complete"),
        ("on", "prefix_g2", False, "short"),
        ("on", "prefix_g2", True, "speech_error"),
        ("on", "prefix_g2", True, "regen"),
        ("on", "prefix_g2", True, "truncate"),
        ("on", "prefix_g2", True, "tail_timeout"),
        ("on", "prefix_g2", True, "policy_changed"),
        ("on", "prefix_g2", True, "stream_deadline"),
        ("on", "whole", False, "retry_held"),
        ("on", "prefix_g2", True, "safety"),
        ("on", "prefix_g2", True, "tail_regen_error"),
        ("on", "prefix_g2", True, "after_playout"),
        ("on", "prefix_g2", True, "no_usage_recorder"),
        *[("on", "prefix_g2", False, outcome) for outcome in sorted(RESERVATION_DRIFT)],
        *[("on", "prefix_g2", True, outcome) for outcome in sorted(SAFETY_DRIFT)],
        *[("on", "prefix_g2", True, outcome) for outcome in REJECTED_TAIL_LANGUAGES],
        ("on", "prefix_g2", True, "pinned_neutral"),
    ],
)
def test_guarded_voice_reply(
    monkeypatch: pytest.MonkeyPatch, data_dir: Path,
    mode: str, gate: str | None, early: bool, outcome: str,
) -> None:
    _run_reply(monkeypatch, data_dir, mode=mode, gate=gate, early=early, outcome=outcome)


@pytest.mark.parametrize(
    ("account", "mode", "early"),
    [
        ("acct_owner", "ptt", True),
        ("acct_member", "ptt", True),
        ("acct_owner_test", "ptt", False),
        ("default", "ptt", False),
        ("acct_owner", "off", False),
    ],
)
def test_guarded_hands_free_streams_only_for_selected_accounts(
    monkeypatch: pytest.MonkeyPatch, data_dir: Path, account: str, mode: str, early: bool,
) -> None:
    monkeypatch.setenv("THERAPY_HANDS_FREE_STREAMING_ACCOUNTS", "acct_owner, acct_member,default,")
    def owner(_root: Path) -> str:
        return account

    monkeypatch.setattr("therapy.lifecycle.account_for_root", owner)
    timings: list[str] = []
    emit = pipeline.emit_event

    def record(name: str, **fields: Any) -> None:
        if name == "voice.reply_timing":
            timings.append(fields["streaming_mode"])
        emit(name, **fields)

    monkeypatch.setattr(pipeline, "emit_event", record)
    _run_reply(
        monkeypatch, data_dir, mode=mode, capture="hands_free", gate="prefix_g2",
        early=early, expect_stream=early,
    )
    assert set(timings) == {"on" if early else mode}


@pytest.mark.parametrize("outcome", ["pending_barge_in", "barge_in"])
def test_selected_hands_free_respects_speech_before_and_during_playout(
    monkeypatch: pytest.MonkeyPatch, data_dir: Path, outcome: str,
) -> None:
    monkeypatch.setenv("THERAPY_HANDS_FREE_STREAMING_ACCOUNTS", "acct_owner")
    def owner(_root: Path) -> str:
        return "acct_owner"

    monkeypatch.setattr("therapy.lifecycle.account_for_root", owner)
    _run_reply(
        monkeypatch, data_dir, mode="ptt", capture="hands_free", gate="prefix_g2",
        early=outcome == "barge_in", outcome=outcome, expect_stream=True,
    )


@pytest.mark.parametrize(
    "outcome", sorted(UNVOICED_CLOSES | PRE_S1_FALLBACKS | {"barge_in"}),
)
def test_unreleased_voice_stays_private(
    monkeypatch: pytest.MonkeyPatch, data_dir: Path, outcome: str,
) -> None:
    _run_reply(
        monkeypatch, data_dir, mode="on", gate="prefix_g2",
        early=outcome == "barge_in", outcome=outcome,
    )


def test_barge_in_during_unheard_gated_stream_finalization_withdraws_without_committing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """When model EOF marks a gated stream closed and starts store finalization before any
    audio has played, a barge-in during that pending commit must withdraw the unheard
    opening instead of finalizing it into `turns`."""
    from pipecat.frames.frames import Frame

    from tests.suites.integration.test_streaming_reply_pipeline import (
        DOWN,
        _end,
        _rig,
        _start,
    )

    ended: list[tuple[int, bool]] = []
    rig = _rig(tmp_path, reply_ended=lambda gen, ok: ended.append((gen, ok)))

    def _no_audio(_execution_id: str) -> bool:
        return False

    rig.relay._stream_played_audio = _no_audio

    pushed: list[Frame] = []

    async def capture(frame: Frame, direction: FrameDirection = DOWN) -> None:
        del direction
        pushed.append(frame)

    monkeypatch.setattr(rig.relay, "push_frame", capture)

    finalize_entered = threading.Event()
    allow_finalize = threading.Event()
    real_finalize_stream = rig.relay._finalize_stream

    def gated_finalize_stream(
        stream: pipeline._ReplyStreamHandle,
        final_text: str | None,
        reason: str | None,
    ) -> pipeline.PersistedVoiceTurn | None:
        finalize_entered.set()
        assert allow_finalize.wait(timeout=5.0)
        return real_finalize_stream(stream, final_text, reason)

    monkeypatch.setattr(rig.relay, "_finalize_stream", gated_finalize_stream)

    async def drive() -> None:
        start = _start()
        start.metadata[pipeline._GATED_STREAM] = True
        start.metadata[pipeline._GUARDED_REPLY_KEY] = "k1"
        handle = await rig.relay.reserve_gated_stream(
            generation=1, opening=S1, language="en", start=start, current=lambda: True,
        )
        assert handle is not None
        start.metadata[pipeline._GATED_STREAM_HANDLE] = handle
        start.metadata[pipeline._GATED_LANGUAGE] = "en"
        await rig.relay.process_frame(start, DOWN)
        seg = LLMTextFrame(text=S1)
        seg.metadata[pipeline._GATED_SEGMENT] = True
        seg.metadata[pipeline._GATED_PRECOMMITTED] = True
        await rig.relay.process_frame(seg, DOWN)

        end = _end()
        end.metadata[pipeline._GUARDED_REPLY_KEY] = "k1"
        end.metadata[pipeline._STREAM_FINAL_TEXT] = S1
        end_task = asyncio.create_task(rig.relay.process_frame(end, DOWN))
        try:
            await asyncio.to_thread(finalize_entered.wait, 5.0)
            assert handle.closed is True
            assert handle.closing is not None
            barge_task = asyncio.create_task(
                rig.relay.process_frame(pipeline._BargeInInterruptionFrame(), DOWN)
            )
            await asyncio.sleep(0.05)
        finally:
            allow_finalize.set()
        await asyncio.gather(end_task, barge_task)

    asyncio.run(drive())
    assert rig.store.active_reply_streams(rig.session_id) == []
    assert _assistant_turns(rig.store, rig.session_id) == []
    assert ended == [(1, False)]
    assert any(isinstance(frame, pipeline._CancelSynthesisFrame) for frame in pushed)
