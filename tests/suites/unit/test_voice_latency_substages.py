# pyright: reportPrivateUsage=false
"""Turn-correlated measurements as exported by the broad JSON logger."""

from __future__ import annotations

import asyncio
import json
import logging
from collections.abc import AsyncGenerator, AsyncIterator, Awaitable, Callable
from contextlib import asynccontextmanager
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast
from unittest.mock import AsyncMock, Mock

import httpx
import pytest
from pipecat.frames.frames import (
    Frame,
    LLMContextFrame,
    LLMFullResponseEndFrame,
    LLMFullResponseStartFrame,
    LLMTextFrame,
    SpeechControlParamsFrame,
    TTSAudioRawFrame,
)
from pipecat.processors.aggregators.llm_context import LLMContext
from pipecat.processors.frame_processor import FrameDirection, FrameProcessor

from tests.utils.scribe_server import scribe_server
from therapy.dialogue import llm_transport, policy_completion, responder
from therapy.dialogue.dispatch import QualifiedReply, ReplyDispatch
from therapy.dialogue.egress_gate import (
    EgressHoldbackGate,
    GateRuntimeState,
    ReleaseSegment,
    SpeculativeTTSRequest,
)
from therapy.extensions import (
    LLMRoute,
    ReplyDraft,
    ReplyPolicyContext,
    ReplyPolicyOverride,
    ReplyQualification,
    WorkerPolicy,
)
from therapy.integrations.pipecat import pipeline
from therapy.observability.logging import (
    BROAD_LOGGER_NAME,
    BroadAttributeAllowlist,
    BroadJsonFormatter,
    emit_event,
)
from therapy.speech import providers, scribe

pytestmark = pytest.mark.unit

TURN = "fe0f87ad-f4d6-444c-8142-bcc48ef3e31b"
OTHER = "dc7d144b-c41d-4900-8e49-930f45b2c884"
CANARY = "private-words-and-keys"
DOWN = FrameDirection.DOWNSTREAM


@pytest.fixture
def events(caplog: pytest.LogCaptureFixture) -> Callable[[str], list[dict[str, Any]]]:
    caplog.set_level(logging.INFO, logger=BROAD_LOGGER_NAME)
    formatter = BroadJsonFormatter()

    def read(name: str = "voice.reply_timing") -> list[dict[str, Any]]:
        lines = [formatter.format(r) for r in caplog.records if r.getMessage() == name]
        assert CANARY not in repr(lines)
        return [json.loads(line) for line in lines]

    return read


async def _reply(work: Callable[[], Awaitable[None]], *, whole: bool = False) -> None:
    finalizer = pipeline._ForegroundReplyFinalizer(FrameProcessor(), lambda: "en")
    finalizer.push_frame = AsyncMock()
    fallback = QualifiedReply("fallback"), None

    async def generate(_deadline: float) -> tuple[QualifiedReply, None]:
        await work()
        return fallback

    async def stream(_deadline: float) -> AsyncGenerator[pipeline._GuardedStreamEvent, None]:
        await work()
        yield pipeline._GuardedStreamEnd("answer", hold_whole=True)

    guarded = pipeline._GuardedVoiceReply(generate, lambda: fallback, None if whole else stream)
    deadline = pipeline._ForegroundReplyDeadline(
        finalizer, reconcile=AsyncMock(), guarded_provider=AsyncMock(return_value=guarded),
    )
    frame = LLMContextFrame(context=LLMContext())
    frame.metadata["therapy.client_turn_ids"] = (TURN,)
    frame.metadata[pipeline._REPLY_CAPTURE_MODE] = "manual"
    try:
        await deadline.process_frame(frame, DOWN)
        assert finalizer._guarded_task is not None
        await finalizer._guarded_task
    finally:
        await finalizer.close()


def test_anthropic_provider_tokens_precede_gate_and_carry_only_timing(
    monkeypatch: pytest.MonkeyPatch, events: Any,
) -> None:
    now = 100.0
    monkeypatch.setattr(pipeline, "time", SimpleNamespace(monotonic=lambda: now))

    class Stream(httpx.AsyncByteStream):
        async def __aiter__(self) -> AsyncIterator[bytes]:
            nonlocal now
            for index, event in enumerate([
                {"type": "message_start", "message": {"model": "model"}},
                {"type": "content_block_start", "index": 0, "content_block": {"type": "thinking"}},
                {"type": "content_block_delta", "index": 0, "delta": {"type": "thinking_delta", "thinking": ""}},
                *[{"type": "content_block_delta", "index": 0, "delta": {"type": "thinking_delta", "thinking": CANARY}}] * 2,
                {"type": "content_block_start", "index": 1, "content_block": {"type": "text", "text": ""}},
                *[{"type": "content_block_delta", "index": 1, "delta": {"type": "text_delta", "text": CANARY}}] * 2,
                {"type": "message_stop"},
            ], 1):
                now = 100 + index / 100
                yield f"data: {json.dumps(event)}\n\n".encode()

    received: list[str] = []

    async def work() -> None:
        async for delta in policy_completion.stream_anthropic_sse_response(
            httpx.Response(200, stream=Stream()), "https://example.org", {},
            expected_model="model", route=None,
        ):
            received.append(delta)

    asyncio.run(_reply(work))
    assert received == [CANARY, CANARY]
    rows = events()
    assert [(r["stage"], r.get("duration_ms")) for r in rows] == [
        ("llm_message_start", 10), ("llm_first_thinking", 40), ("llm_first_text", 70),
        ("qualifier_done", 90),
    ]
    assert all(r["turn_id"] == TURN and r["path"] == "gated" and r["capture_mode"] == "manual" for r in rows)


def test_native_provider_and_downstream_ttft_keep_the_same_turn(
    monkeypatch: pytest.MonkeyPatch, events: Any,
) -> None:
    monkeypatch.delenv("THERAPY_TEST_MODE", raising=False)

    async def run() -> None:
        provider = cast(Any, pipeline.make_llm_service(LLMRoute("anthropic", "model", api_key=CANARY)))
        finalizer = pipeline._ForegroundReplyFinalizer(provider, lambda: "en")
        relay = pipeline.BotTextRelay(lambda: "en", may_stream=lambda: False)
        deadline = pipeline._ForegroundReplyDeadline(finalizer, reconcile=AsyncMock())
        deadline.push_frame = AsyncMock()
        frame = LLMContextFrame(context=LLMContext())
        frame.metadata["therapy.client_turn_ids"] = (TURN,)

        async def stream() -> AsyncIterator[object]:
            yield SimpleNamespace(type="message_start")
            for delta in [SimpleNamespace(type="thinking_delta", thinking=CANARY),
                          SimpleNamespace(type="text_delta", text=CANARY)]:
                yield SimpleNamespace(type="content_block_delta", delta=delta)
                yield SimpleNamespace(type="content_block_delta", delta=delta)

        try:
            await deadline.process_frame(frame, DOWN)
            await provider._call_event_handler("on_before_process_frame", frame)
            raw = await provider._open_message_stream(AsyncMock(return_value=stream()), {})
            assert len([e async for e in raw]) == 5
            await relay.process_frame(finalizer.stamped_start(LLMFullResponseStartFrame()), DOWN)
            await relay.process_frame(LLMTextFrame(CANARY), DOWN)
        finally:
            await finalizer.close()
            await provider._client.close()

    asyncio.run(run())
    rows = events()
    assert [r["stage"] for r in rows] == [
        "llm_message_start", "llm_first_thinking", "llm_first_text", "llm_ttft",
    ]
    assert all(r["turn_id"] == TURN and r["path"] == "native" for r in rows)


def test_fresh_then_reused_llm_connection(monkeypatch: pytest.MonkeyPatch, events: Any) -> None:
    monkeypatch.setattr(responder, "llm_key", Mock(return_value=CANARY))
    body = json.dumps({"content": [{"type": "text", "text": CANARY}]}).encode()

    async def serve(reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        try:
            while await reader.readline():
                size = 0
                while (header := await reader.readline()) not in (b"", b"\r\n"):
                    if header.lower().startswith(b"content-length:"):
                        size = int(header.split(b":")[1])
                await reader.readexactly(size)
                writer.write(b"HTTP/1.1 200 OK\r\nContent-Type: application/json\r\n"
                             + f"Content-Length: {len(body)}\r\n\r\n".encode() + body)
                await writer.drain()
        finally:
            writer.close()

    answers: list[str] = []

    async def work() -> None:
        async with await asyncio.start_server(serve, "127.0.0.1", 0) as server, llm_transport._new_client() as http:
            base = f"http://127.0.0.1:{server.sockets[0].getsockname()[1]}"
            for _ in range(2):
                await http.post(f"{base}/{CANARY}")
            direct = responder._AnthropicResponder("model")
            direct._endpoint = f"{base}/v1/messages"
            answers.append(await direct.complete_messages([{"role": "user", "content": CANARY}]))

    asyncio.run(_reply(work, whole=True))
    assert answers == [CANARY]
    rows = [r for r in events() if r["stage"].startswith("llm_")]
    assert [r["stage"] for r in rows] == ["llm_request_sent", "llm_headers"] * 3
    assert [r["llm_connection_reused"] for r in rows if r["stage"] == "llm_headers"] == [False, True, False]
    assert all(r["turn_id"] == TURN and r["path"] == "whole" for r in rows)


def test_native_grouped_opening_held_to_eof_keeps_the_original_clock_and_members(
    monkeypatch: pytest.MonkeyPatch, events: Any,
) -> None:
    now = 0.0
    monkeypatch.setattr(pipeline, "time", SimpleNamespace(monotonic=lambda: now, time_ns=lambda: 1))

    async def run() -> None:
        nonlocal now
        clock = pipeline.TurnClock()
        clock.start()
        now += 0.5
        finalizer = pipeline._ForegroundReplyFinalizer(FrameProcessor(), lambda: "en")
        deadline = pipeline._ForegroundReplyDeadline(finalizer, reconcile=AsyncMock(), clock=clock)
        deadline.push_frame = AsyncMock()
        frame = LLMContextFrame(context=LLMContext())
        frame.metadata["therapy.client_turn_ids"] = (TURN, OTHER)
        relay = pipeline.BotTextRelay(
            lambda: "en", reply_streams=Mock(), speech_boundary=pipeline.ElevenLabsStreamBoundary,
        )
        relay.push_frame = AsyncMock()
        monitor = pipeline.TTFAMonitor()
        monitor.push_frame = AsyncMock()
        try:
            await deadline.process_frame(frame, DOWN)
            start = finalizer.stamped_start(LLMFullResponseStartFrame())
            clock.abandon()
            now += 0.25
            await relay.process_frame(start, DOWN)
            await relay.process_frame(LLMTextFrame("Oh. Yes. Tell me more about it."), DOWN)
            await relay.process_frame(LLMFullResponseEndFrame(), DOWN)
            await monitor.process_frame(start, DOWN)
            pcm = TTSAudioRawFrame(b"ab", 24000, 1)
            pcm.metadata[pipeline._EXECUTION_ID] = start.metadata[pipeline._EXECUTION_ID]
            pcm.metadata["therapy.client_turn_ids"] = (TURN, OTHER)
            await monitor.process_frame(pcm, DOWN)
        finally:
            await finalizer.close()

    asyncio.run(run())
    rows = events()
    assert [r["stage"] for r in rows] == ["llm_ttft", "s1_grouping", "hold_whole_eof", "first_pcm_sent"]
    assert all(r["turn_ids"] == f"{TURN},{OTHER}" and r["path"] == "native" for r in rows)
    assert all(r["duration_ms"] == 750 for r in rows)


@pytest.mark.parametrize("short", [True, False])
def test_elevenlabs_grouping_eof_and_opening_release(
    short: bool, monkeypatch: pytest.MonkeyPatch, events: Any,
) -> None:
    parts = (
        ["Oh.", " Yes.", " That was difficult."] if short else
        ["It sounds like you had a particularly difficult day.", " What happened next?", " I am here."]
    )
    spoken: list[str] = []

    async def qualify(_draft: ReplyDraft) -> bool:
        return True

    async def stream(_dispatch: ReplyDispatch) -> AsyncIterator[str]:
        for part in parts:
            yield part

    async def chunks(*_args: object, **_kwargs: object) -> AsyncIterator[bytes]:
        yield b""
        yield b"ab"
        yield b"cd"

    provider = providers.ElevenLabsProvider(CANARY)
    monkeypatch.setattr(provider, "synthesize_stream", chunks)
    voice = SimpleNamespace(
        _speech=provider, _speech_route=None, _speech_account=None, _persona=None,
        tts_is_zdr_or_local=Mock(return_value=True), _speculative_speed=AsyncMock(return_value=1.0),
        runtime_voice_tag=Mock(return_value="v"),
    )

    async def synthesize(request: SpeculativeTTSRequest) -> bytes | None:
        pcm = await pipeline._SharedVoiceKokoroTTSService.synthesize_speculative_pcm(
            cast(Any, voice), request, lambda _: None,
        )
        return pcm.audio if pcm is not None else None

    dispatch = ReplyDispatch(
        ReplyPolicyContext(
            account_id="test", session_id=OTHER, locale="en", country=None,
            style="standard", style_user_set=False, user_text=CANARY, capture_mode="manual",
        ),
        ReplyPolicyOverride(policy_revision="rev", egress_gate_mode="prefix_g2",
                            requires_draft_qualification=True, allow_speculative_tts=True),
        (WorkerPolicy(qualify_reply=qualify, qualify_reply_prefix=qualify),),
    )

    async def work() -> None:
        gate = EgressHoldbackGate(
            dispatch=dispatch, stream_attempt=stream, refresh=lambda: dispatch,
            check_runtime=lambda: GateRuntimeState("v", "en", "route", "rev"),
            speech_boundary=pipeline.ElevenLabsStreamBoundary, confirm_release=lambda _text, _index: True,
            synthesize_speculative=synthesize, tts_is_zdr_or_local=True,
            deadline=asyncio.get_running_loop().time() + 5,
        )
        async for event in gate.run():
            if isinstance(event, ReleaseSegment):
                spoken.append(event.text)

    asyncio.run(_reply(work))
    assert " ".join(spoken) == "".join(parts)
    stages = [r["stage"] for r in events() if r["stage"] != "qualifier_done"]
    if short:
        assert stages == ["s1_grouping", "hold_whole_eof", "spec_tts_first_chunk", "spec_tts_done"]
    else:
        assert stages == ["s1_boundary_cut", "spec_tts_first_chunk", "spec_tts_done",
                          "prefix_qual_done", "confirm_release_done"]


def test_scribe_batch_times_all_windows_and_authorizations(events: Any) -> None:
    now = 10.0

    async def authorize(_commit: bool) -> None:
        nonlocal now
        now += 0.002

    def reply(_audio: bytes) -> tuple[str, str]:
        nonlocal now
        now += 0.025
        return CANARY, "eng"

    @asynccontextmanager
    async def connect(url: str, headers: dict[str, str]) -> AsyncGenerator[scribe._Socket]:
        nonlocal now
        async with scribe._websockets_connect(url, headers) as socket:
            now += 0.032
            yield socket
        now += 0.011

    async def run() -> None:
        async with scribe_server(reply=reply) as server:
            client = scribe.ScribeSTT(CANARY, url=server.url, clock=lambda: now, connect=connect)
            result = await client.transcribe(
                b"\x01\x10" * (26 * scribe.RATE), authorize_send=authorize, turn_id=TURN, attempt_id=OTHER,
            )
            assert result.text == f"{CANARY} {CANARY}"
            assert len(server.connections[0].commits) == 2
            before_drain = now
            await scribe.drain_detached_closes()
            assert round((now - before_drain) * 1000) == 11

    asyncio.run(run())
    rows = events("voice.scribe_timing")
    assert len(rows) == 1
    row = rows[0]
    assert row["turn_id"] == TURN
    assert row["attempt_id"] == OTHER
    assert row["piece_count"] == 2
    assert row["pcm_bytes"] == 26 * scribe.RATE * 2
    assert row["auth_checks_count"] == 261
    assert row["auth_checks_ms"] == 522
    assert row["commit_wait_ms"] == 50
    assert row["ws_connect_ms"] == 32
    assert row["ws_close_ms"] == 0


def test_batch_authorization_failure_is_timed_without_sending_or_resting(events: Any) -> None:
    from therapy.extensions import InferenceRouteUnavailable

    class Refuse:
        def __bool__(self) -> bool:
            return False

        async def __call__(self, _commit: bool) -> None:
            raise InferenceRouteUnavailable("route_revoked")

    async def run() -> None:
        async with scribe_server() as server:
            client = scribe.ScribeSTT(CANARY, url=server.url)
            with pytest.raises(InferenceRouteUnavailable):
                await client.transcribe(b"\x01\x10" * 3200, authorize_send=Refuse(), turn_id=TURN)
            assert not server.connections[0].chunks
            assert client.available

    asyncio.run(run())
    [row] = events("voice.scribe_timing")
    assert row["attempt_id"]
    assert row["pcm_bytes"] == row["piece_count"] == 0
    assert (row["turn_id"], row["outcome"], row["auth_checks_count"]) == (TURN, "failed", 1)


def test_reply_timing_rejects_content_in_branch_and_stage(events: Any) -> None:
    emit_event("voice.reply_timing", component="voice", operation="timing", outcome="reached",
               stage=CANARY, path=CANARY, turn_id=CANARY)
    [row] = events()
    assert {"stage", "path", "turn_id"}.isdisjoint(row)
    record = logging.makeLogRecord({"name": "vendor", "path": CANARY, "msg": "warning"})
    assert CANARY not in BroadJsonFormatter().format(record)
    assert BroadAttributeAllowlist().filter(record)
    assert "path" not in vars(record)


def test_held_replay_bypasses_silero_and_releases_after_forwarding(
    monkeypatch: pytest.MonkeyPatch, events: Any,
) -> None:
    analyzer = pipeline._VerdictVADAnalyzer(params=pipeline.vad_params())
    analyzer.set_sample_rate(16_000)
    session = cast(Any, analyzer)._model.session
    infer = Mock(wraps=session.run)
    monkeypatch.setattr(session, "run", infer)
    forwarded: list[tuple[int, FrameDirection] | None] = []
    processor = pipeline._ReplayReleasingVADProcessor(
        analyzer, lambda: forwarded.append(None)
    )

    async def forward(frame: Frame, direction: FrameDirection = DOWN) -> None:
        if not isinstance(frame, SpeechControlParamsFrame):
            forwarded.append((id(frame), direction))

    monkeypatch.setattr(processor, "push_frame", forward)
    params = pipeline.vad_params()
    params.stop_secs += 1.0
    audio = bytes(1024), 16_000, 1
    live = pipeline.InputAudioRawFrame(*audio)
    update = pipeline._ReplayVADParamsUpdateFrame(params=params)
    held = [pipeline._HeldTurnAudioFrame(*audio, client_turn_id=TURN) for _ in range(3)]
    release = pipeline._ReleaseAudioFrame(*audio, client_turn_id=TURN)

    async def run() -> None:
        await processor.process_frame(live, DOWN)
        infer.assert_called_once()
        infer.reset_mock()
        for frame in (update, *held, release):
            await processor.process_frame(frame, DOWN)

    asyncio.run(run())
    assert infer.call_count == 0
    expected_frames = [(id(frame), DOWN) for frame in (live, update, *held, release)]
    assert forwarded == [*expected_frames, None]
    assert analyzer.params == params
    assert processor._silero is not None
    assert processor._silero.elapsed_s is None

    [applied] = events("voice.vad_params_applied")
    assert (applied["operation"], applied["outcome"], applied["count"], applied["audio_seconds"]) == (
        "acquire_for_replay", "quiet", 1, 0.032,
    )
    [skipped] = events("voice.vad_at_release")
    assert (skipped["turn_id"], skipped["outcome"], skipped["duration_ms"]) == (
        TURN, "skipped", 0.0,
    )
    assert (skipped["count"], skipped["audio_seconds"]) == (0, 0.0)
    [released] = events("voice.held_turn_released")
    assert (released["turn_id"], released["outcome"]) == (TURN, "released")


def test_live_silero_onnx_time_excludes_forwarding_and_resets_at_release(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    now = 10.0
    monkeypatch.setattr(pipeline, "time", SimpleNamespace(monotonic=lambda: now))
    analyzer = pipeline._VerdictVADAnalyzer(params=pipeline.vad_params())
    analyzer.set_sample_rate(16_000)
    session = cast(Any, analyzer)._model.session
    infer = Mock(wraps=session.run)

    def measured(*args: Any) -> Any:
        nonlocal now
        now += 0.003
        return infer(*args)

    async def forward(*_args: Any) -> None:
        nonlocal now
        now += 0.2

    monkeypatch.setattr(session, "run", measured)
    processor = pipeline._ReplayReleasingVADProcessor(analyzer, lambda: None)
    monkeypatch.setattr(processor, "push_frame", forward)
    timer = processor._silero
    assert timer is not None

    async def run() -> None:
        audio = bytes(1024), 16_000, 1
        for turn, windows in [(TURN, 3), (OTHER, 2)]:
            infer.reset_mock()
            await processor.process_frame(
                pipeline._ReplayVADParamsUpdateFrame(params=pipeline.vad_params()), DOWN
            )
            for _ in range(windows):
                await processor.process_frame(pipeline.InputAudioRawFrame(*audio), DOWN)
            assert infer.call_count == windows
            elapsed = timer.elapsed_s
            assert elapsed is not None
            assert abs(elapsed - windows * 0.003) < 1e-9
            await processor.process_frame(
                pipeline._ReleaseAudioFrame(*audio, client_turn_id=turn), DOWN
            )
            assert timer.elapsed_s is None
            await processor.process_frame(pipeline.InputAudioRawFrame(*audio), DOWN)
            assert timer.elapsed_s is None

    asyncio.run(run())


def test_ttfa_uses_a_20_ms_timer_for_both_initial_and_repeat_polls() -> None:
    app = Path("src/therapy/server/static/capture-v62/app.js").read_text()
    timer = app[app.index("const TTFA_POLL_MS"):app.index("function settleTtfa(")]
    assert "const TTFA_POLL_MS = 20;" in timer
    assert timer.count("ttfaTimer = setTimeout(pollTtfa, TTFA_POLL_MS);") == 2
    assert "requestAnimationFrame" not in timer


def test_deadline_binds_turn_clock_before_await_and_uses_final_admitted_voice_turns(
    monkeypatch: pytest.MonkeyPatch, events: Any,
) -> None:
    now = 10.0
    monkeypatch.setattr(pipeline, "time", SimpleNamespace(monotonic=lambda: now, time_ns=lambda: 0))
    clock = pipeline.TurnClock()
    clock.start()
    clock.bind_turn(TURN)

    finalizer = pipeline._ForegroundReplyFinalizer(FrameProcessor(), lambda: "en")
    finalizer.push_frame = AsyncMock()
    fallback = QualifiedReply("fallback"), None

    async def reconcile(_frame: LLMContextFrame) -> None:
        nonlocal now
        now = 50.0
        clock.abandon()
        clock.start()  # Another recording reopens the shared clock during await.

    async def prepare_shared(_generation: int, req: pipeline._ReplyRequestFrame) -> bool:
        req.voice_turns = (
            pipeline._VoiceReplyTurn(1, TURN, "first", "en", 1),
            pipeline._VoiceReplyTurn(2, OTHER, "second", "en", 2),
        )
        return True

    async def stream(_deadline: float) -> AsyncGenerator[pipeline._GuardedStreamEvent, None]:
        pipeline.reply_milestone("llm_first_text")
        yield pipeline._GuardedStreamEnd("answer", hold_whole=True)

    guarded = pipeline._GuardedVoiceReply(
        AsyncMock(return_value=fallback), lambda: fallback, stream, "gated",
    )
    deadline = pipeline._ForegroundReplyDeadline(
        finalizer,
        reconcile=reconcile,
        clock=clock,
        guarded_provider=AsyncMock(return_value=guarded),
        prepare_shared=prepare_shared,
    )
    frame = pipeline._ReplyRequestFrame(context=LLMContext())
    frame.metadata[pipeline._REPLY_GENERATION] = 1
    frame.metadata["therapy.client_turn_ids"] = (TURN,)
    frame.metadata[pipeline._TURN_OPENED_AT] = 10.0
    frame.metadata[pipeline._REPLY_CAPTURE_MODE] = "manual"

    async def run() -> None:
        nonlocal now
        try:
            await deadline.process_frame(frame, DOWN)
            now = 52.5
            assert finalizer._guarded_task is not None
            await finalizer._guarded_task
        finally:
            await finalizer.close()

    asyncio.run(run())
    rows = [r for r in events() if r["stage"] == "llm_first_text"]
    assert len(rows) == 1
    assert rows[0]["turn_ids"] == f"{TURN},{OTHER}"
    assert "turn_id" not in rows[0]
    assert rows[0]["duration_ms"] == 42500


def test_tail_regeneration_does_not_repeat_opening_llm_milestones(events: Any) -> None:
    calls = 0

    async def stream_attempt(
        _dispatch: ReplyDispatch, *, continuation_prefix: str | None = None,
    ) -> AsyncGenerator[str, None]:
        nonlocal calls
        calls += 1
        timing = policy_completion.ProviderStreamTiming()
        if continuation_prefix is None:
            timing.text()
            yield "Opening sentence that is long enough to cross the boundary cleanly. "
            yield "Tail with a forbidden claim."
        else:
            timing.thinking()
            timing.text()
            yield "Safe regenerated tail."

    async def qualify_tail(draft: ReplyDraft) -> ReplyQualification:
        if "forbidden" in draft.text:
            return ReplyQualification(approved=False)
        return ReplyQualification(approved=True)

    async def qualify_prefix(_draft: ReplyDraft) -> bool:
        return True

    hooks = (WorkerPolicy(qualify_reply=qualify_tail, qualify_reply_prefix=qualify_prefix),)
    override = ReplyPolicyOverride(
        policy_revision="rev-1",
        egress_gate_mode="prefix_g2",
        requires_draft_qualification=True,
        allow_speculative_tts=True,
    )
    dispatch = ReplyDispatch(
        ReplyPolicyContext(
            account_id="acct-1", session_id=OTHER, locale="en", country=None,
            style="standard", style_user_set=False, user_text=CANARY, capture_mode="manual",
            attempt=1,
        ),
        override,
        hooks,
    )

    async def refresh(
        attempt: Any = 2, *, continuation_prefix: str | None = None,
    ) -> ReplyDispatch:
        return ReplyDispatch(
            ReplyPolicyContext(
                account_id="acct-1", session_id=OTHER, locale="en", country=None,
                style="standard", style_user_set=False, user_text=CANARY, capture_mode="manual",
                attempt=attempt, continuation_prefix=continuation_prefix,
            ),
            override,
            hooks,
        )

    async def run() -> None:
        timing = pipeline._ReplyTiming(0.0, (TURN,), "manual", "gated")
        gate = EgressHoldbackGate(
            dispatch=dispatch,
            stream_attempt=stream_attempt,
            refresh=refresh,
            check_runtime=lambda: GateRuntimeState("v", "en", "s", "rev-1"),
            confirm_release=lambda _text, _index: True,
            synthesize_speculative=AsyncMock(return_value=b"ab"),
            tts_is_zdr_or_local=True,
            deadline=asyncio.get_running_loop().time() + 10.0,
        )
        with pipeline.reply_timing_scope(timing.mark):
            async for _ in gate.run():
                pass

    asyncio.run(run())
    assert calls == 2
    stages = [r["stage"] for r in events()]
    assert stages.count("llm_first_text") == 1
    assert "llm_first_thinking" not in stages


def test_openai_sse_and_native_openai_streams_emit_thinking_and_text_milestones(
    events: Any,
) -> None:
    sse_lines = [
        'data: {"id":"gen-1","choices":[{"delta":{"reasoning_content":"step 1"}}]}',
        'data: {"id":"gen-1","choices":[{"delta":{"reasoning":"step 2"}}]}',
        'data: {"id":"gen-1","choices":[{"delta":{"content":"Hello"}}]}',
        'data: {"id":"gen-1","choices":[{"delta":{"content":" world"}}]}',
        "data: [DONE]",
    ]

    class FakeResponse:
        headers: dict[str, str] = {}

        async def aiter_lines(self) -> AsyncIterator[str]:
            for line in sse_lines:
                yield line
                yield ""

    class FakeChunkStream:
        def __init__(self, chunks: list[SimpleNamespace]) -> None:
            self._chunks = iter(chunks)

        def __aiter__(self) -> FakeChunkStream:
            return self

        async def __anext__(self) -> SimpleNamespace:
            try:
                return next(self._chunks)
            except StopIteration as exc:
                raise StopAsyncIteration from exc

    async def run() -> None:
        timing = pipeline._ReplyTiming(0.0, (TURN,), "manual", "gated")
        with pipeline.reply_timing_scope(timing.mark):
            parts = [
                part
                async for part in policy_completion.stream_openai_sse_response(
                    cast(httpx.Response, FakeResponse()),
                    "https://example.test/v1/chat/completions",
                    {"model": "test"},
                    identity=None,
                    route=None,
                )
            ]
        assert "".join(parts) == "Hello world"

        native_timing = pipeline._ReplyTiming(0.0, (OTHER,), "manual", "native")
        chunks = [
            SimpleNamespace(
                choices=[SimpleNamespace(delta=SimpleNamespace(content=None, model_extra={"reasoning": "plan"}))]
            ),
            SimpleNamespace(
                choices=[SimpleNamespace(delta=SimpleNamespace(content="Hi", model_extra={}))]
            ),
            SimpleNamespace(
                choices=[SimpleNamespace(delta=SimpleNamespace(content=" there", model_extra={}))]
            ),
        ]
        wrapped = pipeline._timed_chat_stream(cast(Any, FakeChunkStream(chunks)))
        with pipeline.reply_timing_scope(native_timing.mark):
            received = [chunk async for chunk in wrapped]
        assert len(received) == 3

    asyncio.run(run())
    rows = [(r["turn_id"], r["path"], r["stage"]) for r in events()]
    assert rows == [
        (TURN, "gated", "llm_first_thinking"),
        (TURN, "gated", "llm_first_text"),
        (OTHER, "native", "llm_first_thinking"),
        (OTHER, "native", "llm_first_text"),
    ]


def test_remote_ollama_fallback_reports_local_reused_connection_truthfully(
    tmp_path: Path, events: Any,
) -> None:
    from therapy.dialogue.remote_ollama import RemoteOllamaTransport

    class FailingRemoteTransport(httpx.AsyncBaseTransport):
        async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
            trace = request.extensions.get("trace")
            if callable(trace):
                await cast(Any, trace)("connection.connect_tcp.started", {})
                await cast(Any, trace)("connection.connect_tcp.failed", {})
            raise httpx.ConnectError("remote unavailable")

    class ReusedLocalTransport(httpx.AsyncBaseTransport):
        async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
            trace = request.extensions.get("trace")
            if callable(trace):
                await cast(Any, trace)("http11.send_request_headers.started", {})
                await cast(Any, trace)("http11.send_request_body.complete", {})
                await cast(Any, trace)("http11.receive_response_headers.complete", {})
            return httpx.Response(200, content=b"data: [DONE]\n\n", request=request)

    async def run() -> None:
        transport = RemoteOllamaTransport(
            remote_url="http://remote.test/v1",
            local_transport=ReusedLocalTransport(),
            remote_transport=FailingRemoteTransport(),
            health_transport=FailingRemoteTransport(),
            circuit_file=tmp_path / "circuit",
        )
        timing = pipeline._ReplyTiming(0.0, (TURN,), "manual", "native")
        try:
            async with httpx.AsyncClient(
                transport=transport,
                event_hooks={"request": [llm_transport.trace_reply_request]},
            ) as client:
                with pipeline.reply_timing_scope(timing.mark):
                    resp = await client.post(
                        "http://local.test/v1/chat/completions",
                        json={"model": "llama3", "stream": True, "messages": []},
                    )
                    assert resp.status_code == 200
        finally:
            await transport.aclose()

    asyncio.run(run())
    headers = [r for r in events() if r["stage"] == "llm_headers"]
    assert len(headers) == 1
    assert headers[0]["llm_connection_reused"] is True


def test_recovered_voice_reply_preserves_recording_id_and_capture_mode(
    events: Any,
) -> None:
    """Recovered voice turns carry their claim on ReplyTarget with empty `voice_turns`."""
    finalizer = pipeline._ForegroundReplyFinalizer(FrameProcessor(), lambda: "en")
    finalizer.push_frame = AsyncMock()
    fallback = QualifiedReply("fallback"), None
    seen_ids: list[object] = []

    obligation = pipeline._ReplyObligation(
        target=pipeline.ReplyTarget(claims=((TURN, "claim-token-1"),)),
    )

    async def prepare_shared(_generation: int, req: pipeline._ReplyRequestFrame) -> bool:
        pipeline._sync_admitted_voice_turns(req, obligation, ())
        return True

    async def guarded_provider(req: LLMContextFrame) -> pipeline._GuardedVoiceReply:
        seen_ids.append(req.metadata.get("therapy.client_turn_ids"))

        async def stream(_deadline: float) -> AsyncGenerator[pipeline._GuardedStreamEvent, None]:
            pipeline.reply_milestone("llm_first_text")
            yield pipeline._GuardedStreamEnd("answer", hold_whole=True)

        return pipeline._GuardedVoiceReply(
            AsyncMock(return_value=fallback), lambda: fallback, stream, "gated",
        )

    deadline = pipeline._ForegroundReplyDeadline(
        finalizer,
        reconcile=AsyncMock(),
        guarded_provider=guarded_provider,
        prepare_shared=prepare_shared,
    )
    frame = pipeline._ReplyRequestFrame(context=LLMContext())
    frame.metadata[pipeline._REPLY_GENERATION] = 1
    frame.metadata["therapy.client_turn_ids"] = (TURN,)
    frame.metadata[pipeline._REPLY_CAPTURE_MODE] = "hands_free"
    assert frame.voice_turns == ()

    async def run() -> None:
        try:
            await deadline.process_frame(frame, DOWN)
            assert finalizer._guarded_task is not None
            await finalizer._guarded_task
        finally:
            await finalizer.close()

    asyncio.run(run())
    assert seen_ids == [(TURN,)]
    rows = [r for r in events() if r["stage"] == "llm_first_text"]
    assert len(rows) == 1
    assert rows[0]["turn_id"] == TURN
    assert rows[0]["capture_mode"] == "hands_free"


@pytest.mark.parametrize("named", [True, False])
def test_old_pcm_cannot_close_a_new_recordings_clock(events: Any, named: bool) -> None:
    async def run() -> None:
        clock = pipeline.TurnClock()
        monitor = pipeline.TTFAMonitor(clock)
        relay = pipeline.TurnStateRelay("pc", clock=clock)
        relay.push_frame = AsyncMock()
        monitor.push_frame = AsyncMock(side_effect=relay.process_frame)

        async def start(turn: str, execution: str) -> None:
            frame = LLMFullResponseStartFrame()
            frame.metadata[pipeline._REPLY_TIMING] = pipeline._ReplyTiming(1, (turn,), "manual", "native")
            frame.metadata[pipeline._STREAMED_REPLY] = execution
            await monitor.process_frame(frame, DOWN)

        async def pcm(turn: str, execution: str) -> None:
            frame = TTSAudioRawFrame(b"ab", 24000, 1, context_id=execution)
            frame.metadata["therapy.execution_id"] = execution
            frame.metadata["therapy.client_turn_ids"] = (turn,)
            await monitor.process_frame(frame, DOWN)

        await start(TURN, "old")
        if named:
            await pcm(TURN, "old")
        clock.start()
        stop = pipeline.UserStoppedSpeakingFrame()
        if named:
            stop.metadata["therapy.client_turn_ids"] = (OTHER,)
        await monitor.process_frame(stop, DOWN)
        await pcm(TURN, "old")
        assert events("turn.ttfa") == []
        assert clock.opened_at is not None
        await start(OTHER, "new")
        await pcm(TURN, "old")
        await pcm(OTHER, "old")
        await pcm(TURN, "new")
        assert events("turn.ttfa") == []
        assert [r["turn_id"] for r in events()] == ([TURN] if named else [])
        await pcm(OTHER, "new")
        assert clock.opened_at is None
        await pcm(OTHER, "new")

    asyncio.run(run())
    assert [r["turn_id"] for r in events()] == ([TURN, OTHER] if named else [OTHER])
    assert [(r["turn_id"], r["execution_id"]) for r in events("turn.ttfa")] == [(OTHER, "new")]


def test_floor_lifecycle_records_turn_and_execution_once_per_transition(events: Any) -> None:
    now = 0.0
    floor = pipeline.UserFloorLease(now=lambda: now, execution=lambda: "current")
    floor.acquire(TURN, 1, manual=True)
    floor.acquire(TURN, 2, manual=True)
    now += pipeline.USER_FLOOR_TTL_S
    assert floor.lapsed()
    assert not floor.lapsed()
    floor.acquire(OTHER, 1, manual=True)
    floor.release(OTHER, 2, "endpoint")
    for event, turns in (
        ("acquire", [TURN, OTHER]), ("refresh", [TURN]), ("lapse", [TURN]), ("release", [OTHER]),
    ):
        rows = events("voice.floor_" + event)
        assert [row["turn_id"] for row in rows] == turns
        assert all(row["execution_id"] == "current" for row in rows)
