"""Plain model limits through the assembled foreground pipeline."""

from __future__ import annotations

import asyncio
import hashlib
import json
import time
import wave
from collections.abc import Awaitable, Callable
from multiprocessing.connection import Connection
from pathlib import Path
from typing import Any, cast

import pytest
from pipecat.frames.frames import (
    Frame,
    LLMContextFrame,
    LLMFullResponseEndFrame,
    LLMFullResponseStartFrame,
    LLMTextFrame,
    TTSAudioRawFrame,
    TTSStartedFrame,
    TTSStoppedFrame,
)
from pipecat.processors.frame_processor import FrameDirection, FrameProcessor

from tests.suites.integration.test_voice_turn_pipeline import (
    _all_stored_assistant_turn_texts,  # pyright: ignore[reportPrivateUsage]
    _AppMessageHandler,  # pyright: ignore[reportPrivateUsage]
    _initialize_processor,  # pyright: ignore[reportPrivateUsage]
    _recorded_assistant_transcripts,  # pyright: ignore[reportPrivateUsage]
    _RecordingTransport,  # pyright: ignore[reportPrivateUsage]
    _run_bot_with_delivery,  # pyright: ignore[reportPrivateUsage]
    _until,  # pyright: ignore[reportPrivateUsage]
)
from tests.suites.integration.test_voice_turn_pipeline import (
    fixed_session_artifacts as fixed_session_artifacts,
)
from tests.utils.voice_pipeline_scenario import finalizing_runner
from therapy.integrations.pipecat import pipeline
from therapy.memory.store import MemoryStore

PARTIAL = "These private unfinished words must never escape."
REAL = "I am here with you. We can take this one step at a time."


class ReplyClock:
    def __init__(self) -> None:
        self.now = time.monotonic()
        self.waits: list[tuple[float, asyncio.Future[None]]] = []

    def __getattr__(self, name: str) -> Any:
        return getattr(time, name)

    def monotonic(self) -> float:
        return self.now

    async def sleep(self, seconds: float) -> None:
        future = asyncio.get_running_loop().create_future()
        self.waits.append((self.now + seconds, future))
        await future

    async def advance(self, seconds: float) -> None:
        self.now += seconds
        for _ in range(100):
            for due, future in self.waits:
                if due <= self.now + 1e-8 and not future.done():
                    future.set_result(None)
            await asyncio.sleep(0)


class ReplyAsyncio:
    def __init__(self, clock: ReplyClock) -> None:
        self.clock = clock

    def __getattr__(self, name: str) -> Any:
        return getattr(asyncio, name)

    async def sleep(self, seconds: float) -> None:
        task = asyncio.current_task()
        if task and task.get_name().startswith("therapy-foreground-reply-"):
            await self.clock.sleep(seconds)
        else:
            await asyncio.sleep(seconds)


class ScriptedProvider(FrameProcessor):
    def __init__(self) -> None:
        _initialize_processor(self)
        self.calls: list[list[object]] = []
        self.commands: asyncio.Queue[str | None] = asyncio.Queue()
        self.cancelled = asyncio.Event()
        self.opened = asyncio.Event()
        self.sent = 0
        self.late = False
        self.late_emitted = asyncio.Event()

    async def process_frame(self, frame: Frame, direction: FrameDirection) -> None:
        await super().process_frame(frame, direction)
        if not isinstance(frame, LLMContextFrame):
            await self.push_frame(frame, direction)
            return
        self.calls.append(list(frame.context.get_messages()))
        await self.push_frame(LLMFullResponseStartFrame())
        self.opened.set()
        try:
            while True:
                text = await self.commands.get()
                if text is None:
                    await self.push_frame(LLMFullResponseEndFrame())
                    return
                await self.push_frame(LLMTextFrame(text=text))
                self.sent += 1
        except asyncio.CancelledError:
            self.cancelled.set()
            if self.late:
                await self.push_frame(LLMTextFrame(text="Late cancelled words."))
                await self.push_frame(LLMFullResponseEndFrame())
                self.late_emitted.set()
            raise


@pytest.fixture
def rig(
    monkeypatch: pytest.MonkeyPatch, data_dir: Path, fixed_session_artifacts: None
) -> tuple[ReplyClock, ScriptedProvider, list[str]]:  # noqa: F811
    del data_dir, fixed_session_artifacts
    clock = ReplyClock()
    provider = ScriptedProvider()
    spoken: list[str] = []

    class IdentifyingVoice(pipeline._DeterministicTestTTS):  # pyright: ignore[reportPrivateUsage]
        async def process_frame(self, frame: Frame, direction: FrameDirection) -> None:
            if isinstance(frame, LLMTextFrame) and not self._skip_tts:
                spoken.append(frame.text)
            await super().process_frame(frame, direction)

        async def _synthesize(self, context_id: str, direction: FrameDirection) -> None:
            pcm = hashlib.sha256("".join(spoken).encode()).digest() * 150
            await self.push_frame(TTSStartedFrame(context_id=context_id), direction)
            await self.push_frame(
                TTSAudioRawFrame(
                    audio=pcm, sample_rate=24000, num_channels=1, context_id=context_id
                ),
                direction,
            )
            await self.push_frame(TTSStoppedFrame(context_id=context_id), direction)

    monkeypatch.setenv("THERAPY_TEST_MODE", "1")
    monkeypatch.setattr(pipeline, "time", clock)
    monkeypatch.setattr(pipeline, "asyncio", ReplyAsyncio(clock))
    monkeypatch.setattr(pipeline, "SmallWebRTCTransport", _RecordingTransport)
    monkeypatch.setattr(pipeline, "make_llm_service", lambda: provider)
    monkeypatch.setattr(pipeline, "_DeterministicTestTTS", IdentifyingVoice)
    return clock, provider, spoken


async def ask(
    handler: Callable[..., Awaitable[None]], transport: object, speaker: bool = True
) -> None:
    await handler(
        transport, {"type": "voice_replies", "enabled": speaker}, "test-client"
    )
    await handler(
        transport, {"type": "user_text", "text": "Please help me today."}, "test-client"
    )


async def send(provider: ScriptedProvider, text: str | None) -> None:
    previous = provider.sent
    provider.commands.put_nowait(text)
    if text is not None:
        await _until(lambda: provider.sent > previous, "provider text delivered", 1.0)
    for _ in range(50):
        await asyncio.sleep(0)


async def assert_answer(expected: str, spoken: list[str], speaker: bool) -> None:
    await _until(
        lambda: _all_stored_assistant_turn_texts() == [expected],
        "one canonical answer",
        1.0,
    )
    await _until(
        lambda: any(
            expected in json.dumps(m, ensure_ascii=False) for m in _recorded_assistant_transcripts()
        ),
        "canonical answer shown",
        1.0,
    )
    transport = _RecordingTransport.current
    assert transport is not None
    if speaker:
        await _until(
            lambda: bool(transport.output_processor.tts_audio), "canonical PCM", 1.0
        )
        assert "".join(spoken) == expected
        pcm = b"".join(f.audio for f in transport.output_processor.tts_audio)
        assert pcm == hashlib.sha256(expected.encode()).digest() * 150
        store = MemoryStore()
        row = next(
            t
            for s in store.sessions()
            for t in store.session_turns(str(s["id"]))
            if t["role"] == "assistant"
        )
        await _until(
            lambda: bool(
                next(
                    t
                    for t in store.session_turns(str(row["session_id"]))
                    if t["id"] == row["id"]
                ).get("audio_path")
            ),
            "complete archive",
            1.0,
        )
        row = next(
            t
            for t in store.session_turns(str(row["session_id"]))
            if t["id"] == row["id"]
        )
        with wave.open(
            str(store.turn_audio_path(str(row["session_id"]), cast(int, row["id"]))),
            "rb",
        ) as recording:
            assert recording.readframes(recording.getnframes()) == pcm
    else:
        assert spoken == []
        assert transport.output_processor.tts_audio == []
    assert PARTIAL not in json.dumps(transport.output_processor.messages)
    assert PARTIAL not in json.dumps(
        [
            dict(t)
            for s in MemoryStore().sessions()
            for t in MemoryStore().session_turns(str(s["id"]))
        ]
    )


@pytest.mark.parametrize("speaker", [False, True])
@pytest.mark.parametrize("schedule", ["first_word", "stopped", "whitespace", "late"])
def test_plain_limit_replaces_private_words_once(
    monkeypatch: pytest.MonkeyPatch,
    rig: tuple[ReplyClock, ScriptedProvider, list[str]],
    speaker: bool,
    schedule: str,
) -> None:
    clock, provider, spoken = rig
    provider.late = schedule == "late"

    async def scenario(handler: _AppMessageHandler, transport: object) -> None:
        await ask(handler, transport, speaker)
        await provider.opened.wait()
        if schedule != "first_word":
            await send(provider, PARTIAL)
            await clock.advance(9.9)
            if schedule == "whitespace":
                await send(provider, " \n\t")
        else:
            await clock.advance(44.9)
        assert _all_stored_assistant_turn_texts() == []
        assert _recorded_assistant_transcripts() == []
        assert spoken == []
        await clock.advance(0.1)
        await assert_answer(pipeline.reply_deadline_note("en"), spoken, speaker)
        assert provider.cancelled.is_set()
        await clock.advance(100)
        assert len(provider.calls) == 1
        assert _all_stored_assistant_turn_texts() == [
            pipeline.reply_deadline_note("en")
        ]

    with finalizing_runner(5.0) as runner:
        _run_bot_with_delivery(monkeypatch, scenario, runner=runner)


@pytest.mark.parametrize("schedule", ["normal", "steady_60", "hard_90"])
def test_plain_limit_controls(
    monkeypatch: pytest.MonkeyPatch,
    rig: tuple[ReplyClock, ScriptedProvider, list[str]],
    schedule: str,
) -> None:
    clock, provider, spoken = rig
    provider.late = schedule == "hard_90"

    async def scenario(handler: _AppMessageHandler, transport: object) -> None:
        await ask(handler, transport)
        await provider.opened.wait()
        if schedule == "normal":
            await send(provider, REAL)
        else:
            for _ in range(20 if schedule == "steady_60" else 30):
                await send(provider, (PARTIAL if schedule == "hard_90" else "I am here with you.") + " ")
                await clock.advance(3)
        if schedule == "hard_90":
            await _until(provider.late_emitted.is_set, "late text and end emitted", 1.0)
            await assert_answer(pipeline.reply_deadline_note("en"), spoken, True)
            transport = _RecordingTransport.current
            assert transport is not None
            assert "Late cancelled words." not in json.dumps(transport.output_processor.messages)
        else:
            await send(provider, None)
            await assert_answer(
                REAL
                if schedule == "normal"
                else " ".join(["I am here with you."] * 20),
                spoken,
                True,
            )
        assert len(provider.calls) == 1

    with finalizing_runner(5.0) as runner:
        _run_bot_with_delivery(monkeypatch, scenario, runner=runner)


def test_boundary_reconciliation_is_inside_first_word_budget(
    monkeypatch: pytest.MonkeyPatch, rig: tuple[ReplyClock, ScriptedProvider, list[str]]
) -> None:
    clock, provider, spoken = rig
    entered = asyncio.Event()
    release = asyncio.Event()
    initialize = pipeline._ForegroundReplyDeadline.__init__  # pyright: ignore[reportPrivateUsage]

    def delayed(
        self: pipeline._ForegroundReplyDeadline,  # pyright: ignore[reportPrivateUsage]
        *args: Any,
        reconcile: Callable[[LLMContextFrame], Awaitable[None]],
        **kwargs: Any,
    ) -> None:
        async def reconcile_after_wait(frame: LLMContextFrame) -> None:
            entered.set()
            await release.wait()
            await reconcile(frame)

        initialize(self, *args, reconcile=reconcile_after_wait, **kwargs)

    monkeypatch.setattr(pipeline._ForegroundReplyDeadline, "__init__", delayed)  # pyright: ignore[reportPrivateUsage]

    async def scenario(handler: _AppMessageHandler, transport: object) -> None:
        await ask(handler, transport, False)
        await entered.wait()
        await clock.advance(45)
        await assert_answer(pipeline.reply_deadline_note("en"), spoken, False)
        release.set()
        for _ in range(100):
            await asyncio.sleep(0)
        assert provider.calls == []

    with finalizing_runner(5.0) as runner:
        _run_bot_with_delivery(monkeypatch, scenario, runner=runner)


def test_cancelled_output_cannot_enter_a_genuine_successor(
    monkeypatch: pytest.MonkeyPatch, rig: tuple[ReplyClock, ScriptedProvider, list[str]]
) -> None:
    clock, provider, spoken = rig

    async def scenario(handler: _AppMessageHandler, transport: object) -> None:
        await ask(handler, transport, False)
        await provider.opened.wait()
        await send(provider, PARTIAL)
        await clock.advance(10)
        await assert_answer(pipeline.reply_deadline_note("en"), spoken, False)
        await handler(
            transport,
            {"type": "user_text", "text": "A different question."},
            "test-client",
        )
        await _until(
            lambda: len(provider.calls) == 2, "genuine successor dispatched", 1.0
        )
        assert PARTIAL not in json.dumps(provider.calls[-1])
        # An output receiver with no originating request must never borrow the current one.
        successor = provider._next  # pyright: ignore[reportPrivateUsage]
        assert successor is not None
        await successor.queue_frame(LLMTextFrame(text="Unattributed stale words."))
        await successor.queue_frame(LLMFullResponseEndFrame())
        await send(provider, REAL)
        await send(provider, None)
        await _until(
            lambda: len(_all_stored_assistant_turn_texts()) == 2,
            "successor committed",
            1.0,
        )
        assert _all_stored_assistant_turn_texts() == [
            pipeline.reply_deadline_note("en"),
            REAL,
        ]
        assert len(provider.calls) == 2

    with finalizing_runner(5.0) as runner:
        _run_bot_with_delivery(monkeypatch, scenario, runner=runner)


def _crash_worker(cut: str, directory: str, channel: Connection) -> None:
    import os
    import traceback

    child_log = Path(directory) / f"{cut}-child.log"
    log_fd = os.open(child_log, os.O_CREAT | os.O_WRONLY, 0o600)
    os.dup2(log_fd, 1)
    os.dup2(log_fd, 2)
    try:
        patch = pytest.MonkeyPatch()
        cast(
            Callable[[pytest.MonkeyPatch], None],
            cast(Any, fixed_session_artifacts).__wrapped__,
        )(patch)
        clock, provider, _spoken = cast(
            Callable[..., tuple[ReplyClock, ScriptedProvider, list[str]]],
            cast(Any, rig).__wrapped__,
        )(patch, Path(directory), None)
        original = pipeline.BotTextRelay._record  # pyright: ignore[reportPrivateUsage]

        async def report_and_hold() -> None:
            session = str(MemoryStore().sessions()[0]["id"])
            assert _recorded_assistant_transcripts() == []
            channel.send(session)
            await asyncio.Event().wait()

        async def hold_record(
            self: pipeline.BotTextRelay, text: str, end: LLMFullResponseEndFrame
        ) -> pipeline.RecordedReply:
            if cut == "before_commit":
                assert text == pipeline.reply_deadline_note("en")
                await report_and_hold()
            persisted = await original(self, text, end)
            if cut == "after_commit":
                assert text == pipeline.reply_deadline_note("en")
                await report_and_hold()
            return persisted

        patch.setattr(pipeline.BotTextRelay, "_record", hold_record)

        async def scenario(handler: _AppMessageHandler, transport: object) -> None:
            await ask(handler, transport, False)
            await provider.opened.wait()
            await send(provider, PARTIAL)
            if cut == "before_decision":
                await report_and_hold()
            await clock.advance(10)
            await asyncio.Event().wait()

        with finalizing_runner(5.0) as runner:
            _run_bot_with_delivery(patch, scenario, runner=runner)
    except BaseException:
        traceback.print_exc()
        channel.send("ERROR")


@pytest.mark.parametrize("cut", ["before_decision", "before_commit", "after_commit"])
def test_kill_across_timeout_commit_recovers_one_answer(
    monkeypatch: pytest.MonkeyPatch,
    rig: tuple[ReplyClock, ScriptedProvider, list[str]],
    cut: str,
    tmp_path: Path,
) -> None:
    import multiprocessing

    context = multiprocessing.get_context("spawn")
    receive, transmit = context.Pipe(duplex=False)
    worker = context.Process(target=_crash_worker, args=(cut, str(tmp_path), transmit))
    worker.start()
    try:
        assert receive.poll(10), (
            f"worker never reached {cut}; log={tmp_path / f'{cut}-child.log'}"
        )
        session_id = receive.recv()
        assert session_id != "ERROR", (tmp_path / f"{cut}-child.log").read_text()
    finally:
        worker.kill()
        worker.join(2)
        receive.close()
        transmit.close()
    _clock, _provider, _spoken = rig
    expected = pipeline.reply_deadline_note("en") if cut == "after_commit" else REAL
    recovered = ScriptedProvider()
    recovered.commands.put_nowait(REAL)
    recovered.commands.put_nowait(None)
    monkeypatch.setattr(pipeline, "make_llm_service", lambda: recovered)
    monkeypatch.setattr(pipeline, "_REPLY_OBLIGATION_GRACE_S", 0.01)

    async def resume(_handler: _AppMessageHandler, _transport: object) -> None:
        await _until(
            lambda: _all_stored_assistant_turn_texts() == [expected],
            "one recovered answer",
            2.0,
        )
        # A committed answer is read as history; an unanswered turn uses live's courtesy.
        if cut != "after_commit":
            await _until(
                lambda: any(
                    expected in json.dumps(m) for m in _recorded_assistant_transcripts()
                ),
                "recovered answer shown",
                1.0,
            )
        else:
            def shown_history() -> bool:
                transport = _RecordingTransport.current
                assert transport is not None
                return any(
                    isinstance(message, dict)
                    and cast(dict[str, object], message).get("type") == "session"
                    and expected in json.dumps(message)
                    for message in transport.output_processor.messages
                )
            await _until(shown_history, "committed apology shown in resumed history", 1.0)
        assert len(recovered.calls) == (0 if cut == "after_commit" else 1)
        history = MemoryStore().session_transcript(session_id)
        assert [t["text"] for t in history if t["role"] == "assistant"] == [expected]
        assert PARTIAL not in json.dumps(history)
        print(f"kill={cut} recovery_calls={len(recovered.calls)} history={history!r}")

    with finalizing_runner(5.0) as runner:
        _run_bot_with_delivery(
            monkeypatch,
            resume,
            new_session=False,
            resume_session_id=session_id,
            resume_session_resolved=True,
            runner=runner,
        )


def test_one_dispatch_is_one_provider_http_request() -> None:
    import httpx
    from openai import APIStatusError

    calls: list[httpx.Request] = []

    async def scenario() -> None:
        def unavailable(request: httpx.Request) -> httpx.Response:
            calls.append(request)
            return httpx.Response(
                503, headers={"retry-after": "0"}, json={"error": "synthetic overload"}
            )

        original = pipeline._openai_compatible_client(  # pyright: ignore[reportPrivateUsage]
            api_key="synthetic",
            base_url="http://model.invalid/v1",
            organization=None,
            project=None,
            default_headers=None,
        )
        client = original.with_options(
            http_client=httpx.AsyncClient(transport=httpx.MockTransport(unavailable))
        )
        try:
            with pytest.raises(APIStatusError):
                await client.chat.completions.create(
                    model="synthetic", messages=[{"role": "user", "content": "Hello"}]
                )
        finally:
            await client.close()
            await original.close()
        assert len(calls) == 1, (
            "one foreground dispatch must not hide SDK transport retries"
        )

    asyncio.run(scenario())


@pytest.mark.parametrize("disconnect", [False, True], ids=["http-503", "disconnect"])
def test_anthropic_foreground_dispatch_makes_one_post(
    monkeypatch: pytest.MonkeyPatch, disconnect: bool
) -> None:
    import httpx
    from anthropic import APIConnectionError, AsyncAnthropic, InternalServerError
    from pipecat.services.anthropic.llm import AnthropicLLMService

    monkeypatch.delenv("THERAPY_TEST_MODE", raising=False)
    monkeypatch.setenv("THERAPY_LLM", "anthropic")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "synthetic")
    requests: list[tuple[str, str]] = []

    def fail(request: httpx.Request) -> httpx.Response:
        requests.append((request.method, request.url.path))
        if disconnect:
            raise httpx.RemoteProtocolError("peer closed without a response", request=request)
        return httpx.Response(
            503,
            headers={"retry-after-ms": "1"},
            json={"type": "error", "error": {"type": "overloaded_error", "message": "busy"}},
        )

    async def scenario() -> None:
        service = pipeline.make_llm_service()
        assert isinstance(service, AnthropicLLMService)
        original = cast(AsyncAnthropic, service._client)  # pyright: ignore[reportPrivateUsage, reportUnknownMemberType]
        async with (
            original,
            original.with_options(
                http_client=httpx.AsyncClient(transport=httpx.MockTransport(fail))
            ) as client,
        ):
            with pytest.raises(APIConnectionError if disconnect else InternalServerError):
                await client.beta.messages.create(
                    model="synthetic",
                    max_tokens=10,
                    messages=[{"role": "user", "content": "Hello"}],
                    stream=True,
                )
        assert requests == [("POST", "/v1/messages")]

    asyncio.run(scenario())


def test_second_message_during_wait_keeps_live_replacement_and_no_reask(
    monkeypatch: pytest.MonkeyPatch,
    rig: tuple[ReplyClock, ScriptedProvider, list[str]],
) -> None:
    clock, provider, spoken = rig

    async def scenario(handler: _AppMessageHandler, transport: object) -> None:
        await ask(handler, transport, False)
        await provider.opened.wait()
        await send(provider, PARTIAL)
        await clock.advance(9)
        await handler(
            transport,
            {"type": "user_text", "text": "Here is my second message."},
            "test-client",
        )
        await _until(lambda: len(provider.calls) == 2, "replacement dispatched", 1.0)
        assert provider.cancelled.is_set()
        assert PARTIAL not in json.dumps(provider.calls[-1])
        assert "Please help me today." in json.dumps(provider.calls[-1])
        assert "Here is my second message." in json.dumps(provider.calls[-1])
        await send(provider, REAL)
        await send(provider, None)
        await assert_answer(REAL, spoken, False)
        await clock.advance(100)
        assert len(provider.calls) == 2
        assert _all_stored_assistant_turn_texts() == [REAL]

    with finalizing_runner(5.0) as runner:
        _run_bot_with_delivery(monkeypatch, scenario, runner=runner)


def test_completed_provider_does_not_time_out_slow_synthesis(
    monkeypatch: pytest.MonkeyPatch,
    rig: tuple[ReplyClock, ScriptedProvider, list[str]],
) -> None:
    clock, provider, spoken = rig
    synthesizing = asyncio.Event()
    release = asyncio.Event()
    original = pipeline._DeterministicTestTTS._synthesize  # pyright: ignore[reportPrivateUsage]

    async def held_synthesis(
        self: pipeline._DeterministicTestTTS,  # pyright: ignore[reportPrivateUsage]
        context_id: str, direction: FrameDirection
    ) -> None:
        synthesizing.set()
        await release.wait()
        await original(self, context_id, direction)

    monkeypatch.setattr(pipeline._DeterministicTestTTS, "_synthesize", held_synthesis)  # pyright: ignore[reportPrivateUsage]

    async def scenario(handler: _AppMessageHandler, transport: object) -> None:
        await ask(handler, transport)
        await provider.opened.wait()
        await clock.advance(44.9)
        await send(provider, REAL)
        await send(provider, None)
        await synthesizing.wait()
        await clock.advance(100)
        release.set()
        await assert_answer(REAL, spoken, True)
        assert len(provider.calls) == 1
        assert not provider.cancelled.is_set()

    with finalizing_runner(5.0) as runner:
        _run_bot_with_delivery(monkeypatch, scenario, runner=runner)


@pytest.mark.parametrize(
    ("phase", "lateness"),
    [
        ("first_text", 0.001), ("first_text", 4.9), ("first_text", 86400.0),
        ("gap_text", 0.001), ("gap_text", 2.9),
        ("first_end", 0.001), ("gap_end", 0.001),
        ("absolute_text", 0.001), ("absolute_end", 0.001),
        ("first_text", 0.0), ("gap_text", 0.0), ("first_end", 0.0),
        ("first_text", -0.001), ("gap_text", -0.001),
    ],
)
def test_provider_arrival_obeys_clock_before_paused_timer(
    monkeypatch: pytest.MonkeyPatch,
    rig: tuple[ReplyClock, ScriptedProvider, list[str]],
    phase: str,
    lateness: float,
) -> None:
    """A synchronous clock jump keeps the timer callback behind the provider."""
    clock, _original_provider, spoken = rig
    release = asyncio.Event()
    early = lateness < 0
    prefix = REAL + " " if early else PARTIAL + " "

    class PausedProvider(ScriptedProvider):
        async def process_frame(self, frame: Frame, direction: FrameDirection) -> None:
            await FrameProcessor.process_frame(self, frame, direction)
            if not isinstance(frame, LLMContextFrame):
                await self.push_frame(frame, direction)
                return
            self.calls.append(list(frame.context.get_messages()))
            await self.push_frame(LLMFullResponseStartFrame())
            if phase.startswith("gap"):
                await self.push_frame(LLMTextFrame(text=prefix))
            self.opened.set()
            try:
                await release.wait()
                # No await between passing the due instant and emitting the arrival.
                clock.now += (10 if phase.startswith("gap") else 45) + lateness
                if not phase.endswith("end"):
                    await self.push_frame(LLMTextFrame(text=REAL))
                await self.push_frame(LLMFullResponseEndFrame())
                return
            except asyncio.CancelledError:
                self.cancelled.set()
                raise

    provider = PausedProvider()
    monkeypatch.setattr(pipeline, "make_llm_service", lambda: provider)
    if phase.startswith("absolute"):
        # Keep the provider moving until just before the hard 90 s bound.
        # This variant uses the ordinary command receiver for the flowing part.
        class AbsoluteProvider(ScriptedProvider):
            async def process_frame(self, frame: Frame, direction: FrameDirection) -> None:
                if isinstance(frame, LLMContextFrame):
                    original_push = self.push_frame
                    async def push_at_due(frame: Frame, direction: FrameDirection = FrameDirection.DOWNSTREAM) -> None:
                        if isinstance(frame, LLMTextFrame) and frame.text == REAL:
                            clock.now += 9.0 + lateness
                        elif isinstance(frame, LLMFullResponseEndFrame) and phase.endswith("end"):
                            clock.now += 9.0 + lateness
                        await original_push(frame, direction)
                    self.push_frame = push_at_due
                await super().process_frame(frame, direction)
        provider = AbsoluteProvider()
        monkeypatch.setattr(pipeline, "make_llm_service", lambda: provider)

    async def scenario(handler: _AppMessageHandler, transport: object) -> None:
        await ask(handler, transport)
        await provider.opened.wait()
        for _ in range(100):
            await asyncio.sleep(0)
        if phase.startswith("absolute"):
            for _ in range(9):
                await send(provider, PARTIAL + " ")
                await clock.advance(9)
            await send(provider, PARTIAL + " ")
            provider.commands.put_nowait(None if phase.endswith("end") else REAL)
        else:
            release.set()
        expected = (prefix if phase.startswith("gap") else "") + REAL if early else pipeline.reply_deadline_note("en")
        await assert_answer(expected, spoken, True)
        assert len(provider.calls) == 1
        assert _all_stored_assistant_turn_texts() == [expected]
        assert sum(1 for message in _recorded_assistant_transcripts()
                    if isinstance(message, dict) and cast(dict[str, object], message).get("text") == expected) == 1

    with finalizing_runner(5.0) as runner:
        _run_bot_with_delivery(monkeypatch, scenario, runner=runner)
