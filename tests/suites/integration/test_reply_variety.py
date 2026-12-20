# pyright: reportPrivateUsage=false
"""Different replies can still be the same reaction over and over."""

from __future__ import annotations

import asyncio
from collections.abc import AsyncGenerator
from pathlib import Path
from typing import cast

import pytest
from pipecat.frames.frames import Frame, LLMContextFrame, LLMTextFrame
from pipecat.processors.frame_processor import FrameDirection

from tests.suites.integration import test_voice_turn_pipeline as voice
from therapy import extensions
from therapy.dialogue import responder
from therapy.dialogue.policy import reply_language_reminder
from therapy.extensions import ReplyPolicyOverride, WorkerPolicy
from therapy.integrations.pipecat import pipeline
from therapy.knowledge.context import TurnContext
from therapy.memory import MemoryStore

pytestmark = pytest.mark.integration

PRIOR = (
    ("I have some clay.", "That sounds fun. What will you make?"),
    ("A small mug.", "That sounds lovely. What color will it be?"),
)
LATEST = "Blue. How do I keep the handle attached?"
ANSWER = "Score both surfaces and add a little slip."


@pytest.mark.parametrize("guarded", [False, True])
def test_resumed_voice_steers_before_speech_once_without_replaying(
    monkeypatch: pytest.MonkeyPatch, data_dir: Path, guarded: bool,
) -> None:
    store = MemoryStore(data_dir)
    store.set_conversation_style("short_clear")
    session = store.create_session()
    for question, answer in PRIOR:
        store.add_turn(session, "user", "text", "en", question)
        store.add_turn(session, "assistant", "text", "en", answer)
    requests: list[str] = []
    spoken: list[str] = []

    class RecordingVoice(pipeline._DeterministicTestTTS):
        async def process_frame(self, frame: Frame, direction: FrameDirection) -> None:
            if direction == FrameDirection.DOWNSTREAM and isinstance(frame, LLMTextFrame):
                spoken.append(frame.text)
            await super().process_frame(frame, direction)

    monkeypatch.setattr(pipeline, "_DeterministicTestTTS", RecordingVoice)
    monkeypatch.setenv("THERAPY_TEST_MODE", "1")
    monkeypatch.setenv("THERAPY_REPLY_STREAMING", "on")
    monkeypatch.setattr(pipeline, "SmallWebRTCTransport", voice._RecordingTransport)
    voice._simulate_stt_on_release(monkeypatch, LATEST)

    if guarded:
        async def stream(self: object, messages: list[responder.Message]) -> AsyncGenerator[str]:
            requests.append(str(messages))
            yield ANSWER

        monkeypatch.setattr(responder._DeterministicResponder, "stream_messages", stream)
        monkeypatch.setattr(extensions, "_worker_policies", (WorkerPolicy(
            reply_policy=lambda _: ReplyPolicyOverride(requires_draft_qualification=False),
        ),))
    else:
        class RecordingModel(pipeline.DeterministicTestLLM):
            async def process_frame(self, frame: Frame, direction: FrameDirection) -> None:
                if isinstance(frame, LLMContextFrame):
                    adapter = pipeline._signed_thought_adapter()()
                    params = adapter.get_llm_invocation_params(frame.context, enable_prompt_caching=False)
                    requests.append(str(params["messages"]))
                await super().process_frame(frame, direction)

        monkeypatch.setattr(pipeline, "DeterministicTestLLM", RecordingModel)

    async def deliver(handler: voice._AppMessageHandler, transport: object) -> None:
        await handler(transport, {"type": "voice_replies", "enabled": True}, "test-client")
        await voice._deliver_audio_turn(handler, transport, "pottery", capture_mode="hands_free")
        assert await voice._await_acks(1) == 1
        assert len(await voice._await_assistant_turns(session, 3)) == 3

    voice._run_bot_with_delivery(monkeypatch, deliver, new_session=False, resume_session_id=session)
    [wire] = requests
    assert wire.count("repeated an opening") == 1
    assert "two questions" in wire
    assert wire.index(PRIOR[-1][1]) < wire.index("repeated an opening") < wire.index(LATEST)
    assert wire.count(LATEST) == 1
    [published] = voice._recorded_assistant_transcripts()
    transcript = store.session_transcript(session)
    assert "repeated an opening" not in str(transcript)
    assert "".join(spoken).strip() == transcript[-1]["text"]
    if guarded:
        assert ANSWER in str(published)


@pytest.mark.parametrize("anthropic", [True, False])
@pytest.mark.parametrize("memory", [None, "The user enjoys pottery."])
def test_http_turn_keeps_verbatim_history_and_steers_in_the_reply_language(
    monkeypatch: pytest.MonkeyPatch, anthropic: bool, memory: str | None,
) -> None:
    client = (
        responder._AnthropicResponder("test") if anthropic
        else responder._OpenAICompatibleResponder("test", "https://fixture.invalid", None)
    )
    seen: list[list[responder.Message]] = []

    async def record(messages: list[responder.Message]) -> str:
        seen.append(messages)
        return "Use argila úmida."

    monkeypatch.setattr(client, "complete_messages", record)
    history = [
        {"role": role, "content": content}
        for user, answer in PRIOR
        for role, content in (("user", user), ("assistant", answer))
    ]
    expected = [dict(message) for message in history]
    text = "Responda em português."
    asyncio.run(client.respond(text, cast(TurnContext, {"note": memory}), history=history, language="pt"))
    [request] = seen
    assert request[1:] == [*expected, {"role": "user", "content": text}]
    assert history == expected
    prompt = request[0]["content"]
    assert prompt.count("repetiu o início") == 1
    assert prompt.index("repetiu o início") < prompt.index(reply_language_reminder("pt"))
    if memory:
        assert prompt.index("repetiu o início") < prompt.index(memory) < prompt.index(reply_language_reminder("pt"))
    assert PRIOR[0][1] not in prompt
