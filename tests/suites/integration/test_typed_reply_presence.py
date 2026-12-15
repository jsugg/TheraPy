# pyright: reportPrivateUsage=false
from __future__ import annotations

import asyncio
from collections.abc import Mapping
from pathlib import Path
from typing import cast

import pytest
from pipecat.frames.frames import (
    BotStartedSpeakingFrame,
    BotStoppedSpeakingFrame,
    Frame,
    LLMConfigureOutputFrame,
    LLMContextFrame,
    LLMFullResponseEndFrame,
    LLMFullResponseStartFrame,
    LLMTextFrame,
    StartFrame,
)
from pipecat.processors.frame_processor import FrameDirection
from pipecat.services.llm_service import LLMService

from tests.suites.integration import test_voice_turn_pipeline as scenario
from tests.suites.integration.test_voice_turn_pipeline import (
    fixed_session_artifacts as fixed_session_artifacts,
)
from tests.utils.voice_pipeline_scenario import finalizing_runner
from therapy.integrations.pipecat import pipeline
from therapy.memory import MemoryStore
from therapy.voice import floor
from therapy.voice.protocol import presence_message


@pytest.mark.usefixtures("fixed_session_artifacts")
@pytest.mark.parametrize("speak", [False, True], ids=["off-to-on", "on-to-off"])
def test_typed_reply_presence_follows_its_recorded_speech_flag(
    monkeypatch: pytest.MonkeyPatch, data_dir: Path, speak: bool,
) -> None:
    monkeypatch.setenv("THERAPY_TEST_MODE", "1")
    monkeypatch.setattr(pipeline, "SmallWebRTCTransport", scenario._RecordingTransport)
    monkeypatch.setattr(floor, "_waiting", {})
    store = MemoryStore()
    session = store.create_session()
    committed, release, switch_applied, end_at_page = (asyncio.Event() for _ in range(4))
    speech_flags: list[bool | None] = []

    class Provider(LLMService):
        async def process_frame(self, frame: Frame, direction: FrameDirection) -> None:
            await super().process_frame(frame, direction)
            if isinstance(frame, LLMConfigureOutputFrame) and frame.skip_tts is speak:
                switch_applied.set()
            if isinstance(frame, LLMContextFrame):
                await self.push_frame(LLMFullResponseStartFrame())
                await self.push_frame(LLMTextFrame(text="This is the answer."))
                await self.push_frame(LLMFullResponseEndFrame())
            else:
                await self.push_frame(frame, direction)

    monkeypatch.setattr(pipeline, "DeterministicTestLLM", Provider)
    record = pipeline.BotTextRelay._record

    async def hold_recorded_reply(
        relay: pipeline.BotTextRelay, text: str, frame: LLMFullResponseEndFrame,
    ) -> object:
        result = await record(relay, text, frame)
        committed.set()
        await release.wait()
        return result

    monkeypatch.setattr(pipeline.BotTextRelay, "_record", hold_recorded_reply)
    process_output = scenario._RecordingOutput.process_frame

    async def observe_end(
        output: scenario._RecordingOutput, frame: Frame, direction: FrameDirection,
    ) -> None:
        await process_output(output, frame, direction)
        if isinstance(frame, LLMFullResponseEndFrame):
            speech_flags.append(frame.skip_tts)
            end_at_page.set()

    monkeypatch.setattr(scenario._RecordingOutput, "process_frame", observe_end)

    async def deliver(handler: scenario._AppMessageHandler, transport: object) -> None:
        assert isinstance(transport, scenario._RecordingTransport)
        output = transport.output_processor

        def page_messages(message_type: str) -> list[object]:
            return [
                message for message in output.messages
                if isinstance(message, dict) and cast(Mapping[str, object], message).get("type") == message_type
            ]

        def presence() -> list[object]:
            return page_messages("presence")

        await handler(transport, {"type": "voice_replies", "enabled": speak}, "c")
        await handler(transport, {"type": "user_text", "text": "My question."}, "c")
        await asyncio.wait_for(committed.wait(), 8)
        [answer] = [row for row in store.session_turns(session) if row["role"] == "assistant"]
        assert answer["modality"] == ("voice" if speak else "text")
        assert presence() == [presence_message("thinking")]
        assert floor.owner_is_waiting()

        await handler(transport, {"type": "voice_replies", "enabled": not speak}, "c")
        await asyncio.wait_for(switch_applied.wait(), 8)
        await handler(transport, {"type": "client_ready"}, "c")
        release.set()
        await asyncio.wait_for(end_at_page.wait(), 8)
        await scenario._until(
            lambda: bool(page_messages("session")),
            "client_ready response", 8,
        )
        assert speech_flags == [not speak]
        assert bool(output.tts_audio) is speak
        if speak:
            assert (presence(), floor.owner_is_waiting()) == ([presence_message("thinking")], True)
            # The recording transport has no playout device. Feed its actual
            # upstream speaking notifications at the point it would emit them.
            await output.push_frame(BotStartedSpeakingFrame(), FrameDirection.UPSTREAM)
            await scenario._until(
                lambda: presence()[-1] == presence_message("speaking"), "speaking presence", 8,
            )
            assert floor.owner_is_waiting()
            await output.push_frame(BotStoppedSpeakingFrame(), FrameDirection.UPSTREAM)
            await scenario._until(
                lambda: presence()[-1] == presence_message("listening"), "playout stop presence", 8,
            )
        assert (presence()[-1], floor.owner_is_waiting()) == (presence_message("listening"), False)

    with finalizing_runner(5) as runner:
        scenario._run_bot_with_delivery(
            monkeypatch, deliver, new_session=False, resume_session_id=session,
            resume_session_resolved=True, durable_voice=False, runner=runner,
        )


@pytest.mark.usefixtures("fixed_session_artifacts")
def test_typed_turn_before_start_frame_reaches_presence_relay_is_not_dropped(
    monkeypatch: pytest.MonkeyPatch, data_dir: Path,
) -> None:
    """A typed turn arriving while StartFrame is still upstream must not drop presence or echo."""
    monkeypatch.setenv("THERAPY_TEST_MODE", "1")
    monkeypatch.setattr(pipeline, "SmallWebRTCTransport", scenario._RecordingTransport)
    monkeypatch.setattr(floor, "_waiting", {})
    store = MemoryStore()
    session = store.create_session()
    start_held = asyncio.Event()
    release_start = asyncio.Event()
    end_at_page = asyncio.Event()

    turn_relay_process = pipeline.TurnRelay.process_frame

    async def hold_start_upstream(
        relay: pipeline.TurnRelay, frame: Frame, direction: FrameDirection,
    ) -> None:
        if isinstance(frame, StartFrame):
            start_held.set()
            await release_start.wait()
        await turn_relay_process(relay, frame, direction)

    monkeypatch.setattr(pipeline.TurnRelay, "process_frame", hold_start_upstream)

    process_output = scenario._RecordingOutput.process_frame

    async def observe_end(
        output: scenario._RecordingOutput, frame: Frame, direction: FrameDirection,
    ) -> None:
        await process_output(output, frame, direction)
        if isinstance(frame, LLMFullResponseEndFrame):
            end_at_page.set()

    monkeypatch.setattr(scenario._RecordingOutput, "process_frame", observe_end)

    async def deliver(handler: scenario._AppMessageHandler, transport: object) -> None:
        assert isinstance(transport, scenario._RecordingTransport)
        output = transport.output_processor

        def page_messages(message_type: str) -> list[dict[str, object]]:
            return [
                cast(dict[str, object], message)
                for message in output.messages
                if isinstance(message, dict)
                and cast(Mapping[str, object], message).get("type") == message_type
            ]

        await asyncio.wait_for(start_held.wait(), 8)
        send_task = asyncio.create_task(
            handler(transport, {"type": "user_text", "text": "Early typed turn."}, "c")
        )
        await scenario._until(
            lambda: any(
                row["role"] == "user" and row["text"] == "Early typed turn."
                for row in store.session_turns(session)
            ),
            "early typed turn recorded",
            8,
        )
        await asyncio.sleep(0.05)
        release_start.set()
        await asyncio.wait_for(send_task, 8)
        await asyncio.wait_for(end_at_page.wait(), 8)

        presence = page_messages("presence")
        assert presence_message("thinking") in presence, f"dropped thinking presence: {presence}"
        user_echoes = [
            msg
            for msg in page_messages("transcript")
            if msg.get("role") == "user" and msg.get("text") == "Early typed turn."
        ]
        assert len(user_echoes) == 1, f"dropped user transcript echo: {user_echoes}"

    with finalizing_runner(5) as runner:
        scenario._run_bot_with_delivery(
            monkeypatch, deliver, new_session=False, resume_session_id=session,
            resume_session_resolved=True, durable_voice=False, runner=runner,
        )
