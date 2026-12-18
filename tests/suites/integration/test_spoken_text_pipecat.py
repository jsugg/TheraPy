# pyright: reportPrivateUsage=false
from __future__ import annotations

import ast
import asyncio
import inspect
from collections.abc import Sequence
from pathlib import Path
from typing import Any, cast

import numpy as np
import pytest
from numpy.typing import NDArray
from pipecat.frames.frames import (
    Frame,
    LLMContextFrame,
    LLMFullResponseEndFrame,
    LLMFullResponseStartFrame,
    LLMTextFrame,
)
from pipecat.processors.frame_processor import FrameDirection, FrameProcessor
from pipecat.services.kokoro.tts import KokoroTTSSettings
from pipecat.transcriptions.language import Language

from tests.suites.integration import test_voice_turn_pipeline as scenario
from tests.suites.integration.inference_decoder_fixture import ShortAudioSynthesizer
from tests.suites.integration.test_voice_turn_pipeline import (
    fixed_session_artifacts as fixed_session_artifacts,
)
from tests.utils.pipecat_frames_harness import (
    _SERVICE_DONE,
    _DelegatedSynthesis,
    _service_audio,
)
from tests.utils.voice_pipeline_scenario import finalizing_runner
from therapy.inference import client as inference
from therapy.inference.client import SynthesisStream
from therapy.integrations.pipecat import pipeline
from therapy.memory import MemoryStore


def _install_production_voice(monkeypatch: pytest.MonkeyPatch) -> _DelegatedSynthesis:
    monkeypatch.setattr(pipeline, "_uses_inference_service", lambda: True)

    class Synthesis(_DelegatedSynthesis):
        def synthesize(self, text: str, **kwargs: Any) -> SynthesisStream:
            stream = super().synthesize(text, **kwargs)
            samples, _rate = ShortAudioSynthesizer().synthesize(text)
            loop = asyncio.get_running_loop()
            loop.call_soon(
                stream.deliver, _service_audio(0, cast(NDArray[np.float32], samples))
            )
            loop.call_soon(stream.deliver, _SERVICE_DONE)
            return stream

    synthesis = Synthesis()
    monkeypatch.setattr(inference, "inference_client", lambda: synthesis)
    monkeypatch.setattr(
        pipeline,
        "_DeterministicTestTTS",
        lambda: pipeline._SharedVoiceKokoroTTSService(
            settings=KokoroTTSSettings(voice="af_heart", language=Language.EN),
        ),
    )
    return synthesis


@pytest.mark.parametrize(
    "reply", ["Good *morning* 🌞! **Ready**?", "That makes sense. 🎉🎉", "🎉🎉"]
)
@pytest.mark.usefixtures("fixed_session_artifacts")
def test_only_synthesizer_text_loses_marks_and_the_next_reply_finishes(
    monkeypatch: pytest.MonkeyPatch,
    data_dir: Path,
    reply: str,
) -> None:
    del data_dir
    monkeypatch.setenv("THERAPY_TEST_MODE", "1")
    monkeypatch.setattr(pipeline, "SmallWebRTCTransport", scenario._RecordingTransport)
    synthesis = _install_production_voice(monkeypatch)
    histories: list[Sequence[Any]] = []
    completed: list[object] = []
    aggregated = asyncio.Event()
    aggregator = pipeline._CanonicalReplyAwareAssistantAggregator
    real_aggregate = aggregator.push_aggregation

    async def aggregate(self: Any) -> str:
        text = await real_aggregate(self)
        aggregated.set()
        return text

    monkeypatch.setattr(aggregator, "push_aggregation", aggregate)
    real_init = pipeline.AssistantVoiceArchiver.__init__

    def init(self: Any, **kwargs: Any) -> None:
        text_complete = kwargs["text_answer_completed"]

        def completed_text(turn_id: int | None) -> None:
            completed.append(turn_id)
            text_complete(turn_id)

        kwargs["text_answer_completed"] = completed_text
        real_init(self, **kwargs)

    monkeypatch.setattr(pipeline.AssistantVoiceArchiver, "__init__", init)
    real_complete = pipeline.AssistantVoiceArchiver._note_answer_complete

    def note_complete(self: pipeline.AssistantVoiceArchiver, execution: Any) -> None:
        completed.append(execution)
        real_complete(self, execution)

    monkeypatch.setattr(
        pipeline.AssistantVoiceArchiver, "_note_answer_complete", note_complete
    )

    class Reply(pipeline.DeterministicTestLLM):
        async def process_frame(self, frame: Frame, direction: FrameDirection) -> None:
            if not isinstance(frame, LLMContextFrame):
                await super().process_frame(frame, direction)
                return
            await FrameProcessor.process_frame(self, frame, direction)
            histories.append(list(frame.context.get_messages()))
            await self.push_frame(LLMFullResponseStartFrame())
            await self.push_frame(
                LLMTextFrame(text=reply if len(histories) == 1 else "Next answer.")
            )
            await self.push_frame(LLMFullResponseEndFrame())

    monkeypatch.setattr(pipeline, "make_llm_service", Reply)

    async def deliver(handler: scenario._AppMessageHandler, transport: object) -> None:
        await handler(
            transport, {"type": "user_text", "text": "Hello, how are you?"}, "c"
        )
        await scenario._until(lambda: len(completed) == 1, "first reply finished", 5.0)
        await asyncio.wait_for(aggregated.wait(), 5.0)
        await handler(transport, {"type": "user_text", "text": "Please continue."}, "c")
        await scenario._until(lambda: len(completed) == 2, "next reply finished", 5.0)

    with finalizing_runner(5.0) as runner:
        scenario._run_bot_with_delivery(monkeypatch, deliver, runner=runner)

    displayed = [
        cast(dict[str, object], message)["text"]
        for message in scenario._recorded_assistant_transcripts()
    ]
    session_id = str(MemoryStore().sessions()[0]["id"])
    assert displayed == [reply, "Next answer."]
    assert scenario._stored_assistant_turn_texts(session_id) == [reply, "Next answer."]
    assert any(
        message.get("role") == "assistant" and message.get("content") == reply
        for message in histories[1]
    ), histories[1]
    requested = [request["text"].strip() for request in synthesis.requests]
    expected = {
        "Good *morning* 🌞! **Ready**?": ["Good morning!", "Ready?", "Next answer."],
        "That makes sense. 🎉🎉": ["That makes sense.", "Next answer."],
        "🎉🎉": ["Next answer."],
    }
    assert requested == expected[reply]


def test_every_spoken_reply_path_reaches_the_shared_synthesis_seam() -> None:
    source = inspect.getsource(pipeline)
    tree = ast.parse(source)
    functions = {
        node.name: node
        for node in ast.walk(tree)
        if isinstance(node, ast.AsyncFunctionDef | ast.FunctionDef)
    }
    routes = {
        "_voice_opening": "LLMTextFrame",
        "_voice_onward": "LLMTextFrame",
        "_run_stream_close": "LLMTextFrame",
        "_finish_intake_at_deadline": "LLMTextFrame",
        "_finish_at_deadline": "LLMTextFrame",
        "_canonical_reply_response_frames": "_CanonicalReplyTextFrame",
        "_queue_reconnect_courtesy": "_ReconnectCourtesyRequestFrame",
    }
    for route, frame in routes.items():
        assert frame in ast.unparse(functions[route]), route
    canonical = next(
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.ClassDef) and node.name == "_CanonicalReplyTextFrame"
    )
    assert "LLMTextFrame" in [ast.unparse(base) for base in canonical.bases]
    assert (
        "foreground_reply_finalizer,\n            bot_text_relay,\n            tts,"
        in source
    )
    assert "tts = await load_off_the_event_loop(build_the_voice)" in source
    seam = ast.unparse(functions["run_tts"])
    assert "text = spoken_text(text)" in seam
    assert seam.index("text = spoken_text(text)") < seam.index(
        "inference_client().synthesize("
    )
    assert seam.index("text = spoken_text(text)") < seam.index(
        "espeak_copies.phonemize("
    )


@pytest.mark.parametrize("silent_reply", ["🎉🎉", '<break time="2s"/>'])
@pytest.mark.usefixtures("fixed_session_artifacts")
def test_silent_voice_reply_is_complete_and_is_not_revoiced_after_restart(
    monkeypatch: pytest.MonkeyPatch,
    data_dir: Path,
    silent_reply: str,
) -> None:
    del data_dir
    monkeypatch.setenv("THERAPY_TEST_MODE", "1")
    monkeypatch.setattr(pipeline, "SmallWebRTCTransport", scenario._RecordingTransport)
    scenario._simulate_stt_on_release(monkeypatch, "Original question.")
    synthesis = _install_production_voice(monkeypatch)
    store = MemoryStore()
    turn_id = "silent-reply-before-reconnect"
    replies: list[str] = []

    class Reply(pipeline.DeterministicTestLLM):
        async def process_frame(self, frame: Frame, direction: FrameDirection) -> None:
            if not isinstance(frame, LLMContextFrame):
                await super().process_frame(frame, direction)
                return
            await FrameProcessor.process_frame(self, frame, direction)
            text = silent_reply if not replies else "Next answer."
            replies.append(text)
            await self.push_frame(LLMFullResponseStartFrame())
            await self.push_frame(LLMTextFrame(text=text))
            await self.push_frame(LLMFullResponseEndFrame())

    monkeypatch.setattr(pipeline, "make_llm_service", Reply)

    def finished() -> bool:
        intake = store.voice_intake(turn_id, include_pcm=False)
        return intake is not None and intake.state == "completed"

    async def deliver(handler: scenario._AppMessageHandler, transport: object) -> None:
        await scenario._deliver_audio_turn(handler, transport, turn_id)
        await scenario._until(finished, "silent reply intake completed", 5.0)
        assert synthesis.requests == []
        await handler(transport, {"type": "user_text", "text": "Please continue."}, "c")
        await scenario._until(
            lambda: len(scenario._recorded_assistant_transcripts()) == 2,
            "next reply delivered",
            5.0,
        )

    with finalizing_runner(5.0) as runner:
        scenario._run_bot_with_delivery(monkeypatch, deliver, runner=runner)

    intake = store.voice_intake(turn_id, include_pcm=False)
    assert intake is not None
    assert intake.assistant_turn_id is not None
    session_id = intake.session_id
    assert store.turn_audio_path(session_id, intake.assistant_turn_id) is None
    assert store.claim_pending_voice_replies(session_id, claimant="restart-probe") == []
    assert store.session_owes_voice_work(session_id) == frozenset()
    [silent] = [
        row
        for row in store.session_turns(session_id)
        if row["id"] == intake.assistant_turn_id
    ]
    assert silent["text"] == silent_reply
    assert silent["modality"] == "text"
    assert len(store.voice_reply_publications(session_id)) == 1

    async def after_restart(
        handler: scenario._AppMessageHandler, transport: object
    ) -> None:
        await handler(
            transport, {"type": "user_text", "text": "Continue after reconnect."}, "c"
        )
        await scenario._until(
            lambda: len(replies) == 3 and len(synthesis.requests) == 2,
            "restart reply answered without revoicing",
            5.0,
        )

    with finalizing_runner(5.0) as runner:
        scenario._run_bot_with_delivery(
            monkeypatch,
            after_restart,
            new_session=False,
            resume_session_id=session_id,
            resume_session_resolved=True,
            runner=runner,
        )

    assert scenario._stored_assistant_turn_texts(session_id) == [
        silent_reply,
        "Next answer.",
        "Next answer.",
    ]
    assert [request["text"].strip() for request in synthesis.requests] == [
        "Next answer.",
        "Next answer.",
    ]
    assert store.session_owes_voice_work(session_id) == frozenset()
