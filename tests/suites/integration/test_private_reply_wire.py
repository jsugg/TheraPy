"""Uncommitted provider words never travel in RTVI notifications."""

import asyncio
import json
from pathlib import Path
from typing import cast

import pytest
from pipecat.frames.frames import (
    Frame,
    LLMContextFrame,
    LLMFullResponseEndFrame,
    LLMFullResponseStartFrame,
    LLMTextFrame,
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


@pytest.mark.parametrize("kind", ["normal", "withheld", "apology"])
@pytest.mark.usefixtures("fixed_session_artifacts")
def test_private_provider_text_never_leaves_in_rtvi(
    monkeypatch: pytest.MonkeyPatch, data_dir: Path, kind: str
) -> None:
    del data_dir
    private = (
        "Estoy contigo. Podemos hablar de esto cuando quieras."
        if kind == "withheld"
        else "I am here with you. We can take our time today."
    )
    expected = (
        "I can reply only in English, Spanish, or Portuguese."
        if kind == "withheld"
        else pipeline.reply_deadline_note("en")
        if kind == "apology"
        else private
    )
    monkeypatch.setenv("THERAPY_TEST_MODE", "1")
    monkeypatch.setattr(pipeline, "SmallWebRTCTransport", _RecordingTransport)
    if kind == "apology":
        monkeypatch.setattr(pipeline, "_FOREGROUND_REPLY_DEADLINE_S", 0.03)

    class Provider(FrameProcessor):
        def __init__(self) -> None:
            _initialize_processor(self)

        async def process_frame(self, frame: Frame, direction: FrameDirection) -> None:
            await super().process_frame(frame, direction)
            if not isinstance(frame, LLMContextFrame):
                await self.push_frame(frame, direction)
                return
            if kind == "apology":
                try:
                    await asyncio.Event().wait()
                except asyncio.CancelledError:
                    await self.push_frame(LLMTextFrame(text=private))
                    await self.push_frame(LLMFullResponseEndFrame())
                    raise
            else:
                await self.push_frame(LLMFullResponseStartFrame())
                await self.push_frame(LLMTextFrame(text=private))
                await self.push_frame(LLMFullResponseEndFrame())

    monkeypatch.setattr(pipeline, "make_llm_service", Provider)

    async def scenario(handler: _AppMessageHandler, transport: object) -> None:
        transport = cast(_RecordingTransport, transport)
        await handler(
            transport, {"type": "reply_language", "language": "en"}, "test-client"
        )
        await handler(
            transport,
            {"type": "user_text", "text": "Please help me today."},
            "test-client",
        )
        await _until(
            lambda: _all_stored_assistant_turn_texts() == [expected],
            "canonical answer committed",
            2.0,
        )
        await _until(
            lambda: any(
                expected in json.dumps(m) for m in _recorded_assistant_transcripts()
            ),
            "canonical answer shown",
            1.0,
        )
        await _until(
            lambda: bool(transport.output_processor.tts_audio), "canonical audio", 1.0
        )
        for _ in range(100):
            await asyncio.sleep(0)
        messages = [
            cast(dict[str, object], m)
            for m in transport.output_processor.messages
            if isinstance(m, dict)
            and cast(dict[str, object], m).get("label") == "rtvi-ai"
        ]
        print(
            f"kind={kind} rtvi_types={sorted({str(m.get('type')) for m in messages})!r} rtvi_messages={messages!r}"
        )
        leaked = [
            m
            for m in messages
            if m.get("type") in {"bot-llm-text", "bot-transcription"}
            and private in json.dumps(m)
        ]
        assert leaked == [], (
            "private provider text bypassed the canonical relay on the wire"
        )
        if kind != "normal":
            assert private not in json.dumps(messages), (
                "withheld words escaped through another RTVI type"
            )

    with finalizing_runner(5.0) as runner:
        _run_bot_with_delivery(monkeypatch, scenario, runner=runner)
