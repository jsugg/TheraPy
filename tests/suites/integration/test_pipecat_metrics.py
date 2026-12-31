"""Pipecat frame-to-owned-metric regression coverage."""

import asyncio

import pytest
from pipecat.frames.frames import (
    BotStartedSpeakingFrame,
    BotStoppedSpeakingFrame,
    CancelFrame,
    ErrorFrame,
    Frame,
    LLMFullResponseEndFrame,
    LLMTextFrame,
    MetricsFrame,
    TTSAudioRawFrame,
    TTSStartedFrame,
    UserStartedSpeakingFrame,
)
from pipecat.metrics.metrics import ProcessingMetricsData, TTSUsageMetricsData
from pipecat.observers.base_observer import FramePushed
from pipecat.processors.frame_processor import FrameDirection, FrameProcessor

from tests.utils.type_contracts import MetricCall
from therapy.dialogue.modality import ReplyModality
from therapy.integrations.pipecat.observability import MetricsFrameAdapter
from therapy.integrations.pipecat.pipeline import BotTextRelay, PresenceRelay


class FakeTTS(FrameProcessor):
    """Processor whose finite component classifier resolves to TTS."""


def _pushed(processor: FrameProcessor, frame: Frame) -> FramePushed:
    return FramePushed(
        source=processor,
        destination=processor,
        frame=frame,
        direction=FrameDirection.DOWNSTREAM,
        timestamp=0,
    )


def test_input_audio_probe_measures_received_audio_content_free(
    metric_calls: list[MetricCall],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The probe turns received audio into seconds + RMS metrics, carrying no content.

    Field triage instrument: comparing these received-audio metrics against
    therapy_utterance_audio_seconds (what VAD/STT actually decoded) separates a
    transport/client loss from a VAD loss — the split behind the owner's long
    message arriving as a single ~4 s decode.
    """
    import numpy as np
    from pipecat.frames.frames import InputAudioRawFrame

    from therapy.integrations.pipecat.pipeline import InputAudioProbe

    probe = InputAudioProbe()

    async def _swallow(
        frame: Frame, direction: FrameDirection = FrameDirection.DOWNSTREAM
    ) -> None:
        del frame, direction

    monkeypatch.setattr(probe, "push_frame", _swallow)
    # One whole second of constant-level 16 kHz mono int16 PCM: |sample| = 1000,
    # so RMS is exactly 1000 and the emitted duration is exactly 1.0 s.
    audio = np.full(16_000, 1000, dtype=np.int16).tobytes()

    async def scenario() -> None:
        await probe.process_frame(
            InputAudioRawFrame(audio=audio, sample_rate=16_000, num_channels=1),
            FrameDirection.DOWNSTREAM,
        )

    asyncio.run(scenario())

    assert ("therapy_input_audio_seconds_total", 1.0, {}) in metric_calls
    assert ("therapy_input_audio_rms", 1000.0, {}) in metric_calls
    assert all(attributes == {} for _, _, attributes in metric_calls)


def test_metrics_adapter_emits_tts_request_synthesis_and_realtime_factor(
    metric_calls: list[MetricCall],
) -> None:
    processor = FakeTTS(name="KokoroTTSService")
    adapter = MetricsFrameAdapter()

    async def scenario() -> None:
        await adapter.on_push_frame(
            _pushed(
                processor,
                MetricsFrame(
                    [
                        TTSUsageMetricsData(
                            processor="KokoroTTSService", model=None, value=20
                        ),
                        ProcessingMetricsData(
                            processor="KokoroTTSService", model=None, value=0.25
                        ),
                    ]
                ),
            )
        )
        await adapter.on_push_frame(
            _pushed(
                processor,
                TTSAudioRawFrame(
                    audio=b"\0" * 32_000, sample_rate=16_000, num_channels=1
                ),
            )
        )
        await adapter.on_push_frame(_pushed(processor, BotStoppedSpeakingFrame()))

    asyncio.run(scenario())

    assert (
        "therapy_tts_requests_total",
        1,
        {"language_group": "unknown", "outcome": "success"},
    ) in metric_calls
    assert (
        "therapy_tts_synthesis_seconds",
        0.25,
        {"language_group": "unknown", "outcome": "success"},
    ) in metric_calls
    assert (
        "therapy_tts_realtime_factor",
        0.25,
        {"language_group": "unknown", "outcome": "success"},
    ) in metric_calls


def test_metrics_adapter_emits_bounded_tts_failure_without_error_content(
    metric_calls: list[MetricCall],
) -> None:
    processor = FakeTTS()
    adapter = MetricsFrameAdapter()

    async def scenario() -> None:
        await adapter.on_push_frame(_pushed(processor, TTSStartedFrame()))
        await adapter.on_push_frame(
            _pushed(processor, ErrorFrame("private-tts-error-canary"))
        )

    asyncio.run(scenario())

    assert (
        "therapy_tts_requests_total",
        1,
        {"language_group": "unknown", "outcome": "error"},
    ) in metric_calls
    assert any(
        name == "therapy_tts_synthesis_seconds" and attributes["outcome"] == "error"
        for name, _, attributes in metric_calls
    )
    assert "private-tts-error-canary" not in repr(metric_calls)


def test_a_tts_error_with_no_start_frame_reports_no_synthesis_time(
    metric_calls: list[MetricCall],
) -> None:
    """A synthesis that was never seen starting is unknown-length, not zero-length.

    The adapter learns when synthesis began from a started frame. An error can
    arrive without one -- the processor failed before announcing itself, or the
    adapter attached mid-turn -- and the interval is then genuinely unknown. The
    site used to substitute 0.0, which lands in the same histogram as a real
    measurement and reads as the fastest synthesis the service ever did; enough
    of them drag the low quantiles somewhere no request has ever been.

    Observation window: the whole `asyncio.run` below. Every metric the adapter
    emits for these two frames is already in `metric_calls` when it returns, so
    the two negative assertions are reading a finished list, not racing one.
    """
    processor = FakeTTS()
    adapter = MetricsFrameAdapter()

    async def scenario() -> None:
        await adapter.on_push_frame(
            _pushed(processor, ErrorFrame("private-tts-error-canary"))
        )

    asyncio.run(scenario())

    # The failure itself is still counted -- withholding the duration must not
    # cost us the error, or an outage looks like silence.
    assert (
        "therapy_tts_requests_total",
        1,
        {"language_group": "unknown", "outcome": "error"},
    ) in metric_calls
    assert not [
        call for call in metric_calls if call[0] == "therapy_tts_synthesis_seconds"
    ]
    # And it is not blamed on the clock, which was never read.
    assert not [
        call
        for call in metric_calls
        if call[0] == "therapy_clock_incoherent_reads_total"
    ]


def test_turn_and_barge_in_metrics_are_content_free(
    metric_calls: list[MetricCall],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    pushed: list[Frame] = []

    async def capture_frame(
        frame: Frame, direction: FrameDirection = FrameDirection.DOWNSTREAM
    ) -> None:
        del direction
        pushed.append(frame)

    turn = BotTextRelay(lambda: "en", lambda: "text")
    presence = PresenceRelay(ReplyModality())
    monkeypatch.setattr(turn, "push_frame", capture_frame)
    monkeypatch.setattr(presence, "push_frame", capture_frame)

    async def process(processor: BotTextRelay | PresenceRelay, frame: Frame) -> None:
        await processor.process_frame(frame, FrameDirection.DOWNSTREAM)

    async def scenario() -> None:
        await process(turn, LLMTextFrame("private-turn-canary"))
        await process(turn, LLMFullResponseEndFrame())
        await process(turn, LLMFullResponseEndFrame())
        await process(presence, BotStartedSpeakingFrame())
        await process(presence, UserStartedSpeakingFrame())
        await process(presence, BotStoppedSpeakingFrame())
        await process(presence, BotStartedSpeakingFrame())
        await process(presence, UserStartedSpeakingFrame())
        await process(presence, CancelFrame())

    asyncio.run(scenario())

    turns = [
        attributes
        for name, _, attributes in metric_calls
        if name == "therapy_conversation_turns_total"
    ]
    assert turns == [
        {"modality": "text", "language_group": "en", "outcome": "success"},
        {"modality": "text", "language_group": "en", "outcome": "incomplete"},
    ]
    assert [
        attributes["outcome"]
        for name, _, attributes in metric_calls
        if name == "therapy_barge_ins_total"
    ] == ["success", "error"]
    assert [
        attributes["outcome"]
        for name, _, attributes in metric_calls
        if name == "therapy_barge_in_stop_seconds"
    ] == ["success", "error"]
    assert "private-turn-canary" not in repr(metric_calls)
