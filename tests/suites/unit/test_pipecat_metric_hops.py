"""One measurement per emission across Pipecat processor hops."""

import asyncio
from itertools import pairwise

import pytest
from pipecat.frames.frames import (
    BotStoppedSpeakingFrame,
    ErrorFrame,
    Frame,
    MetricsFrame,
    TTSAudioRawFrame,
    TTSStartedFrame,
    TTSStoppedFrame,
)
from pipecat.metrics.metrics import (
    LLMTokenUsage,
    LLMUsageMetricsData,
    ProcessingMetricsData,
    TTFBMetricsData,
    TTSUsageMetricsData,
)
from pipecat.observers.base_observer import FramePushed
from pipecat.processors.frame_processor import FrameDirection, FrameProcessor

from tests.utils.type_contracts import MetricCall
from therapy.integrations.pipecat.observability import MetricsFrameAdapter


class FakeTTS(FrameProcessor):
    pass


async def _forward(
    adapter: MetricsFrameAdapter,
    producer: FrameProcessor,
    frame: Frame,
    direction: FrameDirection = FrameDirection.DOWNSTREAM,
) -> None:
    path = [producer] + [FrameProcessor() for _ in range(11)]
    for source, destination in pairwise(path):
        await adapter.on_push_frame(
            FramePushed(
                source=source,
                destination=destination,
                frame=frame,
                direction=direction,
                timestamp=0,
            )
        )


@pytest.mark.parametrize(
    ("metric", "value"),
    [
        ("therapy_tts_requests_total", 1),
        ("therapy_tts_characters_total", 20),
        ("therapy_tts_synthesis_seconds", 0.25),
        ("therapy_tts_realtime_factor", 0.25),
        ("therapy_tts_time_to_first_audio_seconds", 0.125),
    ],
)
def test_forwarded_tts_metrics_count_each_utterance_once(
    metric_calls: list[MetricCall], metric: str, value: float
) -> None:
    tts = FakeTTS()
    adapter = MetricsFrameAdapter()

    async def scenario() -> None:
        for turn in (1, 2):
            await _forward(adapter, tts, TTSStartedFrame())
            for item in (
                TTSUsageMetricsData(processor=tts.name, value=20),
                ProcessingMetricsData(processor=tts.name, value=0.25),
                TTFBMetricsData(processor=tts.name, value=0.125),
            ):
                await _forward(adapter, tts, MetricsFrame([item]))
            await _forward(
                adapter,
                tts,
                TTSAudioRawFrame(
                    audio=bytes(32_000), sample_rate=16_000, num_channels=1
                ),
            )
            await _forward(adapter, tts, TTSStoppedFrame())
            await _forward(adapter, FrameProcessor(), BotStoppedSpeakingFrame())
            samples = [v for name, v, _ in metric_calls if name == metric]
            assert samples == [value] * turn

    asyncio.run(scenario())


def test_forwarded_llm_usage_and_first_token_count_each_response_once(
    metric_calls: list[MetricCall],
) -> None:
    llm = FrameProcessor(name="AnthropicLLMService#0")
    adapter = MetricsFrameAdapter(provider="anthropic")

    async def scenario() -> None:
        for turn in (1, 2):
            for item in (
                LLMUsageMetricsData(
                    processor=llm.name,
                    value=LLMTokenUsage(
                        prompt_tokens=13, completion_tokens=8, total_tokens=21
                    ),
                ),
                TTFBMetricsData(processor=llm.name, value=0.5),
            ):
                await _forward(adapter, llm, MetricsFrame([item]))
            for metric, value in (
                ("therapy_llm_input_tokens_total", 13),
                ("therapy_llm_output_tokens_total", 8),
                ("therapy_llm_time_to_first_token_seconds", 0.5),
            ):
                samples = [v for name, v, _ in metric_calls if name == metric]
                assert samples == [value] * turn

    asyncio.run(scenario())


def test_forwarded_upstream_errors_count_each_failed_synthesis_once(
    metric_calls: list[MetricCall],
) -> None:
    tts = FakeTTS()
    adapter = MetricsFrameAdapter()

    async def scenario() -> None:
        for turn in (1, 2):
            await _forward(adapter, tts, TTSStartedFrame())
            await _forward(
                adapter,
                tts,
                ErrorFrame("failed", processor=tts),
                FrameDirection.UPSTREAM,
            )
            errors = [
                name
                for name, _, attrs in metric_calls
                if attrs.get("outcome") == "error"
            ]
            assert errors.count("therapy_tts_requests_total") == turn
            assert errors.count("therapy_tts_synthesis_seconds") == turn

    asyncio.run(scenario())


def test_forwarded_startup_timings_are_not_measurements(
    metric_calls: list[MetricCall],
) -> None:
    tts = FakeTTS()
    llm = FrameProcessor(name="AnthropicLLMService#0")
    adapter = MetricsFrameAdapter()
    seed = MetricsFrame(
        [
            TTFBMetricsData(processor=llm.name, value=0.0),
            TTFBMetricsData(processor=tts.name, value=0.0),
            ProcessingMetricsData(processor=tts.name, value=0.0),
        ]
    )

    async def scenario() -> None:
        for source in (llm, tts):
            await _forward(adapter, source, seed)
        measured = MetricsFrame(
            [TTFBMetricsData(processor=llm.name, model="model", value=0.0)]
        )
        await _forward(adapter, llm, measured)

    asyncio.run(scenario())
    assert [(name, value) for name, value, _ in metric_calls] == [
        ("therapy_llm_time_to_first_token_seconds", 0.0)
    ]


def test_upstream_metrics_are_not_measurements(metric_calls: list[MetricCall]) -> None:
    tts = FakeTTS()
    frame = MetricsFrame([TTFBMetricsData(processor=tts.name, value=0.25)])
    asyncio.run(_forward(MetricsFrameAdapter(), tts, frame, FrameDirection.UPSTREAM))
    assert metric_calls == []
