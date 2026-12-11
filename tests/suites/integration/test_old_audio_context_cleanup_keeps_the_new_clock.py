import asyncio

import numpy as np
import pytest
from pipecat.frames.frames import Frame
from pipecat.observers.base_observer import FramePushed
from pipecat.processors.frame_processor import FrameDirection

from tests.suites.integration.test_first_audio_belongs_to_its_context import (
    _samples,  # pyright: ignore[reportPrivateUsage]
    _ScriptedSynthesis,  # pyright: ignore[reportPrivateUsage]
    _voice,  # pyright: ignore[reportPrivateUsage]
)
from tests.utils.type_contracts import MetricCall
from therapy.integrations.pipecat.observability import MetricsFrameAdapter


def test_an_old_empty_generator_and_context_end_cannot_cancel_the_new_context_clock(
    monkeypatch: pytest.MonkeyPatch, metric_calls: list[MetricCall]
) -> None:
    now = [100.0]
    voice = _voice(monkeypatch, _ScriptedSynthesis([[]], now))
    vars(voice)["_enable_metrics"] = True
    vars(voice)["_sample_rate"] = 16_000
    observer = MetricsFrameAdapter()

    async def pushed(
        frame: Frame, direction: FrameDirection = FrameDirection.DOWNSTREAM
    ) -> None:
        await observer.on_push_frame(
            FramePushed(
                source=voice,
                destination=voice,
                frame=frame,
                direction=direction,
                timestamp=0,
            )
        )

    monkeypatch.setattr(voice, "push_frame", pushed)

    async def scenario():
        await voice.create_audio_context("old")
        await voice.start_ttfb_metrics(start_time=100.0)
        await voice.create_audio_context("new")
        await voice.start_ttfb_metrics(start_time=200.0)
        assert [frame async for frame in voice.run_tts("Silent.", "old")] == []
        await voice.remove_audio_context("old")
        await voice.on_audio_context_completed("old")
        assert _samples(metric_calls) == []
        now[0] = 200.25
        audio = await voice._audio_frame(  # pyright: ignore[reportPrivateUsage]
            np.full(2_400, 0.25, np.float32), 24_000, "new"
        )
        assert audio.audio
        await voice.remove_audio_context("new")
        await voice.on_audio_context_completed("new")
        await voice.stop_all_metrics()

    asyncio.run(scenario())
    assert _samples(metric_calls) == [
        (
            "therapy_tts_time_to_first_audio_seconds",
            0.25,
            {"language_group": "unknown", "outcome": "success"},
        )
    ]
