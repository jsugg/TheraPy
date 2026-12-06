from __future__ import annotations

import asyncio
import types

import numpy as np
import pytest

pytest.importorskip("pipecat")

from pipecat.frames.frames import (  # noqa: E402
    InputAudioRawFrame,
    LLMFullResponseEndFrame,
    LLMTextFrame,
    OutputTransportMessageUrgentFrame,
    TTSAudioRawFrame,
    UserStoppedSpeakingFrame,
)

from tests.utils.pipecat_frames_harness import (  # noqa: E402
    DOWN,
    MetricCall,
)
from tests.utils.pipecat_frames_harness import Clock as _Clock  # noqa: E402
from tests.utils.pipecat_frames_harness import capture as _capture  # noqa: E402
from tests.utils.pipecat_frames_harness import messages as _messages  # noqa: E402
from tests.utils.pipecat_frames_harness import metrics as metrics  # noqa: E402
from tests.utils.pipecat_frames_harness import named as _named  # noqa: E402
from tests.utils.pipecat_frames_harness import of_type as _of_type  # noqa: E402
from therapy.integrations.pipecat import pipeline  # noqa: E402
from therapy.integrations.pipecat.pipeline import (  # noqa: E402
    BotTextRelay,
    InputAudioProbe,
    TTFAMonitor,
)


def test_ttfa_monitor_records_ttfa_exactly_once_per_turn(
    monkeypatch: pytest.MonkeyPatch, metrics: list[MetricCall]
) -> None:
    clock = _Clock(10.0)
    monkeypatch.setattr(pipeline, "time", types.SimpleNamespace(monotonic=clock))
    monitor = TTFAMonitor()
    _capture(monkeypatch, monitor)
    asyncio.run(monitor.process_frame(UserStoppedSpeakingFrame(), DOWN))  # turn starts
    clock.value = 10.5
    audio = TTSAudioRawFrame(audio=b"\x00\x00", sample_rate=16_000, num_channels=1)
    asyncio.run(monitor.process_frame(audio, DOWN))  # first audio → record once
    clock.value = 11.0
    asyncio.run(monitor.process_frame(audio, DOWN))  # second audio → no re-record
    ttfa = _named(metrics, "therapy_turn_ttfa_seconds")
    assert len(ttfa) == 1
    assert ttfa[0]["mode"] == "cold"  # first reply pays warm-up honestly


def test_bottextrelay_accumulates_and_ships_full_reply(
    monkeypatch: pytest.MonkeyPatch, metrics: list[MetricCall]
) -> None:
    recorded: list[str] = []
    relay = BotTextRelay(
        get_language=lambda: "es", get_modality=lambda: "voice", recorder=recorded.append
    )
    pushed = _capture(monkeypatch, relay)
    asyncio.run(relay.process_frame(LLMTextFrame(text="Hola "), DOWN))
    asyncio.run(relay.process_frame(LLMTextFrame(text="mundo"), DOWN))
    asyncio.run(relay.process_frame(LLMFullResponseEndFrame(), DOWN))
    assert recorded == ["Hola mundo"]
    assert _messages(pushed) == [
        {"type": "transcript", "role": "assistant", "language": "es", "text": "Hola mundo"}
    ]
    turns = _named(metrics, "therapy_conversation_turns_total")
    assert turns
    assert turns[0]["outcome"] == "success"


def test_bottextrelay_empty_reply_is_incomplete_and_unsent(
    monkeypatch: pytest.MonkeyPatch, metrics: list[MetricCall]
) -> None:
    recorded: list[str] = []
    relay = BotTextRelay(get_language=lambda: "en", recorder=recorded.append)
    pushed = _capture(monkeypatch, relay)
    asyncio.run(relay.process_frame(LLMFullResponseEndFrame(), DOWN))
    assert recorded == []
    assert not _of_type(pushed, OutputTransportMessageUrgentFrame)
    turns = _named(metrics, "therapy_conversation_turns_total")
    assert turns
    assert turns[0]["outcome"] == "incomplete"


def test_input_audio_probe_accumulates_and_passes_through(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    probe = InputAudioProbe()
    pushed = _capture(monkeypatch, probe)
    half_second = np.zeros(8_000, dtype=np.int16).tobytes()
    one_second = np.full(16_000, 500, dtype=np.int16).tobytes()
    asyncio.run(
        probe.process_frame(
            InputAudioRawFrame(audio=half_second, sample_rate=16_000, num_channels=1), DOWN
        )
    )
    asyncio.run(
        probe.process_frame(
            InputAudioRawFrame(audio=one_second, sample_rate=16_000, num_channels=1), DOWN
        )
    )
    # Both frames pass through untouched; the 1 s RMS-report branch is crossed.
    assert len(_of_type(pushed, InputAudioRawFrame)) == 2
