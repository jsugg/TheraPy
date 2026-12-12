# ruff: noqa: F403, F405, F722, UP037
from __future__ import annotations

import pytest

pytest.importorskip("pipecat")

from tests.utils.pipecat_frames_harness import *


def test_bottextrelay_empty_english_reply_is_incomplete_and_has_a_fallback(
    monkeypatch: pytest.MonkeyPatch, metric_calls: list[MetricCall]
) -> None:
    recorded: list[str] = []
    relay = BotTextRelay(
        get_language=lambda: "en",
        recorder=lambda text, _recovery, _answers, _covered, _safety: recorded.append(text),
    )
    pushed = _capture(monkeypatch, relay)
    asyncio.run(relay.process_frame(LLMFullResponseEndFrame(), DOWN))
    transcripts = _transcript_messages(pushed)
    assert len(transcripts) == 1
    assert transcripts[0]["language"] == "en"
    assert transcripts[0]["text"]
    assert recorded == [transcripts[0]["text"]]
    turns = _named(metric_calls, "therapy_conversation_turns_total")
    assert turns
    assert turns[0]["outcome"] == "incomplete"
