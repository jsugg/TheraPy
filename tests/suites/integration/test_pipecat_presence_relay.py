from __future__ import annotations

import asyncio

import pytest

pytest.importorskip("pipecat")

from pipecat.frames.frames import (  # noqa: E402
    BotStartedSpeakingFrame,
    BotStoppedSpeakingFrame,
    CancelFrame,
    LLMFullResponseEndFrame,
    OutputTransportMessageUrgentFrame,
    UserStartedSpeakingFrame,
    UserStoppedSpeakingFrame,
)

from tests.utils.pipecat_frames_harness import (  # noqa: E402
    DOWN,
    MetricCall,
)
from tests.utils.pipecat_frames_harness import capture as _capture  # noqa: E402
from tests.utils.pipecat_frames_harness import messages as _messages  # noqa: E402
from tests.utils.pipecat_frames_harness import metrics as metrics  # noqa: E402
from tests.utils.pipecat_frames_harness import named as _named  # noqa: E402
from therapy.dialogue.modality import ReplyModality  # noqa: E402
from therapy.integrations.pipecat.pipeline import PresenceRelay  # noqa: E402
from therapy.server.protocol import presence_message  # noqa: E402


def test_presencerelay_emits_listening_thinking_speaking(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    relay = PresenceRelay(ReplyModality())
    pushed = _capture(monkeypatch, relay)
    asyncio.run(relay.process_frame(UserStartedSpeakingFrame(), DOWN))
    asyncio.run(relay.process_frame(UserStoppedSpeakingFrame(), DOWN))
    asyncio.run(relay.process_frame(BotStartedSpeakingFrame(), DOWN))
    states = _messages(pushed)
    for expected in ("listening", "thinking", "speaking"):
        assert presence_message(expected) in states


def test_presencerelay_barge_in_records_success_outcome(
    monkeypatch: pytest.MonkeyPatch, metrics: list[MetricCall]
) -> None:
    relay = PresenceRelay(ReplyModality())
    _capture(monkeypatch, relay)
    asyncio.run(relay.process_frame(BotStartedSpeakingFrame(), DOWN))  # state → speaking
    asyncio.run(relay.process_frame(UserStartedSpeakingFrame(), DOWN))  # barge begins
    asyncio.run(relay.process_frame(BotStoppedSpeakingFrame(), DOWN))  # barge resolved
    assert {"outcome": "success"} in _named(metrics, "therapy_barge_ins_total")


def test_presencerelay_barge_in_records_error_on_cancel(
    monkeypatch: pytest.MonkeyPatch, metrics: list[MetricCall]
) -> None:
    relay = PresenceRelay(ReplyModality())
    _capture(monkeypatch, relay)
    asyncio.run(relay.process_frame(BotStartedSpeakingFrame(), DOWN))
    asyncio.run(relay.process_frame(UserStartedSpeakingFrame(), DOWN))
    asyncio.run(relay.process_frame(CancelFrame(), DOWN))
    assert _named(metrics, "therapy_barge_ins_total") == [{"outcome": "error"}]


def test_presencerelay_silent_reply_returns_to_listening(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    modality = ReplyModality()
    modality.set_override(False)  # typed → silent reply, no bot audio
    relay = PresenceRelay(modality)
    pushed = _capture(monkeypatch, relay)
    asyncio.run(relay.process_frame(UserStoppedSpeakingFrame(), DOWN))  # thinking
    pushed.clear()
    asyncio.run(relay.process_frame(LLMFullResponseEndFrame(), DOWN))
    assert presence_message("listening") in _messages(pushed)


def test_presencerelay_typed_turn_transcript_marks_thinking(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    relay = PresenceRelay(ReplyModality())
    pushed = _capture(monkeypatch, relay)
    typed = OutputTransportMessageUrgentFrame(
        message={"type": "transcript", "role": "user", "modality": "text", "text": "hi"}
    )
    asyncio.run(relay.process_frame(typed, DOWN))
    assert presence_message("thinking") in _messages(pushed)
